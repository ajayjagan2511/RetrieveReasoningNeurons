import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import logging
import argparse
import math
import torch
import random
import numpy as np
import json, jsonlines
import pickle
import time
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch.nn.functional as F


# set logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)


def scaled_input(minimum_activations, maximum_activations, batch_size, num_batch):

    num_points = batch_size * num_batch
    step = (maximum_activations - minimum_activations) / num_points  # (1, ffn_size)

    res = torch.cat([torch.add(minimum_activations, step * i) for i in range(num_points)], dim=0)  # (num_points, ffn_size)
    return res, step[0] # why [0]? - to make it 1D


def convert_to_triplet_ig(ig_list, layer_start_idx=0):
    ig_triplet = []
    ig = np.array(ig_list) # (layer_num, ffn_size)
    max_ig = ig.max()  # maximum attribution score
    for i in range(ig.shape[0]):
        for j in range(ig.shape[1]):
            #thresholding
            if ig[i][j] >= max_ig * 0.1:
                # Use actual layer index (layer_start_idx + i) instead of assuming i
                actual_layer_idx = layer_start_idx + i
                ig_triplet.append([actual_layer_idx, j, ig[i][j]])
    return ig_triplet


def get_context_attr(idx, prompt_without_context, prompt_with_context, answer_obj, args, model, tokenizer, device, arch_info):
    # Handle tokenization based on model type
    if arch_info["tokenizer_needs_space"]:
        tokens = tokenizer.tokenize(f" {answer_obj}")   # Some models need leading space
    else:
        tokens = tokenizer.tokenize(answer_obj)
    gold_label_ids = tokenizer.convert_tokens_to_ids(tokens)
    
    wo_tokenized_inputs = tokenizer(prompt_without_context, return_tensors="pt")
    wo_input_ids = wo_tokenized_inputs["input_ids"].to(device)
    # attention mask tells us where the padding is.
    wo_attention_mask = wo_tokenized_inputs["attention_mask"].to(device)
    
    w_tokenized_inputs = tokenizer(prompt_with_context, return_tensors="pt")
    w_input_ids = w_tokenized_inputs["input_ids"].to(device)
    w_attention_mask = w_tokenized_inputs["attention_mask"].to(device)
    
    # CRITICAL FIX: Use actual token IDs from the sequence, not from re-tokenizing
    gen_start_w_temp = w_input_ids.shape[1] - len(gold_label_ids)
    actual_gold_label_ids = w_input_ids[0, gen_start_w_temp:].tolist()
    
    # Use the actual token IDs from the sequence
    gold_label_ids = actual_gold_label_ids
    
    # record results
    res_dict = {
        'idx': idx,
        'wo_all_ffn_activations': [],
        'w_all_ffn_activations': [],
        'all_attr_gold': [],
    }

    # one layer at a time
    num_layers = get_num_hidden_layers(model, arch_info)
    # OPTIMIZATION: Analyze fewer layers for speed (you can adjust this range)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers
    
    for tgt_layer in range(layer_start, layer_end):
        
        wo_ffn_activations_dict = dict()
        def wo_forward_hook_fn(module, inp, outp):
            wo_ffn_activations_dict['input'] = inp[0]  # inp type is Tuple

        w_ffn_activations_dict = dict()
        def w_forward_hook_fn(module, inp, outp):
            w_ffn_activations_dict['input'] = inp[0]
        # ========================== get activations when there is no context in the prompt =========================
        # Outer model is the class, inner model is the actual block. Layer number can be specified.
        # within each layer, the first part is the attention, and the second part is the feed forward network(MLP).
        # down projection is the final linear layer in the MLP.
        # hook enables us to add a custom function to the forward pass of a layer. - w/wo_forward_hook_fn
        mlp_layer = get_mlp_layer(model, arch_info, tgt_layer)
        wo_hook = mlp_layer.register_forward_hook(wo_forward_hook_fn)
        # Inference mode 
        with torch.no_grad():
            wo_outputs = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
        # get the activations
        wo_ffn_activations = wo_ffn_activations_dict['input']
        w_hook = mlp_layer.register_forward_hook(w_forward_hook_fn)
        with torch.no_grad():
            w_outputs = model(input_ids=w_input_ids, attention_mask=w_attention_mask)
        w_ffn_activations = w_ffn_activations_dict['input']
        wo_seq_activ = wo_ffn_activations.squeeze(0)
        w_seq_activ  = w_ffn_activations.squeeze(0)

        # position of first generated token in each sequence                   
        gen_start_wo = wo_seq_activ.shape[0] - len(gold_label_ids)
        gen_start_w  = w_seq_activ.shape[0]  - len(gold_label_ids)

        # container to accumulate IG across tokens                            
        ig_gold_accum = torch.zeros_like(w_seq_activ[0])
        per_token_igs = []  # For normalization method
        wo_hook.remove()
        w_hook.remove()

        
        for tok_idx, token_id in enumerate(gold_label_ids):

            # baseline & endpoint activations for *that* token
            wo_tok = wo_seq_activ[gen_start_wo + tok_idx].unsqueeze(0)     # no grad
            w_tok  = w_seq_activ[gen_start_w  + tok_idx].unsqueeze(0)       # will need grad
            
            # Check if we have the right positions
            if gen_start_wo + tok_idx >= wo_seq_activ.shape[0]:
                continue
            if gen_start_w + tok_idx >= w_seq_activ.shape[0]:
                continue
            
            w_tok.requires_grad_(True)

            # create points from minimum_activations to maximum_activations for each neuron?
            scaled_activations, activations_step = scaled_input(
                wo_tok, w_tok, args.batch_size, args.num_batch)          # (m, d)
            scaled_activations.requires_grad_(True)

            # will hold grads for this token
            ig_tok = None

            for i in range(0, args.batch_size, args.batch_size_per_inference):
                batch_activations = scaled_activations[
                    i: i + args.batch_size_per_inference]                # (b,d)

                batched_w_tok = w_tok.repeat(args.batch_size_per_inference, 1)
                batched_ids   = w_input_ids.repeat(args.batch_size_per_inference, 1)
                batched_mask  = w_attention_mask.repeat(args.batch_size_per_inference, 1)

                # CRITICAL FIX: Position should be where we PREDICT the token, not where it appears
                pos_idx = gen_start_w + tok_idx - 1  # Position to predict the current token
                
                # Validate position
                if tok_idx == 0:
                    if pos_idx < 0:
                        continue
                    if pos_idx >= batched_ids.shape[1]:
                        continue

                def i_forward_hook_change_fn(module, inp):
                    inp0 = inp[0].clone()  # Clone to avoid in-place modification issues
                    original_shape = inp0.shape
                    inp0[:, pos_idx, :] = batch_activations
                    return (inp0,)

                change_hook = get_mlp_layer(model, arch_info, tgt_layer).register_forward_pre_hook(i_forward_hook_change_fn)
                
                # REMOVED: model.train()/model.eval() switching as per user request
                outputs = model(input_ids=batched_ids,
                                attention_mask=batched_mask)
                
                tgt_logits = outputs.logits[:, pos_idx, :]                # (b,|V|)
                tgt_probs  = F.softmax(tgt_logits, dim=1)                 # (b,|V|)

                # scalar prob for THIS gold token
                gold_scalar = tgt_probs[:, token_id]                      # (b,)
                
                # Compute gradient of the gold‐token probability w.r.t. the FFN inputs - per neuron
                try:
                    grads = torch.autograd.grad(
                        torch.unbind(gold_scalar), batch_activations,
                        retain_graph=True)[0]                                 # (b,d)
                except RuntimeError as e:
                    grads = torch.zeros_like(batch_activations)

                change_hook.remove()

                ig_tok = grads.sum(dim=0) if ig_tok is None \
                         else ig_tok + grads.sum(dim=0)

            ig_tok = ig_tok * activations_step                            # (d,)
            
            # Optionally clamp negative per-token attributions to 0
            if args.clamp_negatives:
                ig_tok = torch.clamp(ig_tok, min=0.0)
            per_token_igs.append(ig_tok)
            ig_gold_accum += ig_tok
        # combine across tokens
        if args.combine_method == "avg":
            ig_gold_accum /= len(gold_label_ids)
        elif args.combine_method == "norm":
            # Normalize each token's attribution vector, then average
            normed = [v / (v.norm(p=2) + 1e-8) if v.norm(p=2) > 0 else v for v in per_token_igs]
            ig_gold_accum = torch.stack(normed, dim=0).mean(dim=0)

        # ↓ keep the original book-keeping but store the combined vector
        res_dict['wo_all_ffn_activations'].append(
            wo_seq_activ[-1].tolist())     # last token just for reference
        res_dict['w_all_ffn_activations'].append(
            w_seq_activ[-1].tolist())
        
        res_dict['all_attr_gold'].append(
            ig_gold_accum.tolist())


    return res_dict


def get_model_architecture_info(model, model_name, mlp_proj_type="down_proj"):
    """
    Get model-specific architecture information for different model types.
    Returns a dictionary with architecture-specific paths and configurations.
    """
    model_name_lower = model_name.lower()
    
    # Default architecture info (works for most models including Llama, Qwen)
    arch_info = {
        "layers_path": "model.layers",
        "mlp_path": f"mlp.{mlp_proj_type}",
        "num_layers_attr": "num_hidden_layers",
        "tokenizer_needs_space": False,
        "model_type": "unknown"
    }
    
    # Override specific values for known models
    if "qwen" in model_name_lower:
        arch_info["model_type"] = "qwen"
    elif "llama" in model_name_lower:
        arch_info["model_type"] = "llama"
    elif "gemma" in model_name_lower:
        arch_info["model_type"] = "gemma"
        arch_info["tokenizer_needs_space"] = True  # Only Gemma needs space
    else:
        logger.warning(f"Unknown model type {model_name}, using default architecture")
    
    return arch_info


def get_model_layers(model, arch_info):
    """Get the layers object based on architecture info."""
    layers_path = arch_info["layers_path"]
    if layers_path == "model.layers":
        return model.model.layers
    else:
        # For future model architectures with different paths
        parts = layers_path.split(".")
        obj = model
        for part in parts:
            obj = getattr(obj, part)
        return obj


def get_mlp_layer(model, arch_info, layer_idx):
    """Get the MLP projection layer for a specific layer index."""
    layers = get_model_layers(model, arch_info)
    mlp_path = arch_info["mlp_path"]
    
    # Handle common MLP paths
    if mlp_path in ["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]:
        layer_obj = layers[layer_idx]
        proj_name = mlp_path.split(".")[-1]  # Extract "down_proj", "up_proj", etc.
        return getattr(layer_obj.mlp, proj_name)
    else:
        # For future model architectures with different MLP paths
        parts = mlp_path.split(".")
        obj = layers[layer_idx]
        for part in parts:
            obj = getattr(obj, part)
        return obj


def get_num_hidden_layers(model, arch_info):
    """Get the number of hidden layers based on architecture info."""
    num_layers_attr = arch_info["num_layers_attr"]
    return getattr(model.config if hasattr(model, 'config') else model.model.config, num_layers_attr)


def get_generation_config(model_name, max_new_tokens):
    """
    Get model-specific generation configuration.
    """
    model_name_lower = model_name.lower()
    
    base_config = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": 0.7,
        "top_p": 0.9,
        "use_cache": True,
        "early_stopping": True
    }
    
    if "qwen" in model_name_lower:
        # Qwen-specific generation settings
        return {
            **base_config,
            "repetition_penalty": 1.05,  # Qwen often benefits from repetition penalty
        }
    else:
        # Default settings
        return base_config



def main():
    parser = argparse.ArgumentParser()

    # Basic parameters
    parser.add_argument("--data_path",
                        default=None,
                        type=str,
                        required=True,
                        help="The input data path. Should be .json file for the MLM task. ")
    parser.add_argument("--model_path", 
                        default=None, 
                        type=str, 
                        required=True,
                        help="Path to local pretrained model or model identifier from huggingface.co/models.")
    parser.add_argument("--output_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--dataset_name",
                        type=str,
                        default=None,
                        help="Dataset name as output prefix to indentify each running of experiment.")
    parser.add_argument("--model_name",
                        default=None,
                        type=str,
                        help="Model name as output prefix to indentify each running of experiment.")

    # Other parameters
    parser.add_argument("--max_seq_length",
                        default=128,
                        type=int,
                        help="The maximum total input sequence length after WordPiece tokenization. \n"
                            "Sequences longer than this will be truncated, and sequences shorter \n"
                            "than this will be padded.")
    parser.add_argument("--no_cuda",
                        default=False,
                        action='store_true',
                        help="Whether not to use CUDA when available")
    parser.add_argument("--gpu_id",
                        type=str,
                        default='0',
                        help="available gpu id")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help="random seed for initialization")

    # parameters about integrated grad
    parser.add_argument("--num_batch",
                        default=1,
                        type=int,
                        help="Number of examples for each run.")
    parser.add_argument("--batch_size",
                        default=5,
                        type=int,
                        help="The m in the paper.")
    parser.add_argument("--batch_size_per_inference",
                        default=2,
                        type=int,
                        help="The batch size for each inference.")
    parser.add_argument("--num_layers_analyze", 
                        default=8,
                        type=int,
                        help="Number of last layers to analyze.")
    parser.add_argument("--combine_method",             # <-- keep internal name
                        default="avg",
                        choices=["sum", "avg", "norm"],
                        help="How to combine IG over multiple gold tokens (sum|avg|norm). 'norm' normalizes each token's attribution vector before combining.")
    parser.add_argument("--max_new_tokens",
                    default=64,
                    type=int,
                    help="Maximum tokens to generate for the CoT answer.")
    parser.add_argument("--mlp_proj_type",
                    default="down_proj",
                    type=str,
                    choices=["down_proj", "up_proj", "gate_proj"],
                    help="Which MLP projection layer to analyze (down_proj|up_proj|gate_proj).")
    parser.add_argument("--clamp_negatives",
                    default=False,
                    action='store_true',
                    help="Clamp negative attribution values to 0 before neuron identification.")


    args = parser.parse_args()

    # set device
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device("cpu")
        n_gpu = 0
    elif len(args.gpu_id) == 1:
        device = torch.device("cuda:%s" % args.gpu_id)
        n_gpu = 1
    else:
        # TODO: To implement multi gpus
        pass
    print("device: {} n_gpu: {}, distributed training: {}".format(device, n_gpu, bool(n_gpu > 1)))


    # set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

    output_prefix = f"{args.dataset_name}-{args.model_name}-{args.mlp_proj_type}-context"
    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(args.__dict__, open(os.path.join(args.output_dir, output_prefix + '.args.json'), 'w'), sort_keys=True, indent=2)

    # prepare dataset
    with open(args.data_path, "r", encoding="utf-8") as fin:
        data = []
        for json_line in fin:
            line = json.loads(json_line)
            data.append(line)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    # Setup pad token if not present (same for all models)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("***** CUDA.empty_cache() *****")
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(args.model_path, use_cache=True, low_cpu_mem_usage=True, device_map=device, torch_dtype=torch.float16)
    

    model.eval()
    
    # Log model architecture information
    arch_info = get_model_architecture_info(model, args.model_name, args.mlp_proj_type)
    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers
    
    logger.info(f"Detected model type: {arch_info['model_type']}")
    logger.info(f"Number of hidden layers: {num_layers}")
    logger.info(f"Using layers {layer_start} to {layer_end - 1} for attribution analysis ({args.num_layers_analyze} layers)")
    logger.info(f"Analyzing MLP component: {args.mlp_proj_type}")
    

    tic = time.perf_counter()
    count = 0
    print(f"Start process, dataset size: {len(data)}")
    with jsonlines.open(os.path.join(args.output_dir, output_prefix + '.rlt' + '.jsonl'), 'w') as fw:
        for idx, example in enumerate(tqdm(data)):                    
                    
            prompt_with_context   = example["question_with_cot"].strip()
            prompt_without_context = example["question"].strip()

            #ask the model to generate full CoT answer
            generation_config = get_generation_config(args.model_name, args.max_new_tokens)
            with torch.no_grad():                          
                inputs = tokenizer(prompt_with_context,
                                    return_tensors="pt").to(device)
                gen_ids = model.generate(
                    **inputs,
                    **generation_config,
                    pad_token_id=tokenizer.eos_token_id
                )
            target_ids = gen_ids[0, inputs["input_ids"].size(1):]
            answer_obj = tokenizer.decode(target_ids,
                                            skip_special_tokens=True).strip()
            # if(idx ==1):
            #     print(f"Example {idx} with context: {prompt_with_context}")
            #     print(f"Example {idx} without context: {prompt_without_context}")
            #     print(f"Generated answer: {answer_obj}")

            #  append generated answer to both prompts for teacher-forcing
            prompt_with_context_full   = prompt_with_context + " " + answer_obj
            prompt_without_context_full = prompt_without_context + " " + answer_obj

            res_dict = get_context_attr(idx, prompt_without_context_full, prompt_with_context_full, answer_obj, args, model, tokenizer, device, arch_info)
            # Convert to triplet format with correct layer indices
            res_dict["all_attr_gold"] = convert_to_triplet_ig(res_dict["all_attr_gold"], layer_start)
            
            fw.write(res_dict)
            count += 1
            torch.cuda.empty_cache()

            # Save generated answer to a jsonl file
            with open(os.path.join(args.output_dir, 'generated_answers.jsonl'), 'a', encoding='utf-8') as gen_fw:
                json.dump({
                    'idx': idx,
                    'prompt_with_context': prompt_with_context,
                    'prompt_without_context': prompt_without_context,
                    'generated_answer': answer_obj
                }, gen_fw)
                gen_fw.write('\n')
        
    print(f"Saved in {os.path.join(args.output_dir, output_prefix + '.rlt' + '.jsonl')}")

    toc = time.perf_counter()
    time_str = f"***** Costing time: {toc - tic:0.4f} seconds *****"
    print(time_str)
    json.dump(time_str, open(os.path.join(args.output_dir, output_prefix + '.time.json'), 'w'))


if __name__ == "__main__":
    main()