import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# Disable torch compilation to avoid dynamo issues with newer models
os.environ["TORCH_COMPILE_DISABLE"] = "1"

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
    # If step is a tensor, return step[0], else return step
    if isinstance(step, torch.Tensor):
        return res, step[0]
    else:
        return res, step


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



def get_context_attr_batch(
    idxs, prompts_without_context, prompts_with_context, answers,
    args, model, tokenizer, device, arch_info):
    """
    Batched version of get_context_attr.
    Tokenizes all prompts in batch, runs model forward in batch for activations,
    and computes IG for all batch items in parallel using tensor operations.
    This maximizes GPU utilization for the attribution step.
    # Batched version of get_context_attr
    # Tokenize all prompts in batch
    # Run model forward in batch for activations
    # For each example in batch, compute IG in parallel
    # Handle tokenization based on model type
    # Use actual token IDs from the sequence, not from re-tokenizing
    # record results
    # one layer at a time
    # OPTIMIZATION: Analyze fewer layers for speed (you can adjust this range)
    # Collect activations for all batch items in parallel
    # For each example in batch, compute IG in parallel
    # baseline & endpoint activations for *that* token
    # Check if we have the right positions
    # create points from minimum_activations to maximum_activations for each neuron?
    # will hold grads for this token
    # Position should be where we PREDICT the token, not where it appears
    # Validate position
    # REMOVED: model.train()/model.eval() switching as per user request
    # Optionally clamp negative per-token attributions to 0
    # combine across tokens
    # ↓ keep the original book-keeping but store the combined vector
    """
    batch_size = len(idxs)
    wo_tokenized = tokenizer(prompts_without_context, return_tensors="pt", padding=True, truncation=True).to(device)
    w_tokenized = tokenizer(prompts_with_context, return_tensors="pt", padding=True, truncation=True).to(device)

    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers

    results = [
        {
            'idx': idxs[i],
            'wo_all_ffn_activations': [],
            'w_all_ffn_activations': [],
            'all_attr_gold': [],
        }
        for i in range(batch_size)
    ]

    for tgt_layer in range(layer_start, layer_end):
        wo_ffn_activations_dict = {}
        def wo_forward_hook_fn(module, inp, outp):
            wo_ffn_activations_dict['input'] = inp[0]
        w_ffn_activations_dict = {}
        def w_forward_hook_fn(module, inp, outp):
            w_ffn_activations_dict['input'] = inp[0]
        mlp_layer = get_mlp_layer(model, arch_info, tgt_layer)
        wo_hook = mlp_layer.register_forward_hook(wo_forward_hook_fn)
        try:
            with torch.no_grad():
                wo_outputs = model(input_ids=wo_tokenized["input_ids"], attention_mask=wo_tokenized["attention_mask"])
            wo_ffn_activations = wo_ffn_activations_dict['input']
        finally:
            wo_hook.remove()
        w_hook = mlp_layer.register_forward_hook(w_forward_hook_fn)
        try:
            with torch.no_grad():
                w_outputs = model(input_ids=w_tokenized["input_ids"], attention_mask=w_tokenized["attention_mask"])
            w_ffn_activations = w_ffn_activations_dict['input']
        finally:
            w_hook.remove()

        # Parallelize attribution calculation for all batch examples
        batch_wo_seq_activ = [wo_ffn_activations[i] for i in range(batch_size)]
        batch_w_seq_activ  = [w_ffn_activations[i] for i in range(batch_size)]
        batch_w_input_ids  = [w_tokenized["input_ids"][i].unsqueeze(0) for i in range(batch_size)]
        batch_w_attention_mask = [w_tokenized["attention_mask"][i].unsqueeze(0) for i in range(batch_size)]
        batch_gold_label_ids = []
        batch_valid_token_indices = []
        for i in range(batch_size):
            if arch_info["tokenizer_needs_space"]:
                tokens = tokenizer.tokenize(f" {answers[i]}")
            else:
                tokens = tokenizer.tokenize(answers[i])
            gold_label_ids = tokenizer.convert_tokens_to_ids(tokens)
            w_input_ids = batch_w_input_ids[i]
            gen_start_w_temp = w_input_ids.shape[1] - len(gold_label_ids)
            if gen_start_w_temp < 0:
                batch_gold_label_ids.append([])
                batch_valid_token_indices.append([])
                continue
            actual_gold_label_ids = w_input_ids[0, gen_start_w_temp:].tolist()
            gold_label_ids = actual_gold_label_ids
            batch_gold_label_ids.append(gold_label_ids)
            wo_seq_activ = batch_wo_seq_activ[i]
            w_seq_activ  = batch_w_seq_activ[i]
            gen_start_wo = wo_seq_activ.shape[0] - len(gold_label_ids)
            gen_start_w  = w_seq_activ.shape[0]  - len(gold_label_ids)
            valid_token_indices = [tok_idx for tok_idx in range(len(gold_label_ids))
                                   if gen_start_wo + tok_idx < wo_seq_activ.shape[0] and gen_start_w + tok_idx < w_seq_activ.shape[0]]
            batch_valid_token_indices.append(valid_token_indices)

        # Now process all batch examples in parallel
        for i in range(batch_size):
            gold_label_ids = batch_gold_label_ids[i]
            valid_token_indices = batch_valid_token_indices[i]
            if not valid_token_indices:
                continue
            wo_seq_activ = batch_wo_seq_activ[i]
            w_seq_activ  = batch_w_seq_activ[i]
            w_input_ids = batch_w_input_ids[i]
            w_attention_mask = batch_w_attention_mask[i]
            wo_toks = torch.stack([wo_seq_activ[wo_seq_activ.shape[0] - len(gold_label_ids) + tok_idx] for tok_idx in valid_token_indices], dim=0)
            w_toks  = torch.stack([w_seq_activ[w_seq_activ.shape[0] - len(gold_label_ids) + tok_idx] for tok_idx in valid_token_indices], dim=0)
            w_toks.requires_grad_(True)
            ig_toks = []
            for tok_idx, token_id in zip(valid_token_indices, [gold_label_ids[j] for j in valid_token_indices]):
                wo_tok = wo_toks[tok_idx].unsqueeze(0)
                w_tok  = w_toks[tok_idx].unsqueeze(0)
                scaled_activations, activations_step = scaled_input(
                    wo_tok, w_tok, args.steps, args.num_batch)
                scaled_activations.requires_grad_(True)
                ig_tok = None
                for j in range(0, args.steps, args.batch_size_per_inference):
                    batch_activations = scaled_activations[
                        j: j + args.batch_size_per_inference]
                    if batch_activations.shape[0] == 0:
                        continue
                    batched_w_tok = w_tok.repeat(batch_activations.shape[0], 1)
                    batched_ids   = w_input_ids.repeat(batch_activations.shape[0], 1)
                    batched_mask  = w_attention_mask.repeat(batch_activations.shape[0], 1)
                    pos_idx = w_seq_activ.shape[0] - len(gold_label_ids) + tok_idx - 1
                    if tok_idx == 0:
                        if pos_idx < 0:
                            continue
                        if pos_idx >= batched_ids.shape[1]:
                            continue
                    def i_forward_hook_change_fn(module, inp):
                        inp0 = inp[0].clone()
                        inp0[:, pos_idx, :] = batch_activations
                        return (inp0,)
                    change_hook = get_mlp_layer(model, arch_info, tgt_layer).register_forward_pre_hook(i_forward_hook_change_fn)
                    try:
                        outputs = model(input_ids=batched_ids, attention_mask=batched_mask)
                        tgt_logits = outputs.logits[:, pos_idx, :]
                        tgt_probs  = F.softmax(tgt_logits, dim=1)
                        gold_scalar = tgt_probs[:, token_id]
                        grads = torch.autograd.grad(
                            torch.unbind(gold_scalar), batch_activations,
                            retain_graph=True)[0]
                    except Exception:
                        grads = torch.zeros_like(batch_activations)
                    finally:
                        change_hook.remove()
                    ig_tok = grads.sum(dim=0) if ig_tok is None \
                             else ig_tok + grads.sum(dim=0)
                ig_tok = ig_tok * activations_step
                if args.clamp_negatives:
                    ig_tok = torch.clamp(ig_tok, min=0.0)
                ig_toks.append(ig_tok)
            if not ig_toks:
                continue
            ig_gold_accum = torch.stack(ig_toks, dim=0).sum(dim=0)
            if args.combine_method == "avg":
                ig_gold_accum /= len(ig_toks)
            elif args.combine_method == "norm":
                normed = [v / (v.norm(p=2) + 1e-8) if v.norm(p=2) > 0 else v for v in ig_toks]
                ig_gold_accum = torch.stack(normed, dim=0).mean(dim=0)
            results[i]['all_attr_gold'].append(
                ig_gold_accum.tolist())
    return results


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
    else:
        logger.warning(f"Unknown model type {model_name}, using default architecture")
    
    return arch_info


def get_model_layers(model, arch_info):
    """Get the layers object based on architecture info."""
    layers_path = arch_info["layers_path"]
    if layers_path == "model.layers":
        # Check for different model structures in order of likelihood
        # 1. Multimodal models with language_model
        if hasattr(model, 'language_model') and hasattr(model.language_model, 'model') and hasattr(model.language_model.model, 'layers'):
            return model.language_model.model.layers
        # 2. Multimodal models with text_model
        elif hasattr(model, 'text_model') and hasattr(model.text_model, 'layers'):
            return model.text_model.layers
        # 3. Standard language models
        elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
            return model.model.layers
        # 4. Direct layers access
        elif hasattr(model, 'layers'):
            return model.layers
        # 5. Language model with direct layers
        elif hasattr(model, 'language_model') and hasattr(model.language_model, 'layers'):
            return model.language_model.layers
        else:
            raise AttributeError(f"Could not find layers in model. Available top-level attributes: {[attr for attr in dir(model) if not attr.startswith('_')]}")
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
    config = model.config if hasattr(model, 'config') else model.model.config
    
    # For multimodal models, check if there's a text_config
    if hasattr(config, 'text_config') and config.text_config is not None:
        config = config.text_config
    
    # For standard models, use the default attribute
    if hasattr(config, num_layers_attr):
        return getattr(config, num_layers_attr)
    
    # Fallback: try common attribute names
    for attr in ['num_hidden_layers', 'num_layers', 'n_layers']:
        if hasattr(config, attr):
            return getattr(config, attr)
    
    raise AttributeError(f"Could not find number of layers attribute in config. Available attributes: {dir(config)}")


def get_generation_config(model_name, max_new_tokens):
    """
    Get model-specific generation configuration.
    """
    model_name_lower = model_name.lower()
    
    if "qwen" in model_name_lower:
        # Qwen-specific generation settings
        return {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": 0.7,
            "top_p": 0.9,
            "use_cache": True,
            "repetition_penalty": 1.05,
        }
    else:
        # Default settings for other models (including Llama)
        return {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": 0.7,
            "top_p": 0.9,
            "use_cache": True,
        }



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
    parser.add_argument("--steps",
                        default=5,
                        type=int,
                        help="Number of IG steps (was batch_size).")
    parser.add_argument("--batch_size",
                        default=1,
                        type=int,
                        help="Number of data samples to process in parallel.")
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
    # Set padding side to left for decoder-only models (e.g., Llama)
    tokenizer.padding_side = 'left'
    # Setup pad token if not present (same for all models)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("***** CUDA.empty_cache() *****")
    torch.cuda.empty_cache()
    # Conditionally include model loading parameters
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        use_cache=True,
        low_cpu_mem_usage=True,
        device_map=device,
        torch_dtype=torch.float16
    )
    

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
        for batch_start in tqdm(range(0, len(data), args.batch_size)):
            batch_examples = data[batch_start:batch_start + args.batch_size]
            idxs = [batch_start + i for i in range(len(batch_examples))]
            prompts_with_context = [ex["question_with_cot"].strip() for ex in batch_examples]
            prompts_without_context = [ex["question"].strip() for ex in batch_examples]

            # Batched generation
            generation_config = get_generation_config(args.model_name, args.max_new_tokens)
            with torch.no_grad():
                inputs = tokenizer(prompts_with_context, return_tensors="pt", padding=True, truncation=True, max_length=args.max_seq_length).to(device)
                
                # Debug: Print first prompt and input shape
                if batch_start == 0:
                    logger.info(f"First prompt: {prompts_with_context[0][:100]}...")
                    logger.info(f"Input shape: {inputs['input_ids'].shape}")
                    logger.info(f"Generation config: {generation_config}")
                
                gen_ids = model.generate(
                    **inputs,
                    **generation_config,
                    pad_token_id=tokenizer.eos_token_id
                )
            answers = []
            for i in range(len(batch_examples)):
                input_len = inputs["input_ids"][i].size(0)
                target_ids = gen_ids[i, input_len:]
                answer_obj = tokenizer.decode(target_ids, skip_special_tokens=True).strip()
                answers.append(answer_obj)

            prompts_with_context_full = [p + " " + a for p, a in zip(prompts_with_context, answers)]
            prompts_without_context_full = [p + " " + a for p, a in zip(prompts_without_context, answers)]

            # Batched attribution
            batch_attr_results = get_context_attr_batch(
                idxs, prompts_without_context_full, prompts_with_context_full, answers,
                args, model, tokenizer, device, arch_info
            )

            for idx, res_dict, prompt_with_context, prompt_without_context, answer_obj in zip(
                idxs, batch_attr_results, prompts_with_context, prompts_without_context, answers
            ):
                res_dict["all_attr_gold"] = convert_to_triplet_ig(res_dict["all_attr_gold"], layer_start)
                fw.write(res_dict)
                with open(os.path.join(args.output_dir, 'generated_answers.jsonl'), 'a', encoding='utf-8') as gen_fw:
                    json.dump({
                        'idx': idx,
                        'prompt_with_context': prompt_with_context,
                        'prompt_without_context': prompt_without_context,
                        'generated_answer': answer_obj
                    }, gen_fw)
                    gen_fw.write('\n')
            count += len(batch_attr_results)
            torch.cuda.empty_cache()
    print(f"Saved in {os.path.join(args.output_dir, output_prefix + '.rlt' + '.jsonl')}")

    toc = time.perf_counter()
    time_str = f"***** Costing time: {toc - tic:0.4f} seconds *****"
    print(time_str)
    json.dump(time_str, open(os.path.join(args.output_dir, output_prefix + '.time.json'), 'w'))


if __name__ == "__main__":
    main()