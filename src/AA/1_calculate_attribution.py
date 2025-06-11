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
import contextlib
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


def convert_to_triplet_ig(ig_list):
    ig_triplet = []
    ig = np.array(ig_list) # (layer_num, ffn_size)
    for i in range(ig.shape[0]):
        for j in range(ig.shape[1]):
            ig_triplet.append([i, j, ig[i][j]])
    return ig_triplet


def get_context_attr(idx, prompt_without_context, prompt_with_context, answer_obj, args, model, tokenizer, device):
    if not answer_obj or not prompt_without_context or not prompt_with_context:
        raise ValueError(f"Invalid input for example {idx}: empty prompt or answer")
        
    if "gemma" in args.model_name:
        tokens = tokenizer.tokenize(f" {answer_obj}")   # Gemma needs leading space
    else:
        tokens = tokenizer.tokenize(answer_obj)
    gold_label_ids = tokenizer.convert_tokens_to_ids(tokens)
    
    if len(gold_label_ids) == 0:
        raise ValueError(f"No tokens found in answer_obj for example {idx}")

    wo_tokenized_inputs = tokenizer(prompt_without_context, return_tensors="pt")
    wo_input_ids = wo_tokenized_inputs["input_ids"].to(device)
    # attention mask tells us where the padding is.
    wo_attention_mask = wo_tokenized_inputs["attention_mask"].to(device)
    
    w_tokenized_inputs = tokenizer(prompt_with_context, return_tensors="pt")
    w_input_ids = w_tokenized_inputs["input_ids"].to(device)
    w_attention_mask = w_tokenized_inputs["attention_mask"].to(device)

    
    # record results
    res_dict = {
        'idx': idx,
        'wo_all_ffn_activations': [],
        'w_all_ffn_activations': [],
        'all_attr_gold': [],
    }

    # one layer at a time
    num_layers = model.model.config.num_hidden_layers
    for tgt_layer in range(num_layers):
    # for tgt_layer in range(model.model.config.num_hidden_layers):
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
        wo_hook = model.model.layers[tgt_layer].mlp.down_proj.register_forward_hook(wo_forward_hook_fn)
        # Inference mode 
        with torch.no_grad():
            wo_outputs = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
        # get the activations
        wo_ffn_activations = wo_ffn_activations_dict['input']
        w_hook = model.model.layers[tgt_layer].mlp.down_proj.register_forward_hook(w_forward_hook_fn)
        with torch.no_grad():
            w_outputs = model(input_ids=w_input_ids, attention_mask=w_attention_mask)
        w_ffn_activations = w_ffn_activations_dict['input']
        wo_seq_activ = wo_ffn_activations.squeeze(0)
        w_seq_activ  = w_ffn_activations.squeeze(0)

        # position of first generated token in each sequence - with safety checks
        wo_seq_len = wo_seq_activ.shape[0]
        w_seq_len = w_seq_activ.shape[0]
        
        if wo_seq_len < len(gold_label_ids) or w_seq_len < len(gold_label_ids):
            raise ValueError(f"Example {idx}: Generated tokens ({len(gold_label_ids)}) longer than sequence length ({min(wo_seq_len, w_seq_len)})")
            
        gen_start_wo = wo_seq_len - len(gold_label_ids)
        gen_start_w = w_seq_len - len(gold_label_ids)


        wo_hook.remove()
        w_hook.remove()

        # Initialize gold_accum with explicit dimensions to ensure it's a 2D tensor
        gold_accum = torch.zeros_like(wo_seq_activ[-1]).unsqueeze(0)  # Add batch dimension [1, hidden_dim]
        for tok_idx, token_id in enumerate(gold_label_ids):

            # baseline & endpoint activations for the token
            wo_tok = wo_seq_activ[gen_start_wo + tok_idx].unsqueeze(0)     # no grad
            w_tok  = w_seq_activ[gen_start_w  + tok_idx].unsqueeze(0)      

            # difference in activations
            gold_accum += w_tok - wo_tok

        # combine across tokens
        if args.combine_method == "avg":
            gold_accum /= len(gold_label_ids)

        res_dict['wo_all_ffn_activations'].append(
            wo_seq_activ[-1].tolist())     # last token just for reference
        res_dict['w_all_ffn_activations'].append(
            w_seq_activ[-1].tolist())
        
        res_dict['all_attr_gold'].append(
            gold_accum.squeeze(0).tolist())

        
    return res_dict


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
                        choices=[1,2,4,5,10,20],
                        help="The batch size for each inference, you can choose an appropriate value from 1, 2, 4, 5, 10, 20 according to the model size and CUDA mamory.")
    parser.add_argument("--combine_method", 
                        default="avg",
                        choices=["sum", "avg"],
                        help="How to combine IG over multiple gold tokens (sum|avg).")
    parser.add_argument("--max_new_tokens",
                    default=64,
                    type=int,
                    help="Maximum tokens to generate for the CoT answer.")
    parser.add_argument("--cn_dir",
                    default=None,
                    type=str,
                    help="Directory to save the top neurons JSON file.")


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

    output_prefix = f"{args.dataset_name}-{args.model_name}-context"
    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(args.__dict__, open(os.path.join(args.output_dir, output_prefix + '.args.json'), 'w'), sort_keys=True, indent=2)

    # prepare dataset
    with open(args.data_path, "r", encoding="utf-8") as fin:
        data = []
        for json_line in fin:
            line = json.loads(json_line)
            data.append(line)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    print("***** CUDA.empty_cache() *****")
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(args.model_path, use_cache=True, low_cpu_mem_usage=True, device_map=device, torch_dtype=torch.float16)
    
    # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    # model.resize_token_embeddings(len(tokenizer))
    
    # # data parallel
    # if n_gpu > 1:
    #     model = torch.nn.DataParallel(model)

    model.eval()
    

    tic = time.perf_counter()
    count = 0
    print(f"Start process, dataset size: {len(data)}")
    
    # Initialize dictionary to accumulate attributions for averaging
    cumulative_attrs = {}  # {(layer, neuron): [sum_attribution, count]}
    
    # Set up file path for generated answers
    
    # Open output file for generated answers
    with open(os.path.join(args.output_dir, 'generated_answers.jsonl'), 'a', encoding='utf-8') as gen_fw:
        
        for idx, example in enumerate(tqdm(data)):
            
            prompt_with_context = example["question_with_cot"].strip()
            prompt_without_context = example["question"].strip()

            #ask the model to generate full CoT answer
            with torch.no_grad():                          
                inputs = tokenizer(prompt_with_context,
                                    return_tensors="pt").to(device)
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id
                )
            target_ids = gen_ids[0, inputs["input_ids"].size(1):]
            answer_obj = tokenizer.decode(target_ids,
                                            skip_special_tokens=True).strip()
            
            # Check if generated answer is empty
            if not answer_obj:
                print(f"Warning: Empty generated answer for example {idx}. Using a default token.")
                answer_obj = "."  # Use simple default token

            #  append generated answer to both prompts for teacher-forcing
            prompt_with_context_full   = prompt_with_context + " " + answer_obj
            prompt_without_context_full = prompt_without_context + " " + answer_obj                    # Get context attribution with error handling

            res_dict = get_context_attr(idx, prompt_without_context_full, prompt_with_context_full, 
                                        answer_obj, args, model, tokenizer, device)
            
            # Process attributions for averaging
            attribution_triplets = convert_to_triplet_ig(res_dict["all_attr_gold"])
            
            # Accumulate attributions for averaging later
            for layer_idx, neuron_idx, attr_value in attribution_triplets:
                neuron_key = (layer_idx, neuron_idx)
                if neuron_key not in cumulative_attrs:
                    cumulative_attrs[neuron_key] = [attr_value, 1]
                else:
                    cumulative_attrs[neuron_key][0] += attr_value
                    cumulative_attrs[neuron_key][1] += 1
            
            count += 1
            
            # Save generated answer directly to the already-open file
            json.dump({
                'idx': idx,
                'prompt_with_context': prompt_with_context,
                'prompt_without_context': prompt_without_context,
                'generated_answer': answer_obj
            }, gen_fw)
            gen_fw.write('\n')
                

                
            # Clear cache every 5 examples to balance speed and memory
            if idx % 5 == 0:
                torch.cuda.empty_cache()

        
    print(f"Processed {count}/{len(data)} examples successfully")
    
    # Calculate averages and convert to format [layer, neuron, avg_attribution]
    neuron_attributions = []
    for (layer_idx, neuron_idx), (attr_sum, attr_count) in cumulative_attrs.items():
        avg_attr = attr_sum / attr_count
        neuron_attributions.append([layer_idx, neuron_idx, avg_attr])
    
    # Sort by average attribution value (descending)
    neuron_attributions.sort(key=lambda x: x[2], reverse=True)
    
    # Get the top 100 neurons
    top_neurons = neuron_attributions[:100]
    
    # Save top neurons in the specified format
    if args.cn_dir:
        os.makedirs(args.cn_dir, exist_ok=True)
        cn_output_path = os.path.join(args.cn_dir, f"{args.dataset_name}-{args.model_name}-cn_bag-context.json")
        with open(cn_output_path, 'w') as f:
            json.dump(top_neurons, f, indent=2)
        print(f"Saved top 100 neurons in {cn_output_path}")
    
    # Also save complete attribution results for reference
    avg_output_path = os.path.join(args.output_dir, output_prefix + '.avg_attributions.json')
    with open(avg_output_path, 'w') as f:
        json.dump({
            "dataset_size": len(data),
            "processed_examples": count,
            "attributions": neuron_attributions
        }, f, indent=2)
    
    print(f"Saved all neuron attributions in {avg_output_path}")

    toc = time.perf_counter()
    time_str = f"***** Costing time: {toc - tic:0.4f} seconds *****"
    print(time_str)
    json.dump(time_str, open(os.path.join(args.output_dir, output_prefix + '.time.json'), 'w'))


if __name__ == "__main__":
    main()