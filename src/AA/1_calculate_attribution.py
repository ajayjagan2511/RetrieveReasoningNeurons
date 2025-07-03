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
from typing import List, Dict, Any

# set logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

def get_model_architecture_info(model, model_name):
    model_name_lower = model_name.lower()
    arch_info = {
        "layers_path": "model.layers",
        "mlp_path": "mlp.down_proj",
        "num_layers_attr": "num_hidden_layers",
        "tokenizer_needs_space": False,
        "model_type": "unknown"
    }
    if "qwen" in model_name_lower:
        arch_info["model_type"] = "qwen"
    elif "llama" in model_name_lower:
        arch_info["model_type"] = "llama"
    elif "gemma" in model_name_lower:
        arch_info["model_type"] = "gemma"
        arch_info["tokenizer_needs_space"] = True
    else:
        logger.warning(f"Unknown model type {model_name}, using default architecture")
    return arch_info

def get_model_layers(model, arch_info):
    layers_path = arch_info["layers_path"]
    if layers_path == "model.layers":
        return model.model.layers
    else:
        parts = layers_path.split(".")
        obj = model
        for part in parts:
            obj = getattr(obj, part)
        return obj

def get_mlp_layer(model, arch_info, layer_idx):
    layers = get_model_layers(model, arch_info)
    mlp_path = arch_info["mlp_path"]
    if mlp_path in ["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]:
        layer_obj = layers[layer_idx]
        proj_name = mlp_path.split(".")[-1]
        return getattr(layer_obj.mlp, proj_name)
    else:
        parts = mlp_path.split(".")
        obj = layers[layer_idx]
        for part in parts:
            obj = getattr(obj, part)
        return obj

def get_num_hidden_layers(model, arch_info):
    num_layers_attr = arch_info["num_layers_attr"]
    return getattr(model.config if hasattr(model, 'config') else model.model.config, num_layers_attr)

def get_generation_config(model_name, max_new_tokens):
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
        return {**base_config, "repetition_penalty": 1.05}
    else:
        return base_config


def scaled_input(minimum_activations, maximum_activations, batch_size, num_batch):

    num_points = batch_size * num_batch
    step = (maximum_activations - minimum_activations) / num_points  # (1, ffn_size)

    res = torch.cat([torch.add(minimum_activations, step * i) for i in range(num_points)], dim=0)  # (num_points, ffn_size)
    return res, step[0] # why [0]? - to make it 1D


def convert_to_triplet_ig(ig_list, layer_start_idx=0):
    ig_triplet = []
    ig = np.array(ig_list) # (layer_num, ffn_size)
    for i in range(ig.shape[0]):
        for j in range(ig.shape[1]):
            actual_layer_idx = layer_start_idx + i
            ig_triplet.append([actual_layer_idx, j, ig[i][j]])
    return ig_triplet


def get_context_attr(batch_data, args, model, tokenizer, device, arch_info):
    """
    Process a batch of examples for context attribution calculation.
    
    Args:
        batch_data: List of dicts with keys 'question', 'question_with_cot', and optionally 'idx'
        args: Arguments object
        model: The language model
        tokenizer: The tokenizer
        device: Device to run on
        arch_info: Model architecture information
    
    Returns:
        List of result dictionaries, one per example
    """
    if not batch_data:
        return []
    
    # Step 1: Generate answers for the batch
    prompts_with_context = [example["question_with_cot"].strip() for example in batch_data]
    
    # Tokenize all prompts in the batch for generation
    batch_inputs = tokenizer(
        prompts_with_context,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048 if args.max_seq_length is None else args.max_seq_length
    ).to(device)
    
    # Generate answers for the batch
    with torch.no_grad():
        gen_ids = model.generate(
            **batch_inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Extract generated answers
    input_lens = [len(batch_inputs["input_ids"][i]) for i in range(len(prompts_with_context))]
    generated_answers = []
    
    for i, input_len in enumerate(input_lens):
        target_ids = gen_ids[i, input_len:]
        answer = tokenizer.decode(target_ids, skip_special_tokens=True).strip()
        if not answer:
            answer = "."  # Default fallback
        generated_answers.append(answer)
    
    # Step 2: Prepare batch data for parallel attribution calculation
    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers
    
    # Prepare all prompts and tokenize for attribution
    batch_prompts_wo = []  # without context
    batch_prompts_w = []   # with context
    batch_gold_label_ids = []
    valid_examples = []
    
    for idx, (example, answer_obj) in enumerate(zip(batch_data, generated_answers)):
        try:
            example_idx = example.get('idx', idx)
            prompt_without_context = example["question"].strip()
            prompt_with_context = example["question_with_cot"].strip()
            
            # Append generated answer to both prompts for teacher-forcing
            prompt_without_context_full = prompt_without_context + " " + answer_obj
            prompt_with_context_full = prompt_with_context + " " + answer_obj
            
            if not answer_obj or not prompt_without_context_full or not prompt_with_context_full:
                logger.warning(f"Skipping example {example_idx}: empty prompt or answer")
                continue
            
            # Tokenize the answer for attribution calculation
            if arch_info["tokenizer_needs_space"]:
                tokens = tokenizer.tokenize(f" {answer_obj}")
            else:
                tokens = tokenizer.tokenize(answer_obj)
            gold_label_ids = tokenizer.convert_tokens_to_ids(tokens)
            if len(gold_label_ids) == 0:
                logger.warning(f"Skipping example {example_idx}: no tokens found in answer")
                continue
            
            batch_prompts_wo.append(prompt_without_context_full)
            batch_prompts_w.append(prompt_with_context_full)
            batch_gold_label_ids.append(gold_label_ids)
            valid_examples.append((idx, example, answer_obj, prompt_with_context, prompt_without_context))
            
        except Exception as e:
            logger.error(f"Error preparing example {example.get('idx', idx)}: {str(e)}")
            continue
    
    if not valid_examples:
        return []
    
    # Tokenize all prompts for attribution in batches
    wo_batch_inputs = tokenizer(
        batch_prompts_wo,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048 if args.max_seq_length is None else args.max_seq_length
    ).to(device)
    
    w_batch_inputs = tokenizer(
        batch_prompts_w,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048 if args.max_seq_length is None else args.max_seq_length
    ).to(device)
    
    # Step 3: Process each layer with batched forward passes
    results = []
    batch_size = len(valid_examples)
    
    # Initialize result dictionaries for each valid example
    for i, (idx, example, answer_obj, prompt_with_context, prompt_without_context) in enumerate(valid_examples):
        results.append({
            'res_dict': {
                'idx': example.get('idx', idx),
                'wo_all_ffn_activations': [],
                'w_all_ffn_activations': [],
                'all_attr_gold': [],
            },
            'example': example,
            'answer': answer_obj,
            'prompt_with_context': prompt_with_context,
            'prompt_without_context': prompt_without_context
        })
    
    # Process each layer with parallel forward passes
    for tgt_layer in range(layer_start, layer_end):
        # Storage for batch activations
        wo_batch_activations_dict = {'activations': None}
        w_batch_activations_dict = {'activations': None}
        
        def wo_batch_hook_fn(module, inp, outp):
            wo_batch_activations_dict['activations'] = inp[0]  # (batch_size, seq_len, hidden_dim)
        
        def w_batch_hook_fn(module, inp, outp):
            w_batch_activations_dict['activations'] = inp[0]  # (batch_size, seq_len, hidden_dim)
        
        # Forward pass for batch without context
        wo_hook = get_mlp_layer(model, arch_info, tgt_layer).register_forward_hook(wo_batch_hook_fn)
        with torch.no_grad():
            wo_batch_outputs = model(input_ids=wo_batch_inputs["input_ids"], 
                                   attention_mask=wo_batch_inputs["attention_mask"])
        wo_batch_activations = wo_batch_activations_dict['activations']
        wo_hook.remove()
        
        # Forward pass for batch with context
        w_hook = get_mlp_layer(model, arch_info, tgt_layer).register_forward_hook(w_batch_hook_fn)
        with torch.no_grad():
            w_batch_outputs = model(input_ids=w_batch_inputs["input_ids"], 
                                  attention_mask=w_batch_inputs["attention_mask"])
        w_batch_activations = w_batch_activations_dict['activations']
        w_hook.remove()
        
        # Process each example in the batch
        for i, (gold_label_ids, result) in enumerate(zip(batch_gold_label_ids, results)):
            try:
                wo_seq_activ = wo_batch_activations[i]  # (seq_len, hidden_dim)
                w_seq_activ = w_batch_activations[i]    # (seq_len, hidden_dim)
                
                wo_seq_len = wo_seq_activ.shape[0]
                w_seq_len = w_seq_activ.shape[0]
                
                if wo_seq_len < len(gold_label_ids) or w_seq_len < len(gold_label_ids):
                    logger.warning(f"Example {result['res_dict']['idx']}: Generated tokens ({len(gold_label_ids)}) longer than sequence length ({min(wo_seq_len, w_seq_len)})")
                    continue
                
                gen_start_wo = wo_seq_len - len(gold_label_ids)
                gen_start_w = w_seq_len - len(gold_label_ids)
                
                gold_accum = torch.zeros_like(wo_seq_activ[-1]).unsqueeze(0)
                for tok_idx, token_id in enumerate(gold_label_ids):
                    wo_tok = wo_seq_activ[gen_start_wo + tok_idx].unsqueeze(0)
                    w_tok = w_seq_activ[gen_start_w + tok_idx].unsqueeze(0)
                    gold_accum += w_tok - wo_tok
                if args.combine_method == "avg":
                    gold_accum /= len(gold_label_ids)
                
                result['res_dict']['wo_all_ffn_activations'].append(wo_seq_activ[-1].tolist())
                result['res_dict']['w_all_ffn_activations'].append(w_seq_activ[-1].tolist())
                result['res_dict']['all_attr_gold'].append(gold_accum.squeeze(0).tolist())
                
            except Exception as e:
                logger.error(f"Error processing example {result['res_dict']['idx']} in layer {tgt_layer}: {str(e)}")
                continue
    
    return results


def get_gpu_memory_usage():
    """Get current GPU memory usage for monitoring."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3  # GB
    return 0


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

    parser.add_argument("--combine_method",             # <-- keep internal name
                        default="avg",
                        choices=["sum", "avg"])
    parser.add_argument("--max_new_tokens",
                    default=64,
                    type=int,
                    help="Maximum tokens to generate for the CoT answer.")
    parser.add_argument("--cn_dir",
                    default=None,
                    type=str,
                    help="Directory to save the top neurons JSON file.")
    parser.add_argument("--num_layers_analyze",
                    default=8,
                    type=int,
                    help="Number of layers to analyze from the end.")
    parser.add_argument("--batch_size",
                    default=4,
                    type=int,
                    help="Batch size for processing examples concurrently.")

    args = parser.parse_args()
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device("cpu")
        n_gpu = 0
    elif len(args.gpu_id) == 1:
        device = torch.device(f"cuda:{args.gpu_id}")
        n_gpu = 1
    else:
        pass
    print(f"device: {device} n_gpu: {n_gpu}, distributed training: {bool(n_gpu > 1)}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)
    output_prefix = f"{args.dataset_name}-{args.model_name}-context"
    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(args.__dict__, open(os.path.join(args.output_dir, output_prefix + '.args.json'), 'w'), sort_keys=True, indent=2)
    with open(args.data_path, "r", encoding="utf-8") as fin:
        data = [json.loads(json_line) for json_line in fin]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("***** CUDA.empty_cache() *****")
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(args.model_path, use_cache=True, low_cpu_mem_usage=True, device_map=device, torch_dtype=torch.float16)
    model.eval()
    arch_info = get_model_architecture_info(model, args.model_name)
    num_layers = get_num_hidden_layers(model, arch_info)
    print(f"Detected model type: {arch_info['model_type']}")
    print(f"Number of hidden layers: {num_layers}")
    print(f"Analyzing MLP component: down_proj")
    tic = time.perf_counter()
    count = 0
    print(f"Start process, dataset size: {len(data)}")
    
    # Initialize dictionary to accumulate attributions for averaging
    cumulative_attrs = {}  # {(layer, neuron): [sum_attribution, count]}
    
    # Open output file for generated answers
    with open(os.path.join(args.output_dir, 'generated_answers.jsonl'), 'a', encoding='utf-8') as gen_fw:
        
        all_res_dicts = []  # Initialize list to accumulate all res_dicts
        
        # Process data in batches
        for batch_start in tqdm(range(0, len(data), args.batch_size), desc="Processing batches"):
            batch_end = min(batch_start + args.batch_size, len(data))
            batch_data = data[batch_start:batch_end]
            
            # Monitor GPU memory
            if torch.cuda.is_available() and batch_start > 0:
                gpu_usage = get_gpu_memory_usage()
                if batch_start % (args.batch_size * 10) == 0:
                    print(f"GPU Memory: {gpu_usage:.2f}GB")
            
            # Process the batch using the updated get_context_attr function
            batch_results = get_context_attr(batch_data, args, model, tokenizer, device, arch_info)
            
            # Process and write results
            layer_start = max(0, num_layers - args.num_layers_analyze)
            
            for result in batch_results:
                res_dict = result['res_dict']
                
                # Write generated answer
                json.dump({
                    'idx': res_dict['idx'],
                    'prompt_with_context': result['prompt_with_context'],
                    'prompt_without_context': result['prompt_without_context'],
                    'generated_answer': result['answer']
                }, gen_fw)
                gen_fw.write('\n')
                
                # Update cumulative attributions
                attribution_triplets = convert_to_triplet_ig(res_dict["all_attr_gold"], layer_start)
                
                for layer_idx, neuron_idx, attr_value in attribution_triplets:
                    neuron_key = (layer_idx, neuron_idx)
                    if neuron_key not in cumulative_attrs:
                        cumulative_attrs[neuron_key] = [attr_value, 1]
                    else:
                        cumulative_attrs[neuron_key][0] += attr_value
                        cumulative_attrs[neuron_key][1] += 1
                
                # Store res_dict for PCA later
                all_res_dicts.append(res_dict)
            
            count += len(batch_results)
            
            # Clear cache every batch
            torch.cuda.empty_cache()
            
            # Optional: Print progress
            if batch_start % (args.batch_size * 5) == 0:
                print(f"Processed {count}/{len(data)} examples so far...")

        
    print(f"Processed {count}/{len(data)} examples successfully")
    
    # Calculate averages and convert to format [layer, neuron, avg_attribution]
    neuron_attributions = []
    for (layer_idx, neuron_idx), (attr_sum, attr_count) in cumulative_attrs.items():
        avg_attr = attr_sum / attr_count
        neuron_attributions.append([layer_idx, neuron_idx, avg_attr])
    
    # Sort by average attribution value (descending)
    neuron_attributions.sort(key=lambda x: x[2], reverse=True)
    
    top_neurons = neuron_attributions
    
    # Save top neurons in the specified format
    if args.cn_dir:
        os.makedirs(args.cn_dir, exist_ok=True)
        cn_output_path = os.path.join(args.cn_dir, f"{args.dataset_name}-{args.model_name}-cn_bag-context.json")
        with open(cn_output_path, 'w') as f:
            json.dump(top_neurons, f, indent=2)
        print(f"Saved All neurons in {cn_output_path}")
    
    # Also save complete attribution results for reference
    avg_output_path = os.path.join(args.output_dir, output_prefix + '.avg_attributions.json')
    with open(avg_output_path, 'w') as f:
        json.dump({
            "dataset_size": len(data),
            "processed_examples": count,
            "attributions": neuron_attributions
        }, f, indent=2)
    
    print(f"Saved all neuron attributions in {avg_output_path}")

    # Save activations for PCA (average activations per example, per layer, for both context types)
    # --- Begin new code for PCA activations ---
    activations_for_pca = {"with_context": [], "without_context": []}
    for res_dict in all_res_dicts:
        # Each res_dict contains lists: w_all_ffn_activations and wo_all_ffn_activations, one per layer
        # Each is a list of [hidden_dim] (last token of each layer)
        # Save as flat vector per example per context (concatenate all layers)
        w_concat = []
        wo_concat = []
        for w_activ, wo_activ in zip(res_dict["w_all_ffn_activations"], res_dict["wo_all_ffn_activations"]):
            w_concat.extend(w_activ)
            wo_concat.extend(wo_activ)
        activations_for_pca["with_context"].append(w_concat)
        activations_for_pca["without_context"].append(wo_concat)
    pca_path = os.path.join(args.output_dir, output_prefix + '.activations_for_pca.json')
    with open(pca_path, 'w') as f:
        json.dump(activations_for_pca, f, indent=2)
    print(f"Saved activations for PCA in {pca_path}")
    # --- End new code for PCA activations ---

    toc = time.perf_counter()
    time_str = f"***** Costing time: {toc - tic:0.4f} seconds *****"
    print(time_str)
    print(f"***** Batch processing summary *****")
    print(f"Batch size: {args.batch_size}")
    print(f"Average time per example: {(toc - tic) / len(data):.4f} seconds")
    json.dump({
        "total_time": toc - tic,
        "time_str": time_str,
        "batch_size": args.batch_size,
        "avg_time_per_example": (toc - tic) / len(data)
    }, open(os.path.join(args.output_dir, output_prefix + '.time.json'), 'w'), indent=2)


if __name__ == "__main__":
    main()