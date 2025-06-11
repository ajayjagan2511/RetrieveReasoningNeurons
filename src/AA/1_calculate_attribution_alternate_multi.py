import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Set nccl environment variables early to avoid connection issues
os.environ["NCCL_BLOCKING_WAIT"] = "1"
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["NCCL_DEBUG"] = "INFO"
os.environ["NCCL_SOCKET_IFNAME"] = "^lo"

import logging
import argparse
import math
import torch
import random
import numpy as np
import json, jsonlines
import pickle
import time
import socket
from datetime import timedelta
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch.nn.functional as F
import torch.distributed as dist
from accelerate import Accelerator, DistributedType, InitProcessGroupKwargs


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
    max_ig = ig.max()  # maximum attribution score
    for i in range(ig.shape[0]):
        for j in range(ig.shape[1]):
            #thresholding
            if ig[i][j] >= max_ig * 0.1:
                ig_triplet.append([i, j, ig[i][j]])
    return ig_triplet


def get_context_attr(idx, prompt_without_context, prompt_with_context, answer_obj, args, wrapped_model, raw_model, tokenizer, device):
    if "gemma" in args.model_name:
        tokens = tokenizer.tokenize(f" {answer_obj}")   # Gemma needs leading space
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

    
    # record results
    res_dict = {
        'idx': idx,
        'wo_all_ffn_activations': [],
        'w_all_ffn_activations': [],
        'all_attr_gold': [],
    }

    # one layer at a time
    num_layers = wrapped_model.model.config.num_hidden_layers
    for tgt_layer in range(num_layers - 4, num_layers):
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
        wo_hook = raw_model.model.layers[tgt_layer].mlp.down_proj.register_forward_hook(wo_forward_hook_fn)
        # Inference mode 
        with torch.no_grad():
            _ = wrapped_model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
        # get the activations
        wo_ffn_activations = wo_ffn_activations_dict['input']
        w_hook = raw_model.model.layers[tgt_layer].mlp.down_proj.register_forward_hook(w_forward_hook_fn)
        with torch.no_grad():
            _ = wrapped_model(input_ids=w_input_ids, attention_mask=w_attention_mask)
        w_ffn_activations = w_ffn_activations_dict['input']
        wo_seq_activ = wo_ffn_activations.squeeze(0)
        w_seq_activ  = w_ffn_activations.squeeze(0)

        # position of first generated token in each sequence                   
        gen_start_wo = wo_seq_activ.shape[0] - len(gold_label_ids)
        gen_start_w  = w_seq_activ.shape[0]  - len(gold_label_ids)

        wo_hook.remove()
        w_hook.remove()

        gold_accum = torch.zeros_like(wo_seq_activ[-1])
        for tok_idx, token_id in enumerate(gold_label_ids):

            # baseline & endpoint activations for the token
            wo_tok = wo_seq_activ[gen_start_wo + tok_idx].unsqueeze(0)     # no grad
            w_tok  = w_seq_activ[gen_start_w  + tok_idx].unsqueeze(0)      

            # difference in activations
            gold_accum += w_tok - wo_tok

        # combine across tokens
        if args.combine_method == "avg":
            gold_accum /= len(gold_label_ids)

        # ↓ keep the original book-keeping but store the combined vector
        res_dict['wo_all_ffn_activations'].append(
            wo_seq_activ[-1].tolist())     # last token just for reference
        res_dict['w_all_ffn_activations'].append(
            w_seq_activ[-1].tolist())
        
        res_dict['all_attr_gold'].append(
            gold_accum.tolist())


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
    parser.add_argument("--combine_method",             # <-- keep internal name
                        default="avg",
                        choices=["sum", "avg"],
                        help="How to combine IG over multiple gold tokens (sum|avg).")
    parser.add_argument("--max_new_tokens",
                    default=64,
                    type=int,
                    help="Maximum tokens to generate for the CoT answer.")


    args = parser.parse_args()

    # Print environment variables for debugging
    logger.info(f"MASTER_ADDR: {os.environ.get('MASTER_ADDR', 'Not set')}")
    logger.info(f"MASTER_PORT: {os.environ.get('MASTER_PORT', 'Not set')}")
    logger.info(f"RANK: {os.environ.get('RANK', 'Not set')}")
    logger.info(f"WORLD_SIZE: {os.environ.get('WORLD_SIZE', 'Not set')}")
    logger.info(f"LOCAL_RANK: {os.environ.get('LOCAL_RANK', 'Not set')}")
    
    # Print hostname info
    hostname = socket.gethostname()
    logger.info(f"Hostname: {hostname}")
    
    # Force setting MASTER_ADDR from SLURM environment - more reliable approach
    if "SLURM_JOB_NODELIST" in os.environ:
        try:
            import subprocess
            cmd = f"scontrol show hostnames {os.environ['SLURM_JOB_NODELIST']} | head -n1"
            master_addr = subprocess.check_output(cmd, shell=True).decode().strip()
            if master_addr:
                os.environ["MASTER_ADDR"] = master_addr
                print(f"Setting MASTER_ADDR to {master_addr} from SLURM_JOB_NODELIST")
            else:
                # If command returns empty
                os.environ["MASTER_ADDR"] = hostname
                print(f"Setting MASTER_ADDR to current hostname: {hostname}")
        except Exception as e:
            print(f"Error setting MASTER_ADDR from SLURM: {e}")
            os.environ["MASTER_ADDR"] = hostname
            print(f"Setting MASTER_ADDR to current hostname: {hostname}")
    else:
        # Not running under SLURM
        os.environ["MASTER_ADDR"] = "localhost" 
        print("Setting MASTER_ADDR to localhost")
    
    # Ensure MASTER_PORT is set
    if os.environ.get("MASTER_PORT") is None:
        os.environ["MASTER_PORT"] = "29500"
        print("Setting MASTER_PORT to default 29500")
    
    # Set additional environment variables to help with distributed training
    os.environ["NCCL_SOCKET_IFNAME"] = "^lo"  # Avoid loopback interface
    os.environ["NCCL_DEBUG"] = "INFO"
    
    # Configure timeout for process group - make timeout even longer for slow networks
    process_group_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=3600))  # 60 minutes timeout
    
    # Explicitly initialize the accelerator with specific parameters
    accelerator = Accelerator(
        mixed_precision="fp16",
        log_with=None,
        gradient_accumulation_steps=1,
        # Use these kwargs for more controlled initialization
        kwargs_handlers=[process_group_kwargs]
    )

    device = accelerator.device
    logger.info(f"Using device: {device}")
    logger.info(f"Process index: {accelerator.process_index}")
    logger.info(f"Local process index: {accelerator.local_process_index}")
    logger.info(f"Number of processes: {accelerator.num_processes}")

    # set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_prefix = f"{args.dataset_name}-{args.model_name}-context"
    os.makedirs(args.output_dir, exist_ok=True)

    # prepare dataset
    with open(args.data_path, "r", encoding="utf-8") as fin:
        data = []
        for json_line in fin:
            line = json.loads(json_line)
            data.append(line)
    
    print("***** CUDA.empty_cache() *****")
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    # ── Shard data across ranks ────────────────────────────────────────────
    world_size = accelerator.num_processes
    rank = accelerator.process_index
    total = len(data)
    per_proc = (total + world_size - 1) // world_size
    start_idx = rank * per_proc
    end_idx = min(start_idx + per_proc, total)
    my_data_slice = data[start_idx:end_idx]
    if accelerator.is_main_process:
        print(f"Total examples: {total} → world_size={world_size}, per_proc={per_proc}")

    
    model = AutoModelForCausalLM.from_pretrained(
    args.model_path,
    use_cache=True,
    low_cpu_mem_usage=True,
    )
    model.eval()

    # Wrap the model for DDP
    wrapped_model = accelerator.prepare(model)
    # For hooks, get the unwrapped model
    raw_model = accelerator.unwrap_model(wrapped_model)


    tic = time.perf_counter()
    count = 0
    print(f"Start process, dataset size: {len(data)}")
    # Each rank writes its own attribution file & generated answers file
    results_path = os.path.join(args.output_dir, f"{output_prefix}.rlt.rank{rank}.jsonl")
    gen_answers_path = os.path.join(args.output_dir, f"generated_answers.rank{rank}.jsonl")

    with jsonlines.open(results_path, mode="w") as fw_attr, open(gen_answers_path, "a", encoding="utf-8") as fw_gen:
        for local_idx, example in enumerate(tqdm(my_data_slice, desc=f"Rank {rank} Inference")):
            idx = start_idx + local_idx                
            prompt_with_context   = example["question_with_cot"].strip()
            prompt_without_context = example["question"].strip()

            #ask the model to generate full CoT answer
            with torch.no_grad():                          
                raw_inputs = tokenizer(prompt_with_context, return_tensors="pt", padding=True, truncation=True)
                inputs = { k: v.to(device) for k, v in raw_inputs.items() }
                gen_ids = wrapped_model.generate(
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
            # if(idx ==1):
            #     print(f"Example {idx} with context: {prompt_with_context}")
            #     print(f"Example {idx} without context: {prompt_without_context}")
            #     print(f"Generated answer: {answer_obj}")

            #  append generated answer to both prompts for teacher-forcing
            prompt_with_context_full   = prompt_with_context + " " + answer_obj
            prompt_without_context_full = prompt_without_context + " " + answer_obj

            res_dict = get_context_attr(idx, prompt_without_context_full, prompt_with_context_full, answer_obj, args, wrapped_model, raw_model, tokenizer, device)
            #(layer_inex(relative),neuron_index, activation_value)
            res_dict["all_attr_gold"] = convert_to_triplet_ig(res_dict["all_attr_gold"])
            
            fw_attr.write(res_dict)
            count += 1
            torch.cuda.empty_cache()

            # Save generated answer to a jsonl file
            json.dump({'idx': idx,
                    'prompt_with_context': prompt_with_context,
                    'prompt_without_context': prompt_without_context,
                    'generated_answer': answer_obj}, fw_gen)
            fw_gen.write('\n')
        
    if accelerator.is_main_process:
        print(f"✅ Rank {rank} done. Outputs:")
        print(f"  • Attribution → {results_path}")
        print(f"  • Generated answers → {gen_answers_path}")
        print("Merge all ranks with:")
        print(f"  cat {args.output_dir}/{output_prefix}.rlt.rank*.jsonl > all_{output_prefix}.rlt.jsonl")
    
    toc = time.perf_counter()
    time_str = f"***** Costing time: {toc - tic:0.4f} seconds *****"
    print(time_str)
    if accelerator.is_main_process:
        json.dump(args.__dict__,
                open(os.path.join(args.output_dir, output_prefix + ".args.json"), "w"),
                sort_keys=True,
                indent=2)


    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()