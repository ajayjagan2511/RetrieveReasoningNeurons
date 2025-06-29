import logging
import argparse
import math
import os
import torch
import random
import numpy as np
import json, jsonlines
import pickle
import time
import re
from typing import Union, List, Optional
from collections import Counter
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch.nn.functional as F
import sys
# Add the src directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.enhance_model import enhance_neurons


# set logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)


def get_prompts(example, args):
    """Obtain prompts of an example"""
    question_with_cot   = example["question_with_cot"].strip()
    question = example["question"].strip()
    final_answer = example["final_answer"].strip()

    prompts_info = {
        "question": question,
        "question_with_cot": question_with_cot,
        "final_answer": final_answer
    }
    return prompts_info


def get_information(prompt, example, args, tokenizer):
    """Obtain information of an example"""
    question_with_cot   = example["question_with_cot"].strip()
    question_without_cot = example["question"].strip()
    final_answer = example["final_answer"].strip()
    tokens = tokenizer.tokenize(prompt)
    # All templates are simple, almost no one will exceed the length limit.
    if len(tokens) > args.max_seq_length - 2:
        return None
    tokens_info = {
        "tokens": tokens,
        "final_answer": final_answer
    }
    return tokens_info


def completion_task_generation(model, tokenizer, args, prompt_with_context, prompt_without_context, device):
    tokenized_inputs = tokenizer(prompt_with_context, return_tensors="pt")
    input_ids = tokenized_inputs["input_ids"].to(device)
    attention_mask = tokenized_inputs["attention_mask"].to(device)

    if not args.use_cad_decoding: # use greedy decoding
        generate_ids = model.generate(input_ids=input_ids, 
                                        do_sample=True,
                                        temperature=0.7,
                                        top_p=0.9,
                                        max_new_tokens=args.max_new_tokens,
                                        pad_token_id=tokenizer.eos_token_id,
                                        attention_mask=attention_mask)
        full_prediction = tokenizer.decode(generate_ids[0], skip_special_tokens=True)[len(prompt_with_context):]
        
        from typing import Optional, Union

        # It assumes 'full_prediction' (str) exists and aims to produce 'numeric_answer'.

        numeric_answer: Optional[Union[int, float]] = None

        # Ensure full_prediction is not empty or just whitespace
        if full_prediction and full_prediction.strip():

            # 1. Define robust keywords and a powerful regex for number extraction
            keywords = [
                "the final answer is", "the answer is", "the result is", "is equal to",
                "the final value is", "which is", "is:", "ANSWER:"
            ]
            # This regex handles integers, decimals, negatives, and commas
            num_regex = r'(-?\d{1,3}(?:,\d{3})*\.\d+|-?\d{1,3}(?:,\d{3})*|-?\.\d+)'

            # 2. Main Logic: Search from the end of the text backward for keywords
            answer_found = False
            for line in reversed(full_prediction.strip().split('\n')):
                line_lower = line.lower()
                for keyword in keywords:
                    if keyword in line_lower:
                        # Find where the keyword ends to start searching for a number
                        start_pos = line_lower.find(keyword) + len(keyword)
                        substring_after_keyword = line[start_pos:]
                        
                        # Find the first valid number in the rest of the line
                        match = re.search(num_regex, substring_after_keyword)
                        if match:
                            try:
                                number_str = match.group(0).replace(',', '')
                                # Convert to int if it has no decimal part, otherwise float
                                if "." in number_str:
                                    numeric_answer = float(number_str)
                                else:
                                    numeric_answer = int(number_str)
                                answer_found = True
                                break  # Exit the inner keyword loop
                            except (ValueError, IndexError):
                                continue # Skip if conversion fails
                if answer_found:
                    break  # Exit the outer line loop

            # 3. Fallback Logic: If the keyword search failed, find the last number in the entire string
            if numeric_answer is None:
                all_numbers_found = re.findall(num_regex, full_prediction)
                if all_numbers_found:
                    try:
                        last_number_str = all_numbers_found[-1].replace(',', '')
                        if "." in last_number_str:
                            numeric_answer = float(last_number_str)
                        else:
                            numeric_answer = int(last_number_str)
                    except (ValueError, IndexError):
                        # If the last number is somehow invalid, ensure it's None
                        numeric_answer = None

    return full_prediction, numeric_answer




@torch.no_grad()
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
                        help="Path to pretrained model or model identifier from huggingface.co/models.")
    parser.add_argument("--output_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--metric_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the implementation metrics will be written.")
    parser.add_argument("--dataset_name",
                        type=str,
                        default=None,
                        help="Dataset name as output prefix to indentify each running of experiment.")
    parser.add_argument("--model_name",
                        default=None,
                        type=str,
                        help="Model name as output prefix to indentify each running of experiment.")
    parser.add_argument("--cn_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The directory where important positions are stored.")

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
                        help="available gpu_id id")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help="random seed for initialization")
    parser.add_argument("--enhance_cn_num",
                        default=20,
                        type=int,
                        help="The number of context-aware neurons to be erased")
    parser.add_argument("--enhance_strength",
                        type=float,
                        required=True,
                        help="The factor by which the weights of the context neurons need to be enhanced.")
    
    parser.add_argument("--do_random_cn",
                        default=False,
                        action='store_true',
                        help="Set this flag if you want to randomly select context-aware neurons to operate on")
    parser.add_argument("--use_cad_decoding",
                        default=False,
                        action='store_true',
                        help="Set this flag if you want to use CAD decoding.")
    parser.add_argument("--use_instruction_prompt",
                        default=False,
                        action='store_true',
                        help="Set this flag if you want to use instruction prompt.")
    parser.add_argument("--instruction_prompt_type",
                        type=str)
    parser.add_argument("--max_new_tokens",
                        default=256,
                        type=int,
                        help="The maximum number of new tokens to generate")
    parser.add_argument("--percentage",
                        default=False,
                        action='store_true',
                        help="Set this flag to treat enhance_cn_num as percentage of total available neurons instead of absolute number")

    args = parser.parse_args()

    # set device
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device("cpu")
        n_gpu = 0
    elif len(args.gpu_id) == 1:
        device = torch.device("cuda:%s" % args.gpu_id)
        n_gpu = 1
    else:
        # !!! to implement multi-gpus
        pass
    logger.info("device: {} n_gpu: {}, distributed training: {}".format(device, n_gpu, bool(n_gpu > 1)))

    # set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.metric_dir, exist_ok=True)

    # prepare eval set
    with open(args.data_path, "r", encoding="utf-8") as fin:
        data = []
        for json_line in fin:
            json_data = json.loads(json_line)
            data.append(json_data)

    # ========================== load model and tokenizer ===============================
    config = AutoConfig.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        use_cache=True,
        low_cpu_mem_usage=True,
        device_map=device,
    )

    if "llama" in args.model_name:
        print("删除了add_special_tokens")
        # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        # model.resize_token_embeddings(len(tokenizer))
    
    model.eval()

    # logger.info("***** CUDA.empty_cache() *****")
    # torch.cuda.empty_cache()

    print(f'evaluating {args.model_name} with {args.dataset_name}...')
    if args.use_cad_decoding:
        print('Using CAD decoding...')
    
    # calculate and enhance context neurons
    if args.enhance_strength != 1.0:
        print(f'Eval enhanced model...')
        model, cns = enhance_neurons(args=args, model=model)

    total = 0
    correct = 0
    # trap_correct = 0
    predictions = []

    for idx, example in enumerate(tqdm(data)):
        prompts_info = get_prompts(example, args)
        question, question_with_cot = prompts_info["question"], prompts_info["question_with_cot"]
        
        if idx == 0:
            print(question_with_cot)
            print('-'*50)

        tokens_info = get_information(question_with_cot, example, args, tokenizer)
        if tokens_info == None:
            print(f"skip example with id: {idx}")
            continue


        full_prediction, pred_label = completion_task_generation(model, tokenizer, args, question_with_cot, question, device)
        prediction = {
            'prompt': question_with_cot,
            'full_prediction': full_prediction,
            'pred_label': pred_label,
            'final_answer': tokens_info["final_answer"],
            'tokens': tokens_info["tokens"],               
        }
        predictions.append(prediction)
        total += 1
        if pred_label == tokens_info["final_answer"]:
            correct += 1
        # if pred_label == tokens_info["trap_obj"]:
        #     trap_correct += 1

        
    acc = correct / total
    # trap_acc = trap_correct / total

    with open(os.path.join(args.output_dir, f'{args.dataset_name}-{args.model_name}-{args.enhance_cn_num}-{args.enhance_strength}-prediction.json'), 'w') as fout:
        json.dump(predictions, fout, indent=2)

    if args.enhance_strength != 1.0:
        print(f'======================================== {args.dataset_name} {args.model_name} ===========================================')
        print(f'dataset size: {total}')
        print(f'enhanced cn num: {args.enhance_cn_num}')
        print(f"enhance strength: {args.enhance_strength}")
        print(f'accuracy: {acc:.4}')
        # print(f'trap accuracy: {trap_acc:.4}')

        if args.do_random_cn:
            file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-random-all-metrics.json")
            with open(file_out_path, 'a') as fout:
                metrics_json ={
                    "enhanced cn num": args.enhance_cn_num,
                    "enhance strength": args.enhance_strength,
                    "random seed": args.seed,
                    "acc": round(acc * 100, 2),
                    # "trap acc": round(trap_acc * 100, 2),
                    'changed cns': cns,
                }
                fout.write(json.dumps(metrics_json) + "\n")
        else:
            if args.use_cad_decoding:
                file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-CAD-all-metrics.json")
            elif args.use_instruction_prompt:
                file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-{args.instruction_prompt_type}-all-metrics.json")
            else:
                file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-all-metrics.json")
            
            with open(file_out_path, 'a') as fout:
                metrics_json ={
                    "enhanced cn num": args.enhance_cn_num,
                    "enhance strength": args.enhance_strength,
                    "acc": round(acc * 100, 2),
                    # "trap acc": round(trap_acc * 100, 2),
                    'changed cns': cns,
                }
                fout.write(json.dumps(metrics_json) + "\n")
        print(f"Saved metric results in {file_out_path}.")
    else:
        print(f'======================================== {args.dataset_name} {args.model_name} ===========================================')
        print(f'dataset size: {total}')
        print(f'enhanced cn num: {args.enhance_cn_num}')
        print(f"enhance strength: {args.enhance_strength}")
        print(f'accuracy: {acc:.4}')
        # print(f'trap accuracy: {trap_acc:.4}')

        if args.do_random_cn:
            file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-random-all-metrics.json")
            with open(file_out_path, 'a') as fout:
                metrics_json = {
                    "enhanced cn num": args.enhance_cn_num,
                    "enhance strength": args.enhance_strength,
                    "random_seed": args.seed,
                    "correct num": correct,
                    "acc": round(acc * 100, 2),
                    # "trap acc": round(trap_acc * 100, 2),
                }
                fout.write(json.dumps(metrics_json) + "\n")
        else:
            if args.use_cad_decoding:
                file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-CAD-all-metrics.json")
            elif args.use_instruction_prompt:
                file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-{args.instruction_prompt_type}-all-metrics.json")
            else:
                file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-all-metrics.json")
            
            with open(file_out_path, 'a') as fout:
                metrics_json ={
                    "enhanced cn num": args.enhance_cn_num,
                    "enhance strength": args.enhance_strength,
                    "correct num": correct,
                    "acc": round(acc * 100, 2),
                    # "trap acc": round(trap_acc * 100, 2),
                }
                fout.write(json.dumps(metrics_json) + "\n")
        print(f"Saved metric results in {file_out_path}.")
        

if __name__ == "__main__":
    main()