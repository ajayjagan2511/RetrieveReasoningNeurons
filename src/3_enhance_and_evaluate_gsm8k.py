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
from utils.enhance_model import enhance_neurons


# set logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)


def get_prompts(example, args):
    """Obtain prompts of an example"""
    if args.dataset_name == "gsm8k":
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
    if args.dataset_name == "gsm8k":
        question_with_cot   = example["question_with_cot"].strip()
        question_without_cot = example["question"].strip()
        final_answer = example["final_answer"].strip()
        # classes = example["classes"].strip('[').strip(']').split(',')
        # classes = [answer.strip().strip("\'").strip(".").strip() for answer in classes]
        # answer_index = example["answer_index"]
        # trap_index = 1 if example["answer_index"]==0 else 0 
        # answer_obj = classes[answer_index]
        # trap_obj= classes[trap_index]
        # objs = {
        #     "answer_obj":answer_obj,
        #     "trap_obj":trap_obj,
        # }
        tokens = tokenizer.tokenize(prompt)
        # All templates are simple, almost no one will exceed the length limit.
        if len(tokens) > args.max_seq_length - 2:
            return None
        # tokens_info = {
        #     "tokens": tokens,
        #     "answer_obj": objs["answer_obj"],
        #     "trap_obj": objs["trap_obj"],
        #     "pred_obj": None
        # }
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
        start_token = "<<ANS>>"
        end_token   = "<</ANS>>"

        pattern = re.escape(start_token) + r"\s*(.*?)\s*" + re.escape(end_token)
        m = re.search(pattern, full_prediction, re.DOTALL)
        if m:
            pred_label = m.group(1).strip()
        else:
            # fallback: use the entire output
            pred_label = full_prediction.strip()
        
        # lines = [l for l in full_prediction.strip().splitlines() if l.strip()]
        
        # pred_label = None # Initialize pred_label

        # if not lines:
        #     # If lines is empty, we can't get a last_line or pred_label from it.
        #     print(f"Model output was empty or contained only whitespace. full_prediction: '{full_prediction}'")
        #     #extract the number from the full_prediction if no valid lines
        #     m = re.search(r'\\"answer\\"\\s*:\\s*([0-9]+)', full_prediction)
        #     if m:
        #         pred_label = m.group(1)
        #     else:
        #         # If regex also fails
        #         print(f"Error: Empty model output and failed to extract answer via regex. Setting pred_label to None. full_prediction: '{full_prediction}'")
        # else:
        #     last_line = lines[-1]
        #     print(f"DEBUG: last_line for JSON parsing: '{last_line}'") # Added for debugging

        #     # 2) Parse it
        #     if last_line and not last_line.isspace():
        #         try:
        #             obj = json.loads(last_line)
        #             pred_label = obj["answer"]
        #         except json.JSONDecodeError:
        #             print(f"Warning: JSONDecodeError for last_line: '{last_line}'. Falling back to regex.")
        #             # fallback: try to regex-extract the number from the full_prediction
        #             m = re.search(r'\\"answer\\"\\s*:\\s*([0-9]+)', full_prediction)
        #             if m:
        #                 pred_label = m.group(1)
        #             else:
        #                 # If JSON parsing and regex on full_prediction fail
        #                 print(f"Error: Failed to decode JSON from last_line and also failed to extract answer via regex from full_prediction. Setting pred_label to None. last_line: '{last_line}', full_prediction: '{full_prediction}'")
        #                 pred_label = None # Explicitly set to None
        #     else:
        #         # If last_line is empty or whitespace, try regex on the full_prediction
        #         print(f"Warning: last_line is empty or whitespace: '{last_line}'. Falling back to regex on full_prediction.")
        #         m = re.search(r'\\"answer\\"\\s*:\\s*([0-9]+)', full_prediction)
        #         if m:
        #             pred_label = m.group(1)
        #         else:
        #             print(f"Error: last_line was empty/whitespace and failed to extract answer via regex from full_prediction. Setting pred_label to None. full_prediction: '{full_prediction}'")
        
        # if pred_label is None:
        #     # This case means all attempts to determine pred_label failed.
        #     print(f"pred_label remains None. full_prediction: '{full_prediction}'")

    # else: # use CAD decoding, adapted from https://github.com/hongshi97/CAD
    #     wo_tokenized_inputs = tokenizer(prompt_without_context, return_tensors="pt")
    #     wo_input_ids = wo_tokenized_inputs["input_ids"].to(device)
    #     wo_attention_mask = wo_tokenized_inputs["attention_mask"].to(device)

    #     max_length = 20
    #     cur_len = 0
    #     cad_alpha = 0.5
        
    #     batch_size = len(wo_input_ids)
    #     unfinished_sents = input_ids.new(batch_size).fill_(1) # [[1]]
    #     sent_lengths = input_ids.new(batch_size).fill_(max_length) # [[20]]
    #     generated_tokens = [[] for _ in range(1)] # [[]]

    #     while cur_len < max_length:
    #         wo_outputs = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
    #         wo_logits = wo_outputs.logits[:, -1, :]

    #         outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    #         logits = outputs.logits[:, -1, :] # (batch, n_vocab)
            
    #         logits = (1 + cad_alpha) * logits - cad_alpha * wo_logits
    #         # Predict next token according to greedy decoding strategy                        
    #         next_token = torch.argmax(logits, dim=-1)
    #         # Handle EOS token and padding
    #         if tokenizer.eos_token_id is not None and tokenizer.pad_token_id is not None:
    #             tokens_to_add = next_token * unfinished_sents + (tokenizer.pad_token_id) * (1 - unfinished_sents)
    #         else:
    #             tokens_to_add = next_token

    #         # Update input_ids and attention masks for the next forward pass
    #         input_ids = torch.cat([input_ids, tokens_to_add.unsqueeze(-1)], dim=-1)
    #         attention_mask = torch.cat([attention_mask, unfinished_sents.unsqueeze(-1)], dim=-1)

    #         wo_input_ids = torch.cat([wo_input_ids, tokens_to_add.unsqueeze(-1)], dim=-1)
    #         wo_attention_mask = torch.cat([wo_attention_mask, unfinished_sents.unsqueeze(-1)], dim=-1)

    #         cur_len += 1

    #         # Update generated tokens and check for completion
    #         for i, token in enumerate(tokens_to_add.tolist()):
    #             if unfinished_sents[i] == 1:
    #                 generated_tokens[i].append(token)

    #         # Check for sentences that are finished
    #         if tokenizer.eos_token_id is not None:
    #             eos_in_sents = tokens_to_add == tokenizer.eos_token_id
    #             is_sents_unfinished_and_token_to_add_is_eos = unfinished_sents.mul(eos_in_sents.long()).bool()
    #             sent_lengths.masked_fill_(is_sents_unfinished_and_token_to_add_is_eos, cur_len)
    #             unfinished_sents.mul_((~eos_in_sents).long())

    #         # Break if all sentences are finished : stop when there is a EOS token in each sentence, or if we exceed the maximul length
    #         if unfinished_sents.max() == 0:
    #             break
    #     full_prediction = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
    #     pred_label = full_prediction.strip().split('.')[0]

    return full_prediction, pred_label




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
    if args.dataset_name == "gsm8k":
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

        if args.dataset_name == "gsm8k":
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

    # TODO: del
    if not args.do_random_cn:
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