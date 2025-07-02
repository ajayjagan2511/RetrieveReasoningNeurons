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
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'IG')))
from IG.utils.enhance_model import enhance_neurons


# set logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)


def validate_model_support(model_name):
    """
    Validate that the model is supported by the modular architecture.
    """
    supported_models = ["qwen", "llama", "gemma"]
    model_name_lower = model_name.lower()
    
    supported = any(model_type in model_name_lower for model_type in supported_models)
    
    if not supported:
        logger.warning(f"Model '{model_name}' may not be fully supported. "
                      f"Supported models include: {', '.join(supported_models)}")
        logger.warning("The script will attempt to run with default settings but may encounter issues.")
    else:
        detected_type = next(model_type for model_type in supported_models if model_type in model_name_lower)
        logger.info(f"Model '{model_name}' is supported (detected type: {detected_type})")
    
    return supported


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
        "model_type": "unknown",
        "mlp_proj_type": mlp_proj_type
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


def get_generation_config(model_name, max_new_tokens):
    """
    Get model-specific generation configuration.
    """
    model_name_lower = model_name.lower()
    
    base_config = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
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


def setup_tokenizer_for_model(tokenizer, model_name):
    """
    Setup tokenizer with model-specific configurations.
    """
    model_name_lower = model_name.lower()
    
    # Setup pad token if not present (same for all models)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return tokenizer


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


def get_information(prompt, example, args, tokenizer, arch_info=None):
    """Obtain information of an example"""
    question_with_cot   = example["question_with_cot"].strip()
    question_without_cot = example["question"].strip()
    final_answer = example["final_answer"].strip()
    
    # Handle tokenization based on model type
    if arch_info and arch_info.get("tokenizer_needs_space", False):
        tokens = tokenizer.tokenize(f" {prompt}")  # Some models need leading space
    else:
        tokens = tokenizer.tokenize(prompt)
    
    # All templates are simple, almost no one will exceed the length limit.
    if len(tokens) > args.max_seq_length - 2:
        return None
    tokens_info = {
        "tokens": tokens,
        "final_answer": final_answer
    }
    return tokens_info


def completion_task_generation(model, tokenizer, args, prompt_with_context, prompt_without_context, device, arch_info):

    # Set padding token if not already set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    is_batch = isinstance(prompt_with_context, list)
    if not is_batch:
        prompts_with_context = [prompt_with_context]
        prompts_without_context = [prompt_without_context]
    else:
        prompts_with_context = prompt_with_context
        prompts_without_context = prompt_without_context
    
    batch_size = len(prompts_with_context)
    all_predictions = []
    all_numeric_answers = []

    if not args.use_contrastive_decoding:

        tokenized_inputs = tokenizer(prompts_with_context, 
                                   return_tensors="pt", 
                                   padding=True, 
                                   truncation=True,
                                   max_length=args.max_seq_length)
        
        input_ids_batch = tokenized_inputs["input_ids"].to(device)
        attention_mask_batch = tokenized_inputs["attention_mask"].to(device)
        
        # Get model-specific generation config
        generation_config = get_generation_config(args.model_name, args.max_new_tokens)
        
        with torch.no_grad():
            generate_ids = model.generate(
                input_ids=input_ids_batch,
                attention_mask=attention_mask_batch,
                **generation_config,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Process each example in the batch
        for i in range(batch_size):
            generated_tokens = generate_ids[i][input_ids_batch.shape[1]:]
            full_prediction = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            numeric_answer = extract_numeric_answer(full_prediction)
            all_predictions.append(full_prediction)
            all_numeric_answers.append(numeric_answer)

        # with torch.no_grad():
        #     for _ in range(args.max_new_tokens):

        #         outputs = model(input_ids).logits
        #         next_token_logits = outputs[:, -1, :]
        #         adjusted_probs = F.softmax(next_token_logits / 0.7, dim=-1)  # temperature = 0.7

        #         next_token = torch.argmax(adjusted_probs, dim=-1).unsqueeze(-1)
        #         input_ids = torch.cat([input_ids, next_token_id.to(wo_input_ids.device)], dim=1)
        #         style_output_tokens.append(next_token.item())
        #         if next_token.item() == tokenizer.eos_token_id:
        #             break

    else:  # use contrastive decoding
        
        tokenized_with_context = tokenizer(prompts_with_context,
                                         return_tensors="pt",
                                         padding=True,
                                         truncation=True,
                                         max_length=args.max_seq_length)
 
        tokenized_without_context = tokenizer(prompts_without_context,
                                            return_tensors="pt",
                                            padding=True,
                                            truncation=True,
                                            max_length=args.max_seq_length)
        
        input_ids_with_ctx = tokenized_with_context["input_ids"].to(device)
        attention_mask_with_ctx = tokenized_with_context["attention_mask"].to(device)
        input_ids_without_ctx = tokenized_without_context["input_ids"].to(device)
        attention_mask_without_ctx = tokenized_without_context["attention_mask"].to(device)
        
        # Initialize generated tokens for each example
        all_generated_token_ids = [[] for _ in range(batch_size)]
        finished_sequences = [False] * batch_size
        
        # Use mixed precision for faster inference
        dtype_context = torch.autocast(device_type='cuda', dtype=torch.float16) if args.use_mixed_precision else torch.no_grad()
        with dtype_context:
            for step in range(args.max_new_tokens):
                # Early stopping check
                if all(finished_sequences):
                    break
                
                with torch.no_grad():
                    # Get logits for both contexts in parallel but separately
                    outputs_with_ctx = model(input_ids=input_ids_with_ctx, attention_mask=attention_mask_with_ctx)
                    outputs_without_ctx = model(input_ids=input_ids_without_ctx, attention_mask=attention_mask_without_ctx)
                    
                    logits_with_ctx = outputs_with_ctx.logits[:, -1, :]  # [batch_size, vocab_size]
                    logits_without_ctx = outputs_without_ctx.logits[:, -1, :]  # [batch_size, vocab_size]
                    
                    # Apply contrastive formula vectorized across batch
                    log_probs_with_ctx = F.log_softmax(logits_with_ctx, dim=-1)
                    log_probs_without_ctx = F.log_softmax(logits_without_ctx, dim=-1)
                    
                    # Contrastive decoding formula: p_ctx + alpha * (p_ctx - p_no_ctx)
                    alpha = args.contrastive_alpha
                    contrastive_log_probs = log_probs_with_ctx + alpha * (log_probs_with_ctx - log_probs_without_ctx)
                    
                    # The root cause was <s> token being selected, causing orthogonal first words
                    # for i in range(batch_size):
                    #     if not finished_sequences[i]:
                    #         # Mask out special tokens that should never be generated
                    #         special_tokens_to_mask = [
                    #             tokenizer.bos_token_id,  # <s> - beginning of sequence  
                    #             tokenizer.pad_token_id,  # <pad> - padding token
                    #         ]
                            
                    #         for token_id in special_tokens_to_mask:
                    #             if token_id is not None:
                    #                 contrastive_log_probs[i, token_id] = float('-inf')  # Make impossible to select
                    
                    # # Simple repetition penalty: slightly reduce probability of recently used tokens
                    # for i in range(batch_size):
                    #     if not finished_sequences[i] and len(all_generated_token_ids[i]) > 0:
                    #         # Only penalize if the same token appears in last 2 positions
                    #         recent_tokens = all_generated_token_ids[i][-2:]
                    #         for token_id in recent_tokens:
                    #             contrastive_log_probs[i, token_id] -= 5 
                    
                    # Use argmax for deterministic generation (better for reasoning)
                    # print(log_probs_with_ctx.shape, log_probs_without_ctx.shape, log_probs_with_ctx.min(), log_probs_without_ctx.min())
                    adjusted_probs = F.softmax(contrastive_log_probs, dim=-1)

                    top_p = 0.85  # Lower value for better math reasoning (less diversity)
                    if top_p < 1.0:
                        sorted_probs, sorted_indices = torch.sort(adjusted_probs, descending=True)
                        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0
                        # Fix: Handle batch dimension properly
                        for i in range(batch_size):
                            indices_to_remove = sorted_indices[i][sorted_indices_to_remove[i]]
                            adjusted_probs[i, indices_to_remove] = 0.0
                        adjusted_probs = adjusted_probs / adjusted_probs.sum(dim=-1, keepdim=True)
                    
                    # Fix: Sample for each batch element
                    next_token_ids = torch.multinomial(adjusted_probs, num_samples=1).squeeze(-1)
                    
                    
                    # next_token_ids = torch.argmax(contrastive_log_probs, dim=-1)
                    
                    # Update sequences and check for completion
                    next_tokens_list = []
                    for i in range(batch_size):
                        if not finished_sequences[i]:
                            token_id = next_token_ids[i].item()
                            all_generated_token_ids[i].append(token_id)
                            
                            # Check if this sequence is finished
                            if token_id == tokenizer.eos_token_id:
                                finished_sequences[i] = True
                        
                        # For updating input_ids, use the token even for finished sequences
                        next_tokens_list.append(next_token_ids[i])
                
                # Update input sequences for next step
                next_tokens_tensor = torch.stack(next_tokens_list).unsqueeze(1)  # [batch_size, 1]
                # print(next_tokens_tensor.shape, input_ids_with_ctx.shape, input_ids_without_ctx.shape)
                if(args.batch_size == 1):
                    next_tokens_tensor=next_tokens_tensor.squeeze(0)
                # print(next_tokens_tensor.shape, input_ids_with_ctx.shape, input_ids_without_ctx.shape)
                input_ids_with_ctx = torch.cat([input_ids_with_ctx, next_tokens_tensor], dim=1)
                input_ids_without_ctx = torch.cat([input_ids_without_ctx, next_tokens_tensor], dim=1)
                
                # Update attention masks
                attention_mask_with_ctx = torch.cat([
                    attention_mask_with_ctx,
                    torch.ones((batch_size, 1), dtype=torch.long, device=attention_mask_with_ctx.device)
                ], dim=1)
                attention_mask_without_ctx = torch.cat([
                    attention_mask_without_ctx,
                    torch.ones((batch_size, 1), dtype=torch.long, device=attention_mask_without_ctx.device)
                ], dim=1)
        
        # Decode all predictions
        for i in range(batch_size):
            full_prediction = tokenizer.decode(all_generated_token_ids[i], skip_special_tokens=True)
            numeric_answer = extract_numeric_answer(full_prediction)
            all_predictions.append(full_prediction)
            all_numeric_answers.append(numeric_answer)
    
    # Return single values for single example, lists for batch
    if is_batch:
        return all_predictions, all_numeric_answers
    else:
        return all_predictions[0], all_numeric_answers[0]


def extract_numeric_answer(full_prediction):
    """Extract numeric answer from prediction text"""
    from typing import Optional, Union
    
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

    return numeric_answer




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
    parser.add_argument("--use_contrastive_decoding",
                        default=False,
                        action='store_true',
                        help="Set this flag if you want to use contrastive decoding.")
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
    parser.add_argument("--batch_size",
                        default=1,
                        type=int,
                        help="Batch size for processing multiple examples together to better utilize GPU memory")
    parser.add_argument("--percentage",
                        default=False,
                        action='store_true',
                        help="Set this flag to treat enhance_cn_num as percentage of total available neurons instead of absolute number")
    parser.add_argument("--use_cache",
                        default=True,
                        action='store_true',
                        help="Use KV cache for faster generation")
    parser.add_argument("--contrastive_alpha",
                        default=2,
                        type=float,
                        help="Alpha parameter for contrastive decoding")
    parser.add_argument("--use_mixed_precision",
                        default=True,
                        action='store_true',
                        help="Use mixed precision for faster inference")
    parser.add_argument("--mlp_proj_type",
                        default="down_proj",
                        type=str,
                        choices=["down_proj", "up_proj", "gate_proj"],
                        help="Which MLP projection layer to analyze (down_proj|up_proj|gate_proj). Used by enhance_neurons function.")

    args = parser.parse_args()

    # Validate model support
    validate_model_support(args.model_name)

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
        use_cache=args.use_cache,
        low_cpu_mem_usage=True,
        device_map=device,
        torch_dtype=torch.float16 if args.use_mixed_precision else torch.float32,
    )

    # Setup tokenizer with model-specific configurations
    tokenizer = setup_tokenizer_for_model(tokenizer, args.model_name)
    
    # Get model architecture information
    arch_info = get_model_architecture_info(model, args.model_name, args.mlp_proj_type)
    logger.info(f"Detected model type: {arch_info['model_type']}")
    logger.info(f"Architecture info: {arch_info}")
    logger.info(f"Tokenizer needs space prefix: {arch_info['tokenizer_needs_space']}")
    logger.info(f"Analyzing MLP component: {args.mlp_proj_type}")
    
    model.eval()

    # logger.info("***** CUDA.empty_cache() *****")
    # torch.cuda.empty_cache()

    print(f'evaluating {args.model_name} with {args.dataset_name}...')
    print(f'Using batch_size: {args.batch_size}')
    if args.use_contrastive_decoding:
        print('Using contrastive decoding...')

    # calculate and enhance context neurons
    if args.enhance_strength != 1.0:
        print(f'Eval enhanced model...')
        model, cns = enhance_neurons(args=args, model=model)

    total = 0
    correct = 0
    # trap_correct = 0
    predictions = []

    # Process data in batches
    for batch_start in tqdm(range(0, len(data), args.batch_size), desc="Processing batches"):
        batch_end = min(batch_start + args.batch_size, len(data))
        batch_data = data[batch_start:batch_end]
        
        # For contrastive decoding with large batches, split into smaller chunks to avoid OOM
        effective_batch_size = args.batch_size
        if args.use_contrastive_decoding and args.batch_size > 10:
            effective_batch_size = min(10, args.batch_size)  # Limit to 10 for contrastive decoding
        
        # Process in sub-batches if needed
        for sub_batch_start in range(0, len(batch_data), effective_batch_size):
            sub_batch_end = min(sub_batch_start + effective_batch_size, len(batch_data))
            sub_batch_data = batch_data[sub_batch_start:sub_batch_end]
            
            # Prepare batch inputs
            batch_prompts_with_context = []
            batch_prompts_without_context = []
            batch_examples_info = []
            batch_indices = []
            
            for idx, example in enumerate(sub_batch_data):
                prompts_info = get_prompts(example, args)
                question, question_with_cot = prompts_info["question"], prompts_info["question_with_cot"]
                
                tokens_info = get_information(question_with_cot, example, args, tokenizer, arch_info)
                if tokens_info == None:
                    print(f"skip example with id: {batch_start + sub_batch_start + idx}")
                    continue
                
                batch_prompts_with_context.append(question_with_cot)
                batch_prompts_without_context.append(question)
                batch_examples_info.append(tokens_info)
                batch_indices.append(batch_start + sub_batch_start + idx)
            
            # Print first example for debugging
            if batch_start == 0 and sub_batch_start == 0 and batch_prompts_with_context:
                print(batch_prompts_with_context[0])
                print('-'*50)
            
            if not batch_prompts_with_context:
                continue  # Skip if all examples in batch were filtered out
            
            # Process the batch (pass lists for batch processing)
            batch_predictions, batch_pred_labels = completion_task_generation(
                model, tokenizer, args, 
                batch_prompts_with_context, 
                batch_prompts_without_context, 
                device, arch_info
            )
            
            # Process results
            for i, (full_prediction, pred_label) in enumerate(zip(batch_predictions, batch_pred_labels)):
                tokens_info = batch_examples_info[i]
                prompt = batch_prompts_with_context[i]
                
                prediction = {
                    'prompt': prompt,
                    'full_prediction': full_prediction,
                    'pred_label': pred_label,
                    'final_answer': tokens_info["final_answer"],             
                }
                predictions.append(prediction)
                total += 1
                
                # Handle type mismatch: convert both to same type for comparison
                try:
                    # Try to convert final_answer to number for comparison
                    final_answer_str = tokens_info["final_answer"].strip()
                    
                    # More robust numeric check using float conversion
                    try:
                        expected_answer = float(final_answer_str)
                        # Convert to int if it's a whole number (no decimal part)
                        if expected_answer.is_integer():
                            expected_answer = int(expected_answer)
                    except ValueError:
                        # Not a number, keep as string
                        expected_answer = final_answer_str
                    
                    # Compare pred_label (number/None) with expected_answer
                    if pred_label is not None and pred_label == expected_answer:
                        correct += 1
                    elif pred_label is None and str(pred_label) == final_answer_str:
                        correct += 1
                except (ValueError, AttributeError):
                    # Fallback: compare as strings
                    if str(pred_label) == str(tokens_info["final_answer"]):
                        correct += 1
       
    acc = correct / total

    if args.use_contrastive_decoding:
        with open(os.path.join(args.output_dir, f'{args.dataset_name}-{args.model_name}-{args.enhance_cn_num}-{args.enhance_strength}-contrastive-prediction.json'), 'w') as fout:
            json.dump(predictions, fout, indent=2)
    else:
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
            if args.use_contrastive_decoding:
                file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-contrastive-all-metrics.json")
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
            if args.use_contrastive_decoding:
                file_out_path = os.path.join(args.metric_dir, f"{args.dataset_name}-{args.model_name}-contrastive-all-metrics.json")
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