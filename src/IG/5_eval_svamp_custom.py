import os
import re
import json
import torch
from tqdm import tqdm
from utils.enhance_model import enhance_neurons

def extract_answer(text, return_filtered=False):
    """
    Extract the answer from the model's response using the same logic as GSM8K custom eval.
    Cut off at 'Verification:' or 'Question:' as before.
    For ' answer: ' and ' the answer is ', cut off immediately after the phrase and before the next space.
    After cutoff, extract the last occurring number (including decimal and minus sign).
    Return the last valid float found, or None.
    If return_filtered is True, also return the filtered text before extracting the number.
    """
    if not text:
        return (None, None) if return_filtered else None
    text = text.strip()
    cutoffs = [
        r"Verification:",
        r"Question:"
    ]
    min_idx = len(text)
    for cutoff in cutoffs:
        idx = text.lower().find(cutoff.lower())
        if idx != -1 and idx < min_idx:
            min_idx = idx
    filtered = text[:min_idx].strip()
    for phrase in [" answer: ", " answer is "]:
        idx = filtered.lower().find(phrase)
        if idx != -1:
            start = idx + len(phrase)
            before = filtered[:start]
            after = filtered[start:]
            space_idx = after.find(' ')
            if space_idx == -1:
                filtered = before + after.strip()
            else:
                filtered = before + after[:space_idx].strip()
            break
    matches = list(re.finditer(r"-?\d+(?:\.\d+)?", filtered))
    pred = None
    if matches:
        try:
            pred = float(matches[-1].group(0))
        except Exception:
            pred = None
    if return_filtered:
        return pred, filtered
    return pred

def extract_gold_answer(answer_text):
    """
    Extract the gold answer from the gold answer string (after '#### ' if present, else as number).
    Handles both string and float/int input.
    """
    if answer_text is None:
        return None
    if isinstance(answer_text, (float, int)):
        return float(answer_text)
    answer_text = str(answer_text)
    idx = answer_text.rfind('#### ')
    if idx != -1:
        gold = answer_text[idx+5:].strip()
    else:
        gold = answer_text.strip()
    gold = re.sub(r",", "", gold)
    match = re.search(r"-?\d+(?:\.\d+)?", gold)
    if match:
        try:
            return float(match.group(0))
        except Exception:
            return None
    return None

def evaluate_svamp(input_path, model_path, output_dir, output_prefix, batch_size=1, max_new_tokens=64, device='cuda', use_vllm=False, enhance_strength=1.0, enhance_cn_num=20, percentage=False, do_random_cn=False, mlp_proj_type="down_proj", cn_dir=None):
    # Create output directory with output_prefix
    output_dir = os.path.join(output_dir, output_prefix)
    os.makedirs(output_dir, exist_ok=True)
    with open(input_path, 'r') as f:
        data = json.load(f)
    prompts = [d['Body'] + "\n" + d['Question'] for d in data]
    golds = [d['Answer'] for d in data]
    # Enhance model if needed (only for transformers backend)
    model = None
    tokenizer = None
    if not use_vllm:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
        model = model.to(device)
        model.eval()
        if enhance_strength != 1.0:
            print(f"Enhancing model with strength {enhance_strength} ...")
            class Args:
                pass
            args = Args()
            args.enhance_strength = enhance_strength
            args.enhance_cn_num = enhance_cn_num
            args.percentage = percentage
            args.do_random_cn = do_random_cn
            args.mlp_proj_type = mlp_proj_type
            args.cn_dir = cn_dir
            model, _ = enhance_neurons(args=args, model=model)
            model = model.to(device)
            model.eval()
    preds = []
    responses = []
    if use_vllm:
        from vllm import LLM, SamplingParams
        llm = LLM(model=model_path, dtype="float16" if torch.cuda.is_available() else "float32")
        sampling_params = SamplingParams(max_tokens=max_new_tokens, temperature=0.0, top_p=1.0, n=1)
        for i in tqdm(range(0, len(prompts), batch_size)):
            batch_prompts = prompts[i:i+batch_size]
            outputs = llm.generate(batch_prompts, sampling_params)
            for output in outputs:
                resp = output.outputs[0].text if hasattr(output, 'outputs') and output.outputs else output.text
                responses.append(resp)
                pred, filtered = extract_answer(resp, return_filtered=True)
                preds.append((pred, filtered))
    else:
        for i in tqdm(range(0, len(prompts), batch_size)):
            batch_prompts = prompts[i:i+batch_size]
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True).to(device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
            for j, output in enumerate(outputs):
                resp = tokenizer.decode(output, skip_special_tokens=True)
                responses.append(resp)
                pred, filtered = extract_answer(resp, return_filtered=True)
                preds.append((pred, filtered))
    correct = 0
    total = 0
    # Write per-sample details (filtered, match info)
    details_path = os.path.join(output_dir, "svamp_details.jsonl")
    with open(details_path, 'w') as details_f:
        for i, (pred_tuple, gold) in enumerate(zip(preds, golds)):
            pred, filtered_response = pred_tuple
            gold_val = extract_gold_answer(gold)
            match = (pred == gold_val) if (pred is not None and gold_val is not None) else False
            if match:
                correct += 1
            if pred is not None and gold_val is not None:
                total += 1
            details = {
                "idx": i,
                "prompt": prompts[i],
                "response": filtered_response,
                "pred": pred,
                "gold": gold_val,
                "matching": match
            }
            details_f.write(json.dumps(details) + "\n")
    accuracy = correct / total if total > 0 else 0.0
    # Also write a machine-readable accuracy file
    with open(os.path.join(output_dir, "custom_accuracy.json"), 'w') as f:
        json.dump({"accuracy": accuracy, "correct": correct, "total": total}, f)
    return accuracy

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_path', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--task', type=str, required=True)
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--enhance_cn_num', type=float, required=True)
    parser.add_argument('--enhance_strength', type=float, required=True)
    parser.add_argument('--percentage', action='store_true')
    parser.add_argument('--do_random_cn', action='store_true')
    parser.add_argument('--mlp_proj_type', type=str, default="down_proj")
    parser.add_argument('--cn_dir', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--use_vllm', action='store_true')
    args = parser.parse_args()
    output_prefix = f"{args.task}-{args.model_name}-{args.enhance_cn_num}-{args.enhance_strength}"
    evaluate_svamp(
        args.input_path, args.model_path, args.output_dir, output_prefix,
        args.batch_size, args.max_new_tokens, args.device, args.use_vllm,
        args.enhance_strength, args.enhance_cn_num, args.percentage, args.do_random_cn, args.mlp_proj_type, args.cn_dir
    )
