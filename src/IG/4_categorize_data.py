import os
import json
import argparse
import re
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def extract_number_from_response(response):
    # Cutoff at special tokens/phrases
    cutoffs = ["Verification:", "Question:"]
    cutoff_response = response
    min_idx = len(cutoff_response)
    for cutoff in cutoffs:
        idx = cutoff_response.lower().find(cutoff.lower())
        if idx != -1 and idx < min_idx:
            min_idx = idx
    filtered = cutoff_response[:min_idx].strip()
    # Now handle ' answer: ' and ' answer is ' as cutoffs before next space or newline
    for phrase in [" answer: ", " answer is "]:
        idx = filtered.lower().find(phrase)
        if idx != -1:
            start = idx + len(phrase)
            before = filtered[:start]
            after = filtered[start:]
            # Find the first space or newline after the phrase
            space_idx = after.find(' ')
            newline_idx = after.find('\n')
            # Find the earliest cutoff (space or newline, if either exists)
            cut_idx = -1
            if space_idx == -1 and newline_idx == -1:
                cut_idx = -1
            elif space_idx == -1:
                cut_idx = newline_idx
            elif newline_idx == -1:
                cut_idx = space_idx
            else:
                cut_idx = min(space_idx, newline_idx)
            if cut_idx == -1:
                filtered = before + after.strip()
            else:
                filtered = before + after[:cut_idx].strip()
            break  # Only apply the first such phrase found
    # Extract the last occurring number (float or int)
    matches = list(re.finditer(r"[-+]?[0-9]*\.?[0-9]+", filtered))
    if matches:
        try:
            return filtered, float(matches[-1].group(0))
        except Exception:
            return filtered, None
    return filtered, None

def is_correct(pred, gt):
    try:
        return float(pred) == float(gt)
    except Exception:
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--max_seq_length", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path).to(args.device)
    model.eval()

    with open(args.input_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    results_A = []
    results_B = []

    batch_size = args.batch_size  # You can adjust this for your GPU
    for batch_start in tqdm(range(0, len(data), batch_size)):
        batch = data[batch_start:batch_start+batch_size]
        gt_list = [sample.get("final_answer", "").strip() for sample in batch]
        prompts_plain = [sample["question"].strip() for sample in batch]
        prompts_cot = [sample["question_with_cot"].strip() for sample in batch]

        # Generate answers for plain prompts
        inputs_plain = tokenizer(prompts_plain, return_tensors="pt", padding=True, truncation=True, max_length=args.max_seq_length).to(args.device)
        with torch.no_grad():
            gen_ids_plain = model.generate(
                **inputs_plain,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=0.7,
                top_p=0.9,
                use_cache=True,
                early_stopping=True,
                pad_token_id=tokenizer.eos_token_id
            )
        outputs_plain = [tokenizer.decode(gen_ids_plain[i, inputs_plain["input_ids"].shape[1]:], skip_special_tokens=True).strip() for i in range(len(batch))]
        cutoffs_plain = []
        preds_plain = []
        for out in outputs_plain:
            cutoff, pred = extract_number_from_response(out)
            cutoffs_plain.append(cutoff)
            preds_plain.append(pred)

        # Generate answers for CoT prompts
        inputs_cot = tokenizer(prompts_cot, return_tensors="pt", padding=True, truncation=True, max_length=args.max_seq_length).to(args.device)
        with torch.no_grad():
            gen_ids_cot = model.generate(
                **inputs_cot,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=0.7,
                top_p=0.9,
                use_cache=True,
                early_stopping=True,
                pad_token_id=tokenizer.eos_token_id
            )
        outputs_cot = [tokenizer.decode(gen_ids_cot[i, inputs_cot["input_ids"].shape[1]:], skip_special_tokens=True).strip() for i in range(len(batch))]
        cutoffs_cot = []
        preds_cot = []
        for out in outputs_cot:
            cutoff, pred = extract_number_from_response(out)
            cutoffs_cot.append(cutoff)
            preds_cot.append(pred)

        for i, sample in enumerate(batch):
            gt = gt_list[i]
            pred_plain = preds_plain[i]
            pred_cot = preds_cot[i]
            # output_plain and output_cot now store bools for correctness
            output_plain = is_correct(pred_plain, gt)
            output_cot = is_correct(pred_cot, gt)
            cutoff_plain = cutoffs_plain[i]
            cutoff_cot = cutoffs_cot[i]
            correct_plain = output_plain
            correct_cot = output_cot
            result = {
                "question": sample["question"],
                "question_with_cot": sample["question_with_cot"],
                "final_answer": gt,
                "plain_pred": pred_plain,
                "cot_pred": pred_cot,
                "plain_output": output_plain,
                "cot_output": output_cot,
                "generated_ans_plain": cutoff_plain,
                "generated_ans_cot": cutoff_cot,
            }
            if correct_cot and correct_plain:
                results_A.append(result)
            elif correct_cot and not correct_plain:
                results_B.append(result)

        # Save results after each batch
        with open(os.path.join(args.output_dir, f"{args.dataset}-{args.model_name}-always-correct.jsonl"), "a") as fa:
            for r in results_A:
                fa.write(json.dumps(r) + "\n")
        with open(os.path.join(args.output_dir, f"{args.dataset}-{args.model_name}-earlier-incorrect.jsonl"), "a") as fb:
            for r in results_B:
                fb.write(json.dumps(r) + "\n")
        results_A = []
        results_B = []

    print(f"Category A: {len(results_A)} samples (last batch)")
    print(f"Category B: {len(results_B)} samples (last batch)")

if __name__ == "__main__":
    main()