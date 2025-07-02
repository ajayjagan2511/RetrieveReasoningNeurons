import os
import re
import json

def extract_answer(text):
    """
    Extract the answer from the model's response using the same logic as lm-eval-harness GSM8K task.
    Cut off at 'Verification:' or 'Question:' as before.
    For ' answer: ' and ' the answer is ', cut off immediately after the phrase and before the next space.
    After cutoff, extract the last occurring number (including decimal and minus sign).
    Return the last valid float found, or None.
    """
    if not text:
        return None
    text = text.strip()
    # Handle 'Verification:' and 'Question:' as hard cutoffs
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
    # Now handle ' answer: ' and ' answer is ' as cutoffs before next space
    for phrase in [" answer: ", " answer is "]:
        idx = filtered.lower().find(phrase)
        if idx != -1:
            start = idx + len(phrase)
            after = filtered[start:]
            space_idx = after.find(' ')
            if space_idx == -1:
                filtered = after.strip()
            else:
                filtered = after[:space_idx].strip()
            break  # Only apply the first such phrase found
    # Extract the last occurring number (float or int)
    matches = list(re.finditer(r"-?\d+(?:\.\d+)?", filtered))
    if matches:
        try:
            return float(matches[-1].group(0))
        except Exception:
            return None
    return None

def extract_gold_answer(answer_text):
    """
    Extract the gold answer from the gold answer string (after '#### ').
    """
    if not answer_text:
        return None
    # Find after last '#### '
    idx = answer_text.rfind('#### ')
    if idx != -1:
        gold = answer_text[idx+5:].strip()
    else:
        gold = answer_text.strip()
    # Remove commas, extract first float
    gold = re.sub(r",", "", gold)
    match = re.search(r"-?\d+(?:\.\d+)?", gold)
    if match:
        try:
            return float(match.group(0))
        except Exception:
            return None
    return None

def _extract_first_string(obj):
    """Recursively extract the first string from a nested list structure."""
    if isinstance(obj, str):
        return obj
    elif isinstance(obj, list) and obj:
        return _extract_first_string(obj[0])
    else:
        return None

def evaluate_samples(samples_path, output_path):
    """
    Evaluate accuracy for each sample in the lm-eval-harness samples file.
    Write the accuracy to output_path.
    Also write a per-sample jsonl file with question, response, pred, and match status.
    """
    with open(samples_path, 'r') as f:
        samples = [json.loads(line) for line in f if line.strip()]
    correct = 0
    total = 0
    # Prepare per-sample output file
    details_path = os.path.join(os.path.dirname(output_path), os.path.splitext(os.path.basename(output_path))[0] + "_details.jsonl")
    with open(details_path, 'w') as details_f:
        for sample in samples:
            orig_resp = None
            if 'resps' in sample and isinstance(sample['resps'], list) and sample['resps']:
                orig_resp = _extract_first_string(sample['resps'])
            # Apply cutoff logic to resp for both pred and output
            response_post_cutoff = None
            if orig_resp is not None:
                text = str(orig_resp).strip()
                cutoffs = [r"Verification:", r"Question:"]
                min_idx = len(text)
                for cutoff in cutoffs:
                    idx = text.lower().find(cutoff.lower())
                    if idx != -1 and idx < min_idx:
                        min_idx = idx
                response_post_cutoff = text[:min_idx].strip()
            else:
                response_post_cutoff = None
            pred = extract_answer(orig_resp)
            # Always use answer from sample['doc']['answer']
            answer_val = ''
            if 'doc' in sample and isinstance(sample['doc'], dict):
                answer_val = sample['doc'].get('answer', '')
            gold = extract_gold_answer(answer_val)
            match = (pred == gold) if (pred is not None and gold is not None) else False
            if match:
                correct += 1
            if pred is not None and gold is not None:
                total += 1
            details = {
                "question": sample.get("question", sample.get("doc", {}).get("question", "")),
                "response": response_post_cutoff,
                "pred": pred,
                "gold": gold,
                "matching": match
            }
            details_f.write(json.dumps(details) + "\n")
    accuracy = correct / total if total > 0 else 0.0
    with open(output_path, 'w') as f:
        f.write(f"accuracy: {accuracy:.4f}\n")
    return accuracy

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples_path', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    args = parser.parse_args()
    evaluate_samples(args.samples_path, args.output_path)
