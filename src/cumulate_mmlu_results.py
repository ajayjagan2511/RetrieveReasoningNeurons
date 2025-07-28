import os
import re
import json
import glob
import pandas as pd
import argparse
from tabulate import tabulate

def find_results_json(folder):
    # Recursively find a JSON file named results_*.json
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.startswith("results_") and file.endswith(".json"):
                return os.path.join(root, file)
    return None

def parse_results(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    results = []
    for task, val in data.get("results", {}).items():
        acc = val.get("acc,none")
        if acc is not None:
            results.append((task, acc))
    return results

def print_pivot_table(df):
    pivot = df.pivot_table(
        index=["neuron_percentage", "enhancement_rate"],
        columns="key",
        values="accuracy"
    )
    print("\nPivoted 2D Table:")
    print(tabulate(pivot, headers='keys', tablefmt='grid', showindex=True))
    return pivot

def highlight_max_custom(row):
    max_val = row.max()
    is_max = row == max_val
    if is_max.sum() == 1:
        return ['background-color: lightgreen' if v else '' for v in is_max]
    else:
        return ['background-color: orange' if v else '' for v in is_max]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing MMLU results")
    parser.add_argument("--output_dir", type=str, required=False, help="Directory to save pivoted CSV output")
    args = parser.parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir
    # Corrected regex pattern (remove double backslashes)
    pattern = re.compile(r"mmlu-(qwen-2\.5-14b-instruct|llama-3\.1-8b-instruct|qwen3-4b)-(?P<x>[\d\.]+)-(?P<y>[\d\.]+)")
    rows = []
    print(f"Scanning input_dir: {input_dir}")
    for subdir in os.listdir(input_dir):
        print(f"Found subdir: {subdir}")
        match = pattern.match(subdir)
        if match:
            print(f"  Regex matched: {subdir}")
            x = match.group("x")
            y = match.group("y")
            subfolder = os.path.join(input_dir, subdir)
            json_path = find_results_json(subfolder)
            if json_path:
                print(f"    Found results JSON: {json_path}")
                for task, acc in parse_results(json_path):
                    print(f"      Parsed result: {task} = {acc}")
                    rows.append({"neuron_percentage": x, "enhancement_rate": y, "key": task, "accuracy": acc})
            else:
                print(f"    No results JSON found in {subfolder}")
        else:
            print(f"  Regex did not match: {subdir}")
    df = pd.DataFrame(rows)
    if df.empty:
        print("No results found. Please check your input directory and file patterns.")
        return
    print(df.to_string(index=False))
    pivot = print_pivot_table(df)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        # Transpose the pivot table so tasks are rows and (neuron_percentage, enhancement_rate) are columns
        pivot_T = pivot.transpose()
        csv_path = os.path.join(output_dir, "mmlu_pivoted_results.csv")
        pivot_T.to_csv(csv_path)
        print(f"\nPivoted table saved to: {csv_path}")
        # Save as Excel with color for max value in each row
        try:
            import openpyxl
        except ImportError:
            print("openpyxl not found. Please install it to enable Excel export with color.")
            return
        excel_path = os.path.join(output_dir, "mmlu_pivoted_results.xlsx")
        styled = pivot_T.style.apply(highlight_max_custom, axis=1)
        styled.to_excel(excel_path, engine='openpyxl', index=True)
        print(f"Excel file with highlights saved to: {excel_path}")

if __name__ == "__main__":
    main()

# python cumulate_mmlu_results.py --input_dir ../eval_results/dev_results/IG/mmlu_harness_nohup_qwen3-4b_1024_earlier_correct_200_full/outputs --output_dir ../plots/tables/qwen3-4b