import json
import math
import os
from typing import List, Dict, Any
import argparse

def analyze_prediction_accuracy(file_path: str, output_file: str) -> None:
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: The file '{file_path}' is not a valid JSON file.")
        return

    total_records = 0
    exact_match_correct = 0
    one_percent_tolerance_correct = 0

    print(f"Analyzing records from '{file_path}'...\n")

    for i, record in enumerate(data):
        pred_label = record.get("pred_label")
        final_answer_str = record.get("final_answer")

        # --- Data Validation ---
        total_records += 1

        if pred_label is None or final_answer_str is None:
            print(f"Warning: Skipping record {i+1} due to missing 'pred_label' or 'final_answer'.")
            continue

        try:
            # Ensure pred_label is a number, and convert final_answer from string
            pred_numeric = float(str(pred_label).replace(',', ''))
            final_answer_numeric = float(str(final_answer_str).replace(',', ''))
        except (ValueError, TypeError):
            print(f"Warning: Skipping record {i+1} due to non-numeric values. "
                  f"pred_label='{pred_label}', final_answer='{final_answer_str}'")
            continue


        # --- 1) 0% Tolerance (Exact Match) ---
        # Using math.isclose() is robust for comparing floating-point numbers
        if math.isclose(pred_numeric, final_answer_numeric, rel_tol=0.0, abs_tol=0.0):
            exact_match_correct += 1

        # --- 2) 1% Tolerance ---
        # Special case for when the true answer is 0
        if final_answer_numeric == 0:
            if pred_numeric == 0:
                one_percent_tolerance_correct += 1
        else:
            # Calculate the allowed tolerance (1% of the final answer's value)
            tolerance = 0.01 * abs(final_answer_numeric)
            # Check if the difference is within the allowed tolerance
            if abs(pred_numeric - final_answer_numeric) <= tolerance:
                one_percent_tolerance_correct += 1


    if total_records == 0:
        print("No valid records were found to analyze.")
        return

    # --- Print Results ---
    exact_accuracy = (exact_match_correct / total_records) * 100
    print("1) 0% tolerance (exact match):")
    print(f"Correct/Total: {exact_match_correct}/{total_records}")
    print(f"Accuracy: {exact_accuracy:.2f}%\n")

    tolerance_accuracy = (one_percent_tolerance_correct / total_records) * 100
    print("2) 1% tolerance (allow +/-1% difference):")
    print(f"Correct/Total: {one_percent_tolerance_correct}/{total_records}")
    print(f"Accuracy: {tolerance_accuracy:.2f}%")

    # Write results to output file (create if it doesn't exist)
    if output_file:
        with open(output_file, 'a') as f:
            # Use just the filename for cleaner output
            filename = os.path.basename(file_path)
            f.write(f"\n Name of the Input file: {filename}\n")
            f.write("1) 0% tolerance (exact match):\n")
            f.write(f"Correct/Total: {exact_match_correct}/{total_records}\n")
            f.write(f"Accuracy: {exact_accuracy:.2f}%\n\n")

            f.write("2) 1% tolerance (allow +/-1% difference):\n")
            f.write(f"Correct/Total: {one_percent_tolerance_correct}/{total_records}\n")
            f.write(f"Accuracy: {tolerance_accuracy:.2f}%\n")


def analyze_directory(input_dir: str, output_file: str) -> None:
    
    if not os.path.isdir(input_dir):
        print(f"Error: '{input_dir}' is not a valid directory.")
        return

    json_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) 
                 if f.endswith('.json') and os.path.isfile(os.path.join(input_dir, f))]
    
    # Process each JSON file
    for file_path in json_files:
        print(f"\nProcessing file: {os.path.basename(file_path)}")
        analyze_prediction_accuracy(file_path, output_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, 
                        help="Directory path containing JSON files to analyze.")
    parser.add_argument("--output_file", type=str, required=True, 
                        help="Output file to save the analysis results.")
    args = parser.parse_args()
    analyze_directory(args.input_dir, args.output_file)
