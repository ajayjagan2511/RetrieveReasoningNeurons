import os
import json
import re
import argparse
from typing import List, Dict, Any

def extract_data_from_directory(input_dir: str) -> List[Dict[str, Any]]:
    """
    Walks through a directory, finds JSON files matching a specific folder structure,
    and extracts relevant data from them.

    The expected directory structure is:
    .../gsm8k-qwen-2.5-14b-instruct-x-y/any_folder_name/any_file_name.json
    or
    .../gsm8k-llama-2-7b-chat-x-y/any_folder_name/any_file_name.json
    where 'x' is the percentage of neurons and 'y' is the enhancement rate.

    Args:
        input_dir: The path to the root directory to search within.

    Returns:
        A list of dictionaries, where each dictionary contains the
        percentage of neurons, the enhancement rate, and the
        'exact_match,flexible-extract' value.
    """
    results = []
    # Regex to capture the percentage of neurons (x) and enhancement rate (y)
    # from the directory name. Supports both qwen and llama model patterns.
    dir_pattern = re.compile(r'(gsm8k|gsm_plus)-(?:qwen-2\.5-14b-instruct|llama-2-7b-chat|llama-3.1-8b-instruct|qwen3-4b)-([\d\.]+)-([\d\.]+)')

    # os.walk efficiently traverses the directory tree.
    for root, dirs, files in os.walk(input_dir):
        # We check the immediate subdirectories of the input directory
        # for the matching pattern.
        dir_match = dir_pattern.search(os.path.basename(root))

        if dir_match:
            try:
                # Now group(1) is the dataset name (gsm8k or gsm_plus)
                dataset_name = dir_match.group(1)
                percentage_of_neurons = float(dir_match.group(2))
                enhancement_rate = float(dir_match.group(3))

                # Search for JSON files in this directory and all subdirectories
                for sub_root, sub_dirs, sub_files in os.walk(root):
                    for filename in sub_files:
                        # Process only .json files, ignoring the .jsonl files.
                        if filename.endswith('.json') and not filename.endswith('.jsonl'):
                            file_path = os.path.join(sub_root, filename)

                            try:
                                with open(file_path, 'r', encoding='utf-8') as json_file:
                                    data = json.load(json_file)
                                    # Use the dataset_name to access the correct key
                                    results_dict = {
                                        'dataset': dataset_name,
                                        'percentage_of_neurons': percentage_of_neurons,
                                        'enhancement_rate': enhancement_rate,
                                        'exact_match_flexible-extract': data['results'][dataset_name].get('exact_match,flexible-extract', None),
                                        'exact_match_strict-match': data['results'][dataset_name].get('exact_match,strict-match', None)
                                    }
                                    # Look for a .txt file in the same directory as the JSON file
                                    custom_accuracy = None
                                    for f in os.listdir(sub_root):
                                        if f.endswith('.txt'):
                                            txt_path = os.path.join(sub_root, f)
                                            try:
                                                with open(txt_path, 'r', encoding='utf-8') as txt_file:
                                                    for line in txt_file:
                                                        line = line.strip()
                                                        if line.startswith('accuracy:'):
                                                            try:
                                                                custom_accuracy = float(line.split('accuracy:')[1].strip())
                                                                break
                                                            except ValueError:
                                                                continue
                                            except Exception as e:
                                                print(f"Warning: Could not read custom accuracy from '{txt_path}'. Skipping. Error: {e}")
                                            break  # Only use the first .txt file found
                                    results_dict['custom_accuracy'] = custom_accuracy
                                    results.append(results_dict)
                            except (KeyError, TypeError) as e:
                                print(f"Warning: Could not find expected key in '{file_path}'. Skipping. Error: {e}")
                            except json.JSONDecodeError:
                                print(f"Warning: Invalid JSON in file '{file_path}'. Skipping.")
            except (ValueError, IndexError):
                print(f"Warning: Could not parse numbers from directory name '{os.path.basename(root)}'.")

    return results

def main():
    """
    The main function that sets up command-line argument parsing,
    calls the extraction logic, and saves the results to a file.
    """
    parser = argparse.ArgumentParser(
        description="Extract accuracy values from experiment directories and save to a file."
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        help='The input directory containing the folders with experiment results.'
    )
    parser.add_argument(
        '--out_dir',
        type=str,
        help='The output directory where the results file will be saved.'
    )

    args = parser.parse_args()

    try:
        # Ensure the output directory exists; create it if it does not.
        os.makedirs(args.out_dir, exist_ok=True)

        extracted_data = extract_data_from_directory(args.input_dir)

        if not extracted_data:
            print("No data was extracted. Please check the input directory and the folder structure.")
            return

        # Define the output file path.
        output_file_path = os.path.join(args.out_dir, 'accuracy_values.txt')

        # Write the extracted data to the output file.
        with open(output_file_path, 'w') as f:
            for item in extracted_data:
                f.write(f"Percentage of Neurons: {item['percentage_of_neurons']}, "
                        f"Enhancement Rate: {item['enhancement_rate']}, "
                        f"Accuracy (flexible-extract): {item['exact_match_flexible-extract']}, "
                        f"Accuracy (strict-match): {item['exact_match_strict-match']}, "
                        f"Custom Accuracy: {item['custom_accuracy']}\n")

        print(f"\nResults successfully saved to {output_file_path}")

    except OSError as e:
        print(f"Error: An OS-level error occurred. Please check permissions and paths. Details: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


if __name__ == '__main__':
    # This block allows the script to be run from the command line.
    # To use it, save the code as a Python file (e.g., process_results.py) and run:
    # python process_results.py /path/to/your/input_directory /path/to/your/output_directory
    main()

# python extract_accuracy.py --input_dir ../eval_results/dev_results/IG/gsm8k_harness_nohup_qwen3-4b_1024_earlier_correct_200_full_1/outputs --out_dir ../plots/accuracy_graphs/IG_qwen3-4b_1024_gsm8k_earlier_incorrect_200_full_smaller