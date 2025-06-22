#!/usr/bin/env python3
import argparse
import json
import os
import glob
import sys
import logging
import re
from transformers import AutoTokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

def preprocess_text_for_counting(text):
    """
    Preprocess text for token counting with specific conditions:
    1. Remove newlines
    2. Truncate at the first occurrence of "Note" (case insensitive)
    """
    if not text:
        return ""
    
    # Remove newlines
    text = text.replace('\n', '')
    
    # Find the first occurrence of "note" (case insensitive) and truncate
    note_match = re.search(r'\bnote\b', text, re.IGNORECASE)
    if note_match:
        text = text[:note_match.start()]
    
    return text

def count_tokens(text, tokenizer):
    if not text:
        return 0
    tokens = tokenizer.encode(text)
    return len(tokens)

def process_json_file(file_path, tokenizer):
    """Process a standard JSON file."""
    total_tokens = 0
    num_predictions = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
                
                # Handle different JSON structures
                if isinstance(data, list):
                    for item in data:
                        if "full_prediction" in item:
                            num_predictions += 1
                            total_tokens += count_tokens(item["full_prediction"], tokenizer)
                elif isinstance(data, dict):
                    if "full_prediction" in data:
                        num_predictions += 1
                        total_tokens += count_tokens(data["full_prediction"], tokenizer)
                    
                    # Check if the dict has nested items with full_prediction
                    for key, value in data.items():
                        if isinstance(value, list):
                            for item in value:
                                if isinstance(item, dict) and "full_prediction" in item:
                                    num_predictions += 1
                                    total_tokens += count_tokens(item["full_prediction"], tokenizer)
                
            except json.JSONDecodeError as e:
                logger.error(f"Error decoding JSON in file {file_path}: {e}")
                return 0, 0
    except Exception as e:
        logger.error(f"Error processing file {file_path}: {e}")
        return 0, 0
    
    return total_tokens, num_predictions

def process_jsonl_file(file_path, tokenizer):
    """Process a JSONL file line by line."""
    total_tokens = 0
    num_predictions = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, 1):
                try:
                    line = line.strip()
                    if not line:  # Skip empty lines
                        continue
                    
                    data = json.loads(line)
                    
                    if isinstance(data, dict):
                        # Look for the resps field which contains the responses
                        if "resps" in data:
                            # resps is a list of lists where each inner list contains response texts
                            for resp_list in data["resps"]:
                                for resp_text in resp_list:
                                    if resp_text and resp_text != "[invalid]":
                                        # Preprocess text according to specified conditions
                                        processed_text = preprocess_text_for_counting(resp_text)
                                        num_predictions += 1
                                        token_count = count_tokens(processed_text, tokenizer)
                                        total_tokens += token_count
                                        logger.debug(f"Counted {token_count} tokens from response in line {line_number} (after preprocessing)")
                        
                except json.JSONDecodeError as e:
                    logger.error(f"Error decoding JSON at line {line_number} in file {file_path}: {e}")
                    continue
                except Exception as e:
                    logger.error(f"Error processing line {line_number} in file {file_path}: {e}")
                    continue
    except Exception as e:
        logger.error(f"Error opening file {file_path}: {e}")
        return 0, 0
    
    return total_tokens, num_predictions

def process_file(file_path, tokenizer):
    """Process a file based on its extension."""
    if file_path.lower().endswith('.jsonl'):
        return process_jsonl_file(file_path, tokenizer)
    else:
        return process_json_file(file_path, tokenizer)

def main():
    parser = argparse.ArgumentParser(description="Count tokens in full_prediction fields across JSON/JSONL files")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing JSON/JSONL files")
    parser.add_argument("--output_file", type=str, required=True, help="Output file to write results")
    parser.add_argument("--model_name", type=str, default="gpt2", help="Model name for tokenizer (default: gpt2)")
    args = parser.parse_args()
    
    # Load the tokenizer
    try:
        logger.info(f"Loading tokenizer: {args.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    except Exception as e:
        logger.error(f"Error loading tokenizer: {e}")
        logger.info("Using gpt2 tokenizer as fallback")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    if not os.path.isdir(args.input_dir):
        logger.error(f"Input directory {args.input_dir} does not exist!")
        sys.exit(1)
    
    # Find both JSON and JSONL files
    json_files = glob.glob(os.path.join(args.input_dir, "**", "*.json"), recursive=True)
    jsonl_files = glob.glob(os.path.join(args.input_dir, "**", "*.jsonl"), recursive=True)
    
    all_files = json_files + jsonl_files
    
    if not all_files:
        logger.warning(f"No JSON/JSONL files found in {args.input_dir}")
        sys.exit(0)
    
    logger.info(f"Found {len(json_files)} JSON files and {len(jsonl_files)} JSONL files to process")
    
    results = []
    for file_path in all_files:
        logger.info(f"Processing {file_path}")
        token_count, prediction_count = process_file(file_path, tokenizer)
        
        if token_count > 0 or prediction_count > 0:
            relative_path = os.path.relpath(file_path, args.input_dir)
            results.append((relative_path, token_count, prediction_count))
            logger.info(f"Found {prediction_count} predictions with {token_count} total tokens")
        else:
            logger.info(f"No valid full_prediction entries found in {file_path}")
    
    results.sort(key=lambda x: x[1], reverse=True)
    
    # Write results to the output file
    with open(args.output_file, 'w') as f:
        f.write("File,Token Count,Prediction Count, Avg\n")
        for file_name, token_count, prediction_count in results:
            f.write(f"{file_name},{token_count},{prediction_count},{token_count/prediction_count if prediction_count > 0 else 0}\n")

    logger.info(f"Results written to {args.output_file}")
    
    # Print summary
    total_tokens = sum(result[1] for result in results)
    total_predictions = sum(result[2] for result in results)
    logger.info(f"Summary: Processed {len(results)} files with data")
    logger.info(f"Total predictions: {total_predictions}")
    logger.info(f"Total tokens: {total_tokens}")

if __name__ == "__main__":
    main()
