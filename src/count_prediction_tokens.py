#!/usr/bin/env python3
import argparse
import json
import os
import glob
import sys
import logging
from transformers import AutoTokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

def count_tokens(text, tokenizer):
    if not text:
        return 0
    tokens = tokenizer.encode(text)
    return len(tokens)

def process_file(file_path, tokenizer):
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

def main():
    parser = argparse.ArgumentParser(description="Count tokens in full_prediction fields across JSON files")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing JSON files")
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
    
    json_files = glob.glob(os.path.join(args.input_dir, "**", "*.json"), recursive=True)
    
    if not json_files:
        logger.warning(f"No JSON files found in {args.input_dir}")
        sys.exit(0)
    
    logger.info(f"Found {len(json_files)} JSON files to process")
    
    results = []
    for file_path in json_files:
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
