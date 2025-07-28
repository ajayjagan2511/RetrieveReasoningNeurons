#!/usr/bin/env python3
"""
Script to extract accuracy metrics from HellaSwag evaluation results.

This script recursively searches for folders matching the pattern 
"hellaswag-llama-3.1-8b-instruct-x-y" where x is neuron % and y is enhancement rate,
finds JSON result files within them, and extracts accuracy metrics.

Usage: python extract_hellaswag_results.py <input_dir>
"""

import os
import json
import re
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def find_results_json(folder_path: Path) -> Optional[Path]:
    """
    Recursively find a JSON file that looks like a results file.
    
    Args:
        folder_path: Path to search in
        
    Returns:
        Path to the results JSON file, or None if not found
    """
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.startswith('results_') and file.endswith('.json'):
                return Path(root) / file
    return None


def extract_metrics_from_json(json_path: Path) -> Optional[Tuple[float, float]]:
    """
    Extract acc,none and acc_norm,none metrics from a results JSON file.
    
    Args:
        json_path: Path to the JSON file
        
    Returns:
        Tuple of (acc_none, acc_norm_none) or None if extraction fails
    """
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        hellaswag_results = data.get('results', {}).get('hellaswag', {})
        acc_none = hellaswag_results.get('acc,none')
        acc_norm_none = hellaswag_results.get('acc_norm,none')
        
        if acc_none is not None and acc_norm_none is not None:
            return (acc_none, acc_norm_none)
        else:
            print(f"Warning: Could not find required metrics in {json_path}")
            return None
            
    except (json.JSONDecodeError, FileNotFoundError, KeyError) as e:
        print(f"Error reading {json_path}: {e}")
        return None


def parse_folder_name(folder_name: str) -> Optional[Tuple[float, float]]:
    """
    Parse folder name to extract x and y values.
    
    Args:
        folder_name: Name like "hellaswag-llama-3.1-8b-instruct-x-y"
        
    Returns:
        Tuple of (x, y) values or None if parsing fails
    """
    pattern = r'hellaswag-(llama-3\.1-8b-instruct|qwen3-4b)-([0-9.]+)-([0-9.]+)'
    match = re.match(pattern, folder_name)
    if match:
        try:
            x = float(match.group(2))
            y = float(match.group(3))
            return (x, y)
        except ValueError:
            return None
    return None


def find_all_results(input_dir: Path, verbose: bool = False) -> List[Tuple[float, float, float, float]]:
    """
    Find all results in the input directory.
    
    Args:
        input_dir: Root directory to search in
        verbose: Whether to print verbose output
        
    Returns:
        List of tuples (x, y, acc_none, acc_norm_none)
    """
    results = []
    
    # Walk through all subdirectories
    for root, dirs, files in os.walk(input_dir):
        for dir_name in dirs:
            print(f"Checking subdirectory: {dir_name}")
            # Check if directory matches our pattern
            xy_values = parse_folder_name(dir_name)
            if xy_values is not None:
                x, y = xy_values
                folder_path = Path(root) / dir_name
                # Find results JSON in this folder
                json_path = find_results_json(folder_path)
                if json_path:
                    metrics = extract_metrics_from_json(json_path)
                    if metrics:
                        acc_none, acc_norm_none = metrics
                        results.append((x, y, acc_none, acc_norm_none))
                        if verbose:
                            print(f"Found: x={x}, y={y}, acc={acc_none:.6f}, acc_norm={acc_norm_none:.6f}")
                    else:
                        if verbose:
                            print(f"Could not extract metrics from {json_path}")
                else:
                    if verbose:
                        print(f"No results JSON found in {folder_path}")
    
    return results


def format_for_excel(results: List[Tuple[float, float, float, float]]) -> None:
    """
    Format and print results for easy copying to Excel.
    
    Args:
        results: List of tuples (x, y, acc_none, acc_norm_none)
    """
    if not results:
        print("No results found!")
        return
    
    # Sort by x, then by y
    results.sort(key=lambda item: (item[0], item[1]))
    
    # Get unique x and y values
    x_values = sorted(set(item[0] for item in results))
    y_values = sorted(set(item[1] for item in results))
    
    # Create matrices for acc,none and acc_norm,none
    acc_matrix = {}
    acc_norm_matrix = {}
    
    for x, y, acc_none, acc_norm_none in results:
        acc_matrix[(x, y)] = acc_none
        acc_norm_matrix[(x, y)] = acc_norm_none
    
    print("\n" + "="*80)
    print("EXCEL-COPIABLE OUTPUT (PIVOT TABLE FORMAT)")
    print("="*80)
    print("Copy the following 4 rows to Excel:")
    print("-" * 60)
    
    # Row 1: X values (neuron %) - each x at the start of its block, empty cells for other y values
    x_row = []
    for x in x_values:
        y_count_for_x = sum(1 for y in y_values if (x, y) in acc_matrix)
        if y_count_for_x > 0:
            x_row.append(str(x))  # First cell gets the x value
            x_row.extend([""] * (y_count_for_x - 1))  # Remaining cells are empty
    print(",".join(x_row))
    
    # Row 2: Y values (enhancement rates) - all y values for each x
    y_row = []
    for x in x_values:
        for y in y_values:
            if (x, y) in acc_matrix:
                y_row.append(str(y))
    print(",".join(y_row))
    
    # Row 3: ACC,NONE values
    acc_row = []
    for x in x_values:
        for y in y_values:
            if (x, y) in acc_matrix:
                acc_row.append(f"{acc_matrix[(x, y)]:.9f}")
    print(",".join(acc_row))
    
    # Row 4: ACC_NORM,NONE values
    acc_norm_row = []
    for x in x_values:
        for y in y_values:
            if (x, y) in acc_norm_matrix:
                acc_norm_row.append(f"{acc_norm_matrix[(x, y)]:.9f}")
    print(",".join(acc_norm_row))
    
    print("\n" + "="*80)
    print(f"Total combinations found: {len(results)}")
    print(f"X values (neuron %): {x_values}")
    print(f"Y values (enhancement rate): {y_values}")
    print("\nRow descriptions:")
    print("Row 1: Neuron percentages (x values)")
    print("Row 2: Enhancement rates (y values)")
    print("Row 3: acc,none values")
    print("Row 4: acc_norm,none values")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Extract accuracy metrics from HellaSwag evaluation results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python extract_hellaswag_results.py /path/to/eval_results/outputs
  python extract_hellaswag_results.py ../eval_results/dev_results/IG/hellaswag_harness_nohup_qwen3-4b_1024_earlier_correct_200_full/outputs       
"""
    )
    
    parser.add_argument(
        'input_dir',
        type=str,
        help='Input directory containing hellaswag-llama-3.1-8b-instruct-x-y folders'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    
    if not input_dir.exists():
        print(f"Error: Directory {input_dir} does not exist!")
        sys.exit(1)
    
    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory!")
        sys.exit(1)
    
    print(f"Searching for HellaSwag results in: {input_dir}")
    print("Looking for folders matching pattern: hellaswag-llama-3.1-8b-instruct-x-y or hellaswag-qwen3-4b-x-y")
    print("-" * 80)
    
    results = find_all_results(input_dir, verbose=args.verbose)
    format_for_excel(results)


if __name__ == "__main__":
    main()
