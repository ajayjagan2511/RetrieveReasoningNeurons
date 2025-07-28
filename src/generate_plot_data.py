#!/usr/bin/env python3
"""
Script to analyze accuracy_values.txt and generate input/output lists for plotting
Enhancement Rate (x-axis) vs Accuracy (y-axis) with different lines for each percentage of neurons.
"""

from collections import defaultdict

def parse_accuracy_data(file_path):
    """Parse the accuracy values file and return structured data."""
    data = []
    
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                # Parse the line format: "Percentage of Neurons: X, Enhancement Rate: Y, Accuracy: Z"
                parts = line.split(', ')
                
                # Extract values
                neurons_part = parts[0].split(': ')[1]
                enhancement_part = parts[1].split(': ')[1]
                flexible_extract_part = parts[2].split(': ')[1]
                strict_match_part = parts[3].split(': ')[1]
                custom_accuracy_part = parts[4].split(': ')[1]

                neurons = float(neurons_part)
                enhancement = float(enhancement_part)
                flexible_extract = float(flexible_extract_part)
                strict_match = float(strict_match_part)
                custom_accuracy = float(custom_accuracy_part)

                data.append({
                    'neurons': neurons,
                    'enhancement_rate': enhancement,
                    'flexible_extract': flexible_extract,
                    'strict_match': strict_match,
                    'custom_accuracy': custom_accuracy
                })
    
    return data

def generate_plot_data(data, accuracy_key):
    """Generate the data needed for plotting for a given accuracy key."""
    neuron_groups = defaultdict(list)
    for entry in data:
        neuron_groups[entry['neurons']].append(entry)
    neuron_percentages = sorted(neuron_groups.keys())
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan',
              'magenta', 'yellow', 'black', 'lime', 'indigo', 'teal', 'navy', 'maroon', 'darkgreen', 'gold']
    input_lists = []
    output_lists = []
    names = []
    plot_colors = []
    for i, neurons in enumerate(neuron_percentages):
        group_data = neuron_groups[neurons]
        group_data.sort(key=lambda x: x['enhancement_rate'])
        enhancement_rates = [entry['enhancement_rate'] for entry in group_data]
        accuracies = [entry[accuracy_key] for entry in group_data]
        input_lists.append(enhancement_rates)
        output_lists.append(accuracies)
        names.append(f"{neurons}% Neurons")
        plot_colors.append(colors[i % len(colors)])
    return input_lists, output_lists, names, plot_colors

def main():
    # File path
    accuracy_file = "../plots/accuracy_graphs/IG_qwen3-4b_1024_gsm8k_earlier_incorrect_200_full_smaller/accuracy_values.txt"

    # Parse data
    print("Parsing accuracy data...")
    data = parse_accuracy_data(accuracy_file)
    
    print(f"Total data points: {len(data)}")
    
    accuracy_types = [
        ("flexible_extract", "Flexible Extract"),
        ("strict_match", "Strict Match"),
        ("custom_accuracy", "Custom Accuracy")
    ]
    
    for accuracy_key, label in accuracy_types:
        # Generate plot data
        print(f"\nGenerating plot data for {label}...")
        input_lists, output_lists, names, colors = generate_plot_data(data, accuracy_key)
        
        print("\n" + "="*80)
        print(f"INPUT LISTS (Enhancement Rates for each neuron percentage) [{label}]:")
        print("="*80)
        for i, name in enumerate(names):
            print(f"{name}: {input_lists[i]}")
        
        print("\n" + "="*80)
        print(f"OUTPUT LISTS (Accuracies for each neuron percentage) [{label}]:")
        print("="*80)
        for i, name in enumerate(names):
            print(f"{name}: {output_lists[i]}")
        
        print("\n" + "="*80)
        print(f"SHELL SCRIPT FORMAT [{label}]:")
        print("="*80)
        
        # Format for shell script (properly escaped)
        input_str = str(input_lists)
        output_str = str(output_lists)
        names_str = str(names)
        colors_str = str(colors)
        
        print(f'--input_lists "{input_str}" \\')
        print(f'--output_lists "{output_str}" \\')
        print(f'--name "{names_str}" \\')
        print(f'--color "{colors_str}" \\')
        
        print("\n" + "="*80)
        print(f"SUMMARY STATISTICS [{label}]:")
        print("="*80)
        print(f"Number of different neuron percentages: {len(input_lists)}")
        for i, name in enumerate(names):
            enhancement_rates = input_lists[i]
            accuracies = output_lists[i]
            print(f"  {name}: {len(enhancement_rates)} data points")
            print(f"    Enhancement rates: {min(enhancement_rates)} - {max(enhancement_rates)}")
            print(f"    Accuracy range: {min(accuracies):.4f} - {max(accuracies):.4f}")
            print()

if __name__ == "__main__":
    main()
