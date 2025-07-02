import argparse
import ast
import json
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def parse_list(s):
    """Parse a string representation of a list into an actual list."""
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError) as e:
        raise argparse.ArgumentTypeError(f"Invalid list format: {s}. Error: {e}")


def get_neuron_counter(data):
    # Flatten all neurons across all samples
    all_neurons = []
    for sample in data:
        for neuron in sample:
            # neuron: [layer, neuron_no, attribution_value]
            all_neurons.append((neuron[0], neuron[1]))
    return Counter(all_neurons)

def get_top_neurons(counter, percentage):
    total = len(counter)
    top_n = int(np.ceil(total * (percentage / 100.0)))
    return [neuron for neuron, _ in counter.most_common(top_n)]

def plot_layer_distribution(top_neurons, percentage, save_path=None):
    # Count neurons per layer
    layer_counts = defaultdict(int)
    for layer, _ in top_neurons:
        layer_counts[layer] += 1
    layers = sorted(layer_counts.keys())
    counts = [layer_counts[layer] for layer in layers]
    plt.figure(figsize=(10, 6))
    sns.set(style="whitegrid", palette="muted", font_scale=1.2)
    ax = sns.barplot(x=layers, y=counts, palette="viridis")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Number of Neurons")
    ax.set_title(f"Layer Distribution of Top {percentage}% Most Recurring Neurons")
    for i, v in enumerate(counts):
        ax.text(i, v + max(counts)*0.01, str(v), ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Neuron Attribution Layer Distribution Plotter")
    parser.add_argument("--input_path", type=str, help="Path to the input JSON file")
    parser.add_argument("--neuron_percentages", type=parse_list, help="List of neuron percentages (e.g., 1 5 10)")
    parser.add_argument("--output_dir", type=str, help="Path to the output directory")
    args = parser.parse_args()
    with open(args.input_path, "r") as f:
        data = json.load(f)
    neuron_counter = get_neuron_counter(data)
    for per in args.neuron_percentages:
        top_neurons = get_top_neurons(neuron_counter, per)
        plot_layer_distribution(top_neurons, per, save_path=f"{args.output_dir}/layer_dist_top_{int(per)}.png")
        print(f"Saved plot for top {per}% neurons as {args.output_dir}/layer_dist_top_{int(per)}.png")

if __name__ == "__main__":
    main()

# python plot_layer_distribution.py --input_path ../results/cn/IG/gsm8k/gsm8k-qwen-2.5-14b-instruct-cn_bag-context.json --neuron_percentages "[1,2,2.25,2.5,10,100]" --output_dir ../plots/layer_distribution/IG_qwen