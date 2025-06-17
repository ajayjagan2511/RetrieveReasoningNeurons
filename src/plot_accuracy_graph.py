import matplotlib.pyplot as plt
import numpy as np
import argparse
import ast
import os

def parse_list(s):
    """Parse a string representation of a list into an actual list."""
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError) as e:
        raise argparse.ArgumentTypeError(f"Invalid list format: {s}. Error: {e}")

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--title",
                        type=str,
                        help="Title of the plot.")
    parser.add_argument("--input_lists",
                        type=parse_list,
                        help="List of input data for the plot.")
    parser.add_argument("--output_lists",
                        type=parse_list,
                        help="List of output data for the plot.")
    parser.add_argument("--name",
                        type=parse_list,
                        help="Names of the plots.")
    parser.add_argument("--color",
                        type=parse_list,
                        help="Colors for the plots.")
    parser.add_argument("--x_label",
                        type=str,
                        help="Label for the x-axis.")
    parser.add_argument("--y_label",
                        type=str,
                        help="Label for the y-axis.")
    parser.add_argument("--output_path",
                        type=str,
                        help="Path to save the plot image.")
    args = parser.parse_args()

    # For single lists, wrap in another list for proper zipping
    if not isinstance(args.input_lists[0], list):
        args.input_lists = [args.input_lists]
    if not isinstance(args.output_lists[0], list):
        args.output_lists = [args.output_lists]

    # Ensure name and color are lists
    if not isinstance(args.name, list):
        args.name = [args.name]
    if not isinstance(args.color, list):
        args.color = [args.color]

    # Set figure size for better visualization
    plt.figure(figsize=(10, 6))

    for (in_data, out_data, name, color) in zip(args.input_lists, args.output_lists, args.name, args.color):
        # Plot line with markers
        line, = plt.plot(in_data, out_data, label=name, color=color, marker='o', markersize=6)
        
        # Add value labels above each point
        for x, y in zip(in_data, out_data):
            plt.annotate(f'{y:.3f}', 
                        (x, y),
                        textcoords="offset points", 
                        xytext=(0, 10),
                        ha='center',
                        fontsize=9)

    # Add labels and title
    plt.xlabel(args.x_label)
    plt.ylabel(args.y_label)
    plt.title(args.title)

    # Add a legend
    plt.legend()

    # Add a grid
    plt.grid(True)

    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save the plot to a file
    plt.savefig(args.output_path)


if __name__ == "__main__":
    main()