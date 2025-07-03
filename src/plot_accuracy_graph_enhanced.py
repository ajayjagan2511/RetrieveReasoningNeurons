import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import argparse
import ast
import os
import matplotlib.patches as mpatches

# Try to import pandas, gracefully handle if not available
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Warning: pandas not available. Box plots and violin plots will use alternative implementation.")

# Set seaborn style for better aesthetics
sns.set_style("whitegrid")
sns.set_palette("husl")

def parse_list(s):
    """Parse a string representation of a list into an actual list."""
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError) as e:
        raise argparse.ArgumentTypeError(f"Invalid list format: {s}. Error: {e}")

def create_summary_heatmap(input_lists, output_lists, names, output_path):
    """Create a heatmap summary of the accuracy data for better visualization."""
    
    # Handle different x-values and list lengths by creating a unified grid
    # Collect all unique x-values from all series
    all_x_values = set()
    for in_data in input_lists:
        all_x_values.update(in_data)
    
    # Sort x-values for consistent ordering
    enhancement_rates = sorted(list(all_x_values))
    
    # Create data matrix with NaN for missing values
    heatmap_data = []
    
    for i, (in_data, out_data, name) in enumerate(zip(input_lists, output_lists, names)):
        # Create a row for this series
        row = []
        for x_val in enhancement_rates:
            if x_val in in_data:
                # Find the corresponding y-value
                idx = in_data.index(x_val)
                row.append(out_data[idx])
            else:
                # Use NaN for missing data points
                row.append(np.nan)
        heatmap_data.append(row)
    
    heatmap_data = np.array(heatmap_data)
    
    # Create heatmap with seaborn for better aesthetics
    plt.figure(figsize=(14, 10))
    
    # Create mask for NaN values
    mask = np.isnan(heatmap_data)
    
    # Use seaborn heatmap for better visualization
    ax = sns.heatmap(heatmap_data, 
                     annot=True, 
                     fmt='.3f', 
                     cmap='RdYlBu_r',
                     mask=mask,  # Mask NaN values
                     xticklabels=[f'{x:.1f}' for x in enhancement_rates],
                     yticklabels=names,
                     cbar_kws={'label': 'Accuracy'},
                     linewidths=0.5,
                     linecolor='white',
                     square=False,
                     annot_kws={'size': 9, 'weight': 'bold'})
    
    # Enhance the plot
    plt.title('Accuracy Heatmap: Enhancement Rates vs Neuron Percentages\n(Missing data points shown as blank)', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Enhancement Rate', fontsize=14, fontweight='bold')
    plt.ylabel('Neuron Percentage', fontsize=14, fontweight='bold')
    
    # Rotate y-axis labels for better readability
    plt.yticks(rotation=0)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    
    # Save heatmap
    heatmap_path = output_path.replace('.png', '_heatmap.png')
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Summary heatmap saved to: {heatmap_path}")
    
    return heatmap_path

def create_box_plot_summary(input_lists, output_lists, names, output_path):
    """Create box plot summaries showing accuracy distribution for both neuron percentages and enhancement rates."""
    
    if not PANDAS_AVAILABLE:
        print("Warning: Pandas not available. Skipping box plot generation.")
        return None
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))
    
    # === SUBPLOT 1: Neuron Percentage vs Accuracy ===
    # Prepare data for box plot by neuron percentage - handle different list sizes
    data_for_neuron = []
    for i, (in_data, out_data, name) in enumerate(zip(input_lists, output_lists, names)):
        for value in out_data:
            data_for_neuron.append({'Neuron_Percentage': name, 'Accuracy': value})
    
    df_neuron = pd.DataFrame(data_for_neuron)
    
    # Create the box plot for neuron percentages
    sns.boxplot(data=df_neuron, x='Neuron_Percentage', y='Accuracy', 
                palette='husl', showmeans=True, 
                meanprops={'marker': 'D', 'markerfacecolor': 'red', 'markeredgecolor': 'red'},
                ax=ax1)
    
    # Add strip plot for individual points
    sns.stripplot(data=df_neuron, x='Neuron_Percentage', y='Accuracy', 
                  size=4, alpha=0.7, jitter=True, color='black', ax=ax1)
    
    # Enhance the first subplot
    ax1.set_title('Accuracy Distribution by Neuron Percentage', 
                  fontsize=16, fontweight='bold', pad=20)
    ax1.set_xlabel('Neuron Percentage', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Accuracy Distribution', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # === SUBPLOT 2: Enhancement Rate vs Accuracy ===
    # Prepare data for box plot by enhancement rate - handle different x-values and list sizes
    data_for_enhancement = []
    for i, (in_data, out_data, name) in enumerate(zip(input_lists, output_lists, names)):
        # Handle cases where lists have different lengths
        min_len = min(len(in_data), len(out_data))
        for j in range(min_len):
            enh_rate = in_data[j]
            accuracy = out_data[j]
            data_for_enhancement.append({'Enhancement_Rate': f'{enh_rate:.1f}', 'Accuracy': accuracy})
    
    df_enhancement = pd.DataFrame(data_for_enhancement)
    
    # Create the box plot for enhancement rates
    sns.boxplot(data=df_enhancement, x='Enhancement_Rate', y='Accuracy', 
                palette='viridis', showmeans=True, 
                meanprops={'marker': 'D', 'markerfacecolor': 'red', 'markeredgecolor': 'red'},
                ax=ax2)
    
    # Add strip plot for individual points
    sns.stripplot(data=df_enhancement, x='Enhancement_Rate', y='Accuracy', 
                  size=4, alpha=0.7, jitter=True, color='black', ax=ax2)
    
    # Enhance the second subplot
    ax2.set_title('Accuracy Distribution by Enhancement Rate', 
                  fontsize=16, fontweight='bold', pad=20)
    ax2.set_xlabel('Enhancement Rate', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Accuracy Distribution', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save box plot
    boxplot_path = output_path.replace('.png', '_boxplot.png')
    plt.savefig(boxplot_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Box plot summary saved to: {boxplot_path}")
    
    return boxplot_path

def create_violin_plot_summary(input_lists, output_lists, names, output_path):
    """Create violin plot summaries showing accuracy distribution density for both neuron percentages and enhancement rates."""
    
    if not PANDAS_AVAILABLE:
        print("Warning: Pandas not available. Skipping violin plot generation.")
        return None
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))
    
    # === SUBPLOT 1: Neuron Percentage vs Accuracy ===
    # Prepare data for violin plot by neuron percentage - handle different list sizes
    data_for_neuron = []
    for i, (name, in_data, out_data) in enumerate(zip(names, input_lists, output_lists)):
        for value in out_data:
            data_for_neuron.append({'Neuron_Percentage': name, 'Accuracy': value})
    
    df_neuron = pd.DataFrame(data_for_neuron)
    
    # Create violin plot for neuron percentages
    sns.violinplot(data=df_neuron, x='Neuron_Percentage', y='Accuracy', 
                   palette='husl', inner='quartile', ax=ax1)
    
    # Add individual points
    sns.stripplot(data=df_neuron, x='Neuron_Percentage', y='Accuracy', 
                  size=3, alpha=0.6, color='black', ax=ax1)
    
    # Enhance the first subplot
    ax1.set_title('Accuracy Distribution Density by Neuron Percentage', 
                  fontsize=16, fontweight='bold', pad=20)
    ax1.set_xlabel('Neuron Percentage', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Accuracy Distribution', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # === SUBPLOT 2: Enhancement Rate vs Accuracy ===
    # Prepare data for violin plot by enhancement rate - handle different x-values and list sizes
    data_for_enhancement = []
    for i, (name, in_data, out_data) in enumerate(zip(names, input_lists, output_lists)):
        # Handle cases where lists have different lengths
        min_len = min(len(in_data), len(out_data))
        for j in range(min_len):
            enh_rate = in_data[j]
            accuracy = out_data[j]
            data_for_enhancement.append({'Enhancement_Rate': f'{enh_rate:.1f}', 'Accuracy': accuracy})
    
    df_enhancement = pd.DataFrame(data_for_enhancement)
    
    # Create violin plot for enhancement rates
    sns.violinplot(data=df_enhancement, x='Enhancement_Rate', y='Accuracy', 
                   palette='viridis', inner='quartile', ax=ax2)
    
    # Add individual points
    sns.stripplot(data=df_enhancement, x='Enhancement_Rate', y='Accuracy', 
                  size=3, alpha=0.6, color='black', ax=ax2)
    
    # Enhance the second subplot
    ax2.set_title('Accuracy Distribution Density by Enhancement Rate', 
                  fontsize=16, fontweight='bold', pad=20)
    ax2.set_xlabel('Enhancement Rate', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Accuracy Distribution', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save violin plot
    violin_path = output_path.replace('.png', '_violinplot.png')
    plt.savefig(violin_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Violin plot summary saved to: {violin_path}")
    
    return violin_path

def generate_line_plot(args):
    """Generate the main line plot with enhancements."""
    
    # Set up the plot style
    plt.style.use('default')  # Start with default
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(18, 12), dpi=100)
    
    # Set color palette for better distinction
    colors = sns.color_palette("husl", len(args.input_lists))
    
    # Track data for creating a summary subplot
    all_accuracies = []
    neuron_percentages = []
    
    for i, (in_data, out_data, name, color) in enumerate(zip(args.input_lists, args.output_lists, args.name, args.color)):
        # Ensure input and output data have same length
        min_len = min(len(in_data), len(out_data))
        in_data_trimmed = in_data[:min_len]
        out_data_trimmed = out_data[:min_len]
        
        # Use different line styles and markers for better distinction
        linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':', '-', '--']
        markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h', 'x', '+']
        
        # Plot line with markers
        line = ax.plot(in_data_trimmed, out_data_trimmed, 
                      label=name, 
                      color=colors[i], 
                      marker=markers[i % len(markers)], 
                      markersize=10,
                      linewidth=3,
                      linestyle=linestyles[i % len(linestyles)],
                      alpha=0.8,
                      markerfacecolor='white',
                      markeredgewidth=2,
                      markeredgecolor=colors[i])
        
        # Store data for summary
        all_accuracies.extend(out_data_trimmed)
        neuron_percentages.extend([name] * len(out_data_trimmed))
        
        # Add value labels only for key points (every other point to reduce clutter)
        for j, (x, y) in enumerate(zip(in_data_trimmed, out_data_trimmed)):
            if j % 2 == 0 or len(in_data_trimmed) <= 4:  # Show all labels if few points
                ax.annotate(f'{y:.3f}', 
                           (x, y),
                           textcoords="offset points", 
                           xytext=(0, 15),
                           ha='center',
                           fontsize=9,
                           bbox=dict(boxstyle="round,pad=0.3", 
                                   facecolor=colors[i], 
                                   alpha=0.4,
                                   edgecolor='white'),
                           color='black',
                           fontweight='bold')

    # Enhance labels and title
    ax.set_xlabel(args.x_label, fontsize=16, fontweight='bold', color='#2c3e50')
    ax.set_ylabel(args.y_label, fontsize=16, fontweight='bold', color='#2c3e50')
    ax.set_title(args.title, fontsize=18, fontweight='bold', color='#2c3e50', pad=25)
    
    # Improve grid
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)
    
    # Set background color
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('white')

    # Add baseline lines if provided
    if args.baselines is not None:
        # Get current axis limits to draw full-width baselines
        xlims = ax.get_xlim()
        
        # Ensure baseline_labels and baseline_colors are lists or provide defaults
        baseline_labels = args.baseline_labels if args.baseline_labels is not None else [f"Baseline {i+1}" for i in range(len(args.baselines))]
        baseline_colors = args.baseline_colors if args.baseline_colors is not None else ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
        
        # Ensure we have enough labels and colors
        if len(baseline_labels) < len(args.baselines):
            baseline_labels.extend([f"Baseline {i+1}" for i in range(len(baseline_labels), len(args.baselines))])
        if len(baseline_colors) < len(args.baselines):
            baseline_colors.extend(baseline_colors * ((len(args.baselines) // len(baseline_colors)) + 1))
        
        # Draw baseline lines with enhanced styling
        for i, (baseline_y, label, color) in enumerate(zip(args.baselines, baseline_labels, baseline_colors)):
            linestyle = '--' if i == 0 else '-.'
            ax.axhline(y=baseline_y, color=color, linestyle=linestyle, linewidth=4, 
                      alpha=0.8, label=label, zorder=10)
            
            # Add baseline value annotation
            ax.text(xlims[1] * 0.98, baseline_y + 0.002, f'{baseline_y:.3f}', 
                   ha='right', va='bottom', fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8, edgecolor='white'),
                   color='white')

    # Create a sophisticated legend
    legend1 = ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
                       frameon=True, fancybox=True, shadow=True,
                       fontsize=12, title='Legend', title_fontsize=14)
    legend1.get_frame().set_facecolor('#f8f9fa')
    legend1.get_frame().set_edgecolor('#bdc3c7')
    legend1.get_frame().set_linewidth(1.5)
    legend1.get_title().set_fontweight('bold')
    legend1.get_title().set_color('#2c3e50')
    
    # Add tight layout
    plt.tight_layout()
    
    # Create summary statistics box
    if len(args.input_lists) > 1:
        # Calculate some statistics
        avg_accuracy = np.mean(all_accuracies)
        std_accuracy = np.std(all_accuracies)
        max_accuracy = np.max(all_accuracies)
        min_accuracy = np.min(all_accuracies)
        
        # Add statistics text box
        stats_text = f'Statistics:\nMean: {avg_accuracy:.4f}\nStd: {std_accuracy:.4f}\nMax: {max_accuracy:.4f}\nMin: {min_accuracy:.4f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11,
               verticalalignment='top', bbox=dict(boxstyle="round,pad=0.4", 
               facecolor='#ecf0f1', alpha=0.9, edgecolor='#bdc3c7'),
               fontfamily='monospace')
    
    # Enhance axis appearance
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#bdc3c7')
    ax.spines['bottom'].set_color('#bdc3c7')
    ax.tick_params(colors='#2c3e50', which='both', labelsize=12)
    
    # Set y-axis limits with some padding for better visualization
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    ax.set_ylim(y_min - y_range * 0.05, y_max + y_range * 0.1)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save the plot with high quality
    plt.savefig(args.output_path, dpi=300, bbox_inches='tight', 
               facecolor='white', edgecolor='none', format='png')
    
    print(f"✓ Enhanced line plot saved to: {args.output_path}")
    
    return args.output_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--title", type=str, help="Title of the plot.")
    parser.add_argument("--input_lists", type=parse_list, help="List of input data for the plot.")
    parser.add_argument("--output_lists", type=parse_list, help="List of output data for the plot.")
    parser.add_argument("--name", type=parse_list, help="Names of the plots.")
    parser.add_argument("--color", type=parse_list, help="Colors for the plots.")
    parser.add_argument("--x_label", type=str, help="Label for the x-axis.")
    parser.add_argument("--y_label", type=str, help="Label for the y-axis.")
    parser.add_argument("--output_path", type=str, help="Path to save the plot image.")
    parser.add_argument("--baselines", type=parse_list, default=None,
                        help="List of y-axis values for horizontal baseline lines (optional).")
    parser.add_argument("--baseline_labels", type=parse_list, default=None,
                        help="List of labels for baseline lines (optional).")
    parser.add_argument("--baseline_colors", type=parse_list, default=None,
                        help="List of colors for baseline lines (optional).")
    parser.add_argument("--plot_types", type=parse_list, default=['line'],
                        help="Types of plots to generate: 'line', 'heatmap', 'boxplot', 'violin', 'all'. Default is ['line'].")
    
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

    # Determine which plots to generate
    if 'all' in args.plot_types:
        plot_types = ['line', 'heatmap', 'boxplot', 'violin']
    else:
        plot_types = args.plot_types
    
    # Generate plots based on requested types
    generated_files = []
    
    # 1. Generate Line Plot (if requested)
    if 'line' in plot_types:
        line_plot_path = generate_line_plot(args)
        generated_files.append(line_plot_path)
        plt.close('all')  # Close to free memory
    
    # 2. Generate Heatmap (if requested and we have multiple series)
    if 'heatmap' in plot_types and len(args.input_lists) > 1:
        try:
            heatmap_path = create_summary_heatmap(args.input_lists, args.output_lists, args.name, args.output_path)
            generated_files.append(heatmap_path)
        except Exception as e:
            print(f"Warning: Could not generate heatmap due to incompatible data structures: {e}")
        finally:
            plt.close('all')  # Close to free memory
    
    # 3. Generate Box Plot (if requested and we have multiple series)
    if 'boxplot' in plot_types and len(args.input_lists) > 1:
        try:
            boxplot_path = create_box_plot_summary(args.input_lists, args.output_lists, args.name, args.output_path)
            if boxplot_path:
                generated_files.append(boxplot_path)
        except Exception as e:
            print(f"Warning: Could not generate box plot: {e}")
        finally:
            plt.close('all')  # Close to free memory
    
    # 4. Generate Violin Plot (if requested and we have multiple series)
    if 'violin' in plot_types and len(args.input_lists) > 1:
        try:
            violin_path = create_violin_plot_summary(args.input_lists, args.output_lists, args.name, args.output_path)
            if violin_path:
                generated_files.append(violin_path)
        except Exception as e:
            print(f"Warning: Could not generate violin plot: {e}")
        finally:
            plt.close('all')  # Close to free memory
    
    # Print summary
    print(f"\n✓ Generated {len(generated_files)} plot(s):")
    for file_path in generated_files:
        print(f"  📊 {file_path}")
    
    # Close all figures to free memory
    plt.close('all')

if __name__ == "__main__":
    main()
