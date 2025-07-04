import json
import argparse
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # for 3D plotting

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True, help="Path to activations_for_pca.json")
    parser.add_argument("--output_path", type=str, default=None, help="Optional path to save the plot as an image")
    parser.add_argument("--n_components", type=int, default=2, help="Number of PCA components to visualize")
    args = parser.parse_args()
    # Load activations
    with open(args.input_path, 'r') as f:
        activations = json.load(f)
    with_context = np.array(activations["with_context"])
    without_context = np.array(activations["without_context"])

    # Combine for joint PCA fit
    all_activations = np.concatenate([with_context, without_context], axis=0)
    labels = (["with_context"] * len(with_context)) + (["without_context"] * len(without_context))

    # Fit PCA
    pca = PCA(n_components=args.n_components)
    pcs = pca.fit_transform(all_activations)

    # Prepare DataFrame for seaborn or 3D plot
    import pandas as pd
    if args.n_components == 3:
        df = pd.DataFrame({
            "PC1": pcs[:, 0],
            "PC2": pcs[:, 1],
            "PC3": pcs[:, 2],
            "Group": labels
        })
    else:
        df = pd.DataFrame({
            "PC1": pcs[:, 0],
            "PC2": pcs[:, 1],
            "Group": labels
        })

    # Plot
    if args.n_components == 3:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        for group in df['Group'].unique():
            idx = df['Group'] == group
            ax.scatter(df.loc[idx, "PC1"], df.loc[idx, "PC2"], df.loc[idx, "PC3"], label=group, s=60, alpha=0.8)
        ax.set_title("PCA of Neuron Activations (3D)")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
        ax.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]*100:.1f}% var)")
        ax.legend(title="Group")
        plt.tight_layout()
    else:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x="PC1", y="PC2", hue="Group", palette="Set2", s=60, alpha=0.8)
        plt.title("PCA of Neuron Activations")
        plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
        plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
        plt.legend(title="Group")
        plt.tight_layout()
    if args.output_path:
        import os
        output_dir = os.path.dirname(args.output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        plt.savefig(args.output_path, dpi=150)
        print(f"Plot saved to {args.output_path}")
    else:
        plt.show()

if __name__ == "__main__":
    main()

# python 3_pca_visualization.py --input_path ../../results/attribution/AA/gsm8k/gsm8k-qwen-2.5-14b-instruct-context.activations_for_pca.json --output_path ../../plots/PCA/pca_plot_3D.png --n_components 3