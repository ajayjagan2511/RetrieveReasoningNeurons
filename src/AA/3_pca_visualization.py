import json
import argparse
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

def main(i):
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

    # Prepare DataFrame for seaborn
    import pandas as pd
    df = pd.DataFrame({
        "PC1": pcs[:, 0],
        "PC2": pcs[:, 1],
        "Group": labels
    })

    # Plot
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="PC1", y="PC2", hue="Group", palette="Set2", s=60, alpha=0.8)
    plt.title("PCA of Neuron Activations")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    plt.legend(title="Group")
    plt.tight_layout()
    if args.output_path:
        plt.savefig(args.output_path, dpi=150)
        print(f"Plot saved to {args.output_path}")
    else:
        plt.show()

if __name__ == "__main__":
    main()