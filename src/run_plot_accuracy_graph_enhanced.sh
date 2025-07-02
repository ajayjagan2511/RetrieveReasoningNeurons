#!/bin/bash
#SBATCH --job-name=plot_accuracy_graph_enhanced
#SBATCH --output="plots/accuracy_graphs/o_plot_accuracy_graph_%j.out"
#SBATCH --error="plots/accuracy_graphs/err_plot_accuracy_graph_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1  
#SBATCH --mem=2G           
#SBATCH --time=0:10:00 

module purge
module load WebProxy
module load CUDA/12.4.0
module load GCC/11.3.0
export http_proxy=http://10.73.132.63:8080
export https_proxy=http://10.73.132.63:8080

PROJECT_DIR="/scratch/user/ajayjagan2511/retrieve_COT_neurons"
cd $PROJECT_DIR
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

echo "PYTHONPATH: $PYTHONPATH"

COMPUTE_NODE=$(hostname -s)

source ~/.bashrc
conda activate IRCAN

echo "Job started at $(date)"
echo "Running on ${COMPUTE_NODE}.grace2.hprc.tamu.edu"

# Install required packages if not available
pip install seaborn pandas --quiet

# Use first argument to specify plot types, or default to 'all'
PLOT_TYPES=${1:-"['all']"}

echo "Generating plots with types: $PLOT_TYPES"

python src/plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Accuracy / Neuron Percentage - AA Llama-2-7B-Chat" \
    --input_lists "[[1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]]" \
    --output_lists "[[0.18846153846153846, 0.19846153846153847, 0.19846153846153847, 0.18846153846153846, 0.2023076923076923, 0.1946153846153846, 0.19846153846153847, 0.1753846153846154], [0.1946153846153846, 0.19692307692307692, 0.19615384615384615, 0.18769230769230769, 0.16307692307692306, 0.16, 0.14692307692307693, 0.12384615384615384], [0.19153846153846155, 0.17846153846153845, 0.1776923076923077, 0.16307692307692306, 0.15615384615384614, 0.12538461538461537, 0.10769230769230769, 0.09], [0.1946153846153846, 0.1753846153846154, 0.16692307692307692, 0.1346153846153846, 0.09307692307692307, 0.07692307692307693, 0.04153846153846154, 0.023846153846153847], [0.20384615384615384, 0.18076923076923077, 0.16615384615384615, 0.13307692307692306, 0.09769230769230769, 0.04692307692307692, 0.03461538461538462, 0.02076923076923077], [0.1853846153846154, 0.17153846153846153, 0.14384615384615385, 0.11, 0.07384615384615385, 0.03538461538461538, 0.03, 0.021538461538461538], [0.18846153846153846, 0.17153846153846153, 0.13923076923076924, 0.10615384615384615, 0.06615384615384616, 0.045384615384615384, 0.019230769230769232, 0.015384615384615385], [0.1853846153846154, 0.1646153846153846, 0.1346153846153846, 0.10307692307692308, 0.057692307692307696, 0.04153846153846154, 0.014615384615384615, 0.013076923076923076], [0.19076923076923077, 0.17, 0.13692307692307693, 0.1076923076923077, 0.06153846153846154, 0.03923076923076923, 0.01769230769230769, 0.013076923076923076]]" \
    --name "['0.02% Neurons', '0.05% Neurons', '0.1% Neurons', '0.2% Neurons', '0.4% Neurons', '0.6% Neurons', '0.8% Neurons', '1.0% Neurons', '1.2% Neurons']" \
    --color "['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'magenta', 'olive']" \
    --x_label "Enhancement Rate" \
    --y_label "Accuracy" \
    --baselines "[0.1676923076923077, 0.19615384615384615]" \
    --baseline_labels "['Pruned', 'Normal']" \
    --baseline_colors "['black', 'gray']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/AA_llama2/Enhanced_Accuracy_Analysis.png

echo "Job finished at $(date)"

# List generated files
echo "Generated files:"
ls -la plots/accuracy_graphs/Enhanced_Accuracy_Analysis*.png 2>/dev/null || echo "No files found - check for errors above"
