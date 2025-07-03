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

# python plot_accuracy_graph_enhanced.py \
#     --title "Enhancement Rates vs Flexible-Accuracy / Neuron Percentage - AA Llama-2-7B-Chat" \
#     --input_lists "[[2.0, 3.0], [2.0, 3.0], [2.0, 3.0], [2.0, 2.25, 2.5, 3.0], [2.0, 2.5, 3.0], [2.0, 2.25, 2.5, 2.75, 3.0], [2.0, 2.25, 2.5], [2.0, 2.25, 2.5]]" \
#     --output_lists "[[0.8362395754359363, 0.8278999241849886], [0.8339651250947687, 0.8203184230477635], [0.8438210765731615, 0.8127369219105383], [0.8407884761182715, 0.8309325246398787, 0.8263836239575436, 0.8081880212282032], [0.8347232752084913, 0.8263836239575436, 0.8256254738438211], [0.8385140257771039, 0.8271417740712661, 0.824109173616376, 0.8225928733889311, 0.7975739196360879], [0.8377558756633814, 0.8271417740712661, 0.8119787717968158], [0.8294162244124337, 0.8286580742987112, 0.8157695223654283]]" \
#     --name "['1.25% Neurons', '1.5% Neurons', '1.75% Neurons', '2.0% Neurons', '2.25% Neurons', '2.5% Neurons', '2.75% Neurons', '3.0% Neurons']" \
#     --color "['blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive']" \
#     --x_label "Enhancement Rate" \
#     --y_label "Flexible-Accuracy" \
#     --baselines "[0.8218347232752085]" \
#     --baseline_labels "['Normal']" \
#     --baseline_colors "['black']" \
#     --plot_types "['all']" \
#     --output_path ../plots/accuracy_graphs/IG_qwen_1024/flexible/Enhanced_Accuracy_Analysis.png


# python plot_accuracy_graph_enhanced.py \
#     --title "Enhancement Rates vs Strict-Accuracy / Neuron Percentage - AA Llama-2-7B-Chat" \
#     --input_lists "[[2.0, 3.0], [2.0, 3.0], [2.0, 3.0], [2.0, 2.25, 2.5, 3.0], [2.0, 2.5, 3.0], [2.0, 2.25, 2.5, 2.75, 3.0], [2.0, 2.25, 2.5], [2.0, 2.25, 2.5]]" \
#     --output_lists "[[0.3912054586808188, 0.34420015163002277], [0.40181956027293403, 0.33434420015163], [0.4094010614101592, 0.3252463987869598], [0.4116755117513268, 0.4040940106141016, 0.3752843062926459, 0.3161485974222896], [0.3995451099317665, 0.36770280515542075, 0.3419257012888552], [0.4116755117513268, 0.39196360879454134, 0.379833206974981, 0.37907505686125853, 0.35405610310841545], [0.4040940106141016, 0.3949962092494314, 0.37149355572403336], [0.3949962092494314, 0.36770280515542075, 0.36770280515542075]]" \
#     --name "['1.25% Neurons', '1.5% Neurons', '1.75% Neurons', '2.0% Neurons', '2.25% Neurons', '2.5% Neurons', '2.75% Neurons', '3.0% Neurons']" \
#     --color "['blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive']" \
#     --x_label "Enhancement Rate" \
#     --y_label "Strict-Accuracy" \
#     --baselines "[0.3889310083396513]" \
#     --baseline_labels "['Normal']" \
#     --baseline_colors "['black']" \
#     --plot_types "['all']" \
#     --output_path ../plots/accuracy_graphs/IG_qwen_1024/strict/Enhanced_Accuracy_Analysis.png

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Custom-Accuracy / Neuron Percentage - AA Llama-2-7B-Chat" \
    --input_lists "[[2.0, 3.0], [2.0, 3.0], [2.0, 3.0], [2.0, 2.25, 2.5, 3.0], [2.0, 2.5, 3.0], [2.0, 2.25, 2.5, 2.75, 3.0], [2.0, 2.25, 2.5], [2.0, 2.25, 2.5]]" \
    --output_lists "[[0.8577, 0.8446], [0.8584, 0.8398], [0.8615, 0.8255], [0.8596, 0.8479, 0.8513, 0.8398], [0.8619, 0.8525, 0.8436], [0.8624, 0.849, 0.8502, 0.8471, 0.8248], [0.8633, 0.8538, 0.8453], [0.8557, 0.8539, 0.8426]]" \
    --name "['1.25% Neurons', '1.5% Neurons', '1.75% Neurons', '2.0% Neurons', '2.25% Neurons', '2.5% Neurons', '2.75% Neurons', '3.0% Neurons']" \
    --color "['blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive']" \
    --x_label "Enhancement Rate" \
    --y_label "Custom-Accuracy" \
    --baselines "[0.8581]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen_1024/custom/Enhanced_Accuracy_Analysis.png

echo "Job finished at $(date)"

# List generated files
echo "Generated files:"
ls -la plots/accuracy_graphs/Enhanced_Accuracy_Analysis*.png 2>/dev/null || echo "No files found - check for errors above"
