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
    --title "Enhancement Rates vs Accuracy for Different Neuron Percentage" \
    --input_lists "[[1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]]" \
    --output_lists "[[0.1853846153846154, 0.19615384615384615, 0.1930769230769231, 0.2023076923076923, 0.18076923076923077, 0.18692307692307691, 0.18846153846153846, 0.18692307692307691], [0.19076923076923077, 0.20076923076923076, 0.18692307692307691, 0.19538461538461538, 0.1976923076923077, 0.20076923076923076, 0.19615384615384615, 0.18615384615384614], [0.18461538461538463, 0.19230769230769232, 0.1976923076923077, 0.2053846153846154, 0.19615384615384615, 0.19692307692307692, 0.19230769230769232, 0.18846153846153846], [0.18692307692307691, 0.2076923076923077, 0.19846153846153847, 0.20153846153846153, 0.1976923076923077, 0.18153846153846154, 0.18307692307692308, 0.17923076923076922], [0.19076923076923077, 0.2, 0.19846153846153847, 0.19230769230769232, 0.1976923076923077, 0.18615384615384614, 0.16923076923076924, 0.1753846153846154], [0.1853846153846154, 0.19230769230769232, 0.20076923076923076, 0.19615384615384615, 0.19384615384615383, 0.18307692307692308, 0.18307692307692308, 0.1823076923076923], [0.19692307692307692, 0.1930769230769231, 0.20153846153846153, 0.19230769230769232, 0.1930769230769231, 0.1753846153846154, 0.16846153846153847, 0.18153846153846154], [0.18615384615384614, 0.2053846153846154, 0.18769230769230769, 0.18846153846153846, 0.19, 0.17923076923076922, 0.16692307692307692, 0.18307692307692308], [0.19692307692307692, 0.1946153846153846, 0.1976923076923077, 0.1930769230769231, 0.18384615384615385, 0.18153846153846154, 0.18461538461538463, 0.1646153846153846], [0.18923076923076923, 0.19153846153846155, 0.19153846153846155, 0.19, 0.18, 0.1723076923076923, 0.16615384615384615, 0.16692307692307692]]" \
    --name "['2.0% Neurons', '4.0% Neurons', '6.0% Neurons', '8.0% Neurons', '10.0% Neurons', '12.0% Neurons', '14.0% Neurons', '16.0% Neurons', '18.0% Neurons', '20.0% Neurons']" \
    --color "['blue', 'green', 'orange', 'purple', 'brown', 'pink', 'lightgray', 'olive', 'cyan', 'magenta']" \
    --x_label "Enhancement Rate" \
    --y_label "Accuracy" \
    --baselines "[0.19230769230769232, 0.19615384615384615]" \
    --baseline_labels "['Pruned', 'Normal']" \
    --baseline_colors "['black', 'red']" \
    --plot_types "['all']" \
    --output_path plots/accuracy_graphs/Enhanced_Accuracy_Analysis.png

echo "Job finished at $(date)"

# List generated files
echo "Generated files:"
ls -la plots/accuracy_graphs/Enhanced_Accuracy_Analysis*.png 2>/dev/null || echo "No files found - check for errors above"
