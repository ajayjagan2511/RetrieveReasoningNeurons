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
    --title "Enhancement Rates vs Accuracy / Neuron Percentage - IG Qwen 2.5 14B Instruct" \
    --input_lists "[[1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]]" \
    --output_lists "[[0.7815384615384615, 0.7915384615384615, 0.7953846153846154, 0.7661538461538462, 0.6784615384615384, 0.46615384615384614, 0.3346153846153846, 0.20615384615384616], [0.7630769230769231, 0.7753846153846153, 0.7676923076923077, 0.5907692307692308, 0.3161538461538462, 0.13307692307692306, 0.05846153846153846, 0.013076923076923076], [0.7761538461538462, 0.7684615384615384, 0.6846153846153846, 0.36846153846153845, 0.17923076923076922, 0.06461538461538462, 0.023846153846153847, 0.012307692307692308], [0.7476923076923077, 0.77, 0.6453846153846153, 0.4423076923076923, 0.18076923076923077, 0.06461538461538462, 0.023076923076923078, 0.01769230769230769], [0.7784615384615384, 0.7569230769230769, 0.6938461538461539, 0.6130769230769231, 0.38153846153846155, 0.20923076923076922, 0.11692307692307692, 0.06230769230769231], [0.7623076923076924, 0.7192307692307692, 0.6992307692307692, 0.6107692307692307, 0.40923076923076923, 0.2423076923076923, 0.09, 0.036153846153846154], [0.7423076923076923, 0.7230769230769231, 0.6661538461538462, 0.5615384615384615, 0.36923076923076925, 0.15923076923076923, 0.06, 0.02076923076923077], [0.7561538461538462, 0.7315384615384616, 0.6169230769230769, 0.45153846153846156, 0.21076923076923076, 0.07, 0.026153846153846153, 0.023076923076923078], [0.7484615384615385, 0.7346153846153847, 0.6530769230769231, 0.44384615384615383, 0.2023076923076923, 0.07307692307692308, 0.03307692307692308, 0.019230769230769232], [0.7515384615384615, 0.7138461538461538, 0.5738461538461539, 0.2076923076923077, 0.04, 0.022307692307692306, 0.012307692307692308, 0.009230769230769232]]" \
    --name "['2.0% Neurons', '4.0% Neurons', '6.0% Neurons', '8.0% Neurons', '10.0% Neurons', '12.0% Neurons', '14.0% Neurons', '16.0% Neurons', '18.0% Neurons', '20.0% Neurons']" \
    --color "['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'olive', 'cyan', 'magenta']" \
    --x_label "Enhancement Rate" \
    --y_label "Accuracy" \
    --baselines "[0.7115384615384616, 0.7515384615384615]" \
    --baseline_labels "['Pruned', 'Normal']" \
    --baseline_colors "['black', 'gray']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen/Enhanced_Accuracy_Analysis.png

echo "Job finished at $(date)"

# List generated files
echo "Generated files:"
ls -la plots/accuracy_graphs/Enhanced_Accuracy_Analysis*.png 2>/dev/null || echo "No files found - check for errors above"
