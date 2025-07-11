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

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Flexible-Accuracy / Neuron Percentage -Flexible - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75]]" \
--output_lists "[[0.6155231235784685, 0.6215883244882486, 0.6241470811220622, 0.6270849128127369, 0.6171341925701289], [0.6174184988627748, 0.619598180439727, 0.6189347990902199, 0.6051933282789992, 0.5442570128885519], [0.6024450341167551, 0.6007391963608795, 0.6075625473843821, 0.6002653525398028, 0.5860500379075056], [0.6000758150113723, 0.6006444275966641, 0.5972327520849128, 0.5866186504927976, 0.5763836239575436]]" \
--name "['2.0% Neurons', '2.25% Neurons', '2.5% Neurons', '2.75% Neurons']" \
--color "['blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Flexible-Accuracy" \
    --baselines "[0.6004548900682335]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen_1024_gsm_plus_earlier_incorrect_200_full/flexible/Enhanced_Accuracy_Analysis.png


python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Strict-Accuracy / Neuron Percentage - Strict - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75]]" \
--output_lists "[[0.3270470053070508, 0.3451478392721759, 0.3549090219863533, 0.3607846853677028, 0.3516868840030326], [0.3302691432903715, 0.34296815769522365, 0.35073919636087947, 0.34353677028051555, 0.2805155420773313], [0.3100833965125095, 0.31055724033358606, 0.31046247156937073, 0.30288097043214557, 0.28079984836997723], [0.30089082638362397, 0.2986163760424564, 0.29691053828658076, 0.28269522365428357, 0.25748673237300984]]" \
--name "['2.0% Neurons', '2.25% Neurons', '2.5% Neurons', '2.75% Neurons']" \
--color "['blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Strict-Accuracy" \
    --baselines "[0.2950151630022744]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen_1024_gsm_plus_earlier_incorrect_200_full/strict/Enhanced_Accuracy_Analysis.png

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Custom-Accuracy / Neuron Percentage - Custom - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75]]" \
--output_lists "[[0.7352, 0.7414, 0.7451, 0.7433, 0.7349], [0.7346, 0.736, 0.7349, 0.7238, 0.6563], [0.7206, 0.7155, 0.7194, 0.7138, 0.7013], [0.7195, 0.716, 0.7116, 0.7018, 0.6906]]" \
--name "['2.0% Neurons', '2.25% Neurons', '2.5% Neurons', '2.75% Neurons']" \
--color "['blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Custom-Accuracy" \
    --baselines "[0.7171]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen_1024_gsm_plus_earlier_incorrect_200_full/custom/Enhanced_Accuracy_Analysis.png












python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Flexible-Accuracy / Neuron Percentage -Flexible - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75]]" \
--output_lists "[[0.8377558756633814, 0.8256254738438211, 0.8165276724791509, 0.824109173616376, 0.8369977255496588], [0.8271417740712661, 0.8203184230477635, 0.821076573161486, 0.8278999241849886, 0.7975739196360879], [0.821076573161486, 0.8180439727065959, 0.8119787717968158, 0.7998483699772555, 0.7945413191811979], [0.8157695223654283, 0.8165276724791509, 0.8203184230477635, 0.8172858225928734, 0.7998483699772555]]" \
--name "['2.0% Neurons', '2.25% Neurons', '2.5% Neurons', '2.75% Neurons']" \
--color "['blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Flexible-Accuracy" \
    --baselines "[0.8218347232752085]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen_1024_gsm8k_earlier_incorrect_200_full/flexible/Enhanced_Accuracy_Analysis.png


python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Strict-Accuracy / Neuron Percentage - Strict - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75]]" \
--output_lists "[[0.43442001516300227, 0.41925701288855194, 0.4162244124336619, 0.42077331311599697, 0.42835481425322214], [0.43214556482183475, 0.42077331311599697, 0.42077331311599697, 0.4336618650492798, 0.379833206974981], [0.4071266110689917, 0.39196360879454134, 0.38059135708870356, 0.40561031084154664, 0.36770280515542075], [0.39651250947687644, 0.37680060652009095, 0.3601213040181956, 0.3737680060652009, 0.33813495072024263]]" \
--name "['2.0% Neurons', '2.25% Neurons', '2.5% Neurons', '2.75% Neurons']" \
--color "['blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Strict-Accuracy" \
    --baselines "[0.3889310083396513]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen_1024_gsm8k_earlier_incorrect_200_full/strict/Enhanced_Accuracy_Analysis.png

python plot_accuracy_graph_enhanced.py \
    --title "Enhancement Rates vs Custom-Accuracy / Neuron Percentage - Custom - IG Qwen-2.5-14B-Instruct" \
--input_lists "[[1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75], [1.75, 2.0, 2.25, 2.5, 2.75]]" \
--output_lists "[[0.862, 0.8552, 0.8514, 0.8491, 0.865], [0.862, 0.8453, 0.8499, 0.8537, 0.8207], [0.8544, 0.8491, 0.8415, 0.8355, 0.8271], [0.8537, 0.8469, 0.8453, 0.8415, 0.8231]]" \
--name "['2.0% Neurons', '2.25% Neurons', '2.5% Neurons', '2.75% Neurons']" \
--color "['blue', 'green', 'orange', 'purple']" \
    --x_label "Enhancement Rate" \
    --y_label "Custom-Accuracy" \
    --baselines "[0.8581]" \
    --baseline_labels "['Normal']" \
    --baseline_colors "['black']" \
    --plot_types "['all']" \
    --output_path ../plots/accuracy_graphs/IG_qwen_1024_gsm8k_earlier_incorrect_200_full/custom/Enhanced_Accuracy_Analysis.png

echo "Job finished at $(date)"

# List generated files
echo "Generated files:"
ls -la plots/accuracy_graphs/Enhanced_Accuracy_Analysis*.png 2>/dev/null || echo "No files found - check for errors above"
