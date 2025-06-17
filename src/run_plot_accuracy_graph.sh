#!/bin/bash
#SBATCH --job-name=plot_accuracy_graph
#SBATCH --output="plots/accuracy_graphs/o_plot_accuracy_graph_%j.out"
#SBATCH --error="plots/accuracy_graphs/err_plot_accuracy_graph_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1  
#SBATCH --mem=1G           
#SBATCH --time=0:05:00 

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
nvidia-smi

# Use first argument as gpu_id, or default to 0 if not provided
gpu_id=${1:-0}

python src/plot_accuracy_graph.py \
    --title "Accuracy across different Neuron Counts" \
    --input_lists "[[20, 40, 60, 80, 100, 200], [20, 40, 60, 80, 100, 200], [20, 60, 100]]" \
    --output_lists "[[0.199, 0.193, 0.191, 0.203, 0.164, 0.164],[0.204, 0.197, 0.213, 0.201, 0.201, 0.197], [0.192, 0.185, 0.184]]" \
    --name "['AA (x5)', 'IG (x6)', 'Random(x5)']" \
    --color "['red', 'blue', 'green']" \
    --x_label "No of Neurons" \
    --y_label "Accuracy" \
    --output_path plots/accuracy_graphs/All_accuracy.png
echo "Job finished at $(date)"
