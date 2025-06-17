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
    --title "Avg Tokens across IG Enhancements" \
    --input_lists "[0,1,4,5,6,7]" \
    --output_lists "[98.216, 98.72, 101.61, 100.49, 99.47, 99.62]" \
    --name "['20 Neurons']" \
    --color "['red']" \
    --x_label "Enhancement Rate" \
    --y_label "Number of Tokens" \
    --output_path plots/accuracy_graphs/IG_avg_tokens.png
echo "Job finished at $(date)"
