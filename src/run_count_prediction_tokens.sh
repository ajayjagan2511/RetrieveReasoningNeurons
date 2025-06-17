#!/bin/bash
#SBATCH --job-name=count_prediction_tokens_gsm8k
#SBATCH --output="IG/output/o_count_prediction_tokens_gsm8k_%j.out"
#SBATCH --error="IG/error/err_count_prediction_tokens_gsm8k_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=1:00:00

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

python src/count_prediction_tokens.py \
    --input_dir eval_results/dev_results/IG/gsm8k_random_combined_harness/outputs \
    --output_file eval_results/dev_results/IG/gsm8k_random_combined_harness/length/count_prediction_tokens.jsonl

echo "Job finished at $(date)"
