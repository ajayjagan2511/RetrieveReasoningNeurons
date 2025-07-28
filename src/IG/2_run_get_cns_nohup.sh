#!/bin/bash
#SBATCH --job-name=get_cns_AddSub
#SBATCH --output="output/o_get_cns_AddSub_combined_%j.out"
#SBATCH --error="error/err_get_cns_AddSub_combined_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=5:00:00

PROJECT_DIR="/home/ajayjagan2511/retrieve_COT_neurons"
TARGET_GPU_ID="0"
cd $PROJECT_DIR
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"


echo "PYTHONPATH: $PYTHONPATH"

# COMPUTE_NODE=$(hostname -s)

eval "$(conda shell.bash hook)"
conda activate IRCAN


echo "Job started at $(date)"
# echo "Running on ${COMPUTE_NODE}.grace2.hprc.tamu.edu"

export CUDA_VISIBLE_DEVICES="$TARGET_GPU_ID" # **This is crucial for selecting GPU3**
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True # **Memory optimization**
echo "CUDA_VISIBLE_DEVICES set to: $CUDA_VISIBLE_DEVICES"
echo "PYTORCH_CUDA_ALLOC_CONF set to: $PYTORCH_CUDA_ALLOC_CONF"

# Clear GPU memory before starting
python -c "import torch; torch.cuda.empty_cache(); print('GPU cache cleared')" 2>/dev/null || echo "PyTorch not available for cache clearing"
nvidia-smi


# Use first argument as gpu_id, or default to 0 if not provided
gpu_id=0

python src/IG/2_get_cns.py \
    --result_dir results/attribution/IG/qwen3/gsm8k_earlier_incorrect_200\
    --cn_dir results/cn/IG/qwen3-4b/gsm8k_earlier_incorrect_200\
    --model_name qwen3-4b \
    --dataset_name gsm8k