#!/bin/bash
#SBATCH --job-name=calc_attribution_AddSub
#SBATCH --output="output/o_calc_attribution_gsm8k_%j.out"
#SBATCH --error="error/err_calc_attribution_gsm8k_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=120G
#SBATCH --time=23:00:00

PROJECT_DIR="/home/ajayjagan2511/retrieve_COT_neurons"
TARGET_GPU_ID="3"
cd $PROJECT_DIR
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"


echo "PYTHONPATH: $PYTHONPATH"


export CUDA_VISIBLE_DEVICES="$TARGET_GPU_ID" 
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True # **Memory optimization**
echo "CUDA_VISIBLE_DEVICES set to: $CUDA_VISIBLE_DEVICES"
echo "PYTORCH_CUDA_ALLOC_CONF set to: $PYTORCH_CUDA_ALLOC_CONF"

eval "$(conda shell.bash hook)"
conda activate IRCAN


echo "Job started at $(date)"
echo "Running on ${COMPUTE_NODE}.grace2.hprc.tamu.edu"
nvidia-smi

# Use first argument as gpu_id, or default to 0 if not provided
gpu_id=0

model_path=meta-llama/Llama-2-7b-chat-hf
model_name=llama-2-7b-chat

# Grid search for model with enhanced neurons
echo "$model_path $model_name"

python src/AA/1_calculate_attribution.py \
    --model_path meta-llama/Llama-2-7b-chat-hf \
    --data_path data/gsm8k/gsm8k_with_cot.jsonl \
    --model_name llama-2-7b-chat \
    --dataset_name gsm8k \
    --output_dir results/attribution/AA/gsm8k \
    --gpu_id 0 \
    --max_seq_length 128 \
    --batch_size 500 \
    --combine_method "avg" \
    --max_new_tokens 128 \
    --cn_dir results/cn/AA/gsm8k