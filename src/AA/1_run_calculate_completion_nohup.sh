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


python src/AA/1_calculate_attribution.py \
    --model_path Qwen/Qwen2.5-14B-Instruct \
    --data_path data/gsm8k/gsm8k_with_cot_full.jsonl \
    --model_name qwen-2.5-14b-instruct \
    --dataset_name gsm8k \
    --output_dir results/attribution/AA/gsm8k \
    --gpu_id $gpu_id \
    --max_seq_length 384 \
    --max_new_tokens 128 \
    --cn_dir results/cn/AA/gsm8k \
    --batch_size 100 \
    --num_layers_analyze 8