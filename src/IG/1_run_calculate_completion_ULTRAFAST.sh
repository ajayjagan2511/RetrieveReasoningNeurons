#!/bin/bash
#SBATCH --job-name=calc_attribution_AddSub_FAST
#SBATCH --output="output/o_calc_attribution_AddSub_FAST_%j.out"
#SBATCH --error="error/err_calc_attribution_AddSub_FAST_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=120G
#SBATCH --time=8:00:00

PROJECT_DIR="/home/ajayjagan2511/retrieve_COT_neurons"
TARGET_GPU_ID="3"
cd $PROJECT_DIR
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

echo "PYTHONPATH: $PYTHONPATH"

eval "$(conda shell.bash hook)"
conda activate IRCAN

echo "Job started at $(date)"

export CUDA_VISIBLE_DEVICES="$TARGET_GPU_ID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "CUDA_VISIBLE_DEVICES set to: $CUDA_VISIBLE_DEVICES"
echo "PYTORCH_CUDA_ALLOC_CONF set to: $PYTORCH_CUDA_ALLOC_CONF"

# Clear GPU memory before starting
python -c "import torch; torch.cuda.empty_cache(); print('GPU cache cleared')" 2>/dev/null || echo "PyTorch not available for cache clearing"
nvidia-smi

gpu_id=0

# ULTRA-FAST MODE: Extreme optimizations for speed
python src/IG/1_calculate_attribution_with_JAS.py \
    --model_path Qwen/Qwen2.5-14B-Instruct \
    --data_path data/gsm8k/gsm8k-qwen-2.5-14b-instruct-earlier-incorrect_final.jsonl \
    --model_name qwen-2.5-14b-instruct \
    --dataset_name gsm8k \
    --output_dir results/attribution/IG/qwen2.5/JAS/gsm8k_earlier_incorrect_200_ULTRAFAST \
    --gpu_id $gpu_id \
    --max_seq_length 256 \
    --steps 3 \
    --batch_size 50 \
    --combine_method "avg" \
    --max_new_tokens 128 \
    --batch_size_per_inference 25 \
    --mlp_proj_type "down_proj" \
    --num_layers_analyze 4 \
    --mode "JAS" \
    --quantization "fp16"
