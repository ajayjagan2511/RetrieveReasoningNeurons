#!/bin/bash
#SBATCH --job-name=calc_attribution_AddSub
#SBATCH --output="output/o_calc_attribution_AddSub_4_%j.out"
#SBATCH --error="error/err_calc_attribution_AddSub_4_%j.out"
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



# python src/IG/1_calculate_attribution.py \
#     --model_path Qwen/Qwen2.5-14B-Instruct \
#     --data_path data/gsm8k/gsm8k-qwen-2.5-14b-instruct-earlier-incorrect_final.jsonl \
#     --model_name qwen-2.5-14b-instruct \
#     --dataset_name gsm8k \
#     --output_dir results/attribution/IG/gsm8k_earlier_incorrect_200 \
#     --gpu_id $gpu_id \
#     --max_seq_length 256 \
#     --batch_size 10 \
#     --combine_method "avg" \
#     --max_new_tokens 128 \
#     --batch_size_per_inference 10 \
#     --mlp_proj_type "down_proj" \
#     --num_layers_analyze 16



# python src/IG/1_calculate_attribution.py \
#     --model_path meta-llama/Llama-3.1-8B-Instruct \
#     --data_path data/gsm8k/gsm8k-qwen-2.5-14b-instruct-earlier-incorrect_final.jsonl \
#     --model_name llama-3.1-8b-instruct \
#     --dataset_name gsm8k \
#     --output_dir results/attribution/IG/llama3.1/gsm8k_earlier_incorrect_200 \
#     --gpu_id $gpu_id \
#     --max_seq_length 256 \
#     --step 10 \
#     --batch_size 40 \
#     --combine_method "avg" \
#     --max_new_tokens 128 \
#     --batch_size_per_inference 10 \
#     --mlp_proj_type "down_proj" \
#     --num_layers_analyze 16


# python src/IG/1_calculate_attribution.py \
#     --model_path Qwen/Qwen3-4B \
#     --data_path data/gsm8k/gsm8k-qwen-2.5-14b-instruct-earlier-incorrect_final.jsonl \
#     --model_name qwen3-4b \
#     --dataset_name gsm8k \
#     --output_dir results/attribution/IG/qwen3/gsm8k_earlier_incorrect_200 \
#     --gpu_id $gpu_id \
#     --max_seq_length 256 \
#     --step 10 \
#     --batch_size 100 \
#     --combine_method "avg" \
#     --max_new_tokens 128 \
#     --batch_size_per_inference 10 \
#     --mlp_proj_type "down_proj" \
#     --num_layers_analyze 16



# python src/IG/1_calculate_attribution_with_JAS.py \
#     --model_path Qwen/Qwen2.5-14B-Instruct \
#     --data_path data/gsm8k/gsm8k-qwen-2.5-14b-instruct-earlier-incorrect_final.jsonl \
#     --model_name qwen-2.5-14b-instruct \
#     --dataset_name gsm8k \
#     --output_dir results/attribution/IG/qwen2.5/JAS-new-2/gsm8k_earlier_incorrect_200 \
#     --gpu_id $gpu_id \
#     --max_seq_length 256 \
#     --steps 5 \
#     --batch_size 1 \
#     --combine_method "avg" \
#     --max_new_tokens 128 \
#     --batch_size_per_inference 5 \
#     --mlp_proj_type "down_proj" \
#     --num_layers_analyze 32 \
#     --mode "JAS" \
#     --quantization "fp16"


python src/IG/1_calculate_attribution_with_JAS+AP.py \
    --model_path meta-llama/Llama-3.1-8B-Instruct \
    --data_path data/gsm8k/gsm8k-qwen-2.5-14b-instruct-earlier-incorrect_final.jsonl \
    --model_name llama-3.1-8b-instruct \
    --dataset_name gsm8k \
    --output_dir results/attribution/IG/llama3.1/AP/gsm8k_earlier_incorrect_200 \
    --gpu_id $gpu_id \
    --max_seq_length 256 \
    --steps 1 \
    --batch_size 1 \
    --combine_method "avg" \
    --max_new_tokens 128 \
    --batch_size_per_inference 1 \
    --mlp_proj_type "down_proj" \
    --num_layers_analyze 32 \
    --mode "AP" \
    --quantization "fp16" \
    --ap_top_k 50 \
    --ap_best_x 10