#!/bin/bash
#SBATCH --job-name=enhance_attribution_gsm8k
#SBATCH --output="output/o_enhance_attribution_gsm8k_%j.out"
#SBATCH --error="error/err_enhance_attribution_gsm8k_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=120G
#SBATCH --time=23:00:00

# module purge
# module load WebProxy
# module load CUDA/12.4.0
# module load GCC/11.3.0
# export http_proxy=http://10.73.132.63:8080
# export https_proxy=http://10.73.132.63:8080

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

model_path=Qwen/Qwen2.5-14B-Instruct
model_name=qwen-2.5-14b-instruct

# Grid search for model with enhanced neurons
echo "$model_path $model_name"


python src/IG/4_categorize_data.py \
    --model_path Qwen/Qwen2.5-14B-Instruct \
    --input_path data/gsm8k/gsm8k_with_cot.jsonl \
    --model_name qwen-2.5-14b-instruct \
    --dataset_name gsm8k \
    --output_dir data/gsm8k \
    --max_seq_length 256 \
    --batch_size 10 \
    --max_new_tokens 1024
done
