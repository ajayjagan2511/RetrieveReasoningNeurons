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

# Define array of enhancement configurations
declare -a enhance_metrics=(
    "1 0"
    "1 1"
    "2 1.5"
    "2 2"
    "2 2.5"
    "2 3"
    "2 3.5"
    "2 4"
    "2 4.5"
    "2 5"
    "4 1.5"
    "4 2"
    "4 2.5"
    "4 3"
    "4 3.5"
    "4 4"
    "4 4.5"
    "4 5"
    "6 1.5"
    "6 2"
    "6 2.5"
    "6 3"
    "6 3.5"
    "6 4"
    "6 4.5"
    "6 5"
    "8 1.5"
    "8 2"
    "8 2.5"
    "8 3"
    "8 3.5"
    "8 4"
    "8 4.5"
    "8 5"
    "10 1.5"
    "10 2"
    "10 2.5"
    "10 3"
    "10 3.5"
    "10 4"
    "10 4.5"
    "10 5"
    "12 1.5"
    "12 2"
    "12 2.5"
    "12 3"
    "12 3.5"
    "12 4"
    "12 4.5"
    "12 5"
    "14 1.5"
    "14 2"
    "14 2.5"
    "14 3"
    "14 3.5"
    "14 4"
    "14 4.5"
    "14 5"
    "16 1.5"
    "16 2"
    "16 2.5"
    "16 3"
    "16 3.5"
    "16 4"
    "16 4.5"
    "16 5"
    "18 1.5"
    "18 2"
    "18 2.5"
    "18 3"
    "18 3.5"
    "18 4"
    "18 4.5"
    "18 5"
    "20 1.5"
    "20 2"
    "20 2.5"
    "20 3"
    "20 3.5"
    "20 4"
    "20 4.5"
    "20 5"
)

for enhance_val in "${enhance_metrics[@]}"; do
    # Split the string into two values
    enhance_cn_num=$(echo $enhance_val | cut -d' ' -f1)
    enhance_strength=$(echo $enhance_val | cut -d' ' -f2)
    echo "Evaluating enhanced $model_name with gsm8k, where enhance_cn_num=${enhance_cn_num}, enhance_strength=${enhance_strength}"
    python src/IG/3_enhance_and_evaluate_with_harness.py \
        --model_path $model_path \
        --cn_dir results/cn/IG/gsm8k \
        --output_dir eval_results/dev_results/IG/gsm8k_harness_nohup_qwen/outputs \
        --metric_dir eval_results/dev_results/IG/gsm8k_harness_nohup_qwen/metrics \
        --model_name $model_name \
        --gpu_id $gpu_id \
        --max_seq_length 500 \
        --enhance_cn_num ${enhance_cn_num} \
        --enhance_strength ${enhance_strength} \
        --max_new_tokens 384 \
        --batch_size 200 \
        --no_of_samples 1300 \
        --percentage
done
