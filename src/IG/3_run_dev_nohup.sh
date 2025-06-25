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

# Define array of enhancement configurations
declare -a enhance_metrics=(
    "1 1"
)

for enhance_val in "${enhance_metrics[@]}"; do
    # Split the string into two values
    enhance_cn_num=$(echo $enhance_val | cut -d' ' -f1)
    enhance_strength=$(echo $enhance_val | cut -d' ' -f2)
    echo "Evaluating enhanced $model_name with gsm8k, where enhance_cn_num=${enhance_cn_num}, enhance_strength=${enhance_strength}"
    python src/IG/3_enhance_and_evaluate.py \
        --model_path $model_path \
        --data_path data/gsm8k/gsm8k_with_cot_val.jsonl \
        --cn_dir results/cn/IG/AddSub_combined \
        --output_dir eval_results/dev_results/IG/gsm8k/outputs \
        --metric_dir eval_results/dev_results/IG/gsm8k/metrics \
        --dataset_name gsm8k \
        --model_name $model_name \
        --gpu_id $gpu_id \
        --max_seq_length 320 \
        --enhance_cn_num ${enhance_cn_num} \
        --enhance_strength ${enhance_strength} \
        --max_new_tokens 256 \
        --use_contrastive_decoding \
        --batch_size 100 \
        --use_cache \
        --use_mixed_precision

done
