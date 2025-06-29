#!/bin/bash
#SBATCH --job-name=enhance_attribution_gsm8k
#SBATCH --output="output/o_enhance_attribution_gsm8k_harness_%j.out"
#SBATCH --error="error/err_enhance_attribution_gsm8k_harness_%j.out"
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

# Define array of enhancement configurations
declare -a enhance_metrics=(
    "0.02 1.5"
    "0.02 2"
    "0.02 2.5"
    "0.02 3"
    "0.02 3.5"
    "0.02 4"
    "0.02 4.5"
    "0.02 5"
    "0.05 1.5"
    "0.05 2"
    "0.05 2.5"
    "0.05 3"
    "0.05 3.5"
    "0.05 4"
    "0.05 4.5"
    "0.05 5"
    "0.1 1.5"
    "0.1 2"
    "0.1 2.5"
    "0.1 3"
    "0.1 3.5"
    "0.1 4"
    "0.1 4.5"
    "0.1 5"
    "0.2 1.5"
    "0.2 2"
    "0.2 2.5"
    "0.2 3"
    "0.2 3.5"
    "0.2 4"
    "0.2 4.5"
    "0.2 5"
    "0.4 1.5"
    "0.4 2"
    "0.4 2.5"
    "0.4 3"
    "0.4 3.5"
    "0.4 4"
    "0.4 4.5"
    "0.4 5"
    "0.6 1.5"
    "0.6 2"
    "0.6 2.5"
    "0.6 3"
    "0.6 3.5"
    "0.6 4"
    "0.6 4.5"
    "0.6 5"
    "0.8 1.5"
    "0.8 2"
    "0.8 2.5"
    "0.8 3"
    "0.8 3.5"
    "0.8 4"
    "0.8 4.5"
    "0.8 5"
    "1.0 1.5"
    "1.0 2"
    "1.0 2.5"
    "1.0 3"
    "1.0 3.5"
    "1.0 4"
    "1.0 4.5"
    "1.0 5"
    "1.2 1.5"
    "1.2 2"
    "1.2 2.5"
    "1.2 3"
    "1.2 3.5"
    "1.2 4"
    "1.2 4.5"
    "1.2 5"
)

for enhance_val in "${enhance_metrics[@]}"; do
    # Split the string into two values
    enhance_cn_num=$(echo $enhance_val | cut -d' ' -f1)
    enhance_strength=$(echo $enhance_val | cut -d' ' -f2)
    echo "Evaluating enhanced $model_name with gsm8k, where enhance_cn_num=${enhance_cn_num}, enhance_strength=${enhance_strength}"
    python src/AA/2_enhance_and_evaluate_with_harness.py \
        --model_path $model_path \
        --cn_dir results/cn/AA/gsm8k \
        --output_dir eval_results/dev_results/AA/gsm8k_harness_nohup/outputs \
        --metric_dir eval_results/dev_results/AA/gsm8k_harness_nohup/metrics \
        --model_name $model_name \
        --gpu_id $gpu_id \
        --max_seq_length 500 \
        --enhance_cn_num ${enhance_cn_num} \
        --enhance_strength ${enhance_strength} \
        --max_new_tokens 256 \
        --batch_size 200 \
        --no_of_samples 1300 \
        --percentage
done
