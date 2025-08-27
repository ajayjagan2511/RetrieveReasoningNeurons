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

model_path=meta-llama/Llama-3.1-8B-Instruct
model_name=llama-3.1-8b-instruct

# Grid search for model with enhanced neurons
echo "$model_path $model_name"






declare -a enhance_metrics=(
    "1 1"
    "1 1.25"
    "1 1.5"
    "1 1.75"
    "1 2"
    "1 2.25"
    "1 2.5"
    "1 3"
    "1 3.5"
    "1 4"
    "1 4.5"
    "1 5"
    "1 7.5"
    "1 10"
    "1 12.5"
    "1 15"
    "1 17.5"
    "1 20"
    "1 22.5"
    "1 25"
    "1 27.5"
    "1 30"
    "1 35"
    "1 40"
    "1 45"
    "1 50"
)


for enhance_val in "${enhance_metrics[@]}"; do
    # Split the string into two values
    task="gsm8k"
    enhance_cn_num=$(echo $enhance_val | cut -d' ' -f1)
    enhance_strength=$(echo $enhance_val | cut -d' ' -f2)
    echo "Evaluating enhanced $model_name with $task, where enhance_cn_num=${enhance_cn_num}, enhance_strength=${enhance_strength}"
    python src/IG/3_enhance_and_evaluate_with_harness.py \
        --model_path $model_path \
        --cn_dir results/attribution/IG/llama3.1/AP/gsm8k_earlier_incorrect_200 \
        --output_dir eval_results/dev_results/IG/AP/${task}_harness_nohup_llama3.1_1024_earlier_correct_200/outputs \
        --metric_dir eval_results/dev_results/IG/AP/${task}_harness_nohup_llama3.1_1024_earlier_correct_200/metrics \
        --model_name $model_name \
        --gpu_id $gpu_id \
        --max_seq_length 500 \
        --enhance_cn_num ${enhance_cn_num} \
        --enhance_strength ${enhance_strength} \
        --max_new_tokens 1024 \
        --batch_size 1000 \
        --percentage \
        --use_vllm \
        --task $task \
        --mode AP
done

for enhance_val in "${enhance_metrics[@]}"; do
    # Split the string into two values
    task="gsm_plus"
    enhance_cn_num=$(echo $enhance_val | cut -d' ' -f1)
    enhance_strength=$(echo $enhance_val | cut -d' ' -f2)
    echo "Evaluating enhanced $model_name with $task, where enhance_cn_num=${enhance_cn_num}, enhance_strength=${enhance_strength}"
    python src/IG/3_enhance_and_evaluate_with_harness.py \
        --model_path $model_path \
        --cn_dir results/attribution/IG/llama3.1/AP/gsm8k_earlier_incorrect_200 \
        --output_dir eval_results/dev_results/IG/AP/${task}_harness_nohup_llama3.1_1024_earlier_correct_200/outputs \
        --metric_dir eval_results/dev_results/IG/AP/${task}_harness_nohup_llama3.1_1024_earlier_correct_200/metrics \
        --model_name $model_name \
        --gpu_id $gpu_id \
        --max_seq_length 500 \
        --enhance_cn_num ${enhance_cn_num} \
        --enhance_strength ${enhance_strength} \
        --max_new_tokens 1024 \
        --batch_size 1000 \
        --percentage \
        --use_vllm \
        --task $task \
        --mode AP
done





