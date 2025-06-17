#!/bin/bash
#SBATCH --job-name=enhance_attribution_random_gsm8k
#SBATCH --output="output/o_enhance_attribution_random_gsm8k_harness_%j.out"
#SBATCH --error="error/err_enhance_attribution_random_gsm8k_harness_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=120G
#SBATCH --time=23:00:00

module purge
module load WebProxy
module load CUDA/12.4.0
module load GCC/11.3.0
export http_proxy=http://10.73.132.63:8080
export https_proxy=http://10.73.132.63:8080

PROJECT_DIR="/scratch/user/ajayjagan2511/retrieve_COT_neurons"
cd $PROJECT_DIR
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"


echo "PYTHONPATH: $PYTHONPATH"

COMPUTE_NODE=$(hostname -s)

source ~/.bashrc
conda activate IRCAN


echo "Job started at $(date)"
echo "Running on ${COMPUTE_NODE}.grace2.hprc.tamu.edu"
nvidia-smi

# Use first argument as gpu_id, or default to 0 if not provided
gpu_id=${1:-0}

model_path=meta-llama/Llama-2-7b-chat-hf
model_name=llama-2-7b-chat

# Grid search for model with enhanced neurons
echo "$model_path $model_name"

declare -a enhance_metrics=(
    "20 5"
    "60 5"
    "100 5"
    "20 2"
    "100 2"
)

for enhance_val in "${enhance_metrics[@]}"; do
    enhance_cn_num=$(echo $enhance_val | cut -d' ' -f1)
    enhance_strength=$(echo $enhance_val | cut -d' ' -f2)
    random_seed=$RANDOM
    let "random_seed %= 100"
    echo "Evaluating enhanced $model_name with gsm8k, where enhance_cn_num=${enhance_cn_num}, enhance_strength=${enhance_strength} random_seed=${random_seed}"
    python src/IG/3_enhance_and_evaluate_with_harness.py \
        --model_path $model_path \
        --cn_dir results/cn/IG/AddSub_combined_2 \
        --output_dir eval_results/dev_results/IG/gsm8k_random_combined_harness/outputs \
        --metric_dir eval_results/dev_results/IG/gsm8k_random_combined_harness/metrics \
        --model_name $model_name \
        --gpu_id $gpu_id \
        --max_seq_length 320 \
        --enhance_cn_num ${enhance_cn_num} \
        --enhance_strength ${enhance_strength} \
        --max_new_tokens 256 \
        --do_random_cn \
        --seed ${random_seed} \
        --batch_size 20 \
        --no_of_samples 750
done
