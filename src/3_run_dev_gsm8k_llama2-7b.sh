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
for enhance_cn_num in {1..16}
do
    for enhance_strength in {1..20}
    do
        echo "Evaluating enhanced $model_name with gsm8k, where enhance_cn_num=${enhance_cn_num}, enhance_strength=${enhance_strength}"
        python src/3_enhance_and_evaluate_gsm8k.py \
            --model_path $model_path \
            --data_path data/GSM8K/gsm8k_with_cot_val.jsonl \
            --cn_dir results/cn/gsm8k \
            --output_dir eval_results/dev_results/gsm8k/outputs \
            --metric_dir eval_results/dev_results/gsm8k/metrics \
            --dataset_name gsm8k \
            --model_name $model_name \
            --gpu_id $gpu_id \
            --max_seq_length 128 \
            --enhance_cn_num ${enhance_cn_num} \
            --enhance_strength ${enhance_strength} \
            --max_new_tokens 256
    done
done


# Grid search for CAD model with enhanced neurons
# echo "$model_path $model_name"
# for enhance_cn_num in {1..16}
# do
#     for enhance_strength in {2..20}
#     do
#         echo "Evaluating enhanced $model_name with Memo, where enhance_cn_num=${enhance_cn_num}, enhance_strength=${enhance_strength}"
#         python src/3_enhance_and_evaluate_gsm8k.py \
#             --model_path $model_path \
#             --data_path data/MemoTrap/memo-trap_classification_dev.jsonl \
#             --cn_dir results/cn \
#             --output_dir eval_results/dev_results/Memo/outputs \
#             --metric_dir eval_results/dev_results/Memo/metrics \
#             --dataset_name Memo \
#             --model_name $model_name \
#             --gpu_id $gpu_id \
#             --max_seq_length 128 \
#             --enhance_cn_num ${enhance_cn_num} \
#             --enhance_strength ${enhance_strength} \
#             --use_cad_decoding
#     done
# done