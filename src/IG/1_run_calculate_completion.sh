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


python src/IG/1_calculate_attribution.py \
    --model_path Qwen/Qwen2.5-14B-Instruct \
    --data_path data/AddSub/AddSub_with_cot_1.jsonl \
    --model_name qwen-2.5-14b-instruct \
    --dataset_name AddSub \
    --output_dir results/attribution/IG/AddSub_1 \
    --gpu_id 0 \
    --max_seq_length 128 \
    --batch_size 10 \
    --combine_method "avg" \
    --max_new_tokens 128 \
    --batch_size_per_inference 10 \
    --mlp_proj_type "down_proj"