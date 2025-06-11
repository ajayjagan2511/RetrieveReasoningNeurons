#!/bin/bash
#SBATCH --job-name=get_cns_AddSub
#SBATCH --output="output/o_get_cns_AddSub_combined_%j.out"
#SBATCH --error="error/err_get_cns_AddSub_combined_%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=120G
#SBATCH --time=5:00:00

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

python src/IG/2_get_cns.py \
    --result_dir results/attribution/IG/AddSub_combined \
    --cn_dir results/cn/IG/AddSub_combined \
    --model_name llama-2-7b-chat \
    --dataset_name AddSub