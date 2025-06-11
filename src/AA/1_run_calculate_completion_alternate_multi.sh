#!/bin/bash
#SBATCH --job-name=calc_attribution_AddSub_alternate
#SBATCH --output="output/o_calc_attribution_AddSub_alternate_%j.out"
#SBATCH --error="error/err_calc_attribution_AddSub_alternate_%j.out"
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:2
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

# ──────────────────────────────────────────────────────────────────────────────
# Set MASTER_ADDR and MASTER_PORT so that DDP can rendezvous properly
# ──────────────────────────────────────────────────────────────────────────────
# Get the first node in the allocation for the master address
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
MASTER_PORT=29500

# Ensure these are non-empty
if [ -z "$MASTER_ADDR" ]; then
    echo "ERROR: MASTER_ADDR is empty. Setting to localhost."
    MASTER_ADDR="localhost"
fi

# Make sure these environment variables are exported and available to child processes
export MASTER_ADDR
export MASTER_PORT
export NCCL_DEBUG=INFO  # Add NCCL debug info
export NCCL_SOCKET_IFNAME=^lo  # Avoid using loopback interface
export NCCL_BLOCKING_WAIT=1  # More stable behavior for NCCL
export NCCL_ASYNC_ERROR_HANDLING=1  # Better error handling

echo "MASTER_ADDR=$MASTER_ADDR  MASTER_PORT=$MASTER_PORT"
echo "SLURM_NODEID=$SLURM_NODEID"
echo "SLURM_PROCID=$SLURM_PROCID"
echo "SLURM_LOCALID=$SLURM_LOCALID"
echo "SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST"

# Force synchronization before running
sleep 5

# Print network info to help with debugging
echo "Network interfaces:"
ip addr show

# Verify MASTER_ADDR is resolvable
echo "Testing connection to MASTER_ADDR: $MASTER_ADDR"
ping -c 2 $MASTER_ADDR || echo "Warning: Cannot ping MASTER_ADDR, but training may still work"

# Run accelerate with more robust configuration
srun accelerate launch \
    --num_processes=4 \
    --num_machines=2 \
    --mixed_precision=fp16 \
    --machine_rank="$SLURM_NODEID" \
    --main_process_ip="$MASTER_ADDR" \
    --main_process_port=$MASTER_PORT \
    src/1_calculate_attribution_alternate.py \
      --model_path meta-llama/Llama-2-7b-chat-hf \
      --data_path data/AddSub/AddSub_with_cot.jsonl \
      --model_name llama-2-7b-chat \
      --dataset_name AddSub \
      --output_dir results/attribution/AddSub_alternate \
      --max_seq_length 128 \
      --batch_size 10 \
      --combine_method "avg" \
      --max_new_tokens 128 \
      --batch_size_per_inference 1