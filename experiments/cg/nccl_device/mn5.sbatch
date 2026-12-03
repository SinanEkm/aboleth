#!/usr/bin/env bash
#SBATCH --job-name=nccl-devapi
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# devapi_test on MareNostrum 5: 2 nodes x 4 H100. Build first, from
# $WORK/code: source mn5/env.sh && nccl_device/build.sh sm_90.
# NCCL's INFO log is kept to see which GIN backend it picks.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE/nccl_device"
export NCCL_DEBUG=INFO NCCL_DEBUG_FILE=$WORK/logs/nccl-devapi-$SLURM_JOB_ID.%h.%p.log
echo "=== 2 nodes x 4 GPUs"
srun --mpi=pmix --ntasks=8 ./devapi_test
echo "exit $?"
echo "=== 2 nodes x 1 GPU (GIN only)"
srun --mpi=pmix --nodes=2 --ntasks=2 --ntasks-per-node=1 ./devapi_test
echo "exit $?"
echo "=== NCCL log lines about GIN"
cat "$WORK"/logs/nccl-devapi-$SLURM_JOB_ID.*.log | grep -i -E "gin|gdaki|doca|proxy|net/|NET/" | sed 's/^[^ ]* //' | sort | uniq -c | sort -rn | head -40
