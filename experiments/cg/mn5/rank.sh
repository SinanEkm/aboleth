#!/usr/bin/env bash
# One rank of a torch.distributed program under srun: derive RANK,
# WORLD_SIZE, LOCAL_RANK and the rendezvous address from this task's Slurm
# variables, then run the command line.
#
#   srun --ntasks-per-node=4 --gpus-per-node=4 mn5/rank.sh python cg_dist.py ...
set -euo pipefail

# Rank 0 is the first task, on the first node of the step.
MASTER_ADDR=$(scontrol show hostnames "${SLURM_STEP_NODELIST:-$SLURM_JOB_NODELIST}" | head -n1)
export MASTER_ADDR
export MASTER_PORT=${MASTER_PORT:-$((20000 + (SLURM_JOB_ID * 13 + ${SLURM_STEP_ID:-0}) % 10000))}
export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
# Triton's compile cache on the node's local disk, one per rank.
export TRITON_CACHE_DIR=/tmp/triton-$SLURM_JOB_ID-$RANK
exec "$@"
