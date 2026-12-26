#!/usr/bin/env bash
#SBATCH --job-name=aboleth-check
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00

# Aboleth (Tier 2) between all ranks of the job: aboleth/test_exchange.py
# with the default transports (P2P within a node, RDMA between nodes) and
# with every peer over RDMA. Submit from $CODE (env.sh):
#
#   sbatch --nodes=4 --ntasks-per-node=4 --output=$LOGS/%x-%j.out mn5/aboleth_check.sbatch
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"
echo "job $SLURM_JOB_ID: $SLURM_NTASKS ranks on $SLURM_JOB_NODELIST"
for transport in auto rdma; do
  echo "=== test_exchange --transport $transport ($(date +%T))"
  srun mn5/rank.sh python aboleth/test_exchange.py --transport "$transport" \
    2>&1 | grep -v "^W[0-9]" | tail -25
  echo "exit ${PIPESTATUS[0]}"
done
echo "=== done ($(date +%T))"
