#!/usr/bin/env bash
#SBATCH --job-name=gin-exchange
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# gin/test_exchange.py on MareNostrum 5: a Triton kernel exchanging with
# its node's GPUs over LSA and the other node's over GIN. Copy the bitcode
# built locally (gin/build.sh bitcode) and build the host library here first
# (source mn5/env.sh && gin/build.sh host). Submit from $WORK/code.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"
echo "=== 2 nodes x 4 GPUs"
srun --ntasks=8 mn5/rank.sh python gin/test_exchange.py
echo "exit $?"
echo "=== 2 nodes x 1 GPU"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 mn5/rank.sh python gin/test_exchange.py
echo "exit $?"
