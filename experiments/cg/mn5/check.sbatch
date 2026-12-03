#!/usr/bin/env bash
#SBATCH --job-name=cg-check
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# One node: the CG tests (1 rank against the single-GPU solver, 2 and 4
# ranks under torchrun), and aCG on 4 GPUs for 100 iterations, to check
# the environment before the scaling runs.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"
nvidia-smi -L

echo "=== tests"
python -m unittest -v test_partition test_cg_dist 2>&1 | tail -15

echo "=== aCG, 4 GPUs, 100 iterations"
m=Serena
srun --mpi=pmix --ntasks=4 "$ACG" --solver acg --comm nccl \
  --partition="$MATRICES/$m/parts/$m-parts4.mtx" \
  --max-iterations 100 --residual-rtol 0 --numfmt %.17g -v \
  "$MATRICES/$m/$m.mtx" "$MATRICES/$m/b.mtx" > /dev/null 2> "$WORK/logs/check-acg-$SLURM_JOB_ID.log"
echo "exit $?"
grep -E "rank .* device|total solver time|total iterations" "$WORK/logs/check-acg-$SLURM_JOB_ID.log"
