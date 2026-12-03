#!/usr/bin/env bash
#SBATCH --job-name=cg-partition
#SBATCH --account=etur02
#SBATCH --qos=gp_debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=112
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# Split each matrix into the pieces partition.py caches for cg_dist.py,
# from the mtxpartition partitions made on the A100 machine (copied to
# $MATRICES/<m>/parts/), and cache each b as .npy. CPU only.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"

for m in Serena Bump_2911 Queen_4147; do
  (
    python -c "import cg_dist; cg_dist.cached_vector('$MATRICES/$m/b.mtx')"
    for n in 4 16 32; do
      python partition.py "$MATRICES/$m/$m.mtx" "$MATRICES/$m/parts/$m-parts$n.mtx" \
        > "$MATRICES/$m/parts/$m-parts$n.cache.log" 2>&1
      echo "$m parts=$n exit $? $(grep -h 'checked in' "$MATRICES/$m/parts/$m-parts$n.cache.log")"
    done
  ) &
done
wait
du -sh "$MATRICES"/*/parts/*-parts*/
