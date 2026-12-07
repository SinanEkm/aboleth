#!/usr/bin/env bash
#SBATCH --job-name=gin-check
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# cg_gin.py across nodes on a 3D Poisson matrix with b = A 1, against
# cg_dist.py on the same partition: 4 ranks per node (so both LSA and GIN
# carry halo and reduction traffic; from 4 nodes on, several butterfly
# rounds cross nodes), contiguous slabs and scattered rows (every rank
# neighbours every other). Submit from $WORK/code, with --nodes=N to change
# the default of 2.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"
out=$WORK/results/gin-check-$SLURM_JOB_ID
mkdir -p "$out"
ranks=$SLURM_NTASKS
python - "$out/scattered.mtx" "$ranks" <<'EOF'
import sys, numpy as np
n = 64 ** 3
part_of = np.random.default_rng(1).integers(0, int(sys.argv[2]), n)
with open(sys.argv[1], "w") as f:
    f.write("%%MatrixMarket vector array integer general\n")
    f.write(f"{n}\n")
    np.savetxt(f, part_of + 1, fmt="%d")
EOF
for partition in slabs "$out/scattered.mtx"; do
  name=$(basename "$partition" .mtx)
  for program in cg_dist.py cg_gin.py; do
    srun --ntasks="$ranks" mn5/rank.sh python "$program" poisson3d:64 \
      --partition "$partition" --tol 1e-10 --maxiter 2000 \
      --spmv-inner 128x8/w4 --spmv-outer 128x8/w4 \
      --out "$out/$name-${program%.py}" > "$out/$name-${program%.py}.log" 2>&1
    echo "$name $program exit $?: $(grep -h 'ranks=' "$out/$name-${program%.py}.log")"
  done
  python - "$out/$name-cg_dist" "$out/$name-cg_gin" <<'EOF'
import sys, numpy as np
a, b = (np.load(f"{d}/x.npy") for d in sys.argv[1:])
ha, hb = (np.load(f"{d}/history.npy") for d in sys.argv[1:])
n = min(ha.size, hb.size)
print(f"  x difference {np.linalg.norm(a - b) / np.linalg.norm(a):.2e}, "
      f"iterations {ha.size - 1} / {hb.size - 1}, r.r history max relative "
      f"difference {np.max(np.abs(ha[:n] - hb[:n]) / ha[:n]):.2e}")
EOF
done
