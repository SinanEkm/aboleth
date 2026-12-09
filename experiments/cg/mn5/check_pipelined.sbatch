#!/usr/bin/env bash
#SBATCH --job-name=pipelined-check
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# cg_pipelined.py (or PROGRAM, one or more programs, e.g.
# cg_pipelined_graph.py) across nodes on a 3D Poisson matrix with b = A 1,
# against REFERENCE's reference and assert_agrees (default
# test_cg_pipelined: aCG's pipelined CG in PyTorch on one GPU): 4 ranks per
# node, contiguous slabs and scattered rows (every rank neighbours every
# other, so the halo goes over LSA and GIN). On one node (--nodes=1) it runs
# the unit tests UNITTESTS (default test_cg_pipelined
# test_cg_pipelined_graph test_cg_gin; test_bicgstab_pipelined for REFERENCE
# test_bicgstab_pipelined) first. For pipelined BiCGStab:
#
#   sbatch --export=ALL,PROGRAM="bicgstab_pipelined.py bicgstab_pipelined_graph.py",REFERENCE=test_bicgstab_pipelined mn5/check_pipelined.sbatch
#
# Submit from $WORK/code, with --nodes=N to change the default of 2.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"
out=$WORK/results/pipelined-check-$SLURM_JOB_ID
mkdir -p "$out"
ranks=$SLURM_NTASKS
PROGRAM=${PROGRAM:-cg_pipelined.py}
REFERENCE=${REFERENCE:-test_cg_pipelined}
if [[ $REFERENCE == test_bicgstab_pipelined ]]; then
  UNITTESTS=${UNITTESTS:-test_bicgstab_pipelined}
else
  UNITTESTS=${UNITTESTS:-test_cg_pipelined test_cg_pipelined_graph test_cg_gin}
fi
echo "job $SLURM_JOB_ID: $PROGRAM, $ranks ranks on $SLURM_JOB_NODELIST"

if ((SLURM_NNODES == 1)); then
  echo "=== tests"
  srun --nodes=1 --ntasks=1 --gpus-per-node=4 \
    python -m unittest -v $UNITTESTS 2>&1 | tail -40
fi

python - "$out/scattered.mtx" "$ranks" <<'EOF'
import sys, numpy as np
n = 64 ** 3
part_of = np.random.default_rng(1).integers(0, int(sys.argv[2]), n)
with open(sys.argv[1], "w") as f:
    f.write("%%MatrixMarket vector array integer general\n")
    f.write(f"{n}\n")
    np.savetxt(f, part_of + 1, fmt="%d")
EOF
names=()
for program in $PROGRAM; do
  for partition in slabs "$out/scattered.mtx"; do
    name=${program%.py}-$(basename "$partition" .mtx)
    names+=("$name")
    srun --ntasks="$ranks" mn5/rank.sh python "$program" poisson3d:64 \
      --partition "$partition" --tol 1e-10 --maxiter 2000 \
      --spmv-inner 128x8/w4 --spmv-outer 128x8/w4 \
      --out "$out/$name" > "$out/$name.log" 2>&1
    echo "$name exit $?: $(grep -h 'ranks=' "$out/$name.log")"
  done
done
srun --nodes=1 --ntasks=1 --gpus-per-node=1 python - "$out" "$REFERENCE" "${names[@]}" <<'EOF'
import importlib, json, sys, unittest, numpy as np
t = importlib.import_module(sys.argv[2])
x0, k0, h0 = t.reference("poisson3d:64", 1e-10, 2000)
case = unittest.TestCase()
for name in sys.argv[3:]:
    d = f"{sys.argv[1]}/{name}"
    x, h = np.load(f"{d}/x.npy"), np.load(f"{d}/history.npy")
    with open(f"{d}/result.json") as f:
        res = json.load(f)
    n = min(h.size, h0.size)
    try:
        t.assert_agrees(case, res["iterations"], h, x, k0, h0, x0,
                        **getattr(t, "MULTI_RANK", {}))
        verdict = "PASS"
    except AssertionError as e:
        verdict = f"FAIL {str(e).splitlines()[0]}"
    print(f"  {name}: {verdict}; iterations {res['iterations']} / {k0}, "
          f"x difference {np.linalg.norm(x - x0) / np.linalg.norm(x0):.2e}, "
          f"||r|| history max relative difference "
          f"{np.max(np.abs(np.sqrt(h[:n]) - np.sqrt(h0[:n])) / np.sqrt(h0[:n])):.2e}, "
          f"true residual {res['true_relative_residual']:.2e}, "
          f"{1e6 * res['seconds_per_iteration']:.1f} us/iter")
EOF
