#!/usr/bin/env bash
#SBATCH --job-name=aboleth-compare
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00

# Pipelined CG with Aboleth (Tier 2) communication against the same solver
# with NCCL's device API and against aCG, on GPUS GPUs (1, 4 or a multiple
# of 4; 4 per node), on the same nodes in one job, for each matrix:
#
#   acg-2s          baseline aCG, --solver acg-pipelined --comm nccl
#   acgpcg-3s       SC'26 artifact aCG, --solver acg-pipelined-preconditioned
#                   --preconditioner 0 --comm nccl-split (three streams; its
#                   pipelined PCG, slower than acg-2s at every point in
#                   RESULTS.md section 12, kept for reference)
#   triton-nccl     cg_pipelined_graph.py (NCCL GIN, CUDA graphs)
#   triton-aboleth  cg_pipelined_aboleth.py (Aboleth, CUDA graphs)
#   triton-aboleth-inplace  the same with ABOLETH_CG_STREAMS=0 (its launches
#                   on the caller's stream, as before the side streams)
# OUT_TAG=-x writes to $RESULTS/<matrix>/np<GPUS>/aboleth-x.
#
# ITERATIONS (10,000) iterations each, as RESULTS.md section 12. The two
# Triton solvers run the same kernels in the same order and sum in the same
# order once they use the same SpMV configurations (triton-nccl tunes them
# and writes spmv-configs.json, triton-aboleth reads it), so their x and
# r.r histories must be identical; the job checks that. RUNS selects a subset (default "acg-2s acgpcg-3s triton-nccl
# triton-aboleth"). Outputs go to $RESULTS/<matrix>/np<GPUS>/aboleth/.
# Submit from $CODE (env.sh) with --output in the project folder:
#
#   sbatch --nodes=8 --ntasks-per-node=4 --output=$LOGS/%x-%j.out \
#     --export=ALL,GPUS=32 mn5/aboleth_compare.sbatch
#   sbatch --nodes=1 --ntasks-per-node=1 --gpus-per-node=1 \
#     --output=$LOGS/%x-%j.out --export=ALL,GPUS=1 mn5/aboleth_compare.sbatch
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"

GPUS=${GPUS:?set GPUS}
ITERATIONS=${ITERATIONS:-10000}
RUNS=" ${RUNS:-acg-2s acgpcg-3s triton-nccl triton-aboleth} "
RUNS=${RUNS//:/ }  # or colon-separated
ARTIFACT=${ARTIFACT:-/gpfs/scratch/etur02/koc037305/sc26-artifact-v4}
echo "job $SLURM_JOB_ID: $GPUS GPU(s) on $SLURM_JOB_NODELIST; runs$RUNS"

partition_args() {
  ((GPUS > 1)) && echo "--partition=$MATRICES/$m/parts/$m-parts$GPUS.mtx"
}

acg() {  # baseline aCG; x to stdout
  # shellcheck disable=SC2046
  srun --mpi=pmix --ntasks="$GPUS" "$ACG" --solver acg-pipelined --comm nccl \
    $(partition_args) --max-iterations "$ITERATIONS" --residual-rtol 0 \
    --numfmt %.17g -v "$MATRICES/$m/$m.mtx" "$MATRICES/$m/b.mtx"
}

acgpcg_3s() {  # the artifact's aCG, three streams (its own environment)
  (
    module purge >/dev/null 2>&1
    module use /apps/ACC/NVIDIA-HPC-SDK/25.5/modulefiles >/dev/null 2>&1
    module load nvhpc-hpcx-cuda12/25.5 >/dev/null 2>&1
    pkgs=$HOME/pkgs
    export LD_LIBRARY_PATH=$pkgs/metis-32-5.1.0/lib:$pkgs/petsc-32-3.21.5/lib:$pkgs/hypre-32-2.31.0/lib:$LD_LIBRARY_PATH
    export OMP_NUM_THREADS=16
    # See pipelined_compare.sbatch: the wrapper keeps every rank's exit
    # status at 0 when the artifact's acg-cuda reports a stale CUDA error.
    # shellcheck disable=SC2046
    mpirun -np "$GPUS" --map-by "ppr:$((GPUS < 4 ? GPUS : 4)):node" --bind-to none \
      -x LD_LIBRARY_PATH -x OMP_NUM_THREADS /bin/sh -c '"$0" "$@"; exit 0' \
      "$ARTIFACT/bin/acg-cuda" --solver acg-pipelined-preconditioned \
      --preconditioner 0 --comm nccl-split --allreduce-cta 1 --p2p-cta 8 \
      $(partition_args) --max-iterations "$ITERATIONS" --residual-rtol 0 \
      --numfmt %.17g -v "$MATRICES/$m/$m.mtx" "$MATRICES/$m/b.mtx"
  )
}

triton() {  # triton <script> [cg_dist args...]
  local script=$1; shift
  local source=("$MATRICES/$m/parts/$m-parts$GPUS")
  ((GPUS == 1)) && source=("$MATRICES/$m/$m.mtx" --partition slabs)
  srun --ntasks="$GPUS" mn5/rank.sh python "$script" "${source[@]}" \
    --b "$MATRICES/$m/b.mtx" --tol 0 --maxiter "$ITERATIONS" "$@"
}

for m in ${MATRICES_TO_RUN:-Serena Bump_2911 Queen_4147}; do
  out=$RESULTS/$m/np$GPUS/aboleth${OUT_TAG:-}
  mkdir -p "$out"
  echo "=== $m, $GPUS GPU(s) ($(date +%T))"
  if [[ $RUNS == *" acg-2s "* ]]; then
    acg > "$out/acg-2s-x.raw" 2> "$out/acg-2s.log"
    echo "acg-2s exit $?: $(grep -h 'total solver time' "$out/acg-2s.log")"
    sed -n '/^%%MatrixMarket/,$p' "$out/acg-2s-x.raw" |
      grep -E '^(%|[-+0-9.eE ]+$)' > "$out/acg-2s-x.mtx" && rm "$out/acg-2s-x.raw"
  fi
  if [[ $RUNS == *" acgpcg-3s "* ]]; then
    acgpcg_3s > /dev/null 2> "$out/acgpcg-3s.log"
    echo "acgpcg-3s exit $?: $(grep -h 'total solver time' "$out/acgpcg-3s.log")"
  fi
  acg_x=()
  rm -f "$out/spmv-configs.json"
  [[ -s $out/acg-2s-x.mtx ]] && acg_x=(--acg-x "$out/acg-2s-x.mtx")
  for run in triton-nccl triton-aboleth triton-aboleth-inplace; do
    [[ $RUNS == *" $run "* ]] || continue
    script=cg_pipelined_graph.py
    [[ $run == triton-aboleth* ]] && script=cg_pipelined_aboleth.py
    (if [[ $run == *-inplace ]]; then export ABOLETH_CG_STREAMS=0; fi
     triton "$script" "${acg_x[@]}" --spmv-configs "$out/spmv-configs.json" \
       --out "$out/$run" > "$out/$run.log" 2>&1)
    echo "$run exit $?: $(grep -h 'ranks=' "$out/$run.log")"
    grep -h "aboleth peers\|staged\|doorbell" "$out/$run.log" | head -3
  done
  for b in triton-aboleth triton-aboleth-inplace; do
    [[ -s $out/triton-nccl/x.npy && -s $out/$b/x.npy ]] || continue
    python - "$out/triton-nccl" "$out/$b" <<'EOF'
import sys
import numpy as np
a, b = sys.argv[1:3]
same = all(np.array_equal(np.load(f"{a}/{n}"), np.load(f"{b}/{n}"))
           for n in ("x.npy", "history.npy"))
print(f"triton-nccl and {b.rsplit('/', 1)[1]}: "
      f"{'same bits' if same else 'DIFFERENT'}")
EOF
  done
  rm -f "$out"/triton-*/x.npy  # large; the comparison is done
done
echo "=== done ($(date +%T))"
