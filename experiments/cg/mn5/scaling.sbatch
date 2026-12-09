#!/usr/bin/env bash
#SBATCH --job-name=cg-scaling
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# aCG and the Triton CG on GPUS GPUs (1, 4 or a multiple of 4; 4 per node):
# 10,000 iterations of each for the timing and the x comparison, then
# three 500-iteration Nsight Systems profiles (aCG, Triton with CUDA
# tracing, Triton with NVTX only). Submit from $WORK/code:
#
#   sbatch --nodes=8 --ntasks-per-node=4 --export=ALL,GPUS=32 mn5/scaling.sbatch
#   sbatch --nodes=1 --ntasks-per-node=1 --export=ALL,GPUS=1 mn5/scaling.sbatch
#
# MATRICES_TO_RUN (default all three) picks the matrices, STEPS (default
# "acg triton profile") the parts to run, PROGRAM (default cg_dist.py; or
# cg_graph.py, cg_gin.py, cg_pipelined.py, cg_pipelined_graph.py) the
# Triton solver, written to <np dir>/$TRITON_OUT (default triton,
# triton-graph, triton-gin, triton-pipelined, triton-pipelined_graph). ACG_SOLVER (default acg; or acg-pipelined) picks aCG's
# solver, written to <np dir>/$ACG_OUT{.log,-x.mtx} (default acg,
# acg-pipelined), and the Triton run compares its x with that one.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"

GPUS=${GPUS:?set GPUS}
ITERATIONS=${ITERATIONS:-10000}
PROFILE_ITERATIONS=${PROFILE_ITERATIONS:-500}
STEPS=" ${STEPS:-acg triton profile} "
PROGRAM=${PROGRAM:-cg_dist.py}
# cg_dist.py -> triton, cg_graph.py -> triton-graph, cg_gin.py -> triton-gin
TRITON_OUT=${TRITON_OUT:-triton$(p=${PROGRAM%.py}; [[ $p == cg_dist ]] || echo "-${p#cg_}")}
ACG_SOLVER=${ACG_SOLVER:-acg}
ACG_OUT=${ACG_OUT:-$ACG_SOLVER}
NSYS_FLAGS="--trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --force-overwrite=true"
echo "job $SLURM_JOB_ID: $GPUS GPU(s) on $SLURM_JOB_NODELIST"

acg() {  # acg <iterations> [prefix...]: aCG on GPUS GPUs; x to stdout
  local iterations=$1; shift
  local partition=()
  ((GPUS > 1)) && partition=(--partition="$MATRICES/$m/parts/$m-parts$GPUS.mtx")
  srun --mpi=pmix --ntasks="$GPUS" "$@" "$ACG" --solver "$ACG_SOLVER" --comm nccl \
    "${partition[@]}" --max-iterations "$iterations" --residual-rtol 0 \
    --numfmt %.17g -v "$MATRICES/$m/$m.mtx" "$MATRICES/$m/b.mtx"
}

triton() {  # triton <iterations> [prefix...] -- [cg_dist args...]
  local iterations=$1; shift
  local prefix=()
  while [[ $1 != -- ]]; do prefix+=("$1"); shift; done; shift
  local source=("$MATRICES/$m/parts/$m-parts$GPUS")
  ((GPUS == 1)) && source=("$MATRICES/$m/$m.mtx" --partition slabs)
  srun --ntasks="$GPUS" mn5/rank.sh "${prefix[@]}" python "$PROGRAM" \
    "${source[@]}" --b "$MATRICES/$m/b.mtx" --tol 0 --maxiter "$iterations" "$@"
}

for m in ${MATRICES_TO_RUN:-Serena Bump_2911 Queen_4147}; do
  out=$WORK/results/$m/np$GPUS
  mkdir -p "$out/profile"
  echo "=== $m, $GPUS GPU(s) ($(date +%T))"

  if [[ $STEPS == *" acg "* ]]; then
    acg "$ITERATIONS" > "$out/$ACG_OUT-x.raw" 2> "$out/$ACG_OUT.log"
    echo "aCG ($ACG_SOLVER) exit $?: $(grep -h 'total solver time' "$out/$ACG_OUT.log")"
    # x: the MatrixMarket header, comments and numbers, without the
    # warnings other ranks may print to stdout
    sed -n '/^%%MatrixMarket/,$p' "$out/$ACG_OUT-x.raw" | grep -E '^(%|[-+0-9.eE ]+$)' \
      > "$out/$ACG_OUT-x.mtx" && rm "$out/$ACG_OUT-x.raw"
  fi

  if [[ $STEPS == *" triton "* ]]; then
    triton "$ITERATIONS" -- --acg-x "$out/$ACG_OUT-x.mtx" --out "$out/$TRITON_OUT" \
      > "$out/$TRITON_OUT.log" 2>&1
    echo "Triton ($PROGRAM) exit $?: $(grep -h 'ranks=' "$out/$TRITON_OUT.log")"
  fi

  [[ $STEPS == *" profile "* ]] || continue
  acg "$PROFILE_ITERATIONS" nsys profile $NSYS_FLAGS \
    -o "$out/profile/acg.%q{SLURM_PROCID}" > /dev/null 2> "$out/profile/acg.log"
  echo "aCG profile exit $?"
  triton "$PROFILE_ITERATIONS" nsys profile $NSYS_FLAGS \
    -o "$out/profile/triton.%q{SLURM_PROCID}" -- --nvtx \
    > "$out/profile/triton.log" 2>&1
  echo "Triton profile exit $?: $(grep -h 'ranks=' "$out/profile/triton.log")"
  triton "$PROFILE_ITERATIONS" nsys profile --trace=nvtx --sample=none \
    --cpuctxsw=none --force-overwrite=true \
    -o "$out/profile/triton-nvtx.%q{SLURM_PROCID}" -- --nvtx \
    > "$out/profile/triton-nvtx.log" 2>&1
  echo "Triton NVTX profile exit $?: $(grep -h 'ranks=' "$out/profile/triton-nvtx.log")"

  ls "$out"/profile/*.nsys-rep | xargs -P 16 -I{} sh -c \
    'nsys export -t sqlite -f true -o "${1%.nsys-rep}.sqlite" "$1" > /dev/null 2>&1' _ {}
done
echo "=== done ($(date +%T))"
