#!/usr/bin/env bash
#SBATCH --job-name=pipelined-compare
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# Pipelined CG on GPUS GPUs (1, 4 or a multiple of 4; 4 per node), on the
# same nodes in one job, for each matrix:
#
#   acg-2s       baseline aCG, --solver acg-pipelined --comm nccl (two
#                streams: compute, and the copy of gamma to the host)
#   acgpcg-2s    SC'26 artifact aCG, --solver acg-pipelined-preconditioned
#                --preconditioner 0 --comm nccl (two streams)
#   acgpcg-3s    the same with --comm nccl-split --allreduce-cta 1
#                --p2p-cta 8, as the artifact's PIPE-PCG-nccl-split: the
#                allreduce on a third stream, the allreduce and the halo on
#                communicators split from the main one. (The CUDA build
#                ignores the two CTA options: the split communicators get
#                maxCTAs 2 and 4.)
#   triton       cg_pipelined_graph.py
#
# STEPS (default "time profile"): "time" runs ITERATIONS (10,000)
# iterations of each and writes <np dir>/<name>{.log,-x.mtx} (Triton:
# triton-pipelined-graph-c/); "profile" takes Nsight Systems traces of
# PROFILE_ITERATIONS (500) iterations, one report per rank, into
# <np dir>/profile-pipelined/: aCG with CUDA, NVTX and OS-runtime tracing,
# Triton with each CUDA graph node traced (triton-nodes) and with whole
# graphs (triton-graphs); not on 1 GPU. The artifact's acg-cuda writes no x
# (see acgpcg below), so its runs are checked by their residual. Submit
# from $WORK/code:
#
#   sbatch --nodes=8 --ntasks-per-node=4 --export=ALL,GPUS=32 mn5/pipelined_compare.sbatch
#   sbatch --nodes=1 --ntasks-per-node=1 --gpus-per-node=1 --export=ALL,GPUS=1 mn5/pipelined_compare.sbatch
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"

GPUS=${GPUS:?set GPUS}
ITERATIONS=${ITERATIONS:-10000}
PROFILE_ITERATIONS=${PROFILE_ITERATIONS:-500}
STEPS=" ${STEPS:-time profile} "
ARTIFACT=${ARTIFACT:-/gpfs/scratch/etur02/koc037305/sc26-artifact-v4}
NSYS=$(command -v nsys)  # from env.sh's CUDA; the artifact's subshell purges modules
NSYS_ACG="--trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --force-overwrite=true"
echo "job $SLURM_JOB_ID: $GPUS GPU(s) on $SLURM_JOB_NODELIST"

acg() {  # acg <iterations> [prefix...]: baseline aCG; x to stdout
  local iterations=$1; shift
  local partition=()
  ((GPUS > 1)) && partition=(--partition="$MATRICES/$m/parts/$m-parts$GPUS.mtx")
  srun --mpi=pmix --ntasks="$GPUS" "$@" "$ACG" --solver acg-pipelined --comm nccl \
    "${partition[@]}" --max-iterations "$iterations" --residual-rtol 0 \
    --numfmt %.17g -v "$MATRICES/$m/$m.mtx" "$MATRICES/$m/b.mtx"
}

acgpcg() {  # acgpcg <comm args> <iterations> [prefix...]: artifact aCG
  local comm=$1 iterations=$2; shift 2
  local partition=()
  ((GPUS > 1)) && partition=(--partition="$MATRICES/$m/parts/$m-parts$GPUS.mtx")
  (
    # The artifact's environment (NVHPC 25.5, HPC-X Open MPI and its NCCL).
    module purge >/dev/null 2>&1
    module use /apps/ACC/NVIDIA-HPC-SDK/25.5/modulefiles >/dev/null 2>&1
    module load nvhpc-hpcx-cuda12/25.5 >/dev/null 2>&1
    pkgs=$HOME/pkgs
    export LD_LIBRARY_PATH=$pkgs/metis-32-5.1.0/lib:$pkgs/petsc-32-3.21.5/lib:$pkgs/hypre-32-2.31.0/lib:$LD_LIBRARY_PATH
    export OMP_NUM_THREADS=16
    # shellcheck disable=SC2086
    # The artifact's acg-cuda ends its solve with cudaGetLastError(), which
    # on some ranks returns a stale error: those ranks exit 1 without
    # writing x, and mpirun then kills the rest (and their profiles). The
    # sh wrapper keeps every rank's exit status at 0.
    mpirun -np "$GPUS" --map-by "ppr:$((GPUS < 4 ? GPUS : 4)):node" --bind-to none \
      -x LD_LIBRARY_PATH -x OMP_NUM_THREADS "$@" \
      /bin/sh -c '"$0" "$@"; exit 0' \
      "$ARTIFACT/bin/acg-cuda" --solver acg-pipelined-preconditioned \
      --preconditioner 0 $comm "${partition[@]}" --max-iterations "$iterations" \
      --residual-rtol 0 --numfmt %.17g -v "$MATRICES/$m/$m.mtx" "$MATRICES/$m/b.mtx"
  )
}
COMM_2S="--comm nccl"
COMM_3S="--comm nccl-split --allreduce-cta 1 --p2p-cta 8"

triton() {  # triton <iterations> [prefix...] -- [cg_dist args...]
  local iterations=$1; shift
  local prefix=()
  while [[ $1 != -- ]]; do prefix+=("$1"); shift; done; shift
  local source=("$MATRICES/$m/parts/$m-parts$GPUS")
  ((GPUS == 1)) && source=("$MATRICES/$m/$m.mtx" --partition slabs)
  srun --ntasks="$GPUS" mn5/rank.sh "${prefix[@]}" python cg_pipelined_graph.py \
    "${source[@]}" --b "$MATRICES/$m/b.mtx" --tol 0 --maxiter "$iterations" "$@"
}

keep_x() {  # keep_x <raw> <mtx>: the MatrixMarket part of aCG's stdout
  sed -n '/^%%MatrixMarket/,$p' "$1" | grep -E '^(%|[-+0-9.eE ]+$)' > "$2" && rm "$1"
}

for m in ${MATRICES_TO_RUN:-Serena Bump_2911 Queen_4147}; do
  out=$WORK/results/$m/np$GPUS
  prof=$out/profile-pipelined
  mkdir -p "$prof"
  echo "=== $m, $GPUS GPU(s) ($(date +%T))"

  if [[ $STEPS == *" time "* ]]; then
    acg "$ITERATIONS" > "$out/acg-2s-x.raw" 2> "$out/acg-2s.log"
    echo "acg-2s exit $?: $(grep -h 'total solver time' "$out/acg-2s.log")"
    keep_x "$out/acg-2s-x.raw" "$out/acg-2s-x.mtx"
    for s in 2s 3s; do
      comm=COMM_${s^^}
      acgpcg "${!comm}" "$ITERATIONS" > "$out/acgpcg-$s-x.raw" 2> "$out/acgpcg-$s.log"
      echo "acgpcg-$s exit $?: $(grep -h 'total solver time' "$out/acgpcg-$s.log")"
      rm -f "$out/acgpcg-$s-x.raw"  # no x (see acgpcg)
    done
    triton "$ITERATIONS" -- --acg-x "$out/acg-2s-x.mtx" \
      --out "$out/triton-pipelined-graph-c" > "$out/triton-pipelined-graph-c.log" 2>&1
    echo "triton exit $?: $(grep -h 'ranks=' "$out/triton-pipelined-graph-c.log")"
  fi

  [[ $STEPS == *" profile "* ]] && ((GPUS > 1)) || continue
  acg "$PROFILE_ITERATIONS" nsys profile $NSYS_ACG \
    -o "$prof/acg-2s.%q{SLURM_PROCID}" > /dev/null 2> "$prof/acg-2s.log"
  echo "acg-2s profile exit $?"
  for s in 2s 3s; do
    comm=COMM_${s^^}
    acgpcg "${!comm}" "$PROFILE_ITERATIONS" "$NSYS" profile $NSYS_ACG \
      -o "$prof/acgpcg-$s.%q{OMPI_COMM_WORLD_RANK}" > /dev/null 2> "$prof/acgpcg-$s.log"
    echo "acgpcg-$s profile exit $?"
  done
  triton "$PROFILE_ITERATIONS" nsys profile --trace=cuda,nvtx,osrt \
    --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true \
    -o "$prof/triton-nodes.%q{SLURM_PROCID}" -- --nvtx > "$prof/triton-nodes.log" 2>&1
  echo "triton-nodes profile exit $?: $(grep -h 'ranks=' "$prof/triton-nodes.log")"
  triton "$PROFILE_ITERATIONS" nsys profile --trace=cuda,nvtx,osrt \
    --cuda-graph-trace=graph --sample=none --cpuctxsw=none --force-overwrite=true \
    -o "$prof/triton-graphs.%q{SLURM_PROCID}" -- --nvtx > "$prof/triton-graphs.log" 2>&1
  echo "triton-graphs profile exit $?: $(grep -h 'ranks=' "$prof/triton-graphs.log")"

  ls "$prof"/*.nsys-rep | xargs -P 16 -I{} sh -c \
    'nsys export -t sqlite -f true -o "${1%.nsys-rep}.sqlite" "$1" > /dev/null 2>&1' _ {}
done
echo "=== done ($(date +%T))"
