#!/usr/bin/env bash
#SBATCH --job-name=bicgstab-compare
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# Pipelined BiCGStab on GPUS GPUs (1, 4 or a multiple of 4; 4 per node), on
# the same nodes in one job, for each matrix:
#
#   acgbicg-2s   SC'26 artifact aCG, --solver acg-pipelined-bicgstab
#                --comm nccl (the allreduces on the compute stream)
#   acgbicg-3s   the same with --comm nccl-split: the allreduces on a third,
#                highest-priority stream, on a communicator split from the
#                main one
#   triton-bicgstab, triton-bicgstab-graph
#                bicgstab_pipelined.py and bicgstab_pipelined_graph.py
#
# The baseline aCG has no BiCGStab, so aCG here is the SC'26 artifact's
# build (aCG 5ff8adb, NVHPC 25.5), run as pipelined_compare.sbatch runs it.
#
# STEPS (default "time converge"): "time" runs ITERATIONS (1,000, as the
# artifact's PIPE-BICGSTAB runs) iterations of each with no stopping test,
# into <np dir>/bicgstab/<name>.log (Triton also <name>/); "converge" runs
# acgbicg-2s and triton-bicgstab-graph to ||r|| < TOL ||r0|| (1e-9), at
# most MAXITER (10,000) iterations, into <name>-tol.log; "profile" takes
# Nsight Systems traces of PROFILE_ITERATIONS (500) iterations, one report
# per rank (not on 1 GPU). The artifact's acg-cuda writes no x, so its runs
# are compared by their residuals. Submit from $WORK/code:
#
#   sbatch --nodes=8 --ntasks-per-node=4 --export=ALL,GPUS=32 mn5/bicgstab_compare.sbatch
#   sbatch --nodes=1 --ntasks-per-node=1 --gpus-per-node=1 --export=ALL,GPUS=1 mn5/bicgstab_compare.sbatch
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"

GPUS=${GPUS:?set GPUS}
ITERATIONS=${ITERATIONS:-1000}
TOL=${TOL:-1e-9}
MAXITER=${MAXITER:-10000}
PROFILE_ITERATIONS=${PROFILE_ITERATIONS:-500}
STEPS=" ${STEPS:-time converge} "
ARTIFACT=${ARTIFACT:-/gpfs/scratch/etur02/koc037305/sc26-artifact-v4}
NSYS=$(command -v nsys)  # from env.sh's CUDA; the artifact's subshell purges modules
NSYS_ACG="--trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --force-overwrite=true"
echo "job $SLURM_JOB_ID: $GPUS GPU(s) on $SLURM_JOB_NODELIST"

acg() {  # acg <comm args> <iterations> <rtol> [prefix...]: artifact aCG
  local comm=$1 iterations=$2 rtol=$3; shift 3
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
    # The sh wrapper keeps every rank's exit status at 0 (see
    # pipelined_compare.sbatch: a stale cudaGetLastError() at the end of
    # the solve makes some ranks exit 1, and mpirun would kill the rest).
    # shellcheck disable=SC2086
    mpirun -np "$GPUS" --map-by "ppr:$((GPUS < 4 ? GPUS : 4)):node" --bind-to none \
      -x LD_LIBRARY_PATH -x OMP_NUM_THREADS "$@" \
      /bin/sh -c '"$0" "$@"; exit 0' \
      "$ARTIFACT/bin/acg-cuda" --solver acg-pipelined-bicgstab \
      $comm "${partition[@]}" --max-iterations "$iterations" \
      --residual-rtol "$rtol" --numfmt %.17g -v "$MATRICES/$m/$m.mtx" "$MATRICES/$m/b.mtx"
  )
}
COMM_2S="--comm nccl"
COMM_3S="--comm nccl-split"

triton() {  # triton <program> <iterations> <tol> [prefix...] -- [cg_dist args...]
  local program=$1 iterations=$2 tol=$3; shift 3
  local prefix=()
  while [[ $1 != -- ]]; do prefix+=("$1"); shift; done; shift
  local source=("$MATRICES/$m/parts/$m-parts$GPUS")
  ((GPUS == 1)) && source=("$MATRICES/$m/$m.mtx" --partition slabs)
  srun --ntasks="$GPUS" mn5/rank.sh "${prefix[@]}" python "$program" \
    "${source[@]}" --b "$MATRICES/$m/b.mtx" --tol "$tol" --maxiter "$iterations" "$@"
}
PROGRAMS=(triton-bicgstab:bicgstab_pipelined.py
          triton-bicgstab-graph:bicgstab_pipelined_graph.py)

for m in ${MATRICES_TO_RUN:-Serena Bump_2911 Queen_4147}; do
  out=$WORK/results/$m/np$GPUS/bicgstab
  prof=$out/profile
  mkdir -p "$prof"
  echo "=== $m, $GPUS GPU(s) ($(date +%T))"

  if [[ $STEPS == *" time "* ]]; then
    for s in 2s 3s; do
      comm=COMM_${s^^}
      acg "${!comm}" "$ITERATIONS" 0 > /dev/null 2> "$out/acgbicg-$s.log"
      echo "acgbicg-$s exit $?: $(grep -h 'total solver time' "$out/acgbicg-$s.log")"
    done
    for entry in "${PROGRAMS[@]}"; do
      name=${entry%%:*}
      triton "${entry#*:}" "$ITERATIONS" 0 -- --out "$out/$name" > "$out/$name.log" 2>&1
      echo "$name exit $?: $(grep -h 'ranks=' "$out/$name.log")"
    done
  fi

  if [[ $STEPS == *" converge "* ]]; then
    acg "$COMM_2S" "$MAXITER" "$TOL" > /dev/null 2> "$out/acgbicg-2s-tol.log"
    echo "acgbicg-2s to $TOL exit $?: $(grep -hE 'total solver time|iterations:' "$out/acgbicg-2s-tol.log" | tr '\n' ' ')"
    triton bicgstab_pipelined_graph.py "$MAXITER" "$TOL" -- \
      --out "$out/triton-bicgstab-graph-tol" > "$out/triton-bicgstab-graph-tol.log" 2>&1
    echo "triton-bicgstab-graph to $TOL exit $?: $(grep -h 'ranks=' "$out/triton-bicgstab-graph-tol.log")"
  fi

  [[ $STEPS == *" profile "* ]] && ((GPUS > 1)) || continue
  for s in 2s 3s; do
    comm=COMM_${s^^}
    acg "${!comm}" "$PROFILE_ITERATIONS" 0 "$NSYS" profile $NSYS_ACG \
      -o "$prof/acgbicg-$s.%q{OMPI_COMM_WORLD_RANK}" > /dev/null 2> "$prof/acgbicg-$s.log"
    echo "acgbicg-$s profile exit $?"
  done
  triton bicgstab_pipelined_graph.py "$PROFILE_ITERATIONS" 0 nsys profile \
    --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    --force-overwrite=true -o "$prof/triton-nodes.%q{SLURM_PROCID}" -- --nvtx \
    > "$prof/triton-nodes.log" 2>&1
  echo "triton-nodes profile exit $?: $(grep -h 'ranks=' "$prof/triton-nodes.log")"
  ls "$prof"/*.nsys-rep | xargs -P 16 -I{} sh -c \
    'nsys export -t sqlite -f true -o "${1%.nsys-rep}.sqlite" "$1" > /dev/null 2>&1' _ {}
done
echo "=== done ($(date +%T))"
