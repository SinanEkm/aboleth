#!/usr/bin/env bash
#SBATCH --job-name=bicgstab-compare
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# Pipelined BiCGStab on GPUS GPUs (1, 4 or a multiple of 4; 4 per node), on
# the same nodes in one job, for each matrix. VARIANT (default rr; "rr
# plain" runs both, on the same nodes) picks
# aCG's acg-pipelined-bicgstab-rr, with residual replacement every 100
# iterations up to iteration 1000 (and Triton's, with the same defaults),
# or with VARIANT=plain acg-pipelined-bicgstab (Triton with
# ACG_BICGSTAB_RR_PERIOD=0). Outputs, with SUFFIX "-rr" or "":
#
#   acgbicg$SUFFIX-2s   SC'26 artifact aCG, --comm nccl (the allreduces on
#                       the compute stream)
#   acgbicg$SUFFIX-3s   the same with --comm nccl-split: the allreduces on a
#                       third, highest-priority stream, on a communicator
#                       split from the main one
#   acgbicg-rr-graph-2s, acgbicg-rr-graph-3s (VARIANT=rr only)
#                       acg-pipelined-bicgstab-rr-graph, the same aCG solver
#                       with each iteration and each residual replacement
#                       replayed as a CUDA graph: the artifact's source with
#                       mn5/acg-bicgstab-graph.patch, built by
#                       mn5/build_acg_graph.sh into ACG_GRAPH_BIN
#   triton-bicgstab$SUFFIX, triton-bicgstab$SUFFIX-graph
#                       bicgstab_pipelined.py and bicgstab_pipelined_graph.py
#   triton-bicgstab-aboleth$SUFFIX, triton-bicgstab-aboleth$SUFFIX-graph
#                       bicgstab_pipelined_aboleth.py and its graph version
#                       (the same solver with Aboleth Tier 2 communication)
#
# The four Triton runs share one SpMV tuning (the first writes
# spmv-configs$SUFFIX.json, the others read it), so NCCL and Aboleth sum in
# the same order; the job checks that they give the same bits, eager
# against eager and graph against graph, then deletes their x.npy.
#
# MATRICES_TO_RUN=heart12 runs the cardiac matrix (139.6M rows) from the
# dataset in env.sh instead, with aCG's default b = 1 (inputs below).
#
# The baseline aCG has no BiCGStab, so aCG here is the SC'26 artifact's
# build (aCG 5ff8adb, NVHPC 25.5), run as pipelined_compare.sbatch runs it.
# "check" (not in the default STEPS) runs the patched binary's eager and
# graph solvers, 2- and 3-stream, twice each for each of CHECK_ITERATIONS
# ("5 10 150": before rounding is amplified, and past the replacement at
# 100), and prints their final residuals.
#
# STEPS (default "time converge"): "time" runs ITERATIONS (1,000, as the
# artifact's PIPE-BICGSTAB runs) iterations of each with no stopping test,
# into <np dir>/bicgstab/<name>.log (Triton also <name>/); "converge" runs
# the 2-stream aCG and the Triton graph version to ||r|| < TOL ||r0||
# (1e-9), at most MAXITER (10,000) iterations, into <name>-tol.log, and
# with VARIANT=rr also the Triton graph version replacing every 100
# iterations with no upper limit (ACG_BICGSTAB_RR_MAXIT=0;
# <name>-nocap-tol); "profile" takes
# Nsight Systems traces of PROFILE_ITERATIONS (500) iterations, one report
# per rank (not on 1 GPU), of the solvers in PROFILE_SOLVERS (default
# "acg acg-graph triton": eager aCG, graph aCG, both Triton versions; add
# "aboleth" for the Aboleth versions, "aboleth-inplace" for them with
# ABOLETH_CG_STREAMS=0). SKIP_ACG=1 leaves out the aCG timing
# runs, INPLACE=1 adds the Aboleth versions with ABOLETH_CG_STREAMS=0,
# REUSE=1 those with ABOLETH_CG_REUSE=4, NOREUSE=1 those with
# ABOLETH_CG_REUSE=1, ONEKERNEL=1 those with ABOLETH_CG_REDUCE=rdma, and
# OUT_TAG=-x writes to $RESULTS/<matrix>/np<GPUS>/bicgstab-x. The artifact's acg-cuda writes no x, so its runs
# are compared by their residuals. Outputs go to $RESULTS (env.sh; default
# $WORK/results). Submit from $CODE (default $WORK/code):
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
STEPS=${STEPS//:/ }  # or colon-separated
VARIANTS=${VARIANT:-rr}
for VARIANT in $VARIANTS; do
  [[ $VARIANT == rr || $VARIANT == plain ]] || { echo "VARIANT must be rr and/or plain" >&2; exit 1; }
done
ARTIFACT=${ARTIFACT:-/gpfs/scratch/etur02/koc037305/sc26-artifact-v4}
ACG_GRAPH_BIN=${ACG_GRAPH_BIN:-$WORK/acg-graph/bin/acg-cuda}
PROFILE_SOLVERS=" ${PROFILE_SOLVERS:-acg acg-graph triton} "  # or colon-separated
PROFILE_SOLVERS=${PROFILE_SOLVERS//:/ }
CHECK_ITERATIONS=${CHECK_ITERATIONS:-"5 10 150"}
NSYS=$(command -v nsys)  # from env.sh's CUDA; the artifact's subshell purges modules
NSYS_ACG="--trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --force-overwrite=true"
echo "job $SLURM_JOB_ID: $GPUS GPU(s) on $SLURM_JOB_NODELIST, variants $VARIANTS"

inputs() {  # aCG's and Triton's inputs for matrix $m on $GPUS GPUs
  if [[ $m == heart12 ]]; then
    # aCG's binary matrix, the dataset's partitions and aCG's default
    # b = 1 (env.sh; pieces from partition_heart.sbatch).
    ACG_INPUT=(--binary "$HEART_MATRIX")
    PARTITION_FILE=$(printf "%s/heart12_uniform_backward_dt0100_fe_A_rcm_%04d_parts.mtx" \
      "$CARDIAC/partitions" "$GPUS")
    [[ -f $PARTITION_FILE ]] || PARTITION_FILE=$HEART/${PARTITION_FILE##*/}
    TRITON_SOURCE=("$HEART/heart12-parts$GPUS")
    TRITON_B=ones
  else
    ACG_INPUT=("$MATRICES/$m/$m.mtx" "$MATRICES/$m/b.mtx")
    PARTITION_FILE=$MATRICES/$m/parts/$m-parts$GPUS.mtx
    TRITON_SOURCE=("$MATRICES/$m/parts/$m-parts$GPUS")
    ((GPUS == 1)) && TRITON_SOURCE=("$MATRICES/$m/$m.mtx" --partition slabs)
    TRITON_B=$MATRICES/$m/b.mtx
  fi
}

acg() {  # acg <comm args> <iterations> <rtol> [prefix...]: artifact aCG
  # (ACG_BIN and SOLVER, if set, pick another binary and solver)
  local comm=$1 iterations=$2 rtol=$3; shift 3
  local partition=()
  ((GPUS > 1)) && partition=(--partition="$PARTITION_FILE")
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
      "${ACG_BIN:-$ARTIFACT/bin/acg-cuda}" --solver "${SOLVER:-$ACG_SOLVER}" \
      $comm "${partition[@]}" --max-iterations "$iterations" \
      --residual-rtol "$rtol" --numfmt %.17g -v "${ACG_INPUT[@]}"
  )
}
COMM_2S="--comm nccl"
COMM_3S="--comm nccl-split"

triton() {  # triton <program> <iterations> <tol> [prefix...] -- [cg_dist args...]
  local program=$1 iterations=$2 tol=$3; shift 3
  local prefix=()
  while [[ $1 != -- ]]; do prefix+=("$1"); shift; done; shift
  srun --ntasks="$GPUS" mn5/rank.sh "${prefix[@]}" python "$program" \
    "${TRITON_SOURCE[@]}" --b "$TRITON_B" --tol "$tol" --maxiter "$iterations" "$@"
}

for m in ${MATRICES_TO_RUN:-Serena Bump_2911 Queen_4147}; do
 inputs
 for VARIANT in $VARIANTS; do
  case $VARIANT in
    rr) SUFFIX=-rr; ACG_SOLVER=acg-pipelined-bicgstab-rr; unset ACG_BICGSTAB_RR_PERIOD ;;
    plain) SUFFIX=; ACG_SOLVER=acg-pipelined-bicgstab; export ACG_BICGSTAB_RR_PERIOD=0 ;;
  esac
  PROGRAMS=(triton-bicgstab$SUFFIX:bicgstab_pipelined.py
            triton-bicgstab$SUFFIX-graph:bicgstab_pipelined_graph.py
            triton-bicgstab-aboleth$SUFFIX:bicgstab_pipelined_aboleth.py
            triton-bicgstab-aboleth$SUFFIX-graph:bicgstab_pipelined_aboleth_graph.py)
  # INPLACE=1: also the Aboleth versions with their launches on the
  # caller's stream (ABOLETH_CG_STREAMS=0), as before the side streams.
  [[ ${INPLACE:-0} == 1 ]] && PROGRAMS+=(
    triton-bicgstab-aboleth-inplace$SUFFIX:bicgstab_pipelined_aboleth.py
    triton-bicgstab-aboleth-inplace$SUFFIX-graph:bicgstab_pipelined_aboleth_graph.py)
  # REUSE=1: also the Aboleth versions with declared reuse on the halo
  # send (ABOLETH_CG_REUSE=4: four send buffers per slot).
  [[ ${REUSE:-0} == 1 ]] && PROGRAMS+=(
    triton-bicgstab-aboleth-reuse$SUFFIX:bicgstab_pipelined_aboleth.py
    triton-bicgstab-aboleth-reuse$SUFFIX-graph:bicgstab_pipelined_aboleth_graph.py)
  # NOREUSE=1: also the Aboleth versions without declared reuse on the halo
  # send (ABOLETH_CG_REUSE=1: explicitly off).
  [[ ${NOREUSE:-0} == 1 ]] && PROGRAMS+=(
    triton-bicgstab-aboleth-noreuse$SUFFIX:bicgstab_pipelined_aboleth.py
    triton-bicgstab-aboleth-noreuse$SUFFIX-graph:bicgstab_pipelined_aboleth_graph.py)
  # ONEKERNEL=1: also the Aboleth versions whose reduction is one kernel
  # over a second, all-RDMA World (ABOLETH_CG_REDUCE=rdma).
  [[ ${ONEKERNEL:-0} == 1 ]] && PROGRAMS+=(
    triton-bicgstab-aboleth-onekernel$SUFFIX:bicgstab_pipelined_aboleth.py
    triton-bicgstab-aboleth-onekernel$SUFFIX-graph:bicgstab_pipelined_aboleth_graph.py)
  ACG_NAME=acgbicg$SUFFIX
  out=$RESULTS/$m/np$GPUS/bicgstab${OUT_TAG:-}
  prof=$out/profile
  mkdir -p "$prof"
  echo "=== $m, $GPUS GPU(s), $ACG_SOLVER ($(date +%T))"

  if [[ $STEPS == *" check "* && $VARIANT == rr ]]; then
    for n in $CHECK_ITERATIONS; do
      for s in 2s 3s; do
        comm=COMM_${s^^}
        for solver in $ACG_SOLVER $ACG_SOLVER $ACG_SOLVER-graph $ACG_SOLVER-graph; do
          log=$out/check-$solver-$s-$n.log
          ACG_BIN=$ACG_GRAPH_BIN SOLVER=$solver acg "${!comm}" "$n" 0 > /dev/null 2> "$log"
          echo "check $solver $s exit $?: $(grep -hE '^ *(iterations|residual 2-norm):' "$log" | tr -s ' ' | tr '\n' ' ')"
        done
      done
    done
  fi

  if [[ $STEPS == *" time "* ]]; then
    for s in 2s 3s; do
      [[ ${SKIP_ACG:-0} == 1 ]] && break
      comm=COMM_${s^^}
      acg "${!comm}" "$ITERATIONS" 0 > /dev/null 2> "$out/$ACG_NAME-$s.log"
      echo "$ACG_NAME-$s exit $?: $(grep -h 'total solver time' "$out/$ACG_NAME-$s.log")"
      [[ $VARIANT == rr ]] || continue
      ACG_BIN=$ACG_GRAPH_BIN SOLVER=$ACG_SOLVER-graph \
        acg "${!comm}" "$ITERATIONS" 0 > /dev/null 2> "$out/$ACG_NAME-graph-$s.log"
      echo "$ACG_NAME-graph-$s exit $?: $(grep -h 'total solver time' "$out/$ACG_NAME-graph-$s.log")"
    done
    rm -f "$out/spmv-configs$SUFFIX.json"
    for entry in "${PROGRAMS[@]}"; do
      name=${entry%%:*}
      (if [[ $name == *-inplace* ]]; then export ABOLETH_CG_STREAMS=0; fi
       if [[ $name == *-reuse* ]]; then export ABOLETH_CG_REUSE=4; fi
       if [[ $name == *-noreuse* ]]; then export ABOLETH_CG_REUSE=1; fi
       if [[ $name == *-onekernel* ]]; then export ABOLETH_CG_REDUCE=rdma; fi
       triton "${entry#*:}" "$ITERATIONS" 0 -- \
         --spmv-configs "$out/spmv-configs$SUFFIX.json" --out "$out/$name" \
         > "$out/$name.log" 2>&1)
      echo "$name exit $?: $(grep -h 'ranks=' "$out/$name.log")"
    done
    grep -h "aboleth peers" "$out/triton-bicgstab-aboleth$SUFFIX.log" | head -1 | cut -c1-200
    for pair in "" -graph -inplace -inplace-graph -reuse -reuse-graph \
        -noreuse -noreuse-graph -onekernel -onekernel-graph; do
      kind=${pair#-inplace}
      kind=${kind#-reuse}
      kind=${kind#-noreuse}
      kind=${kind#-onekernel}
      a=$out/triton-bicgstab$SUFFIX$kind
      b=$out/triton-bicgstab-aboleth${pair%"$kind"}$SUFFIX$kind
      [[ -s $a/x.npy && -s $b/x.npy ]] || continue
      python - "$a" "$b" <<'PY'
import sys
import numpy as np
a, b = sys.argv[1:3]
same = all(np.array_equal(np.load(f"{a}/{n}"), np.load(f"{b}/{n}"))
           for n in ("x.npy", "history.npy"))
print(f"{a.rsplit('/', 1)[1]} and {b.rsplit('/', 1)[1]}: "
      f"{'same bits' if same else 'DIFFERENT'}")
PY
    done
    rm -f "$out"/triton-bicgstab*/x.npy  # large; the comparison is done
  fi

  if [[ $STEPS == *" converge "* ]]; then
    acg "$COMM_2S" "$MAXITER" "$TOL" > /dev/null 2> "$out/$ACG_NAME-2s-tol.log"
    echo "$ACG_NAME-2s to $TOL exit $?: $(grep -hE 'total solver time|iterations:|residual 2-norm' "$out/$ACG_NAME-2s-tol.log" | tr -s ' ' | tr '\n' ' ')"
    if [[ $VARIANT == rr ]]; then
      ACG_BIN=$ACG_GRAPH_BIN SOLVER=$ACG_SOLVER-graph \
        acg "$COMM_2S" "$MAXITER" "$TOL" > /dev/null 2> "$out/$ACG_NAME-graph-2s-tol.log"
      echo "$ACG_NAME-graph-2s to $TOL exit $?: $(grep -hE 'total solver time|iterations:|residual 2-norm' "$out/$ACG_NAME-graph-2s-tol.log" | tr -s ' ' | tr '\n' ' ')"
    fi
    name=triton-bicgstab$SUFFIX-graph-tol
    triton bicgstab_pipelined_graph.py "$MAXITER" "$TOL" -- \
      --out "$out/$name" > "$out/$name.log" 2>&1
    echo "$name exit $?: $(grep -h 'ranks=' "$out/$name.log")"
    if [[ $VARIANT == rr ]]; then
      name=triton-bicgstab$SUFFIX-graph-nocap-tol
      (export ACG_BICGSTAB_RR_MAXIT=0
       triton bicgstab_pipelined_graph.py "$MAXITER" "$TOL" -- \
         --out "$out/$name" > "$out/$name.log" 2>&1)
      echo "$name exit $?: $(grep -h 'ranks=' "$out/$name.log")"
    fi
  fi

  [[ $STEPS == *" profile "* ]] && ((GPUS > 1)) || continue
  for s in 2s 3s; do
    comm=COMM_${s^^}
    if [[ $PROFILE_SOLVERS == *" acg "* ]]; then
      acg "${!comm}" "$PROFILE_ITERATIONS" 0 "$NSYS" profile $NSYS_ACG \
        -o "$prof/$ACG_NAME-$s.%q{OMPI_COMM_WORLD_RANK}" > /dev/null 2> "$prof/$ACG_NAME-$s.log"
      echo "$ACG_NAME-$s profile exit $?"
    fi
    [[ $VARIANT == rr && $PROFILE_SOLVERS == *" acg-graph "* ]] || continue
    ACG_BIN=$ACG_GRAPH_BIN SOLVER=$ACG_SOLVER-graph \
      acg "${!comm}" "$PROFILE_ITERATIONS" 0 "$NSYS" profile $NSYS_ACG --cuda-graph-trace=node \
      -o "$prof/$ACG_NAME-graph-$s.%q{OMPI_COMM_WORLD_RANK}" > /dev/null 2> "$prof/$ACG_NAME-graph-$s.log"
    echo "$ACG_NAME-graph-$s profile exit $?"
  done
  # The Triton solvers: NCCL GIN (triton-*) and Aboleth (aboleth-*), eager
  # and graph (traced node by node), sharing the time step's SpMV tuning
  # (or the first profiled run's).
  # aboleth-inplace: the Aboleth versions with ABOLETH_CG_STREAMS=0.
  for kind in triton aboleth aboleth-inplace; do
    [[ $PROFILE_SOLVERS == *" $kind "* ]] || continue
    eager=bicgstab_pipelined.py graph=bicgstab_pipelined_graph.py
    [[ $kind == aboleth* ]] && eager=bicgstab_pipelined_aboleth.py \
      graph=bicgstab_pipelined_aboleth_graph.py
    for run in eager:$eager nodes:$graph; do
      name=$kind-${run%%:*}$SUFFIX
      graph_trace=()
      [[ ${run%%:*} == nodes ]] && graph_trace=(--cuda-graph-trace=node)
      (if [[ $kind == *-inplace ]]; then export ABOLETH_CG_STREAMS=0; fi
       triton "${run#*:}" "$PROFILE_ITERATIONS" 0 nsys profile \
         --trace=cuda,nvtx,osrt "${graph_trace[@]}" --sample=none --cpuctxsw=none \
         --force-overwrite=true -o "$prof/$name.%q{SLURM_PROCID}" -- --nvtx \
         --spmv-configs "$out/spmv-configs$SUFFIX.json" > "$prof/$name.log" 2>&1)
      echo "$name profile exit $?: $(grep -h 'ranks=' "$prof/$name.log")"
    done
  done
  ls "$prof"/*.nsys-rep | xargs -P 16 -I{} sh -c \
    'nsys export -t sqlite -f true -o "${1%.nsys-rep}.sqlite" "$1" > /dev/null 2>&1' _ {}
 done
done
echo "=== done ($(date +%T))"
