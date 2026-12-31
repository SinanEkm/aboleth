#!/usr/bin/env bash
#SBATCH --job-name=aboleth-prof-dump
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00

# Multi-node MareNostrum 5 H100 (sm_90a) analysis job:
#   Part A (DO_DUMP=1):    Dump Scheduled TTIR, Lowered TTIR, PTX, and SASS
#                          for rank 0 (node leader) and rank 1 (non-leader) on
#                          DUMP_MATRIX (default Serena) across CG and BiCGStab,
#                          split and onekernel, then print the compiler scorecard.
#   Part B (DO_PROFILE=1): Run Nsight Systems profiles (500 iters, node-level
#                          CUDA graph traces) for CG and BiCGStab -rr across
#                          MATRICES_TO_RUN, export to SQLite, and write
#                          summary.txt (table + rank-0 timelines).
#
# Submit from $CODE (experiments/cg):
#   sbatch --nodes=4 --ntasks-per-node=4 --output=$LOGS/%x-%j.out \
#     --export=ALL,GPUS=16 ir_analysis/profile_dump_aboleth.sbatch
#   sbatch --nodes=8 --ntasks-per-node=4 --output=$LOGS/%x-%j.out \
#     --export=ALL,GPUS=32 ir_analysis/profile_dump_aboleth.sbatch
set -uo pipefail
CODE=${CODE:-/gpfs/projects/etur02/sekmekcibasi/aboleth/experiments/cg}
[[ -f "$SLURM_SUBMIT_DIR/mn5/env.sh" ]] && CODE=$SLURM_SUBMIT_DIR
source "$CODE/mn5/env.sh"
cd "$CODE"

GPUS=${GPUS:-16}
DO_DUMP=${DO_DUMP:-1}
DO_PROFILE=${DO_PROFILE:-1}
DUMP_MATRIX=${DUMP_MATRIX:-Serena}
PROFILE_ITERS=${PROFILE_ITERS:-500}
BASE_OUT=${BASE_OUT:-$RESULTS/quick-exp/np$GPUS}
DUMP_BASE=$BASE_OUT/h100-dumps
mkdir -p "$DUMP_BASE"

echo "job $SLURM_JOB_ID: GPUS=$GPUS nodes=$SLURM_JOB_NODELIST DO_DUMP=$DO_DUMP DO_PROFILE=$DO_PROFILE ($(date +%T))"

if [[ $DO_DUMP == 1 ]]; then
  echo "================ PART A: H100 IR/PTX/SASS DUMPS ($(date +%T)) ================"
  dump_case() {
    local tag=$1 script=$2 reduce_mode=$3 cfg=$4
    local out_dir=$DUMP_BASE/$tag
    rm -rf "$out_dir"
    mkdir -p "$out_dir/rank0" "$out_dir/rank1"
    echo "--- Dump $tag ($script, REDUCE=$reduce_mode) ($(date +%T)) ---"
    local cfg_args=()
    [[ -s $cfg ]] && cfg_args=(--spmv-configs "$cfg")
    (
      export ABOLETH_CG_REDUCE=$reduce_mode
      srun --ntasks="$GPUS" bash -c '
        source "'"$CODE"'/mn5/env.sh"
        cd "'"$CODE"'"
        if [[ $SLURM_PROCID == 0 || $SLURM_PROCID == 1 ]]; then
          rdir="'"$out_dir"'/rank${SLURM_PROCID}"
          export TRITON_CACHE_DIR="/tmp/aboleth_dump_cache_${SLURM_JOB_ID}_'"$tag"'_r${SLURM_PROCID}"
          rm -rf "$TRITON_CACHE_DIR"
          export TRITON_KERNEL_DUMP=1
          export TRITON_DUMP_DIR="$rdir"
          export ABOLETH_DUMP_SCHEDULED_TTIR=1
          exec mn5/rank.sh python "'"$script"'" "'"$MATRICES/$DUMP_MATRIX/parts/$DUMP_MATRIX-parts$GPUS"'" \
            --b "'"$MATRICES/$DUMP_MATRIX/b.mtx"'" --tol 0 --maxiter 5 \
            '"${cfg_args[*]}"' > "$rdir/stdout.log" 2>&1
        else
          exec mn5/rank.sh python "'"$script"'" "'"$MATRICES/$DUMP_MATRIX/parts/$DUMP_MATRIX-parts$GPUS"'" \
            --b "'"$MATRICES/$DUMP_MATRIX/b.mtx"'" --tol 0 --maxiter 5 \
            '"${cfg_args[*]}"' > /dev/null 2>&1
        fi
      '
    )
    echo "Dump $tag exit $?; rank0 dirs: $(find "$out_dir/rank0" -maxdepth 1 -mindepth 1 -type d | wc -l)"
  }

  dump_case cg-split       cg_pipelined_aboleth.py             split "$BASE_OUT/cg/$DUMP_MATRIX/spmv-configs.json"
  dump_case cg-onekernel   cg_pipelined_aboleth.py             rdma  "$BASE_OUT/cg/$DUMP_MATRIX/spmv-configs.json"
  dump_case bicg-split     bicgstab_pipelined_aboleth_graph.py split "$BASE_OUT/bicgstab/$DUMP_MATRIX/spmv-configs-rr.json"
  dump_case bicg-onekernel bicgstab_pipelined_aboleth_graph.py rdma  "$BASE_OUT/bicgstab/$DUMP_MATRIX/spmv-configs-rr.json"

  python ir_analysis/inspect_aboleth_ir.py "$DUMP_BASE" > "$DUMP_BASE/scorecard.txt" 2>&1
  cat "$DUMP_BASE/scorecard.txt"
fi

if [[ $DO_PROFILE == 1 ]]; then
  echo "================ PART B: NSIGHT PROFILES NP=$GPUS ($(date +%T)) ================"
  for m in ${MATRICES_TO_RUN:-Serena Bump_2911 Queen_4147}; do
    cg_out=$BASE_OUT/cg/$m
    cg_prof=$cg_out/profile
    mkdir -p "$cg_prof"
    echo "--- CG profile $m ($(date +%T)) ---"
    for entry in \
      nccl-nodes:cg_pipelined_graph.py \
      aboleth-nodes:cg_pipelined_aboleth.py \
      aboleth-onekernel-nodes:cg_pipelined_aboleth.py; do
      name=${entry%%:*}
      script=${entry#*:}
      (
        if [[ $name == *-onekernel-* ]]; then export ABOLETH_CG_REDUCE=rdma; fi
        srun --ntasks="$GPUS" mn5/rank.sh nsys profile --trace=cuda,nvtx,osrt \
          --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true \
          -o "$cg_prof/$name.%q{SLURM_PROCID}" python "$script" \
          "$MATRICES/$m/parts/$m-parts$GPUS" --b "$MATRICES/$m/b.mtx" --tol 0 \
          --maxiter "$PROFILE_ITERS" --nvtx --spmv-configs "$cg_out/spmv-configs.json" \
          > "$cg_prof/$name.log" 2>&1
      )
      echo "CG $name profile exit $?: $(grep -h 'ranks=' "$cg_prof/$name.log")"
    done
    ls "$cg_prof"/*.nsys-rep | xargs -P 32 -I{} sh -c \
      'nsys export -t sqlite -f true -o "${1%.nsys-rep}.sqlite" "$1" > /dev/null 2>&1' _ {}
    {
      python profiling/pipelined_profile.py "$cg_prof"
      echo ""
      python profiling/pipelined_profile.py "$cg_prof" --timeline nccl-nodes 0
      echo ""
      python profiling/pipelined_profile.py "$cg_prof" --timeline aboleth-nodes 0
      echo ""
      python profiling/pipelined_profile.py "$cg_prof" --timeline aboleth-onekernel-nodes 0
    } > "$cg_prof/summary.txt" 2>&1
    rm -f "$cg_prof"/*.sqlite
    find "$cg_prof" -name '*.nsys-rep' ! -name '*.0.nsys-rep' -delete

    bg_out=$BASE_OUT/bicgstab/$m
    bg_prof=$bg_out/profile
    mkdir -p "$bg_prof"
    echo "--- BiCGStab profile $m ($(date +%T)) ---"
    for entry in \
      triton-nodes-rr:bicgstab_pipelined_graph.py:node \
      aboleth-nodes-rr:bicgstab_pipelined_aboleth_graph.py:node \
      aboleth-onekernel-nodes-rr:bicgstab_pipelined_aboleth_graph.py:node \
      aboleth-eager-rr:bicgstab_pipelined_aboleth.py:eager; do
      IFS=: read -r name script mode <<< "$entry"
      graph_trace=()
      [[ $mode == node ]] && graph_trace=(--cuda-graph-trace=node)
      (
        if [[ $name == *-onekernel-* ]]; then export ABOLETH_CG_REDUCE=rdma; fi
        srun --ntasks="$GPUS" mn5/rank.sh nsys profile --trace=cuda,nvtx,osrt \
          "${graph_trace[@]}" --sample=none --cpuctxsw=none --force-overwrite=true \
          -o "$bg_prof/$name.%q{SLURM_PROCID}" python "$script" \
          "$MATRICES/$m/parts/$m-parts$GPUS" --b "$MATRICES/$m/b.mtx" --tol 0 \
          --maxiter "$PROFILE_ITERS" --nvtx --spmv-configs "$bg_out/spmv-configs-rr.json" \
          > "$bg_prof/$name.log" 2>&1
      )
      echo "BiCGStab $name profile exit $?: $(grep -h 'ranks=' "$bg_prof/$name.log")"
    done
    ls "$bg_prof"/*.nsys-rep | xargs -P 32 -I{} sh -c \
      'nsys export -t sqlite -f true -o "${1%.nsys-rep}.sqlite" "$1" > /dev/null 2>&1' _ {}
    {
      python profiling/bicgstab_profile.py "$bg_prof"
      echo ""
      python profiling/bicgstab_profile.py "$bg_prof" --timeline triton-nodes-rr 0
      echo ""
      python profiling/bicgstab_profile.py "$bg_prof" --timeline aboleth-nodes-rr 0
      echo ""
      python profiling/bicgstab_profile.py "$bg_prof" --timeline aboleth-onekernel-nodes-rr 0
    } > "$bg_prof/summary.txt" 2>&1
    rm -f "$bg_prof"/*.sqlite
    find "$bg_prof" -name '*.nsys-rep' ! -name '*.0.nsys-rep' -delete
  done
fi

echo "================ ALL DONE ($(date +%T)) ================"
