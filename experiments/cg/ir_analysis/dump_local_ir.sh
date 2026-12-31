#!/usr/bin/env bash
# Dump Aboleth Scheduled TTIR, Lowered TTIR, PTX, and SASS locally on 4 GPUs
# and print the compiler scorecard.
#
# Usage (from repo root):
#   experiments/cg/ir_analysis/dump_local_ir.sh [OUT_DIR]
#
# Environment overrides:
#   SOLVER=cg|bicgstab          (default: cg)
#   TRANSPORT=rdma|auto         (default: rdma; auto uses P2P on 1 node)
#   REDUCE=split|rdma           (default: split)
#   FAKE_LSA=2                  (default: 2 -> 2 synthetic nodes on 4 GPUs)
#   NPROCS=4                    (default: 4)
#   MATRIX=poisson2d:24         (default: poisson2d:24)
#   PASSES=""                   (optional ABOLETH_PASSES override, e.g. +vector-wqe-stores)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=${1:-/tmp/aboleth-ir-dump}
SOLVER=${SOLVER:-cg}
TRANSPORT=${TRANSPORT:-rdma}
REDUCE=${REDUCE:-split}
FAKE_LSA=${FAKE_LSA:-2}
NPROCS=${NPROCS:-4}
MATRIX=${MATRIX:-poisson2d:24}
PASSES=${PASSES:-}

case $SOLVER in
  cg)       SCRIPT=$ROOT/experiments/cg/cg_pipelined_aboleth.py ;;
  bicgstab) SCRIPT=$ROOT/experiments/cg/bicgstab_pipelined_aboleth_graph.py ;;
  *) echo "SOLVER must be cg or bicgstab, got $SOLVER" >&2; exit 1 ;;
esac

CACHE="${OUT}-cache"
SOLVE_OUT="${OUT}-solve"
rm -rf "$OUT" "$CACHE" "$SOLVE_OUT"
mkdir -p "$OUT" "$CACHE"

echo "Dumping $SOLVER (TRANSPORT=$TRANSPORT REDUCE=$REDUCE FAKE_LSA=$FAKE_LSA PASSES=${PASSES:-default}) -> $OUT"
(
  export TRITON_CACHE_DIR="$CACHE"
  export TRITON_KERNEL_DUMP=1
  export TRITON_DUMP_DIR="$OUT"
  export ABOLETH_DUMP_SCHEDULED_TTIR=1
  export ABOLETH_CG_TRANSPORT="$TRANSPORT"
  export ABOLETH_CG_REDUCE="$REDUCE"
  export ABOLETH_CG_FAKE_LSA="$FAKE_LSA"
  [[ $TRANSPORT == rdma ]] && export ABOLETH_RDMA_SUBMIT=${ABOLETH_RDMA_SUBMIT:-staged}
  [[ -n $PASSES ]] && export ABOLETH_PASSES="$PASSES"
  "$ROOT/.venv/bin/torchrun" --standalone --master-addr=127.0.0.1 \
    --nproc-per-node "$NPROCS" "$SCRIPT" "$MATRIX" \
    --partition slabs --maxiter 5 --tol 0 --out "$SOLVE_OUT" \
    > "$OUT/stdout.log" 2>&1
)

echo ""
"$ROOT/.venv/bin/python" "$ROOT/experiments/cg/ir_analysis/inspect_aboleth_ir.py" "$OUT"
echo ""
echo "Full dumps saved in $OUT (inspect with ir_analysis/inspect_aboleth_ir.py --scheduled/--lowered/--ptx)."
