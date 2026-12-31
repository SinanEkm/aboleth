# Aboleth Compiler IR & Multi-Node Profile Analysis Tools

Self-contained scripts for inspecting what Aboleth compiles our CG and BiCGStab
communication kernels into—without having to read raw PTX by hand—and for
pairing compiler output with multi-node Nsight Systems timelines.

## Recommended 4-Level Inspection Workflow

1. **Nsight Systems timeline** (`profiling/pipelined_profile.py`,
   `profiling/bicgstab_profile.py`): find *which* kernel or idle gap actually
   sits on the critical path.
2. **Level 1 — Scheduled TTIR (`--scheduled`)**: ~35 lines of high-level MLIR
   right after Aboleth's planning/scheduling passes (`aboleth.post_inline`,
   `aboleth.post_signal`, `aboleth.submit {batchSize = ...}`, `aboleth.poll`).
   Shows whether passes fired, batched, or elided ops.
3. **Level 2 — Lowered TTIR (`--lowered`)**: structured MLIR right after
   `aboleth-lower-rdma` / `aboleth-lower-p2p` with Python variable names and
   `scf.while` / `tt.atomic_rmw` / `tt.store` / `ttg.barrier` ops intact—far
   more readable than PTX.
4. **Level 3 — Compiler scorecard (default mode) & PTX/SASS (`--ptx`)**:
   automatically summarizes atomics, barriers, spin-loops, `%clock64` reads,
   system-scope stores/loads, scalar WQE stores, and SASS register spills
   (`LDL`/`STL`).

---

## Files in This Folder

| File | Purpose |
|---|---|
| `dump_local_ir.sh` | One-command local 4-GPU dump runner (`TRITON_KERNEL_DUMP=1`, `ABOLETH_DUMP_SCHEDULED_TTIR=1`) that compiles CG or BiCGStab with a fresh Triton cache and prints the scorecard. |
| `inspect_aboleth_ir.py` | Scorecard and IR/PTX inspector for any local or MareNostrum 5 dump directory. |
| `profile_dump_aboleth.sbatch` | MareNostrum 5 Slurm job that dumps H100 (`sm_90a`) IR/PTX/SASS for rank 0 (node leader) and rank 1 (non-leader) and runs Nsight Systems profiles (`500` iterations, `--cuda-graph-trace=node`). |

---

## Usage

### 1. Dump and inspect locally (4 GPUs)

Run from the repository root:

```bash
# Default: CG, staged RDMA lowering, 2 synthetic nodes (FAKE_LSA=2), split reduction
experiments/cg/ir_analysis/dump_local_ir.sh /tmp/aboleth-ir-rdma

# Local P2P lowering (NVLink within 1 node)
TRANSPORT=auto experiments/cg/ir_analysis/dump_local_ir.sh /tmp/aboleth-ir-p2p

# BiCGStab with one-kernel reduction (ABOLETH_CG_REDUCE=rdma)
SOLVER=bicgstab REDUCE=rdma experiments/cg/ir_analysis/dump_local_ir.sh /tmp/aboleth-ir-bicg-onekernel

# Compare an Aboleth compiler pass flag (e.g. +vector-wqe-stores)
PASSES=+vector-wqe-stores experiments/cg/ir_analysis/dump_local_ir.sh /tmp/aboleth-ir-wqe
```

Available environment overrides for `dump_local_ir.sh`:
- `SOLVER=cg|bicgstab` (default: `cg`)
- `TRANSPORT=rdma|auto` (default: `rdma`; `rdma` defaults to `ABOLETH_RDMA_SUBMIT=staged`)
- `REDUCE=split|rdma` (default: `split`)
- `FAKE_LSA=2` (default: `2`, creating synthetic multi-node groups on 1 machine)
- `NPROCS=4` (default: `4`)
- `MATRIX=poisson2d:24` (default: `poisson2d:24`)
- `PASSES=""` (optional `ABOLETH_PASSES` string, e.g. `+vector-wqe-stores`)

### 2. Inspect any dump directory (local or downloaded from MN5)

```bash
# Compact compiler scorecard across all communication kernels:
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-rdma

# Include non-communication kernels (SpMV, updates, dots) and show full paths:
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-rdma --all --paths

# Level 1: Scheduled TTIR (~35 lines, before RDMA/P2P lowering):
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-rdma \
  --scheduled allreduce2_leaders_kernel

# Level 2: Lowered TTIR (comm/sync ops only, or add --full for the whole IR):
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-rdma \
  --lowered allreduce2_leaders_kernel --limit 1
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-p2p \
  --lowered allreduce2_broadcast_kernel --limit 1
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-p2p \
  --lowered halo_send_kernel --full --limit 1

# Level 3: Key PTX instructions (or add --full for complete PTX):
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-rdma \
  --ptx allreduce2_leaders_kernel --limit 1
```

#### Scorecard columns
- `transport`: `RDMA(CAS)` = RDMA Atomic Compare-And-Swap signal (`0x11`),
  `RDMA(WR)` = RDMA write signal, `P2P(EXCH)` = NVLink `atomic_rmw exch, release, sys`
  signal, `P2P` = wait-only / acquire load.
- `atm`: total `atom.*` instructions in PTX.
- `bar`: `bar.sync` barriers.
- `whl`: `scf.while` spin-wait loops in Lowered TTIR.
- `clk`: `%clock64` timer reads (CQE timeout polling).
- `stS` / `ldS`: system-scope (`*.sys`) stores and loads.
- `ldV`: `ld.volatile` loads.
- `stW`: predicated scalar WQE `st.global.b32/b64` stores.
- `spl`: SASS register spills (`LDL` / `STL`).

### 3. Reproduce multi-node H100 (`sm_90a`) dumps & Nsight profiles on MareNostrum 5

Submit from `/gpfs/projects/etur02/sekmekcibasi/aboleth/experiments/cg`:

```bash
# 4 nodes (16 H100 GPUs): H100 IR/PTX/SASS dumps + Nsight Systems profiles
sbatch --nodes=4 --ntasks-per-node=4 \
  --output=/gpfs/projects/etur02/sekmekcibasi/cg-logs/prof-np16-%j.out \
  --export=ALL,GPUS=16 ir_analysis/profile_dump_aboleth.sbatch

# Dumps only (fast, ~2 min) or profiles only:
sbatch --nodes=4 --ntasks-per-node=4 \
  --output=/gpfs/projects/etur02/sekmekcibasi/cg-logs/dump-np16-%j.out \
  --export=ALL,GPUS=16,DO_DUMP=1,DO_PROFILE=0 ir_analysis/profile_dump_aboleth.sbatch
```

Download the dumps and profile summaries to your local machine (skipping large `.cubin`/`.llir`/`.ttgir` files):

```bash
rsync -av --include='*/' --include='stdout.log' --include='*.ttir' \
  --include='*.ptx' --include='*.sass' --include='scorecard.txt' \
  --include='summary.txt' --exclude='*' \
  koc037305@alogin1.bsc.es:/gpfs/projects/etur02/sekmekcibasi/cg-results/quick-exp/np16/h100-dumps/ \
  ./h100-dumps-np16/

python experiments/cg/ir_analysis/inspect_aboleth_ir.py ./h100-dumps-np16
```

To inspect exported Nsight Systems profiles directly (before deleting `.sqlite` files, or on rank-0 `.nsys-rep` traces exported locally):

```bash
python experiments/cg/profiling/pipelined_profile.py <cg_profile_dir>
python experiments/cg/profiling/pipelined_profile.py <cg_profile_dir> --timeline aboleth-nodes 0

python experiments/cg/profiling/bicgstab_profile.py <bicgstab_profile_dir>
python experiments/cg/profiling/bicgstab_profile.py <bicgstab_profile_dir> --timeline aboleth-nodes-rr 0
```
