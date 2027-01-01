# Implemented Aboleth Compiler Optimizations

This directory documents every compiler optimization implemented and evaluated
for our multi-GPU Krylov solver workloads (pipelined CG and pipelined BiCGStab
with Aboleth Tier-2 communication). Each document is written to be directly
reusable for papers and presentations: it records the profiling evidence that
motivated the pass, the compiler IR / PTX root cause, the memory-model
correctness proof, the exact C++/MLIR/Python implementation, reproducible
before/after benchmarks, ablation studies, and vector SVG figures.

## Index

| # | Optimization | Pass / Switches | Target | Headline Kernel Gain | Headline Wall-Time Gain (32 H100s) | Write-up & Figures |
|---|---|---|---|---|---|---|
| 01 | **P2P Release-Store Signal & Wide Inline Stores** | `p2p-release-store`, `p2p-wide-inline` (enabled by default in `AbolethLowerP2PPass`) | CUDA NVLink P2P (`LowerP2P.cpp`) | **-15% to -22%** on P2P `broadcast`, `gather`, and `halo_send` kernels | **-1.93%** CG Serena (`-1.46 µs/it`), **-1.80%** BiCGStab Serena (`-2.83 µs/it`), **-1.25%** CG Bump (`-1.18 µs/it`), 100% bitwise `SAME` | [01_p2p_release_store_and_wide_inline.md](01_p2p_release_store_and_wide_inline.md) · [protocol SVG](figures/01_p2p_protocol_before_after.svg) · [results SVG](figures/01_p2p_h100_results.svg) |
| 02 | **P2P Staging Elision (Zero-Copy Direct NVLink Packing)** | `p2p-elide-staging` (enabled by default in `AbolethLowerP2PPass`) | CUDA NVLink P2P (`LowerP2P.cpp`) | **2.4×–2.7× faster** P2P `halo_send_kernel` (`-58%` to `-63%` on Bump); **-38% to -41%** total `kernels: halo` (parity with NCCL GIN); `2 → 0` SASS spills | **-3.21%** BiCGStab Serena (`-4.97 µs/it`), **-1.10%** BiCGStab Queen (`-2.93 µs/it`), **-0.95%** BiCGStab Bump, **-0.93%** CG Serena (on top of #01), 100% bitwise `SAME` | [02_p2p_staging_elision.md](02_p2p_staging_elision.md) · [architecture SVG](figures/02_p2p_staging_before_after.svg) · [results SVG](figures/02_p2p_staging_h100_results.svg) |
| 03 | **P2P Shared-Fence Fan-Out** | `p2p-shared-fence` (enabled by default in `AbolethLowerP2PPass`) | CUDA NVLink P2P (`LowerP2P.cpp`) | **1.74×–2.10× faster** 3-peer P2P broadcast on top of #01 (`6.37 → 3.66 µs` CG, `8.72 → 4.37 µs` BiCGStab; **2.04×–2.50×** total vs. baseline) | **-2.99%** CG Serena (`-2.21 µs/it`), **-2.72%** BiCGStab Serena (`-4.15 µs/it`), **-2.53%** CG Bump (`-2.32 µs/it`), **-2.33%** BiCGStab Bump (`-4.46 µs/it`), 100% bitwise `SAME` | [03_p2p_shared_fence.md](03_p2p_shared_fence.md) · [protocol SVG](figures/03_p2p_shared_fence_before_after.svg) · [results SVG](figures/03_p2p_shared_fence_results.svg) |
| 04 | **RDMA Lazy Cumulative CQE Polling for Inline Sends** | `rdma-lazy-inline-cqe` (`lazy-inline-cqe`, stride `128` slots, enabled by default in `AbolethLowerRDMAPass`) | mlx5 InfiniBand RDMA (`LowerRDMA.cpp`, `aboleth_runtime_internal.h`) | **-13.3% to -13.5%** mean RDMA `leaders` kernel (`35.7 → 30.9 µs` CG, `38.6 → 33.5 µs` BiCGStab; **-35.7%** non-poll iter `32.2 → 20.7 µs`), **-9.6% to -11.0%** total `kernels: allreduce` | **-5.34%** CG Bump (`-4.81 µs/it`), **-5.15%** CG Serena (`-3.56 µs/it`), **-3.54%** BiCGStab Serena (`-5.13 µs/it`), **-6.27%** CG `onekernel` Bump (`-6.25 µs/it`), 10/10 improved, 100% bitwise `SAME` | [04_rdma_lazy_inline_cqe.md](04_rdma_lazy_inline_cqe.md) · [protocol SVG](figures/04_rdma_lazy_cqe_before_after.svg) · [results SVG](figures/04_rdma_lazy_cqe_results.svg) |

## Structure & Conventions

- **`NN_<short_name>.md`** — Self-contained technical write-up for optimization
  `NN` (Motivation, Root Cause & Correctness, Before/After IR & PTX, Compiler
  Implementation, Experimental Evaluation & Ablation, Follow-up).
- **`figures/NN_*.svg`** — Vector SVG figures (embedded in the Markdown and
  directly importable into LaTeX/Inkscape/Keynote/PowerPoint) plus their
  reproducible Python generator (`figures/generate_NN_figures.py`).
- **Backlog of unimplemented ideas:** See [`../OPTIMIZATION_IDEAS.md`](../OPTIMIZATION_IDEAS.md).
- **IR/PTX/SASS inspection tools:** See [`../ir_analysis/README.md`](../ir_analysis/README.md).
