# Handoff: multi-GPU Triton CG, compared against aCG

Read this first if you continue the CG work in `experiments/cg/`. Every result
so far, with an explanation of each, is in `RESULTS.md`; keep it updated
when new results come in. Last updated 2026-12-08.

## The goal

A multi-GPU conjugate gradient written in Triton (with PyTorch for setup and
`torch.distributed` for communication) that follows aCG's CUDA CG
(`acg-cuda --solver acg`) kernel for kernel, and is **compared against aCG,
which is the baseline**. Every result we report is a comparison with aCG on
the same matrix, the same right-hand side and the same partition. Later the
communication moves to Aboleth, the compiler this repo is about.

## Where things stand

| Phase | What | Status |
|---|---|---|
| 0 | aCG multi-GPU baseline (1, 2, 4 GPUs) | done: fixed-iteration and converged runs, tables below |
| 1 | `partition.py`: per-rank matrix pieces and halo plans, cached | done, checked against aCG |
| 2 | `triton-acg-dist` (`cg_dist.py`): multi-GPU Triton CG over NCCL | done: correct against aCG; **does not scale yet** (host overhead, see Phase 2 result) |
| — | profiles (Bump, 4 A100s) and scaling to 32 H100s on MareNostrum 5 | done, asked for by the user: `RESULTS.md` sections 6 and 7 |
| — | CUDA-graph variant (`cg_graph.py`) and an NCCL device API test (`nccl_device/`) | done, asked for by the user: `RESULTS.md` section 8, `NOTES.md` |
| — | NCCL GIN variant (`cg_gin.py`, `gin/`): GPU-initiated halo and reductions through NCCL's device API | done, asked for by the user: `RESULTS.md` sections 9 and 10, `NOTES.md`. Correct to 32 GPUs; after the section 10 changes (hierarchical `putValue` reductions, overlapped host sync) 15% faster than aCG on Serena at 32 H100s, within 2% on Bump, 10% slower on Queen |
| — | Pipelined CG (`cg_pipelined.py`): aCG's `--solver acg-pipelined` with NCCL GIN communication, no CUDA graph | done, asked for by the user: `RESULTS.md` section 11. Correct to 32 GPUs against aCG's pipelined solver; as fast on 1 GPU; CPU-bound at about 175–215 µs from 16 H100s on, 1.23–1.66× slower than aCG's pipelined solver on 32 (after the v2 eager fixes) |
| — | Pipelined CG with CUDA graphs (`cg_pipelined_graph.py`): each pass of `cg_pipelined.py` replayed as a graph, convergence test on the GPU | done, asked for by the user: `RESULTS.md` section 12. Same bits as the eager solver; faster than aCG's pipelined solver at every point (0–8% on 1–4 GPUs, 9–25% on 16–32 H100s; 85.4 / 106.8 / 138.8 µs against 113.9 / 127.0 / 171.4 on 32) |
| — | Profiles of the pipelined solvers, and aCG with three streams (`--comm nccl-split`) | done, asked for by the user: `RESULTS.md` section 12 (2026-12-09). Triton wins because aCG's 2-stream loop runs its allreduce on the compute stream before the SpMV; the artifact's 3-stream PCG overlaps it but its host sync idles the GPU. Traces in `~/matrices/<m>/profile-pipelined/` |
| — | Pipelined BiCGStab (`bicgstab_pipelined.py`, `bicgstab_pipelined_graph.py`): the SC'26 aCG's `acg-pipelined-bicgstab` (not `-rr`) with NCCL GIN, eager and CUDA-graph | done, asked for by the user: `RESULTS.md` section 13 (2026-12-09). Graph and eager give the same bits; residuals agree with aCG's in size (BiCGStab amplifies rounding, so the tests check early history, iterations within 25% and x). The graph version is faster than the faster of aCG 2-/3-stream at every point, 5–19% on 16–32 H100s (1,000-iteration runs); the baseline aCG has no BiCGStab, so aCG is the artifact's build. Since section 14 (asked for by the user) it follows `acg-pipelined-bicgstab-rr` by default (`ACG_BICGSTAB_RR_PERIOD=0` for the plain solver): replacement does not reduce the iteration-count spread or reach 1e-9 (not even in 60,000 iterations on 32 GPUs), and aCG's cap at iteration 1000 lets the residual gap reopen; the graph version stays 2–19% faster than aCG `-rr` on 16–32 GPUs. Section 15 (asked for by the user: a fairer comparison and profiles; rewritten 2026-12-16 for aCG's own `acg-pipelined-bicgstab-rr-graph` from `~/repos/aCG`, built in the MN5 home `~/acg-graph-new`): graph against graph Triton is 3–14% faster at 11 of 12 points (tie on Bump at 32; Triton numbers from earlier jobs, its MN5 venv `~/repos/aboleth` is gone), eager against eager it is faster on 1 GPU and 11–57% slower from 16 on; aCG's 2-stream graph is slower than its eager |
| 3 | comparison and benchmark harness against aCG, with per-phase timings | **next; needs the user's go-ahead** |
| 4 | optimizations (see below), then Aboleth | not started |

The user approves each phase before it starts. Phases 0, 1 and 2 were
approved and are finished. Ask before starting Phase 3 or any fix for the
host overhead.

The user's decisions (2026-11-26):

1. Communication goes over **NCCL via `torch.distributed`** first, matching
   aCG's `--comm nccl`.
2. Partitions come from **aCG's `mtxpartition`** (METIS), and the same file
   goes to aCG (`--partition=FILE`) and to `partition.py`, so both solvers
   split the matrix identically.
3. **Aboleth** comes only after the multi-GPU Triton CG is verified correct
   against aCG.

Phases 0–2, the graph and GIN variants were merged to `main` in PR #4
(commit `1665886` and before); section 10's results are on `main`.
`cg_pipelined.py` is committed on `main` (`0691e6a`, not pushed);
`cg_pipelined_graph.py` is on `main` too (`8967ed3`, not pushed); the
2-/3-stream comparison and profiles (`mn5/pipelined_compare.sbatch`,
`profiling/pipelined_profile.py`) are not committed yet. Commit and push only when the
user asks, and commit straight to `main` (no new branch) unless the user
says otherwise.

## Machine and environment

- One node: 4 × A100-SXM4-40GB, every pair connected by NVLink (NV4). 256 CPU
  cores, 503 GB RAM.
- Python: `.venv/bin/python` in the repo root (torch 2.13 + cu126, NCCL
  2.29.3, editable Triton in `third_party/triton`). The system `python` has
  no torch. pytest is not installed; the tests use `unittest`.
- aCG source: `~/repos/aCG`. Binary: `~/repos/aCG/build-a100/acg-cuda`
  (MPI, NCCL and METIS; no NVSHMEM; built without the profiling that would
  split solver time into SpMV, halo and allreduce, so that breakdown prints
  zeros).
- Run aCG with this environment:

  ```bash
  export LD_LIBRARY_PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/25.9/cuda/13.0/targets/x86_64-linux/lib \
         OMPI_MCA_pml=ob1 OMPI_MCA_osc=pt2pt OMP_NUM_THREADS=16
  mpirun -np 4 --bind-to none -x LD_LIBRARY_PATH -x OMPI_MCA_pml -x OMPI_MCA_osc -x OMP_NUM_THREADS \
    ~/repos/aCG/build-a100/acg-cuda --solver acg --comm nccl \
    --partition=$HOME/matrices/Serena/parts/Serena-parts4.mtx \
    --max-iterations 10000 --residual-rtol 0 --numfmt %.17g -v \
    ~/matrices/Serena/Serena.mtx ~/matrices/Serena/Serena-fixed-10000/b.mtx > x.mtx 2> acg.log
  ```

  Rank 0 writes the global x, in global row order, to stdout. aCG writes x
  only when it converges, or when every tolerance is 0 (then it runs exactly
  `--max-iterations`). With a tolerance it did not meet, it exits nonzero and
  writes nothing.
- `mtxpartition` is built at `~/repos/aCG/build-mtxpartition/mtxpartition`.
  Its CMakeLists leaves out `acg/prefixsum.c`, so the stock build fails to
  link. It was linked by hand with that file added; aCG's sources are
  unchanged. The one-line upstream fix is to add `../acg/prefixsum.c` to
  `mtxpartition/CMakeLists.txt`.

## Data

The matrices and outputs live under `~/matrices/`, not in the repo:

| Matrix | Rows | Nonzeros (both triangles) | Read time (`.mtx`) |
|---|---|---|---|
| `Serena/Serena.mtx` | 1,391,349 | 64,531,701 | ~16 s |
| `Bump_2911/Bump_2911.mtx` | 2,911,419 | 127,729,899 | ~30 s |
| `Queen_4147/Queen_4147.mtx` | 4,147,110 | 329,499,284 | ~78–115 s |

- `Bump_2911/Bump_2911.mtx` is a symbolic link to
  `/DATA/sekmekcibasi23/sc26-ae-suitesparse-mtx/mtx/Bump_2911.mtx` (identical
  to SuiteSparse's archive). The SuiteSparse download host (`*.r2.dev`) is
  blocked from this machine; look under `/DATA/sekmekcibasi23` for other
  matrices before downloading. Bump's converged runs use tol 1e-2, as Queen's.
- `<m>/<m>-fixed-10000/b.mtx`: the right-hand side b = A·1 (`%.17g`) used by
  every run so far. The exact solution is x = 1.
- `<m>/parts/<m>-parts{2,4}.mtx`: mtxpartition partition vectors. Parts are
  numbered from 1; aCG and `partition.read_partition` both subtract 1.
  The 16- and 32-part files (`<m>-parts{16,32}.mtx`) are here too; their
  `partition.py` caches only on MareNostrum 5 (`$WORK/matrices/<m>/parts/`).
- `<m>/parts/<m>-parts{2,4}/`: `partition.py`'s cache, `rank{r}.npz` plus
  `meta.json` (Serena about 760 MB, Queen about 3.8 GB). Load these; do not
  re-read the `.mtx`.
- `<m>/acg-mgpu/`: aCG multi-GPU runs, `np{N}-nccl[-tol*].log` and
  `x-np{N}-nccl[-tol*].mtx`.
- `<m>/acg-pipelined/`: aCG `--solver acg-pipelined`, 10,000 iterations on
  1, 2, 4 GPUs (`np{N}-fixed.log`, `x-np{N}-fixed.mtx`). The Triton
  pipelined runs against it are in `<m>/triton-mgpu/`
  (`np{N}-fixed-pipelined*`, and `np{N}-fixed-pipelined-graph*` for the
  graph version). Loading Queen's `.mtx` for 1 GPU takes about 18 minutes.
- `<m>/profile-pipelined/np{4,16,32}/`: Nsight Systems reports of the
  pipelined solvers (see RESULTS.md section 12), one per rank, with
  `summary.txt`; np32 has the `.nsys-rep` files only (the SQLite exports
  are on MareNostrum 5).
- `<m>/<m>-fixed-10000/`, `*-compare-3way*`, and
  `~/matrices/{fixed-10000-*,compare-*-3way*}.json`: the earlier single-GPU
  comparisons (aCG against `triton` and `triton-acg`).

## Files in `experiments/cg/`

| File | What it is |
|---|---|
| `cg.py` | Single-GPU driver. Arms `triton` (fused, 5 launches per iteration) and `triton-acg` (aCG's kernel sequence one for one). Also SpMV tuning (`tune_spmv`, `tuned_config`) and `run()`. |
| `kernels.py` | Triton CSR SpMV `spmv_dot_kernel` (optional fused dot product), reduction and fused-arm kernels, `spmv_candidates`. |
| `acg_kernels.py` | aCG's kernels in Triton: grid-stride `dot` (partials then `kernels.reduce`), `daxpy_alpha`, `daxpy_minus_alpha`, `daypx_beta`. Grid of 2 programs per SM × 1024 threads, which is what aCG's occupancy query gives on an A100 (216 × 1024). |
| `compare_acg.py` | Single-GPU comparison: runs aCG as a subprocess (`--comm none`) and the Triton arms on the same b, then reports iterations, the residual the solver stopped on, the recomputed true residual, the error against x = 1, time and x differences. |
| `matrices.py` | `CsrMatrix` (int64 row pointers, int32 columns, float64 values), Poisson generators, MatrixMarket reader. `load(spec, device="cpu")` gives a host CSR. |
| `partition.py` | **Phase 1.** Splits a matrix by a partition file into per-rank `Part`s, checks them, and caches them. `partition.load(dir, rank, device)` reads one rank. |
| `cg_dist.py` | **Phase 2.** `triton-acg-dist`: one process per GPU under `torchrun`; `Halo` (pack kernel + grouped `batch_isend_irecv` on a comm stream), `Spmv` (inner, then outer with accumulate), `solve` (aCG's iteration), distributed true residual and error, gather of x. `--acg-x` reports the x difference against aCG; `--nvtx` names each step of an iteration for nsys (3% slower, off by default). |
| `profiling/` | Analysis of Nsight Systems traces: `iters.py` (iterations, launches paired with GPU work), `compare.py` (aCG and Triton per step), `nvtx_only.py` (Triton host time per NVTX range), `scaling.py` (MareNostrum 5 tables: time per iteration, x difference, profile breakdown). See `RESULTS.md` sections 6 and 7. |
| `mn5/` | MareNostrum 5 jobs: `env.sh` (modules, venv, NCCL), `rank.sh` (torch rank variables from Slurm), `partition.sbatch` (caches, CPU queue), `check.sbatch` (tests and aCG on one node), `scaling.sbatch` (both solvers, timed and profiled, on `GPUS` GPUs). Work directory `/gpfs/scratch/etur02/koc037305/cg-scaling/`; aCG built there in `acg-build/` from `~/repos/aCG/aCG-main` (identical to the local aCG; its METIS in `~/opt` needs `-lm`). `acc_debug` takes one job per user at a time; 1 GPU needs `--gpus-per-node=1`. Open MPI's UCX prints a version warning on stdout, so `scaling.sbatch` filters aCG's x. |
| `cg_graph.py` | `cg_dist.py`'s solver with each iteration captured once as a CUDA graph and replayed (same kernels, NCCL calls and order; bit for bit the same results). Reuses `cg_dist.main`, which now takes the solve function, its warm-up and the solver name. |
| `test_cg_graph.py` | `cg_graph.py` bit for bit against `cg_dist.py`: 1 rank in process, 2 and 4 ranks under torchrun. |
| `nccl_device/` | `devapi_test.cu` (NCCL device API: properties, LSA and GIN exchanges checked and timed against host-issued NCCL), `build.sh`, `mn5.sbatch`. Results in `NOTES.md`. |
| `cg_gin.py` | The CUDA-graph solver with GPU-initiated communication: Triton kernels send the halo (LSA stores within a node, GIN puts between nodes) and reduce the dot products (hierarchical LSA + inter-node `putValue` butterfly across uniform multi-node layouts, flat butterfly for single-node/1-GPU-per-node powers of two, else all-to-all) through NCCL's device API. `Exchange` holds the symmetric window, the device communicator and the neighbour table (cleaned up via `close_exchanges`). Reuses `cg_dist.main`. |
| `test_cg_gin.py` | `cg_gin.py`: 1 rank bit for bit against `cg_dist.py` (eager and graph); 2 and 4 ranks through `test_cg_dist.SeveralRanksTest` with `program = "cg_gin.py"`. Needs `gin/build.sh` first. |
| `gin/` | Triton bridge to NCCL's device API: `nccl_triton.cu` (device wrappers including `putValue`, built to bitcode), `nccl_host.cu` (setup/teardown and pinned-flag wait, built to `libnccl_triton_host.so`), `nccl_triton.py` (Triton externs and `Comm`), `build.sh` (prefers Triton's bundled clang++ with CUDA >= 12.8, nvcc), `test_exchange.py`; MareNostrum 5 jobs `mn5.sbatch` (exchange test), `check.sbatch` (cg_gin against cg_dist across nodes), `profile.sbatch` with `kernel_times.py`. |
| `cg_pipelined.py` | aCG's pipelined CG (`--solver acg-pipelined`): one reduction of (r·r, w·r) per pass, the fused six-vector update in one kernel (its γ_prev/α_prev alternate between two slot pairs, since Triton has no grid sync), cg_gin's halo and pair versions of its reductions (`allreduce2_*`). Issued kernel by kernel, no CUDA graph. The halo of w waits for the pass's reduction (a put has no matching receive; see the docstring). Reuses `cg_dist.main`. |
| `test_cg_pipelined.py` | `cg_pipelined.py` against a PyTorch transcription of aCG's pipelined CG: 1 rank in process; 2, 3, 4 ranks under torchrun. |
| `cg_pipelined_graph.py` | `cg_pipelined.py` with each pass a CUDA graph (two, for even and odd passes, since ghost slots, channels and the γ_prev/α_prev pairs alternate). A `check_kernel` makes the convergence test on the GPU and the update skips itself once it says stop; halo epochs come from device counters. Leaves the shared `Exchange` where an eager solve would. |
| `mn5/pipelined_compare.sbatch` | On MN5, one job per GPU count: baseline aCG pipelined (2-stream), the SC'26 artifact's pipelined PCG with `--comm nccl` and `--comm nccl-split` (3-stream), and `cg_pipelined_graph.py`; 10,000-iteration timings and 500-iteration Nsight traces. The artifact binary needs its own environment (NVHPC 25.5 HPC-X module, `~/pkgs` libraries), set in a subshell; it exits 1 on some ranks without writing x (a stale `cudaGetLastError()`), so the script masks its exit status. |
| `profiling/pipelined_profile.py` | Per-iteration breakdown of those traces (front, SpMV, tail, GPU idle, kernel time by category, host blocking), and `--timeline` for one iteration of one rank. |
| `test_cg_pipelined_graph.py` | `test_cg_pipelined`'s tests on the graph solver, plus bit-for-bit equality with `cg_pipelined.py` on 1 and 4 ranks. |
| `mn5/check_pipelined.sbatch` | `cg_pipelined.py` across nodes (64³ Poisson, slabs and scattered) against that reference; on one node it runs `test_cg_pipelined`, `test_cg_pipelined_graph` and `test_cg_gin` first; `PROGRAM=cg_pipelined_graph.py` checks the graph version. `mn5/scaling.sbatch` takes `ACG_SOLVER=acg-pipelined` and `PROGRAM=cg_pipelined.py`. |
| `bicgstab_pipelined.py` | The SC'26 aCG's pipelined BiCGStab with residual replacement (`acgsolvercuda_solve_pipelined_bicgstab_rr`; every 100 iterations up to 1000, `ACG_BICGSTAB_RR_PERIOD`/`_MAXIT` override, period 0 = plain `acgsolvercuda_solve_pipelined_bicgstab`; the replacement's halos go through z's window region, each followed by a one-value allreduce, and it is a third CUDA graph): two fused kernels per iteration (steps 1–5 with R1's dots, steps 8–11 with R2's), aCG's one-thread β/α/ρ update folded into the first with (α, ρ) alternating between slot pairs, z and w each in the NCCL window with their ghosts, GIN allreduces of up to 8 values, halo epochs and the pass counter in device counters. `solve(..., graph=True)` captures two graphs (one per parity). Its own `Exchange` and `close_exchanges`. |
| `bicgstab_pipelined_graph.py` | Entry point for `bicgstab_pipelined.solve(graph=True)`, with a warm-up that compiles eagerly and then captures. |
| `test_bicgstab_pipelined.py` | Both against a PyTorch transcription of aCG's pipelined BiCGStab (Poisson and an upwinded convection–diffusion matrix written to a temporary `.mtx`), graph bit for bit against eager, zero right-hand side and a lucky breakdown, replacement periods 100, 5, 7 (capped) and 0; 2, 3, 4 ranks under torchrun with a period of 10. Its docstrings give the measured rounding spread that sets the tolerances. |
| `mn5/acg-bicgstab-graph.patch`, `mn5/build_acg_graph.sh` | `build_acg_graph.sh` builds an aCG source tree given as `ACG_SRC` (section 15: `~/repos/aCG`, with its own graph solver) with the artifact's environment and `marenostrum5.patch`. Without `ACG_SRC` it applies the earlier patch, superseded by aCG's own solver, which adds `acg-pipelined-bicgstab-rr-graph` (each iteration and each replacement captured once and replayed as CUDA graphs, node priorities kept, the host waiting on an external event after the scalar copy, an untimed warm-up graph solve) to a copy of the SC'26 artifact's aCG, built with the artifact's environment into `$WORK/acg-graph/bin/acg-cuda`; the artifact is only read. |
| `profiling/bicgstab_profile.py` | Per-iteration breakdown of the BiCGStab traces (wall and median wall, GPU idle, kernel time by category, host syncs, launches), using `pipelined_profile.py`'s loader; `--timeline` for one iteration of one rank. |
| `mn5/bicgstab_compare.sbatch` | On MN5, one job per GPU count: the artifact's `acg-pipelined-bicgstab` with `--comm nccl` and `--comm nccl-split`, the patched binary's `-rr-graph` (both, for `VARIANT=rr`), and both Triton versions, 1,000 iterations (`STEPS=time`), for `VARIANT` `rr` (default), `plain` or `"rr plain"` (same nodes); `converge` (to `TOL`, at most `MAXITER`) and `profile` steps. `mn5/check_pipelined.sbatch` takes `PROGRAM` (a list) and `REFERENCE=test_bicgstab_pipelined` for the cross-node check. |
| `NOTES.md` | Questions and answers along the way (why Triton's NCCL calls cost more, how to cut that cost, NCCL GIN on both machines). |
| `test_cg_dist.py` | 1 rank bit for bit against `triton-acg`; 2 and 4 ranks (torchrun subprocesses, slabs and scattered rows) against it to rounding. Run `cd experiments/cg && ../../.venv/bin/python -m unittest -v test_cg_dist`. |
| `test_partition.py` | `unittest` tests for `partition.py`. Run `cd experiments/cg && ../../.venv/bin/python -m unittest -v test_partition`. |

Modules import each other by bare name (`import kernels`), so run scripts from
`experiments/cg` or with it on the path. The pip package `kernels` in `.venv`
has the same name; the `pyproject.toml` `[tool.basedpyright]` section makes
editors resolve the local one (see "Other open items").

## How aCG runs CG on several GPUs

The source is `~/repos/aCG/acg/cgcuda.c`, `acgsolvercuda_solvempi`
(~lines 398–1108). The multi-GPU parts:

- **Processes.** One MPI rank per GPU. Rank 0 reads the matrix, partitions its
  rows (METIS, or `--partition` file), and sends each rank its piece
  (`acgsymcsrmatrix_partition`, then scatter).
- **Local numbering** (`acg/graph.c`, `acggraph_partition`): interior rows
  (owned, no neighbour owned elsewhere), then border rows (owned, with one),
  each in increasing global order, then ghosts. Ghosts are grouped by owning
  rank in increasing rank order, and in increasing global order within a group.
- **Local matrix** (`acg/symcsrmatrix.c`, `acgsymcsrmatrix_dsymv_init`):
  `A` is owned × owned, in full (both triangles) CSR. `O` covers rows and
  columns from `borderrowoffset` onwards and holds border × ghost entries
  (its ghost rows are empty).
- **Halo** (`acg/graph.c`, `acggraph_halo`; `acg/halo.c`): to each neighbour
  in increasing rank order, send the border rows adjacent to it, in global
  order. They arrive contiguously in that neighbour's ghost range. For
  `--comm nccl`: a pack kernel, then `ncclGroupStart`, one
  `ncclRecv`/`ncclSend` per neighbour, `ncclGroupEnd`, all on a separate
  `commstream`.
- **One iteration** (`cgcuda.c` ~846–1000):
  1. On `commstream`: wait for the "p ready" event, pack, start the halo.
     Meanwhile, on the main stream: `t = A p` (owned block).
  2. Halo end; record an event on `commstream`; the main stream waits for it;
     then `t += O p` (border rows, with β = 1).
  3. `pdott = p·t` over owned entries, then `ncclAllReduce` in place, in
     device memory, on the main stream.
  4. `rnrm2sqr_prev = rnrm2sqr` (device-to-device copy).
  5. `daxpy_minus_alpha`: r −= (rr/pt)·t.
  6. `rnrm2sqr = r·r` over owned entries, then `ncclAllReduce`.
  7. Event; `copystream` waits on it, then an async device-to-host copy of
     rr into pinned memory.
  8. `daxpy_alpha`: x += (rr_prev/pt)·p.
  9. `daypx_beta`: p = (rr/rr_prev)·p + r; record "p ready".
  10. Synchronize `copystream`; on the host, stop if √rr < rtol·‖r0‖.

  Dot products and vector updates cover owned entries only; p is the only
  vector with ghosts.
- Other aCG solvers, for Phase 4: `--solver acg-pipelined` (one allreduce per
  iteration) and `acg-device` (one persistent cooperative kernel using
  NVSHMEM; not built here, and not reproducible in Triton, which cannot
  synchronize a whole grid inside a kernel).

## Phase 1 result: `partition.py` matches aCG

`partition.py` reproduces the numbering, the `A` and `O` blocks and the halo
plan above. Each `Part` holds `interior`, `border`, `ghosts`,
`global_index` (local row to global row; owned rows first, then ghosts),
`inner` (owned × owned), `outer` (border rows × columns numbered from the first
border row; multiply it by `v[interior:]`) and `halo` (`neighbours`,
`send_counts`, `send_index`, `recv_counts`; ghosts from `neighbours[i]` land
at `owned + recv_offsets[i]`).

Checks done:

- Every split is verified before saving: send and receive lists pair up, and
  a simulated distributed SpMV equals the global one (5e-16 on Serena, 1e-17
  on Queen).
- **Each rank's halo send count, receive count and number of messages equal
  aCG's own log** (the `rank N sends/receives … B/it` lines, at 8 bytes per
  double) for Serena and Queen at 2 and 4 parts: all 12 rank layouts.
- The unit tests pass. A reordered send list and a corrupted matrix value
  are both caught by `check`.

## Baseline: aCG numbers to compare against

Bump_2911's baseline (same procedure) is in `RESULTS.md` sections 1 and 3,
which hold every matrix's numbers with explanations.

All runs use b = A·1 from `<m>-fixed-10000/b.mtx`, x0 = 0, `--comm nccl`,
and the partition files above. The 1-GPU rows are the earlier `--comm none`
runs. Error is ‖x − 1‖/‖1‖. "x diff" is ‖x − x_aCG,1GPU‖/‖x_aCG,1GPU‖.

**Exactly 10,000 iterations** (`--residual-rtol 0 --max-iterations 10000`):

| Matrix | GPUs | µs/iter | Speedup | Residual ‖r‖/‖b‖ | Error | x diff |
|---|---|---|---|---|---|---|
| Serena | 1 | 823.7 | 1.00 | 9.709e-7 | 8.144e-2 | — |
| Serena | 2 | 478.0 | 1.72 | 1.025e-6 | 8.144e-2 | 9.9e-6 |
| Serena | 4 | 294.3 | 2.80 | 1.025e-6 | 8.144e-2 | 1.0e-5 |
| Queen | 1 | 3842 | 1.00 | 5.819e-2 | 0.9408 | — |
| Queen | 2 | 2020 | 1.90 | 6.219e-2 | 0.9408 | 8.1e-4 |
| Queen | 4 | 1055 | 3.64 | 6.498e-2 | 0.9408 | 4.7e-4 |

**Converged** (`--max-iterations 100000`; Serena `--residual-rtol 1e-9`,
Queen `1e-2`):

| Matrix | GPUs | Iterations | µs/iter | Speedup (solve time) | Residual ‖r‖/‖b‖ | Error | x diff |
|---|---|---|---|---|---|---|---|
| Serena | 1 | 29,245 | 822.4 | 1.00 | 9.823e-10 | 8.144e-2 | — |
| Serena | 2 | 29,265 | 478.6 | 1.72 | 9.998e-10 | 8.144e-2 | 6.3e-9 |
| Serena | 4 | 29,257 | 293.5 | 2.80 | 9.865e-10 | 8.144e-2 | 4.7e-9 |
| Queen | 1 | 34,971 | 3839 | 1.00 | 9.759e-3 | 0.8132 | — |
| Queen | 2 | 34,731 | 2015 | 1.92 | 9.516e-3 | 0.8144 | 5.6e-3 |
| Queen | 4 | 34,860 | 1056 | 3.65 | 9.509e-3 | 0.8138 | 2.5e-3 |

The 1-GPU converged rows come from `Serena-compare-3way/` and
`Queen_4147-compare-3way-1e-2/`. Splitting the matrix changes aCG's own
iteration count by up to 0.7% (Queen, 1 vs 2 GPUs), which sets the scale for
"agrees" below.

Single-GPU reference for the Triton arms (converged, from the earlier
comparison): Serena aCG 29,245 iterations at 822 µs/iter, `triton-acg`
29,229 at 833 µs, `triton` 29,259 at 926 µs. Queen aCG 34,971 at 3839 µs,
`triton-acg` 34,783 at 3893 µs, `triton` 34,848 at 4262 µs.

## How to compare a multi-GPU Triton run with aCG

A comparison only counts if both solvers use the same matrix, the same b
file, x0 = 0, the same partition file, the same number of GPUs and the same
stopping rule, checked every iteration on √(r·r) < tol·‖r0‖.

Report, for each solver and GPU count: iterations, the recurrence residual
the solver stopped on, the true residual ‖b − A x‖/‖b‖ recomputed with one
global cuSPARSE SpMV, the error against x = 1, time per iteration, speedup
over that solver's own 1-GPU run, and ‖x_Triton − x_aCG‖/‖x_aCG‖ for the same
GPU count. Phase 3 adds a split of each iteration into SpMV, halo and
allreduce, timed with CUDA events in both solvers (aCG's own breakdown is not
available in this build).

What counts as agreeing (CG's residual is not monotone, so residuals and
iteration counts need not match exactly):

- **1 rank**: `triton-acg-dist` must give the same residual history as the
  single-GPU `triton-acg`, bit for bit. With one part there are no border
  rows or ghosts, so the arithmetic is the same. Any difference is a bug.
- **2 and 4 ranks, fixed 10,000 iterations**: the residual stays within the
  per-iteration oscillation band (Serena about 9.3e-7 to 1.85e-6, Queen about
  5.1e-2 to 8.2e-2 near iteration 10,000). The error against x = 1 matches
  aCG's to 4 digits. The x difference against aCG on the same GPU count is no
  larger than aCG's own 1-GPU vs N-GPU difference (about 1e-5 Serena, about
  1e-3 Queen).
- **Converged**: both meet the tolerance on the true residual, and iteration
  counts agree to within about 1% (on one GPU they differed by 0.05–0.5%).
- Halo bytes per iteration per rank equal aCG's log lines. This is
  guaranteed by `partition.py`; re-check it if the partitioning changes.

Gathering x: each rank holds `x[:owned]`, whose global rows are
`part.global_index[:owned]`. Scatter into a global vector on rank 0 (or save
per-rank `.npy` files and assemble) and compare with aCG's x file.

## Phase 2 result: `triton-acg-dist` (`cg_dist.py`)

Run:

```bash
cd experiments/cg
../../.venv/bin/torchrun --standalone --nproc-per-node 4 cg_dist.py \
  ~/matrices/Serena/parts/Serena-parts4 --b ~/matrices/Serena/Serena-fixed-10000/b.mtx \
  --tol 1e-9 --maxiter 100000 --acg-x ~/matrices/Serena/acg-mgpu/x-np4-nccl-tol1e-9.mtx \
  --out ~/matrices/Serena/triton-mgpu/np4-tol1e-9
```

`--tol 0` runs exactly `--maxiter`. The first argument may also be a matrix
plus `--partition FILE|slabs`; then every rank reads and splits it. b files
are cached as `.npy` beside the `.mtx` (done for both matrices and every aCG
x file). Rank 0 writes `result.json`, `history.npy` (r·r per iteration) and
`x.npy` (global order). Outputs of the runs below:
`~/matrices/<m>/triton-mgpu/np{N}-{fixed,tol*}/` and `.log`.

Implementation as planned: `kernels.spmv_dot_kernel` got an `ACCUMULATE`
constexpr (default off; the other arms are unchanged) and `cg.spmv` an
`accumulate` argument. Inner and outer SpMV are tuned per rank.

**Correctness (all pass except one criterion that turned out to be wrong):**

- 1 rank, Serena, 10,000 iterations, same SpMV config: residual history and
  x **bitwise equal** to `triton-acg` (also on two Poisson grids in the tests).
- Halo bytes per rank per iteration equal aCG's log lines (checked Serena np4,
  Queen np2 and np4).
- Fixed 10,000 iterations ("x diff" here is against aCG on the same GPU count):

  | Matrix | GPUs | Residual | Error ‖x−1‖/‖1‖ (aCG) | x diff vs aCG | µs/iter (aCG) |
  |---|---|---|---|---|---|
  | Serena | 2 | 1.081e-6 | 8.1444e-2 (8.144e-2) | 3.8e-6 | 730.2 (478.0) |
  | Serena | 4 | 1.013e-6 | 8.1444e-2 (8.144e-2) | 2.1e-6 | 745.9 (294.3) |
  | Queen | 2 | 6.506e-2 | 0.94078 (0.9408) | 4.3e-4 | 2151 (2020) |
  | Queen | 4 | 6.365e-2 | 0.94082 (0.9408) | 6.6e-4 | 1365 (1055) |

- Converged:

  | Matrix | GPUs | Iterations (aCG) | Δ | Residual | Error (aCG) | x diff vs aCG | µs/iter (aCG) |
  |---|---|---|---|---|---|---|---|
  | Serena 1e-9 | 2 | 29,229 (29,265) | −0.12% | 9.765e-10 | 8.1439e-2 (8.144e-2) | 8.2e-9 | 717.1 (478.6) |
  | Serena 1e-9 | 4 | 29,315 (29,257) | +0.20% | 9.657e-10 | 8.1439e-2 (8.144e-2) | 5.5e-10 | 749.6 (293.5) |
  | Queen 1e-2 | 2 | 34,457 (34,731) | −0.79% | 9.788e-3 | 0.8156 (0.8144) | 5.4e-3 | 2147 (2015) |
  | Queen 1e-2 | 4 | 33,817 (34,860) | −3.0% | 9.711e-3 | 0.8186 (0.8138) | 2.3e-2 | 1383 (1056) |

  Queen np4 misses the "within about 1%" criterion, and that criterion is
  wrong for Queen at 1e-2: over the last 4,000 iterations its residual swings
  between 1.0× and 2.7× the tolerance while the median falls only from about
  1.65× to 1.5×. The first dip below the tolerance can land anywhere in a
  window of thousands of iterations, so the stopping iteration (and with it x
  and the error) is a lottery between rounding orders. For Queen, judge by the
  fixed-iteration runs, which agree. The 1% criterion stands for Serena.

**Performance: it does not scale yet.** Serena takes ~730–750 µs/iter on 2
and 4 GPUs (aCG 478 / 294); Queen 2151 / 1365 (aCG 2020 / 1055); 1 rank costs
852 µs against `triton-acg`'s 832 (the two NCCL allreduces). The cause is host
time, measured per call on 4 ranks (Serena):
`batch_isend_irecv` halo start + wait ≈ 220 µs, each `dist.all_reduce` ≈ 60 µs,
each Triton launch ≈ 20–30 µs (a `dot` is two launches ≈ 32 µs), a 1-element
copy ≈ 12 µs: about 570 µs of CPU work per iteration. Because the host waits
for rr every iteration (as aCG does), none of that hides behind GPU work, and
on 4 GPUs it exceeds the GPU work (inner SpMV ≈ 190 µs on Serena). aCG issues
the same sequence from C with a few µs per call.

Fix options (not started; ask the user):

- **CUDA graph of one iteration** (Triton kernels, the pack, the grouped
  P2P and both allreduces captured, with the comm-stream fork/join), replayed
  once per iteration, followed by the same host test. The GPU work stays
  exactly aCG's sequence; only the launch path changes. Likely the largest win.
- Cheaper Python: preallocated launch paths (Triton `kernel[grid]` caching,
  fewer `copy_`), which helps less.
- Phase 4 a/b (symmetric-memory allreduce, push halo) also remove the NCCL
  host cost, but change the communication, so measure them after the graph.

## Phase 4 options (choose after Phase 3 shows where the time goes)

The guess is that the two small allreduces per iteration limit scaling,
especially on Serena (2.80× on 4 GPUs against 3.64× for Queen).

- a. Scalar allreduce over NVLink through
  `torch.distributed._symmetric_memory` (available) instead of NCCL.
- b. Push-style halo: the pack kernel writes into neighbours' ghost slots
  over NVLink and sets a flag. This is the Triton/NVLink counterpart of
  aCG's NVSHMEM path.
- c. Aboleth tier 1 or 2 (`docs/TIERS.md`) for the halo and reductions. Risk:
  `docs/BUILDING.md` lists Hopper and Blackwell only, and this machine has
  A100s, so check that first.
- d. Pipelined CG (one allreduce per iteration), compared against aCG's
  `--solver acg-pipelined`: done without a CUDA graph (`cg_pipelined.py`,
  `RESULTS.md` section 11; CPU-bound from 16 GPUs on) and with one
  (`cg_pipelined_graph.py`, section 12; faster than aCG's pipelined solver
  from 1 to 32 GPUs). Not profiled yet.

## Next: Aboleth optimizations to try (the user's to-do, 2026-12-28)

The user chose these as the next experiments, after the Aboleth Tier 2
solvers (`RESULTS.md` section 17) turned out slower than NCCL GIN across
nodes. Ablation (each switch flipped, kernels compiled and compared,
2026-12-28): of Aboleth's 20 `ABOLETH_PASSES` switches only
`invariant-descriptors` (on) and `vector-wqe-stores` (off) change our 9
communication kernels, and only over RDMA; over P2P none does. The rest
need repeated sends inside one kernel (loops, declared reuse, several sends
to one peer), and our solvers launch a kernel per exchange with one
put + signal per peer, then a plain `aboleth.wait(s)`.

1. **Declared reuse** — *tried 2026-12-28 (`RESULTS.md` section 19): works,
   shortens the halo send, no measurable iteration gain across nodes; kept
   opt-in as `ABOLETH_CG_REUSE`.* (`completion-planning`, `materialize-completion`):
   `aboleth.wait(s, iteration=epoch, reuse=SLOTS)` with the device-loaded
   epoch the graphs already keep (allowed, `docs/COMPILER_SEMANTICS.md`),
   so the halo send waits for its CQE only every few iterations; needs the
   final drain (`CompiledPhase.retirement_manifest`) at teardown. The one
   pass that fits the current structure.
2. **One kernel for both transports** — *quick test tried 2026-12-29 and
   re-timed after reduction/broadcast overlap fixes (`RESULTS.md` section
   20): with parallelized RDMA broadcast, overlapped butterfly
   completions, BiCGStab `put_inline` for 1–2 values and pre-allocated
   `SideStreams` events, both `split` (3 launches) and `onekernel`
   (all-RDMA) beat NCCL GIN across 16 and 32 GPUs (same bits); `split`
   stays 4–8 µs faster on Serena and Bump because intra-node P2P is
   cheaper than RDMA loopback, so `ABOLETH_CG_REDUCE=rdma` stays opt-in
   and no mixed-backend compiler change was made.* Originally: export the
   P2P and RDMA parts as device functions (`docs/TIERS.md`, inline
   fragment / device function) and call both from one halo-send kernel and
   one reduction kernel, as NCCL GIN does, instead of one launch per
   transport.
3. **`vector-wqe-stores`** — *tried 2026-12-30 (`RESULTS.md` section 22):
   flat within ±0.3 µs across all 16- and 32-GPU CG/BiCGStab graph runs
   (including `heart12`), and hung twice in eager BiCGStab (`heart12` 32
   GPUs, Queen 16 GPUs); keep off.* (16-byte RDMA-write WQE stores;
   changes 3 of our RDMA kernels.)
4. **`endpoint-fanout`** for large halos (heart12): splitting a transfer
   over several NIC queues; does not fire on today's kernels, check whether
   it would with a record domain.
5. **A persistent solve** (one kernel looping over iterations) would bring
   in `elide-epochs`, `defer-announcement` and `coalesce-submissions`;
   a large redesign. *Section 22's post-fix 32-GPU profiles show the
   20–38 µs inter-graph replay gap (`GPU idle` + `cudaGraphLaunch`) is now
   the #1 bottleneck on Serena and Bump, so multi-iteration graph
   unrolling or a persistent solve is the highest-leverage next step.*
6. **Keep SMs free:** *section 22's post-fix 32-GPU profiles show side
   streams already eliminated SM contention (`reduce_leaders_kernel`
   overlaps `spmv_dot_kernel` directly), so capping the SpMV grid is
   unlikely to help.*

Already tried (fix 1 of section 17's profile): the Aboleth launches on
their own highest-priority streams (`cg_pipelined_aboleth.SideStreams`,
cross-node halo part first; `ABOLETH_CG_STREAMS=0` turns it off).

Additional workload-specific compiler optimization ideas derived from
sections 20 and 22's measurements and traces are collected in
`OPTIMIZATION_IDEAS.md`.

## Gotchas learned so far

- Background wait loops of the form `while pgrep -f …` match their own
  command line and never exit. Wait on PIDs or use the harness notifications.
- `compare_acg.py` decides "converged" as: the log has no "not converged"
  **and** the residual is below `--tol`. With tolerance 0, aCG reports
  success after `--max-iterations`.
- aCG's residual and the Triton arms' residual oscillate by up to a factor of
  2 between iterations on Queen. Never compare a single iteration's residual
  with a tight threshold.
- Splitting Queen with `partition.py` needs about 27 GB of host RAM and 2–3
  minutes. Run it once; use the cache.
- The fused `triton` arm's SpMV loads `p[row]` before the gather loop on
  purpose (comment in `kernels.py`). Keep that if you edit the kernel.

## Other open items (not CG; do not start unasked)

- Branch `fix/world-smoke-node-identity` (commit `08d9829`) is pushed to
  origin. Opening the PR is waiting on `gh auth login`. Its body was drafted
  in the session scratchpad, which may be gone.
- Editor setup: the `[tool.basedpyright]` section in `pyproject.toml` lets
  basedpyright find the Triton source and the local `kernels.py`. Zed's
  completion dropdown failing over SSH was a stale remote buffer, fixed by
  fully reconnecting the remote project.
