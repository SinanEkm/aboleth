# Results: Triton CG against aCG, on 1 to 32 GPUs

Every measurement made so far in `experiments/cg/`, with what each one shows.
aCG's CUDA CG (`acg-cuda --solver acg`) is the baseline throughout. For the
plan, the code layout and how to continue, read `HANDOFF.md`. Last updated 2026-12-08 (section 10: MareNostrum 5 re-run after GIN/graph fixes and optimizations; section 11: pipelined CG with NCCL GIN, before and after eager optimizations, against aCG's pipelined solver; section 12: the same pipelined CG with CUDA graphs, against aCG with two and three streams, with profiles; updated 2026-12-09).

## Summary

- **The Triton CG gives the same answers as aCG, on 1, 2 and 4 GPUs, for all
  three matrices.** On one GPU the multi-GPU solver reproduces the single-GPU
  `triton-acg` solver bit for bit. On 2 and 4 GPUs it agrees with aCG to
  within rounding, which is the most that can be expected (see "What correct
  means on several GPUs").
- **On one GPU, the Triton solver matches aCG's speed**: 1.3–1.4% slower on
  Serena and Queen, 5.4% faster on Bump_2911.
- **On several GPUs, it does not speed up as aCG does yet.** On 4 GPUs aCG is
  2.5× faster on Serena, 1.7× on Bump and 1.3× on Queen. The cause is
  measured: Python and `torch.distributed` spend about 570 µs of CPU time per
  iteration, and the CPU waits for the GPU once per iteration, so that time
  adds directly to every iteration. The GPU work itself is not the problem.
- **Profiles of both solvers confirm it, step by step** (section 6). On 4
  GPUs (Bump) the GPU work per iteration is the same in both, about 470 µs,
  and the Triton SpMV is 3% faster than cuSPARSE. aCG's CPU issues an
  iteration in about 200 µs and then waits for the GPU; Triton's needs about
  750 µs, so the GPUs wait for it.
- **On MareNostrum 5, 1 to 32 H100 GPUs (section 7), the gap grows with
  scale.** On one GPU the two solvers are equally fast (within 2%), and on
  every GPU count Triton's x agrees with aCG's to within rounding. aCG
  speeds up to 3.8× (Serena), 7.4× (Bump) and 13.7× (Queen) on 32 GPUs;
  Triton is fastest at 4 GPUs on Serena and Bump and at 16 on Queen, and
  slower beyond, so on 32 GPUs it is 3.9–5.0× slower than aCG. The cause is
  the same CPU cost, which grows with the number of halo neighbours, and
  every rank waits for the slowest CPU at each allreduce.
- **Replaying each iteration as one CUDA graph removes most of that cost**
  (section 8). `cg_graph.py` gives bit for bit the same results as the
  eager solver, and its CPU time per iteration falls from about 750 µs to
  20 µs. On MareNostrum 5 it scales like aCG: 3.8× (Serena), 6.3× (Bump)
  and 11.4× (Queen) on 32 GPUs, and at every GPU count it is between 2%
  faster and 20% slower than aCG (the eager version was 1.2–5.0× slower on
  several GPUs).
- **With GPU-initiated communication the Triton CG comes close to aCG, and
  after the section 10 optimizations beats or matches it up to 32 GPUs**
  (sections 9 and 10). `cg_gin.py`'s kernels exchange the halo and reduce the
  dot products themselves through NCCL's device API (NVLink stores within a
  node, GIN puts between nodes), so the CPU issues no communication. Its x
  agrees with aCG's to rounding at every scale. Adding inline GIN `putValue`,
  a hierarchical intra-node LSA + inter-node GIN leader butterfly, pinned-flag
  overlap of `daxpy_alpha`/`daypx_beta` with host sync and next graph replay,
  and tighter `dot`/`vector_grid` sizing improves `cg_gin.py` at every
  MareNostrum 5 point: on 32 H100s it is **15% faster than aCG on Serena**
  (143.9 vs 169.1 µs, scaling 4.51× vs aCG's 3.81×), within **1.5% on Bump**
  (182.3 vs 179.6 µs), and **10% slower on Queen** (247.0 vs 223.8 µs, down
  from 19%); `cg_graph.py` also drops 13–16 µs/iter at 32 GPUs and beats aCG
  on Serena (161.4 vs 169.1 µs).
- **Pipelined CG** (section 11): `cg_pipelined.py` follows aCG's
  `--solver acg-pipelined` (one reduction of two numbers per iteration),
  with NCCL GIN communication and, as asked, no CUDA graph. Its x agrees
  with aCG's pipelined solver to rounding from 1 to 32 GPUs. After the
  section 11 eager optimizations (fused `dot2`+`reduce2`, cached `ri`/`wi`
  in the fused update, no `tick_kernel`, single 16-byte GIN put per
  reduction round, double-buffered ghosts, and concurrent `halo` +
  `allreduce2` overlapped with `q = A w`), it **beats aCG's pipelined
  solver on 1 GPU across all three matrices** (0.93–0.99×), drops **up to
  58–82 µs/iter on 2–4 A100s** (matching or beating aCG on Bump and Queen
  at 2 A100s) and **21–39 µs/iter on 4 H100s** for Bump and Queen (matching
  aCG on Queen at 4 H100s, 813.0 vs 811.6 µs). However, aCG's pipelined
  solver remains faster at scale (108–174 µs on 32 H100s, 22–36% faster
  than aCG's standard solver): without a CUDA graph, Triton's eager
  pipelined solver still hits a ~175–215 µs CPU launch + multi-rank
  straggler floor at 16–32 H100s (1.23–1.66× slower than aCG pipelined on
  32 GPUs), confirming that a rotated CUDA graph is needed to close the
  16–32 GPU gap.
- **Pipelined CG with CUDA graphs** (section 12): `cg_pipelined_graph.py`
  replays each pass of `cg_pipelined.py` as a CUDA graph, with the
  convergence test moved to the GPU. It gives the eager solver's bits, and
  it is **faster than aCG's pipelined solver at every point measured**:
  by 0–8% on 1–4 GPUs and by 9–25% on 16–32 H100s. On 32 H100s it takes
  85.4 / 106.8 / 138.8 µs per iteration (Serena / Bump / Queen) against
  aCG pipelined's 113.9 / 127.0 / 171.4, and scales 8.0× / 12.6× / 22.5×.
  It is the fastest Triton CG so far.
- **Why it beats aCG, and aCG with three streams** (section 12, profiles):
  aCG's pipelined solver ("2-stream", `--comm nccl`) issues its allreduce
  on the compute stream ahead of the SpMV, so the reduction pipelined CG
  is meant to hide is not hidden: 83 µs per iteration before the SpMV can
  start on 32 GPUs, against 36 for Triton, whose reduction runs on its
  own stream alongside q = A w. aCG's SpMV and update kernels are faster
  than Triton's. The SC'26 artifact's 3-stream aCG (`--comm nccl-split`,
  only in its pipelined PCG) overlaps the allreduce and is 1.13–1.31×
  faster than with two streams from 16 GPUs on. Its host still blocks the
  GPU before the outer SpMV, though, and that solver does more work per
  iteration, so it stays slower than the baseline's 2-stream pipelined CG,
  and Triton is 1.3–1.6× faster than it on 16 and 32 GPUs.
- **Pipelined BiCGStab** (section 13): `bicgstab_pipelined.py` follows the
  SC'26 aCG's `acg-pipelined-bicgstab` with NCCL GIN communication.
  `bicgstab_pipelined_graph.py` replays it as CUDA graphs and gives the same
  bits. Its residuals agree with aCG's in size; BiCGStab amplifies rounding,
  so no closer check is possible. Over 1,000 iterations the graph version
  is faster than the faster of aCG's 2- and 3-stream variants at every
  point: by 5–10% on 1–4 GPUs and by 5–19% on 16–32 H100s. On 32 it takes
  150.5 / 197.5 / 254.9 µs against 184.8 / 208.8 / 300.6.
- **With residual replacement** (section 14): the solver now follows aCG's
  `acg-pipelined-bicgstab-rr` by default. Replacement keeps the recurrence
  and true residuals together, but only while it runs: aCG's schedule stops
  it at iteration 1000.
  - It fixes neither the iteration-count spread between runs that round
    differently nor convergence. No solver reaches 1e-9 on the three
    matrices, even in 60,000 iterations on 32 GPUs.
  - It costs a few µs per iteration on 32 GPUs.
  - The graph version stays faster than the faster aCG `-rr` variant, by
    4–10% on 1–4 GPUs and 2–19% on 16–32: 166.2 / 211.4 / 268.4 µs on 32,
    against 204.5 / 215.6 / 307.0.
- **Against aCG's own CUDA-graph BiCGStab** (section 15,
  `acg-pipelined-bicgstab-rr-graph`, 2026-12-16):
  - Graph against graph, Triton is 3–14% faster at 11 of 12 points, and ties
    on Bump at 32 GPUs: 162.0 / 206.3 / 270.6 µs against 188.2 / 204.0 /
    283.8 on 32. Triton's numbers are from earlier jobs on other nodes (its
    MN5 environment is gone), so the ratios carry about 10% uncertainty.
  - Eager against eager, Triton is 5–10% faster on 1 GPU, about even on 4,
    and 11–57% slower from 16 GPUs on, where its Python launches dominate.
  - Graphs make aCG's 3-stream solver up to 10% faster but its 2-stream one
    5–17% slower on 16–32 GPUs.
  - Profiled: the 3-stream graph aCG and Triton's graph version leave the
    GPU about equally idle on 16–32 GPUs, so Triton's lead comes from its
    fused dot products, SpMV and GIN halo. In aCG's graphs the NCCL halo
    starts about 45 µs late, which the 2-stream variant cannot hide.
- **Aboleth Tier 2 communication** (section 17, 2026-12-25/26): the
  pipelined CG and BiCGStab with their halo and reductions written as
  Aboleth put/signal/wait operations instead of NCCL device-API calls give
  NCCL GIN's results bit for bit on 1–32 GPUs. With CUDA graphs they match
  NCCL GIN within a node (within 1.5%) and are 1–26% slower across nodes
  (the cause is in section 18, not the doorbell as first guessed). CG with Aboleth is still faster than aCG at every point
  (1–26%); BiCGStab with Aboleth beats aCG's fastest on 4 GPUs (3–4%) and
  on Serena at 32 (12%), and is 4–22% slower at the other cross-node
  points. Eager Aboleth BiCGStab is 1.5–2.7× slower than eager NCCL
  across nodes, likely host time per launch (not measured).
- **Aboleth side streams** (section 18, 2026-12-28): Aboleth was slower
  across nodes because each kernel serves one transport, so its halo send
  and reduction are 2–3 launches in a row, and the later ones waited for
  the interior SpMV to end instead of overlapping it (profiled; the staged
  doorbell is not the cause). Running each group of launches on its own
  highest-priority stream fixes it: with graphs, CG with Aboleth is 1–10%
  faster than NCCL GIN at 16 and 32 GPUs, BiCGStab ties or beats it on
  Bump and Queen and is 5–6% slower on Serena; same bits throughout. Only
  2 of Aboleth's 20 optimization switches change our kernels.
- **Aboleth reduction fixes & one-kernel test** (section 20, 2026-12-29):
  overlapping butterfly sender completions across rounds, parallelizing
  multi-peer broadcast/all-to-all sends, using `put_inline` for BiCGStab's
  1- and 2-value reductions, and pre-allocating `SideStreams` events cut
  three-launch (`split`, default) iteration times by 5–9% on Serena and
  Bump and one-kernel (`ABOLETH_CG_REDUCE=rdma`, opt-in) times by 14–24%
  (up to 48 µs/iter), with eager BiCGStab 4–15% faster; same bits
  throughout. Both Aboleth variants now beat NCCL GIN across 16 and 32
  GPUs (up to 16.5% faster for `split` on Serena CG and 10–11% on
  Serena/Bump BiCGStab at 32 GPUs); `split` remains 4–8 µs faster than
  `onekernel` on Serena and Bump because intra-node P2P is faster than
  RDMA loopback, so `ABOLETH_CG_REDUCE` stays `split` by default.
  Section 21 collects the final same-node tables against the aCG
  baseline, and section 22 records the `vector-wqe-stores` ablation and
  post-fix 32-GPU Nsight Systems profiles.
- **`vector-wqe-stores` and post-fix 32-GPU profiles** (section 22,
  2026-12-30): `ABOLETH_PASSES=+vector-wqe-stores` is flat within ±0.3 µs
  across every CG and BiCGStab graph run on 16 and 32 GPUs (and `heart12`
  32 GPUs) and hung twice in eager BiCGStab (`heart12` 32 GPUs, Queen 16
  GPUs), so it stays off. Post-fix 32-GPU Nsight profiles show Aboleth
  `split` cuts reduction kernel time by **18–28%** vs NCCL GIN (and
  `halo_wait` from 6–17 µs to 1.4–2.5 µs), confirms SM contention is
  already eliminated by side streams (so capping the SpMV grid is
  unlikely to help), and identifies the **20–38 µs per-iteration
  graph-replay gap (`GPU idle` + `cudaGraphLaunch`)** as the #1
  remaining bottleneck on Serena and Bump.
- **Declared reuse on the Aboleth halo send** (section 19, 2026-12-28):
  several send buffers per halo slot and `aboleth.wait(s, iteration=,
  reuse=4)`, so the send waits for completion only every fourth time.
  It shortens the halo send kernel (median 98 → 58 µs locally over RDMA)
  but changes the iteration time by 2.3% or less at 11 of 12
  cross-node points, as the halo already overlaps the SpMV; off by
  default (`ABOLETH_CG_REUSE`).
- **The cardiac matrix heart12 on 32 GPUs** (section 16, 2026-12-26;
  re-timed 2026-12-30 after side-stream and reduction fixes; 139.6M rows,
  2.1G nonzeros, 30–100× the SuiteSparse matrices): with the fixed
  Aboleth solver, Triton's graph BiCGStab takes 1965 µs per iteration
  with NCCL GIN and 1969 µs with Aboleth `split` (down from 2075 µs,
  -5.1%; 2124 µs without side streams), against 2355 µs for aCG's fastest
  (3-stream graph): both are **16% faster than aCG**, and eager Aboleth
  (1983 µs) beats eager NCCL GIN (2083 µs) by 4.8%; same bits throughout.
  SpMV dominates at this size, so graphs and streams change aCG by under
  7%. The 64-, 128- and 256-GPU runs (`50844118`, `50844119`, `50842107`)
  are queued on `acc_ehpc`.

### Side-by-side summary: aCG vs Triton (µs/iter, 10,000 iterations)

#### MareNostrum 5 (H100, 1–32 GPUs; latest section 10 `graph` and `GIN`)

| Matrix | GPUs | aCG (µs/iter) | Triton eager (µs/iter) | Triton graph (µs/iter) | Triton GIN (µs/iter) | GIN / aCG |
|---|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 644.4 | 660.4 | 647.6 | 648.8 | 1.01× |
| Serena | 4 | 205.2 | 407.6 | 229.4 | 210.6 | 1.03× |
| Serena | 16 | 166.8 | 659.3 | 187.7 | 173.6 | 1.04× |
| Serena | 32 | 169.1 | 843.7 | **161.4** | **143.9** | **0.85×** |
| Bump_2911 | 1 | 1326.3 | 1306.4 | **1299.3** | **1300.7** | **0.98×** |
| Bump_2911 | 4 | 357.8 | 539.7 | 378.6 | 360.6 | 1.01× |
| Bump_2911 | 16 | 200.6 | 683.8 | 233.4 | 210.5 | 1.05× |
| Bump_2911 | 32 | 179.6 | 881.1 | 191.9 | 182.3 | 1.02× |
| Queen_4147 | 1 | 3055.2 | 3052.3 | **3042.9** | **3045.1** | **1.00×** |
| Queen_4147 | 4 | 791.3 | 935.0 | 807.1 | **780.2** | **0.99×** |
| Queen_4147 | 16 | 291.3 | 704.0 | 342.3 | 316.7 | 1.09× |
| Queen_4147 | 32 | 223.8 | 863.8 | 252.8 | 247.0 | 1.10× |

#### Local node (4 × A100, 1–4 GPUs; sections 1, 5, 8, 9)

| Matrix | GPUs | aCG (µs/iter) | Triton eager (µs/iter) | Triton graph (µs/iter) | Triton GIN (µs/iter) | best Triton / aCG |
|---|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 823.7 | 832.4 | — | — | 1.01× |
| Serena | 2 | 478.0 | 730.2 | 516.4 | **476.6** | **1.00×** |
| Serena | 4 | 294.3 | 745.9 | 335.5 | 303.6 | 1.03× |
| Bump_2911 | 1 | 1663.5 | **1573.2** | — | — | **0.95×** |
| Bump_2911 | 2 | 904.2 | 1055.6 | **885.1** | **845.8** | **0.94×** |
| Bump_2911 | 4 | 494.5 | 846.2 | 531.2 | **485.2** | **0.98×** |
| Queen_4147 | 1 | 3842.1 | 3892.3 | — | — | 1.01× |
| Queen_4147 | 2 | 2020.0 | 2151.0 | 2057.1 | **2001.5** | **0.99×** |
| Queen_4147 | 4 | 1055.0 | 1365.0 | 1088.7 | **1045.5** | **0.99×** |

(1-GPU A100 eager column is `triton-acg`. After the section 10 optimizations,
a 2,000-iteration spot check on 2 idle A100s on Serena gave `cg_graph` 507.9
and `cg_gin` **455.6 µs/iter**, 0.95× of aCG.)

## Setup

**Machine.** One node with 4 × NVIDIA A100-SXM4-40GB, every pair of GPUs
connected by NVLink. PyTorch 2.13 (CUDA 12.6), NCCL 2.29.3. Other users'
processes were resident on the GPUs but idle (0% utilization) during the
timed runs.

**Matrices** (symmetric positive definite, from the SuiteSparse collection):

| Matrix | Rows | Nonzeros | Nonzeros per row | Converged runs use |
|---|---|---|---|---|
| Serena | 1,391,349 | 64,531,701 | 46 | tol 1e-9 |
| Bump_2911 | 2,911,419 | 127,729,899 | 44 | tol 1e-2 |
| Queen_4147 | 4,147,110 | 329,499,284 | 79 | tol 1e-2 |

Per iteration, Bump is about 2× Serena's work and Queen about 5×. Serena
converges easily. Bump and Queen are hard: after 10,000 iterations their
residual is still only down to 2–6e-2, so their converged runs stop at
1e-2, a tolerance reached in 13,000–35,000 iterations. Bump's tolerance was
chosen after its 10,000-iteration run, to match Queen's.

**The problem solved.** b = A·1, written once to a file with 17 significant
digits and read by every solver, so all solvers solve the same system and the
exact solution is x = 1. Start from x0 = 0. Stop when ‖r‖ < tol·‖r0‖, tested on
the CPU every iteration (aCG's rule), or run a fixed number of iterations.

**The solvers.**

| Name | What it is |
|---|---|
| aCG | The baseline, `acg-cuda --solver acg`. One MPI process per GPU, NCCL for communication, cuSPARSE and cuBLAS for the math. |
| `triton-acg` | Single-GPU Triton CG that issues aCG's kernels in aCG's order, one for one. |
| `triton` | Single-GPU Triton CG with the iteration fused into 5 kernels, scalars kept on the GPU (`--check-every` defaults to 50 in `cg.py`, overridden to 1 in `compare_acg.py` for section 1 to match aCG's per-iteration stopping test). |
| `triton-acg-dist` | Multi-GPU version of `triton-acg` (`cg_dist.py`): one process per GPU under `torchrun`, NCCL through `torch.distributed`, and aCG's multi-GPU structure (halo exchange overlapped with the local SpMV, two allreduces per iteration). |

**The partition.** Both solvers split the matrix rows with the same METIS
partition file, made by aCG's `mtxpartition`, so each GPU owns the same rows
in both.

**What the columns mean.**

- *Residual*: ‖r‖/‖b‖, the recurrence residual the solver stopped on.
- *True residual*: ‖b − A·x‖/‖b‖, recomputed afterwards from the returned x.
- *Error*: ‖x − 1‖/‖1‖, the distance from the exact solution.
- *x diff*: ‖x_a − x_b‖/‖x_b‖, how far two solvers' answers are apart.
- *µs/iter*: solve time divided by iterations, excluding setup. On several
  GPUs it is the slowest process's time.

A note on the error: it stays at 0.081 for Serena and 0.84–0.94 for Bump and
Queen even after the residual has converged. These matrices are badly
conditioned, so a small residual does not mean x is close to 1. All solvers
show the same values, so this is a property of the problems, not of any
solver.

## 1. Single GPU: the Triton solvers against aCG

### Run to convergence

| Matrix | Solver | Iterations | vs aCG | µs/iter | vs aCG | True residual | Error | x diff vs aCG |
|---|---|---|---|---|---|---|---|---|
| Serena | aCG | 29,245 | — | 822.4 | — | 9.823e-10 | 0.08143930 | — |
| Serena | `triton-acg` | 29,229 | −0.05% | 833.0 | +1.3% | 9.871e-10 | 0.08143930 | 1.5e-8 |
| Serena | `triton` | 29,259 | +0.05% | 926.1 | +12.6% | 9.859e-10 | 0.08143930 | 2.1e-9 |
| Bump | aCG | 13,795 | — | 1665.7 | — | 8.690e-3 | 0.8424 | — |
| Bump | `triton-acg` | 13,678 | −0.85% | 1574.2 | −5.5% | 9.995e-3 | 0.8430 | 4.8e-3 |
| Bump | `triton` | 13,311 | −3.5% | 1751.9 | +5.2% | 9.767e-3 | 0.8454 | 2.6e-2 |
| Queen | aCG | 34,971 | — | 3838.9 | — | 9.759e-3 | 0.8132 | — |
| Queen | `triton-acg` | 34,783 | −0.54% | 3893.4 | +1.4% | 9.546e-3 | 0.8142 | 4.5e-3 |
| Queen | `triton` | 34,848 | −0.35% | 4261.5 | +11.0% | 9.683e-3 | 0.8137 | 2.2e-3 |

**What this shows.** All solvers meet the tolerance, and for each the true
residual equals the recurrence residual, so the solvers' internal residual
can be trusted. On Serena the iteration counts agree within 0.05% and the
error is identical to 8 digits. On Bump and Queen the counts differ by up to
3.5%, for the reason explained in section 4 ("Why converged runs on Bump and
Queen stop at different iterations"): their residual hovers just above the
tolerance for thousands of iterations, so where it first dips below is
sensitive to rounding. The larger x differences on Bump (up to 2.6e-2) follow
from stopping at different iterations, not from different arithmetic. The
fixed-iteration runs below, where every solver does the same work, show
that.

**Speed.** `triton-acg`, which mirrors aCG kernel for kernel, is within 1.4%
of aCG on Serena and Queen and 5.5% faster on Bump. It issues the same
sequence of operations; only the SpMV and dot product kernels are
implemented differently (Triton instead of cuSPARSE and cuBLAS). On Bump the
SpMV alone takes 1339 µs of the 1574 µs iteration, so the gain is almost
certainly the Triton SpMV being faster than cuSPARSE on this matrix.

The fused `triton` solver launches fewer kernels but is 5–13% slower. Its
SpMV also computes the p·t dot product in the same kernel, and that fused
kernel is slower than the plain SpMV: on Bump, 1537 µs against 1339 µs in
the SpMV tuning. The 200 µs lost there outweighs the launches saved.

### Exactly 10,000 iterations

| Matrix | Solver | µs/iter | True residual | Error | x diff vs aCG |
|---|---|---|---|---|---|
| Serena | aCG | 823.7 | 9.709e-7 | 0.08144406 | — |
| Serena | `triton-acg` | 832.4 | 9.550e-7 | 0.08144402 | 7.1e-6 |
| Bump | aCG | 1663.5 | 4.356e-2 | 0.86823 | — |
| Bump | `triton-acg` | 1573.2 | 2.120e-2 | 0.86806 | 1.8e-3 |
| Queen | aCG | 3842.1 | 5.819e-2 | 0.94076 | — |
| Queen | `triton-acg` | 3892.3 | 6.393e-2 | 0.94079 | 5.7e-4 |

**What this shows.** This is the better accuracy test, because every solver
does the same amount of work and the comparison does not depend on when a
tolerance happened to be crossed. The errors agree to 5–6 digits on
Serena and to 3–4 digits on Bump and Queen.

The residuals differ by up to 2× (Bump). That is not an error. CG's residual
is not monotone: from one iteration to the next it moves up and down, by a
factor of about 2 on Serena and Queen and up to 6 on Bump (between 1.3e-2 and
7.9e-2 over Bump's iterations 9,500–10,000). Two correct solvers that round
slightly differently sit at different points of that oscillation. These
single-GPU differences set the scale the multi-GPU runs can show and still
be correct.

## 2. How the matrices split across GPUs

Each GPU owns a set of rows. *Interior* rows touch only rows the same GPU
owns. *Border* rows also touch rows owned by other GPUs, whose current values
(*ghosts*) must be received every iteration in the *halo exchange*.

| Matrix | GPUs | Rank | Interior | Border | Ghosts | Neighbours | Sent per iteration |
|---|---|---|---|---|---|---|---|
| Serena | 2 | 0 | 678,156 | 17,518 | 17,390 | 1 | 140 KB |
| Serena | 2 | 1 | 678,285 | 17,390 | 17,518 | 0 | 139 KB |
| Serena | 4 | 0 | 328,596 | 19,242 | 19,575 | 1, 2, 3 | 158 KB |
| Serena | 4 | 1 | 330,981 | 16,855 | 17,111 | 0, 2, 3 | 137 KB |
| Serena | 4 | 2 | 329,247 | 18,590 | 18,877 | 0, 1, 3 | 153 KB |
| Serena | 4 | 3 | 332,568 | 15,270 | 15,954 | 0, 1, 2 | 124 KB |
| Bump | 2 | 0 | 1,423,711 | 31,998 | 32,004 | 1 | 256 KB |
| Bump | 2 | 1 | 1,423,706 | 32,004 | 31,998 | 0 | 256 KB |
| Bump | 4 | 0 | 694,601 | 33,253 | 33,923 | 1, 2, 3 | 271 KB |
| Bump | 4 | 1 | 690,761 | 37,094 | 38,077 | 0, 2, 3 | 304 KB |
| Bump | 4 | 2 | 687,433 | 40,422 | 41,103 | 0, 1, 3 | 331 KB |
| Bump | 4 | 3 | 688,342 | 39,513 | 40,308 | 0, 1, 2 | 321 KB |
| Queen | 2 | 0 | 2,040,945 | 32,610 | 32,628 | 1 | 261 KB |
| Queen | 2 | 1 | 2,040,927 | 32,628 | 32,610 | 0 | 261 KB |
| Queen | 4 | 0 | 996,351 | 40,426 | 41,096 | 1, 3 | 327 KB |
| Queen | 4 | 1 | 992,124 | 44,654 | 45,469 | 0, 2, 3 | 365 KB |
| Queen | 4 | 2 | 995,913 | 40,864 | 41,429 | 1, 3 | 330 KB |
| Queen | 4 | 3 | 994,755 | 42,023 | 42,784 | 0, 1, 2 | 344 KB |

**What this shows.** METIS splits all three matrices evenly (owned rows per
GPU within 1%) with small borders: 2.5–5.5% of a GPU's rows on Serena,
2.2–5.6% on Bump, 1.6–4.3% on Queen. The data exchanged per iteration is
124–365 KB per GPU. Over NVLink, at hundreds of GB/s, moving that takes a few
microseconds, so on this machine the halo's cost is its latency and per-call
overhead, not its bandwidth.

**Checked against aCG.** `partition.py` numbers rows and builds the halo
exactly as aCG does. For all 18 rank layouts above, the number of values each
GPU sends and receives, and the number of messages, equal the
`rank N sends/receives … B/it` lines in aCG's own logs. A simulated
distributed SpMV on the CPU equals the undistributed one to 5e-16 (Serena),
5e-18 (Bump) and 1e-17 (Queen).

## 3. aCG on several GPUs (the baseline)

### Exactly 10,000 iterations

| Matrix | GPUs | µs/iter | Speedup | Residual | Error | x diff vs aCG on 1 GPU |
|---|---|---|---|---|---|---|
| Serena | 1 | 823.7 | 1.00 | 9.709e-7 | 0.08144 | — |
| Serena | 2 | 478.0 | 1.72 | 1.025e-6 | 0.08144 | 9.9e-6 |
| Serena | 4 | 294.3 | 2.80 | 1.025e-6 | 0.08144 | 1.0e-5 |
| Bump | 1 | 1663.5 | 1.00 | 4.356e-2 | 0.86823 | — |
| Bump | 2 | 904.2 | 1.84 | 2.873e-2 | 0.86819 | 4.5e-4 |
| Bump | 4 | 494.5 | 3.36 | 3.404e-2 | 0.86811 | 1.3e-3 |
| Queen | 1 | 3842 | 1.00 | 5.819e-2 | 0.9408 | — |
| Queen | 2 | 2020 | 1.90 | 6.219e-2 | 0.9408 | 8.1e-4 |
| Queen | 4 | 1055 | 3.64 | 6.498e-2 | 0.9408 | 4.7e-4 |

### Run to convergence

| Matrix | GPUs | Iterations | µs/iter | Speedup (solve time) | Residual | Error | x diff vs aCG on 1 GPU |
|---|---|---|---|---|---|---|---|
| Serena | 1 | 29,245 | 822.4 | 1.00 | 9.823e-10 | 0.08144 | — |
| Serena | 2 | 29,265 | 478.6 | 1.72 | 9.998e-10 | 0.08144 | 6.3e-9 |
| Serena | 4 | 29,257 | 293.5 | 2.80 | 9.865e-10 | 0.08144 | 4.7e-9 |
| Bump | 1 | 13,795 | 1665.7 | 1.00 | 8.690e-3 | 0.8424 | — |
| Bump | 2 | 13,166 | 906.2 | 1.93 | 9.420e-3 | 0.8463 | 3.4e-2 |
| Bump | 4 | 13,157 | 492.2 | 3.55 | 9.801e-3 | 0.8464 | 3.5e-2 |
| Queen | 1 | 34,971 | 3839 | 1.00 | 9.759e-3 | 0.8132 | — |
| Queen | 2 | 34,731 | 2015 | 1.92 | 9.516e-3 | 0.8144 | 5.6e-3 |
| Queen | 4 | 34,860 | 1056 | 3.65 | 9.509e-3 | 0.8138 | 2.5e-3 |

**What this shows.**

- **Scaling.** On 4 GPUs aCG reaches 3.64× on Queen, 3.36× on Bump and 2.80×
  on Serena: the less work per GPU, the worse it scales. Each iteration has
  fixed costs that do not shrink with more GPUs: the halo exchange's
  latency, two allreduces of one number each, and the CPU-side convergence
  test. On Serena each GPU's share of the work is small (about 200 µs on 4
  GPUs), so these fixed costs are a large fraction of an iteration. Bump has
  2× and Queen 5× more work per GPU, which hides them better.
- **aCG does not agree with itself bit for bit** across GPU counts. After
  10,000 iterations its 4-GPU x differs from its 1-GPU x by 1e-5 (Serena),
  1.3e-3 (Bump) and 5e-4 (Queen). Splitting the matrix changes the order of
  additions in the dot products and the SpMV, so the last bits differ, and
  over thousands of CG iterations those differences grow. Converged, its
  iteration count changes by up to 0.7% on Queen and 4.6% on Bump (13,795 on
  1 GPU, 13,166 on 2). This sets the scale of "agreement" for our multi-GPU
  solver.
- The Bump converged speedups (1.93, 3.55) are slightly higher than the
  per-iteration speedups (1.84, 3.36) only because the multi-GPU runs happened
  to stop 4.6% earlier.

## 4. Triton on several GPUs: correctness

### What correct means on several GPUs

On one GPU, `triton-acg-dist` performs exactly the same floating-point
operations as `triton-acg`, so bit-for-bit equality is required. On 2 or 4
GPUs no solver can be bit-for-bit equal to anything else: aCG differs from
itself, as section 3 shows. Correct there means the differences are the size
rounding produces and no larger. Concretely:

1. The true residual, recomputed independently, matches the residual the
   solver reports, so the distributed SpMV and the halo give the right
   product.
2. With a fixed iteration count, the error matches aCG's to the digits the
   single-GPU comparison matches (section 1), and our x is no further from
   aCG's than the correct solutions are from each other (aCG on 1, 2 and 4
   GPUs, and `triton-acg`).
3. When run to convergence, both meet the tolerance. Iteration counts agree
   within the spread seen in sections 1 and 3, which is tight on Serena and
   wide on Bump and Queen.

### One GPU: identical to the single-GPU solver

10,000 iterations, the same SpMV configuration and the same b:

| Matrix | Solver | µs/iter | Final r·r | Residual history | x |
|---|---|---|---|---|---|
| Serena | `triton-acg` | 831.7 | 41068536500259912 | — | — |
| Serena | `triton-acg-dist`, 1 GPU | 851.9 | 41068536500259912 | bitwise equal | bitwise equal |
| Bump | `triton-acg` | 1575.0 | 3.308306095457743e+26 | — | — |
| Bump | `triton-acg-dist`, 1 GPU | 1577.5 | 3.308306095457743e+26 | bitwise equal | bitwise equal |

**What this shows.** All 10,001 residuals and every entry of x (1.39 million
on Serena, 2.91 million on Bump) are identical. The multi-GPU code adds
nothing that changes the arithmetic when there is nothing to exchange. The
extra 2.5–20 µs per iteration is the cost of the two NCCL allreduce calls,
which are still made on one GPU; on Bump it is hidden behind the longer GPU
work.

### Two and four GPUs, 10,000 iterations

True residual and error recomputed with one global cuSPARSE SpMV on the
gathered x, for our x and for aCG's x on the same number of GPUs. This check
does not use any of our partitioning or halo code.

| Matrix | GPUs | True residual (aCG) | Error (aCG) | x diff vs aCG | aCG's own 1-vs-N x diff |
|---|---|---|---|---|---|
| Serena | 2 | 1.081e-6 (1.025e-6) | 0.081444 (0.081444) | 3.8e-6 | 9.9e-6 |
| Serena | 4 | 1.013e-6 (1.025e-6) | 0.081444 (0.081444) | 2.1e-6 | 1.0e-5 |
| Bump | 2 | 2.367e-2 (2.873e-2) | 0.86818 (0.86819) | 1.3e-4 | 4.5e-4 |
| Bump | 4 | 2.321e-2 (3.404e-2) | 0.86784 (0.86811) | 2.8e-3 | 1.3e-3 |
| Queen | 2 | 6.506e-2 (6.220e-2) | 0.940777 (0.940801) | 4.3e-4 | 8.1e-4 |
| Queen | 4 | 6.365e-2 (6.498e-2) | 0.940818 (0.940782) | 6.5e-4 | 4.7e-4 |

**What this shows.** On Serena and Queen, and on Bump with 2 GPUs, the errors
agree with aCG's to 4–6 digits, and our x is as close to or closer to aCG's
on the same GPU count than aCG's 1-GPU and N-GPU answers are to each other.
The residuals are within the normal up-and-down oscillation described in
section 1. The true residual equals the residual the solver reported, so the
distributed SpMV is right. The halo moves exactly as many bytes per GPU as
aCG's logs report.

**Bump on 4 GPUs needed a closer look.** Its x is 2.8e-3 from aCG's, twice
aCG's own 1-vs-4 difference, and its error agrees to 3 digits rather than 4.
To tell a bug from rounding, all six correct-by-construction solutions were
compared pairwise (‖xi − xj‖/‖xj‖):

|  | aCG 1 | aCG 2 | aCG 4 | Triton 1 | Triton 2 | Triton 4 |
|---|---|---|---|---|---|---|
| aCG 1 | — | 4.5e-4 | 1.3e-3 | 1.8e-3 | 5.8e-4 | 4.2e-3 |
| aCG 2 | 4.5e-4 | — | 8.8e-4 | 1.4e-3 | 1.3e-4 | 3.7e-3 |
| aCG 4 | 1.3e-3 | 8.8e-4 | — | 4.8e-4 | 7.5e-4 | 2.8e-3 |
| Triton 1 | 1.8e-3 | 1.4e-3 | 4.8e-4 | — | 1.2e-3 | 2.4e-3 |
| Triton 2 | 5.8e-4 | 1.3e-4 | 7.4e-4 | 1.2e-3 | — | 3.6e-3 |
| Triton 4 | 4.2e-3 | 3.7e-3 | 2.8e-3 | 2.4e-3 | 3.6e-3 | — |

The five other solutions differ from one another by 1.3e-4 to 1.8e-3. Even
aCG and `triton-acg` on one GPU differ by 1.8e-3, so on Bump rounding alone
moves x by about 1e-3 after 10,000 iterations. Triton on 4 GPUs sits 2.4–4.2e-3
from the rest: at the edge of the group, not far outside it.

The deciding test: the 4-GPU run was repeated with other SpMV configurations.
The SpMV's BLOCK_K sets the order in which each row's products are added, so
changing it changes only the rounding:

| Inner / outer SpMV | Error | x diff vs aCG 4 | vs the tuned run |
|---|---|---|---|
| 32x16 / 128x16 (tuned run's BLOCK_K) | 0.86781 | 3.1e-3 | 2.8e-4 |
| 32x16 / 64x8 | 0.86799 | 1.3e-3 | 1.6e-3 |
| 128x16 / 128x8 | 0.86799 | 1.3e-3 | 1.6e-3 |

Changing BLOCK_K only in the outer SpMV (the border rows' ghost terms, about
1% of the nonzeros) moves x by 1.6e-3 and brings it to 1.3e-3 from aCG's
4-GPU x, exactly aCG's own 1-vs-4 difference. So the tuned run's distance was
rounding: a different order of a few additions grows into differences of a
few 1e-3 on this matrix. The two runs with the same BLOCK_K are bit for bit
identical, which also shows the solver is deterministic (block size and warp
count do not change the result, only the order of additions does).

### Two and four GPUs, run to convergence

| Matrix | GPUs | Iterations (aCG) | Difference | True residual | Error (aCG) | x diff vs aCG |
|---|---|---|---|---|---|---|
| Serena, 1e-9 | 2 | 29,229 (29,265) | −0.12% | 9.766e-10 | 0.081439 (0.081439) | 8.2e-9 |
| Serena, 1e-9 | 4 | 29,315 (29,257) | +0.20% | 9.657e-10 | 0.081439 (0.081439) | 5.5e-10 |
| Bump, 1e-2 | 2 | 12,891 (13,166) | −2.1% | 9.897e-3 | 0.8480 (0.8463) | 1.6e-2 |
| Bump, 1e-2 | 4 | 13,730 (13,157) | +4.4% | 9.834e-3 | 0.8427 (0.8464) | 3.3e-2 |
| Queen, 1e-2 | 2 | 34,457 (34,731) | −0.79% | 9.788e-3 | 0.8156 (0.8144) | 5.4e-3 |
| Queen, 1e-2 | 4 | 33,817 (34,860) | −3.0% | 9.711e-3 | 0.8186 (0.8138) | 2.3e-2 |

**What this shows.** On Serena the iteration counts agree within 0.2%, the
error is identical to 6 digits, and x agrees with aCG's to 1e-8 or better.

On Bump and Queen all runs meet the tolerance, but stop at iterations up to
4.4% apart, and x differs accordingly (an extra 600 iterations, as Bump on 4
GPUs ran, lowers the error from 0.8464 to 0.8427). The differences are of
the same size as aCG's own: aCG on 2 or 4 GPUs stops 4.6% earlier than aCG on
1 GPU, and its x then differs by 3.4–3.5e-2.

#### Why converged runs on Bump and Queen stop at different iterations

| Run | Residual / tolerance in the last 2,000–4,000 iterations: lowest | median | highest | First time below 1.2× the tolerance | Stopped |
|---|---|---|---|---|---|
| Queen, 4 GPUs (last 4,000) | 1.05 | 1.65 | 2.67 | 31,356 | 33,817 |
| Bump, 2 GPUs (last 2,000) | 1.01 | 2.07 | 6.77 | 11,189 | 12,891 |
| Bump, 4 GPUs (last 2,000) | 1.00 | 1.89 | 5.87 | 11,882 | 13,730 |

For thousands of iterations the residual swings between just above the
tolerance and several times it, while its typical value falls only slowly.
The solver stops at the first downward swing that crosses the line, which can
come anywhere in a window thousands of iterations wide: Bump on 2 GPUs first
came within 20% of the tolerance at iteration 11,189 but did not cross it
until 12,891. Any rounding difference, including the one between aCG on 1 and
2 GPUs, shifts that moment. For Bump and Queen at this tolerance, the
fixed-iteration comparison above is the meaningful one.

### Automated tests (`test_cg_dist.py`, all pass)

- 1 GPU, on two Poisson grids, one run to a tolerance and one for a fixed
  count: residual history and x bitwise equal to `triton-acg`.
- 2 and 4 GPUs on a 3D Poisson grid split into contiguous slabs: the
  iteration count is within 1 of the single-GPU solver's, the residual history
  agrees to 1e-6 relative, and x to 1e-9.
- 4 GPUs with rows assigned to GPUs at random, so most rows are border rows
  and every GPU exchanges data with every other: the same checks pass. This
  exercises the halo far harder than METIS partitions do.

These grids are well conditioned, so rounding differences do not grow and
the comparisons can be tight; that is why they agree to 1e-9 while Bump and
Queen do not.

## 5. Triton on several GPUs: speed

| Matrix | GPUs | aCG µs/iter | Triton µs/iter | Triton / aCG | aCG speedup | Triton speedup |
|---|---|---|---|---|---|---|
| Serena | 1 | 823.7 | 832.4 | 1.01 | 1.00 | 1.00 |
| Serena | 2 | 478.0 | 730.2 | 1.53 | 1.72 | 1.14 |
| Serena | 4 | 294.3 | 745.9 | 2.53 | 2.80 | 1.12 |
| Bump | 1 | 1663.5 | 1573.2 | 0.95 | 1.00 | 1.00 |
| Bump | 2 | 904.2 | 1055.6 | 1.17 | 1.84 | 1.49 |
| Bump | 4 | 494.5 | 846.2 | 1.71 | 3.36 | 1.86 |
| Queen | 1 | 3842 | 3892 | 1.01 | 1.00 | 1.00 |
| Queen | 2 | 2020 | 2151 | 1.06 | 1.90 | 1.81 |
| Queen | 4 | 1055 | 1365 | 1.29 | 3.64 | 2.85 |

(Fixed 10,000 iterations. The 1-GPU Triton row is `triton-acg`. The converged
runs give the same per-iteration times within 3%.)

**What this shows.** The Triton solver stops getting faster beyond 2 GPUs on
Serena and falls further behind aCG the more GPUs it uses on every matrix.
On 4 GPUs it is 350–450 µs per iteration slower than aCG on Serena and Bump,
and 310 µs on Queen: roughly a constant amount, regardless of the matrix.
That points to a fixed cost per iteration, not to the GPU work, which scales
with the matrix.

Why: in this design the CPU waits for the GPU once per iteration, to read
r·r and test convergence, as aCG does. The next iteration can only start
after the CPU has issued all of its work, so the CPU time spent issuing an
iteration adds to the GPU time instead of overlapping with it. Measured on 4
GPUs (Serena), CPU time per call:

| Call | Per iteration | CPU time per call | CPU time per iteration |
|---|---|---|---|
| Halo exchange (`batch_isend_irecv` + wait, with the pack kernel) | 1 | 220 µs | 220 µs |
| `dist.all_reduce` of one number | 2 | 60 µs | 120 µs |
| Dot product (two Triton launches) | 2 | 32 µs | 64 µs |
| Vector update (one Triton launch) | 3 | 20 µs | 60 µs |
| SpMV launch (inner and outer) | 2 | ≈25 µs | ≈50 µs |
| Copies, events, synchronization | — | 12–14 µs | ≈40 µs |
| **Total** | | | **≈570 µs** |

On 4 GPUs Serena's whole iteration takes aCG 294 µs, and our inner SpMV takes
about 190 µs of GPU time. The 570 µs of CPU time per iteration is larger than
all the GPU work, so it decides the iteration time, which therefore stays
near 730–750 µs on 2 and 4 GPUs. Bump has 2× and Queen 5× Serena's GPU work
per iteration, so part of the same overhead overlaps with GPU work and costs
a smaller fraction: Bump still reaches 1.86× and Queen 2.85× on 4 GPUs. On 1
GPU, Triton is as fast as aCG or faster (Bump), so the kernels are not what
holds it back. aCG issues the same sequence from C, where each call costs a
few microseconds.

This is a property of driving the GPU from Python, not of the GPU work
(which is aCG's, kernel for kernel) or of NCCL's data transfer (a few µs at
these sizes). Recording one iteration's GPU work, including the halo
exchange and both allreduces, as a CUDA graph and replaying it each
iteration removes this CPU cost (implemented and measured in section 8).

## 6. Profiles: aCG and Triton step by step

Both solvers on Bump_2911, 4 GPUs, 500 iterations (after their warmups),
traced with Nsight Systems 2025.6.1
(`/opt/nvidia/nsight-systems/2025.6.1/bin/nsys`, not on PATH).

**How it was measured.**

- **GPU time.** Both runs traced with the same settings
  (`--trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none`). Each kernel and
  copy is matched to the host call that launched it, and labelled with the
  CG step it belongs to, in launch order. The two solvers issue the same
  steps in the same order (aCG's loop is `acgsolvercuda_solvempi` in
  `acg/cgcuda.c`).
- **Host time, aCG.** aCG has no NVTX ranges, so a step's host time is the
  time from the end of the previous step's launch call to the end of this
  step's.
- **Host time, Triton.** From NVTX ranges (`cg_dist.py --nvtx`, which names
  each step), in a second trace that records NVTX only. CUDA tracing adds a
  cost to every CUDA call: it slowed Triton from 846 to 1307 µs per iteration
  and aCG only from 495 to 550, because Triton makes more and slower calls.
  The NVTX-only trace ran at 871 µs per iteration, close to the 862 µs of an
  untraced run with `--nvtx` (836 µs without it; the ranges cost 3%, so they
  are off unless asked for).

**Per step, µs per iteration, mean over 500 iterations and the 4 GPUs:**

| Step | GPU, aCG | GPU, Triton | Host, aCG | Host, Triton |
|---|---|---|---|---|
| Halo: pack | 4.0 | 4.2 | 8 | 26 |
| Halo: send/receive (NCCL) | 45 | **191** | 28 | **201** |
| SpMV, inner | 379 | **366** | 19 | 37 |
| Halo: unpack (aCG) / wait (Triton) | 4.1 | — | 6 | 15 |
| SpMV, outer | 15 | 16 | 16 | 43 |
| dot p·t | 13 | 16 | 19 | 36 |
| allreduce p·t (NCCL) | 23 | **197** | 21 | **73** |
| copy rr → rr_prev | 2.6 | 2.5 | 15 | 19 |
| r −= α t | 9.7 | 9.1 | 6 | 30 |
| dot r·r | 12 | 10 | 19 | 35 |
| allreduce r·r (NCCL) | 13 | **88** | 20 | **65** |
| copy r·r to the host | 2.2 | 2.1 | 15 | 44 |
| x += α p | 10 | 9.2 | 7 | 30 |
| p = β p + r | 7.7 | 7.6 | 6 | 23 |
| **Host: issue the iteration** | | | **≈200** | **≈750** |
| **Host: wait for r·r** | | | 346 | 118 |

(aCG's SpMV rows include cuSPARSE's small scaling kernel before each SpMV,
and its dots include cuBLAS's second reduction kernel, as Triton's include
its `reduce_kernel`. Triton's host steps sum to 795 µs; the other 76 µs of
its 871 µs iteration is Python between the ranges. aCG's host times come
from the CUDA-traced run, so if anything they are slightly high.)

**What this shows.**

1. **The GPU work is the same.** Triton's inner SpMV is 3% faster than
   cuSPARSE's (366 vs 379 µs), the outer SpMV and the vector kernels are
   within a microsecond or two, and both copies take the same time. Without
   waiting, an iteration is about 470 µs of GPU work in both solvers.
2. **The NCCL rows measure waiting, not communication.** Both solvers send
   the same bytes with the same NCCL kernels. aCG's allreduces take 13–23 µs,
   Triton's 88–197 µs, and its halo 191 µs against 45. An NCCL kernel starts
   on each GPU as soon as that GPU reaches it and then spins until every rank
   has launched its part, so its duration includes waiting for the slowest
   rank's CPU. In aCG the CPUs are ahead of the GPUs and arrive together; in
   Triton they are behind, by different amounts on each rank.
3. **aCG's CPU runs ahead of its GPU.** It issues the whole iteration in
   about 200 µs (a few microseconds per call, from C), then waits 346 µs for
   the GPU. Its iteration time is GPU time.
4. **Triton's CPU is the bottleneck.** It needs about 750 µs to issue work
   the GPU finishes in about 470 µs. Its 118 µs wait at the end is mostly
   waiting for the other ranks' CPUs to reach the allreduce. Where the 750 µs
   goes, against aCG:
   - **Halo send/receive: 201 µs against 28.** `dist.batch_isend_irecv`
     records and waits on CUDA events and checks for stream capture around
     every send and receive, then `wait()` adds more of the same; the trace
     shows about 40 such calls before NCCL's one kernel launch.
   - **The two allreduces: 138 µs against 41.** Each `dist.all_reduce` of one
     number also creates and destroys a CUDA event.
   - **Triton kernel launches: about 15–20 µs each, against about 6** for a
     launch from C. Nine launches per iteration make about 150 µs.
   - **The two torch copies: 63 µs against 30.**

This is the same conclusion as section 5, now measured per step and against
aCG directly: the kernels are as fast as aCG's, and the difference is the CPU
cost of issuing them from Python and `torch.distributed`. Section 8 captures
an iteration as a CUDA graph to remove almost all of the 750 µs.

**Reproduce.** Traces and aCG's log are in `~/matrices/Bump_2911/profile/`
(`acg-np4.nsys-rep`, `triton-np4.nsys-rep`, `triton-np4-nvtxonly.nsys-rep`);
they open in the Nsight Systems GUI. The scripts are in
`experiments/cg/profiling/`: `iters.py` splits a trace into iterations and
pairs each launch with its GPU work, `compare.py` prints the GPU and host
columns above, and `nvtx_only.py` the Triton host column. The traces were
taken with:

```bash
NSYS=/opt/nvidia/nsight-systems/2025.6.1/bin/nsys
# Triton: --trace=cuda,nvtx,osrt for the GPU columns, --trace=nvtx for the host column
$NSYS profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none -o triton-np4 \
  ../../.venv/bin/torchrun --standalone --nproc-per-node 4 cg_dist.py \
  ~/matrices/Bump_2911/parts/Bump_2911-parts4 \
  --b ~/matrices/Bump_2911/Bump_2911-fixed-10000/b.mtx --tol 0 --maxiter 500 --nvtx
# aCG: the mpirun command from HANDOFF.md, with --max-iterations 500 --residual-rtol 0
$NSYS profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none -o acg-np4 mpirun -np 4 ...
$NSYS export -t sqlite -o acg-np4.sqlite acg-np4.nsys-rep   # likewise for the others
python profiling/compare.py --acg acg-np4.sqlite --triton triton-np4.sqlite
python profiling/nvtx_only.py triton-np4-nvtxonly.sqlite
```

## 7. Scaling on MareNostrum 5: 1 to 32 GPUs

Both solvers on Serena, Bump_2911 and Queen_4147, on 1, 4, 16 and 32 GPUs
of MareNostrum 5's accelerated partition (4 NVIDIA H100 64 GB per node, 80
CPU cores per node; 16 GPUs are 4 nodes and 32 GPUs 8). Each GPU count
ran exactly 10,000 iterations of each solver for the timing and the x
comparison, then three 500-iteration Nsight Systems profiles (aCG, Triton
with CUDA tracing, Triton with NVTX only), as in section 6.

**Setup, and what was kept identical to the A100 runs.**

- **aCG**: the same source as the A100 runs (`~/repos/aCG/aCG-main` on
  MareNostrum 5, checked file by file against `~/repos/aCG`; the SC'26
  artifact's aCG on the same machine is a later, different version and was
  not used). Built in Release for sm_90 with gcc 13.2, CUDA 12.8 and Open
  MPI 4.1.5, without NVSHMEM.
- **NCCL**: aCG is linked to the NCCL that torch uses (2.29.3, from the
  venv), so both solvers communicate through the same library.
- **Triton**: the same Triton commit as on the A100 machine, torch 2.13. All
  7 tests (`test_partition`, `test_cg_dist`) pass on a MareNostrum 5 node.
- **Inputs**: the same matrix files and b vectors (checksums match). The 4-
  part partitions are the A100 runs' files; the 16- and 32-part ones were
  made with `mtxpartition` in the same way. Both solvers read the same
  partition file, and `partition.py` checks each split against a global
  SpMV (to 1e-16 or better).
- **Launch**: one process per GPU with 20 CPU cores, started by `srun`
  (aCG through PMIx; Triton through `mn5/rank.sh`, which sets torch's
  rank variables). On 1 GPU, aCG runs as one process and Triton is
  `cg_dist.py` on one rank, which the tests show is bit for bit the
  single-GPU `triton-acg` solver.

### Time per iteration (10,000 iterations)

| Matrix | GPUs | aCG µs/iter | Triton µs/iter | Triton / aCG | aCG speedup | Triton speedup |
|---|---|---|---|---|---|---|
| Serena | 1 | 644.4 | 660.4 | 1.02 | 1.00 | 1.00 |
| Serena | 4 | 205.2 | 407.6 | 1.99 | 3.14 | 1.62 |
| Serena | 16 | 166.8 | 659.3 | 3.95 | 3.86 | 1.00 |
| Serena | 32 | 169.1 | 843.7 | 4.99 | 3.81 | 0.78 |
| Bump | 1 | 1326.3 | 1306.4 | 0.98 | 1.00 | 1.00 |
| Bump | 4 | 357.8 | 539.7 | 1.51 | 3.71 | 2.42 |
| Bump | 16 | 200.6 | 683.8 | 3.41 | 6.61 | 1.91 |
| Bump | 32 | 179.6 | 881.1 | 4.91 | 7.39 | 1.48 |
| Queen | 1 | 3055.2 | 3052.3 | 1.00 | 1.00 | 1.00 |
| Queen | 4 | 791.3 | 935.0 | 1.18 | 3.86 | 3.26 |
| Queen | 16 | 291.3 | 704.0 | 2.42 | 10.49 | 4.34 |
| Queen | 32 | 223.8 | 863.8 | 3.86 | 13.65 | 3.53 |

(Speedups are against the same solver on 1 GPU.)

**What this shows.**

- **One GPU: the same speed.** Triton is within 2% of aCG on all three
  matrices (2% slower on Serena, 2% faster on Bump, equal on Queen). The
  H100 is 1.2–1.3× faster than the A100 for both.
- **aCG scales until communication latency dominates.** On 32 GPUs its GPU
  work per iteration is 45 µs (Serena) to 115 µs (Queen), but its NCCL
  operations (the halo and two allreduces, now between nodes) take about
  150–180 µs. So its iteration stops shrinking at about 170–240 µs: Serena
  gains nothing beyond 16 GPUs, Bump little, and Queen, with the most work
  per GPU, keeps scaling to 13.7×.
- **Triton gets slower beyond 4 GPUs (16 for Queen).** Its time per
  iteration rises to 840–880 µs on 32 GPUs, whatever the matrix: on 32
  GPUs it no longer depends on the GPU work, only on the CPU cost and on
  waiting (next subsection).

### Correctness at every scale

| Matrix | GPUs | Triton x vs aCG x (same GPUs) | aCG x vs aCG x on 1 GPU |
|---|---|---|---|
| Serena | 1 / 4 / 16 / 32 | 4.5e-6 / 6.4e-6 / 5.3e-7 / 4.8e-7 | — / 1.0e-5 / 3.6e-6 / 4.0e-6 |
| Bump | 1 / 4 / 16 / 32 | 2.8e-3 / 3.1e-3 / 2.5e-3 / 2.2e-3 | — / 2.8e-3 / 4.0e-3 / 9.6e-4 |
| Queen | 1 / 4 / 16 / 32 | 1.9e-3 / 5.7e-4 / 1.3e-3 / 7.0e-4 | — / 7.1e-4 / 1.6e-4 / 2.7e-4 |

(Relative 2-norm differences after 10,000 iterations.) Every difference
between Triton and aCG is of the size of aCG's own change between GPU
counts, which is rounding (section 4: splitting the rows changes the order
of the additions, and on Bump and Queen the differences grow over 10,000
iterations). Triton's error against the exact solution is the same at every
scale and as in the A100 runs: 0.081444 on Serena, 0.8680–0.8683 on Bump,
0.94075–0.94088 on Queen.

### Profiles: where an iteration goes at each scale

From the 500-iteration profiles, µs per iteration, mean over all ranks.
GPU columns: SpMV (inner and outer), the other kernels and copies, and the
NCCL kernels (halo and both allreduces; their time includes waiting for
the other ranks, section 6). Host columns: the time the CPU takes to issue
an iteration, and its wait for r·r at the end. For Triton the host columns
and the iteration come from the NVTX-only trace (CUDA tracing inflates
them), so the GPU and host columns of a Triton row are from two runs;
Triton's `NCCL` GPU column therefore includes extra spin-waiting caused by
CUPTI slowing the host during the CUDA-traced run (which is why on Serena
at 32 GPUs it exceeds the NVTX-only iteration time, 958 vs 951 µs).

| Matrix | GPUs | Solver | SpMV | other kernels | NCCL | host: issue | host: wait | iteration |
|---|---|---|---|---|---|---|---|---|
| Serena | 1 | aCG | 563 | 78 | — | 44 | 609 | 653 |
| Serena | 1 | Triton | 573 | 74 | — | 208 | 454 | 661 |
| Serena | 4 | aCG | 139 | 31 | 49 | 98 | 138 | 236 |
| Serena | 4 | Triton | 154 | 26 | 209 | 411 | 45 | 456 |
| Serena | 16 | aCG | 41 | 21 | 133 | 119 | 95 | 214 |
| Serena | 16 | Triton | 48 | 20 | 662 | 505 | 225 | 730 |
| Serena | 32 | aCG | 26 | 19 | 148 | 119 | 111 | 230 |
| Serena | 32 | Triton | 17 | 19 | 958 | 536 | 415 | 951 |
| Bump | 1 | aCG | 1119 | 202 | — | 43 | 1293 | 1336 |
| Bump | 1 | Triton | 1109 | 191 | — | 193 | 1111 | 1304 |
| Bump | 4 | aCG | 282 | 44 | 56 | 96 | 283 | 379 |
| Bump | 4 | Triton | 293 | 37 | 87 | 405 | 166 | 571 |
| Bump | 16 | aCG | 73 | 25 | 157 | 120 | 127 | 247 |
| Bump | 16 | Triton | 82 | 22 | 656 | 515 | 224 | 739 |
| Bump | 32 | aCG | 41 | 21 | 158 | 120 | 122 | 242 |
| Bump | 32 | Triton | 46 | 20 | 849 | 548 | 424 | 971 |
| Queen | 1 | aCG | 2759 | 283 | — | 44 | 3013 | 3057 |
| Queen | 1 | Triton | 2773 | 273 | — | 201 | 2848 | 3049 |
| Queen | 4 | aCG | 699 | 60 | 65 | 95 | 710 | 805 |
| Queen | 4 | Triton | 703 | 48 | 126 | 400 | 555 | 955 |
| Queen | 16 | aCG | 170 | 29 | 181 | 110 | 222 | 332 |
| Queen | 16 | Triton | 186 | 24 | 681 | 469 | 264 | 733 |
| Queen | 32 | aCG | 89 | 25 | 179 | 116 | 164 | 280 |
| Queen | 32 | Triton | 99 | 22 | 895 | 510 | 418 | 928 |

(Profiling slows aCG's iterations by 1% on 1 GPU to 36% on 32, compared
with the untraced runs above; Triton's NVTX-only iterations are 0–13%
slower than its untraced ones.)

**Halo neighbours per rank** (from the partitions), which drive the host
cost of the halo:

| Matrix | 4 GPUs | 16 GPUs | 32 GPUs |
|---|---|---|---|
| Serena | 3 | 8.5 (5–12) | 10.5 (2–16) |
| Bump | 3 | 9.2 (5–12) | 10.9 (6–15) |
| Queen | 2.5 (2–3) | 6.0 (3–9) | 8.5 (4–14) |

(Mean, with min–max.)

**Bump, step by step on 4 and 32 GPUs** (host time per step from the
NVTX-only Triton trace, GPU time from the CUDA-traced runs; µs):

| Step | GPU aCG 4 / 32 | GPU Triton 4 / 32 | host aCG 4 / 32 | host Triton 4 / 32 |
|---|---|---|---|---|
| halo send/recv | 38 / 68 | 44 / 185 | 11 / 19 | 100 / 231 |
| SpMV inner | 273 / 35 | 282 / 39 | 9 / 24 | 21 / 23 |
| allreduce p·t | 11 / 57 | 35 / 494 | 11 / 11 | 35 / 38 |
| allreduce r·r | 7 / 33 | 8 / 169 | 11 / 11 | 31 / 31 |
| wait for r·r | | | 283 / 122 | 166 / 424 |
| iteration | | | 379 / 242 | 571 / 971 |

**What the profiles show.**

1. **The GPU work keeps matching aCG and shrinks as expected.** Triton's
   SpMV is within 2% of cuSPARSE on 1 GPU and up to 17% slower on the
   smaller pieces of 4–16 GPUs (faster on Serena at 32 GPUs), and
   the other kernels take the same time. On 32 GPUs both do only 40–120 µs
   of GPU work per iteration.
2. **aCG is limited by communication latency, not by its CPU.** Its host
   issues an iteration in 95–120 µs on several GPUs and then waits. Its
   NCCL kernels grow from about 50–65 µs on 4 GPUs (one node) to about
   130–180 µs on 16 and 32 (between nodes), which sets its floor of about
   170–240 µs per iteration.
3. **Triton's CPU cost grows with the number of neighbours.** Issuing an
   iteration takes 400–410 µs on 4 GPUs and 470–550 µs on 16 and 32. Almost
   all of the growth is the halo: on Bump, `batch_isend_irecv` takes the
   host 100 µs with 3 neighbours and 231 µs with 10.9 on average, about
   10 µs per send or receive. MareNostrum 5's CPUs issue Triton's iteration
   faster than the A100 machine's (about 400 against 750 µs on 4 GPUs), but
   the cost per operation is the same kind.
4. **Every rank then waits for the slowest CPU.** An allreduce cannot
   finish until every rank has launched it, so each iteration is paced by
   the rank whose CPU takes longest, the one with the most neighbours (up
   to 14–16). This is the growing "wait for r·r" (166 → 424 µs on Bump)
   and the NCCL kernels of 650–960 µs on 16 and 32 GPUs, which are almost
   all waiting: aCG's same operations take 130–180 µs.

So on 32 GPUs Triton's iteration (840–880 µs untraced) is the slowest
rank's CPU time plus communication latency, and the GPU work (about 35–120
µs) no longer matters. This is the same cause as on one node (sections 5
and 6), made larger by more neighbours per rank and by waiting across
ranks. Section 8 captures an iteration as a CUDA graph to remove the
per-operation CPU cost, including the per-neighbour halo cost.

**Reproduce.** Scripts are in `experiments/cg/mn5/` (`env.sh`, `rank.sh`,
`partition.sbatch`, `check.sbatch`, `scaling.sbatch`; see the header of
each). On MareNostrum 5 everything lives in
`/gpfs/scratch/etur02/koc037305/cg-scaling/` (`code/`, `matrices/`,
`acg-build/`, `results/`, `logs/`). The tables come from
`python profiling/scaling.py results` (time per iteration, x difference,
profile breakdown; also writes `scaling.json`) and `profiling/compare.py`
and `nvtx_only.py` (per step). The `acc_debug` queue takes one job per user
at a time, so the GPU counts ran one after another.

## 8. The CUDA-graph variant (`cg_graph.py`)

Sections 5–7 trace the gap to aCG to the CPU time spent issuing each
iteration's operations from Python and `torch.distributed`. `cg_graph.py`
is the same solver with that cost removed: one iteration's GPU work is
captured once into a CUDA graph, and each iteration is a single replay.

**What changed, and what did not.** The kernels, the NCCL operations
(halo through `batch_isend_irecv`, two allreduces through
`dist.all_reduce`), their order and their arguments are `cg_dist.py`'s.
Inside the graph the iteration starts by recording "p ready" (the halo's
stream waits on it, as before), and the copy of r·r to the host joins back
into the main stream at the end, because a capture must end with every
forked stream joined. The host still reads r·r after every iteration and
stops as aCG does, so iteration counts are unchanged. The capture (about
1 ms, once per solve) is inside the timed solve.

**Correctness.** With the same SpMV configurations, `cg_graph.py` gives
bit for bit the same x and r·r history as `cg_dist.py`: checked by
`test_cg_graph.py` on 1 rank (in process, converged and fixed runs), 2 and
4 ranks (slabs) and 4 ranks with scattered rows, and on Bump with 4 A100s
for 2,000 iterations. In the runs below each program tunes its own SpMV
configurations, which changes the order of some additions, so x differs
from the eager runs' by rounding; against aCG it differs by 8.7e-5 to
2.8e-3 on Bump and Queen and 3e-6 to 1.1e-5 on Serena, as the eager
solver's did.

### Time per iteration, 4 A100s (10,000 iterations)

| Matrix | GPUs | aCG µs/iter | Triton eager | Triton graph | graph / aCG |
|---|---|---|---|---|---|
| Serena | 2 | 478.0 | 730.2 | 516.4 | 1.08 |
| Serena | 4 | 294.3 | 745.9 | 335.5 | 1.14 |
| Bump | 2 | 904.2 | 1055.6 | 885.1 | 0.98 |
| Bump | 4 | 494.5 | 846.2 | 531.2 | 1.07 |
| Queen | 2 | 2020 | 2151 | 2057.1 | 1.02 |
| Queen | 4 | 1055 | 1365 | 1088.7 | 1.03 |

### Time per iteration, MareNostrum 5 H100s (10,000 iterations)

| Matrix | GPUs | aCG µs/iter | Triton eager | Triton graph | graph / aCG | aCG speedup | graph speedup |
|---|---|---|---|---|---|---|---|
| Serena | 1 | 644.4 | 660.4 | 655.1 | 1.02 | 1.00 | 1.00 |
| Serena | 4 | 205.2 | 407.6 | 237.6 | 1.16 | 3.14 | 2.76 |
| Serena | 16 | 166.8 | 659.3 | 185.8 | 1.11 | 3.86 | 3.53 |
| Serena | 32 | 169.1 | 843.7 | 174.7 | 1.03 | 3.81 | 3.75 |
| Bump | 1 | 1326.3 | 1306.4 | 1306.0 | 0.98 | 1.00 | 1.00 |
| Bump | 4 | 357.8 | 539.7 | 383.8 | 1.07 | 3.71 | 3.40 |
| Bump | 16 | 200.6 | 683.8 | 226.7 | 1.13 | 6.61 | 5.76 |
| Bump | 32 | 179.6 | 881.1 | 207.7 | 1.16 | 7.39 | 6.29 |
| Queen | 1 | 3055.2 | 3052.3 | 3050.1 | 1.00 | 1.00 | 1.00 |
| Queen | 4 | 791.3 | 935.0 | 811.1 | 1.03 | 3.86 | 3.76 |
| Queen | 16 | 291.3 | 704.0 | 345.3 | 1.19 | 10.49 | 8.83 |
| Queen | 32 | 223.8 | 863.8 | 268.6 | 1.20 | 13.65 | 11.36 |

**Host time per iteration** (Bump, 4 A100s, 2,000 iterations, NVTX-only
trace): the replay takes the CPU **20.5 µs**, against about 750 µs to issue
the eager iteration (section 6); the CPU then waits 498 µs for the GPU. The
capture takes 0.9 ms once.

**What this shows.**

1. **The host cost was the whole difference on one node.** With it gone,
   Triton is between 2% faster (Bump, 2 A100s) and 14% slower than aCG on
   2 and 4 A100s, and 3–16% slower on 4 H100s, from 1.06–2.5× slower
   before.
2. **The graph variant scales like aCG across nodes.** On 32 GPUs it is
   3.2–4.8× faster than the eager version and 3–20% slower than aCG; its
   speedups (3.8×, 6.3×, 11.4×) follow aCG's (3.8×, 7.4×, 13.7×). Replaying
   the graph removes the per-neighbour cost of the halo, and with every CPU
   spending only a replay per iteration, no rank's CPU holds the others back
   at the allreduces.
3. **What remains, 5–55 µs per iteration, is not yet measured at scale.**
   On one node the replay itself (about 20 µs) is the likely part: the next
   iteration can be launched only after the host has read r·r, so the
   replay does not overlap with GPU work, while aCG issues each kernel as
   earlier ones run. Profiling the graph variant on 16 and 32 GPUs (with
   Nsight Systems' graph-node tracing) would show the rest.

The NCCL operations are still issued from the CPU, now once per graph
replay. GPU-initiated communication through NCCL's device API, which the
test in `nccl_device/` shows works on both machines (`NOTES.md`), is the
next step that removes the CPU from communication entirely.

**Reproduce.** Locally: `torchrun --standalone --nproc-per-node N
cg_graph.py <parts dir> --b <b.mtx> --tol 0 --maxiter 10000 --acg-x <aCG
x> --out <dir>` (outputs `~/matrices/<m>/triton-mgpu/np{2,4}-fixed-graph/`
and `.log`). On MareNostrum 5: `sbatch ... --export=ALL,GPUS=N,STEPS=triton,PROGRAM=cg_graph.py
mn5/scaling.sbatch`, which writes `<m>/np<N>/triton-graph/`.

## 9. GPU-initiated communication: the NCCL GIN variant (`cg_gin.py`)

`cg_graph.py` still issues every NCCL operation from the CPU, once per graph
replay. `cg_gin.py` removes the CPU from communication: its Triton kernels
exchange the halo and reduce the two dot products themselves, through
NCCL's device API (`NOTES.md`): NVLink loads and stores (**LSA**) between
GPUs of one node, and **GIN** puts (the GPU posts to the InfiniBand NIC
itself; GDAKI on MareNostrum 5) between nodes. There are no
`torch.distributed` calls inside an iteration, which is replayed as one CUDA
graph, as in `cg_graph.py`.

**How Triton calls NCCL** (`gin/`). NCCL's device API is C++ header
templates. `gin/nccl_triton.cu` wraps the parts the solver needs in seven C
functions (an LSA pointer to a peer's window, a local pointer, an LSA flag
raise and wait, a GIN put that increments a signal on the peer, a signal
wait, a flush). `gin/build.sh` compiles them with clang to LLVM bitcode for
sm_80 and sm_90, which Triton links into a kernel through `extern_libs`
(`gin/nccl_triton.py` declares them as Triton externs). Triton runs an
extern call on every thread, so each wrapper acts from thread 0 between
`__syncthreads()`. `gin/nccl_host.cu` is a small host library for the setup
(communicator, symmetric windows from `ncclMemAlloc`, the device
communicator with its GIN signals). Getting the bitcode to link took:

- CUDA 12 headers (the HPC SDK's 12.2): clang includes a texture header
  that CUDA 13 no longer has;
- `-std=gnu++17`, since NCCL's headers use `typeof`;
- a one-line `__stwt` (store write-through), which clang's CUDA headers
  lack;
- `-fgpu-flush-denormals-to-zero`: Triton refuses to link a module whose
  flush-to-zero setting differs from its own.

`gin/test_exchange.py` checks and times an exchange with every peer from a
Triton kernel: 21.7 µs per round from a CUDA graph on 4 A100s; 34.3 µs on
2 MareNostrum 5 nodes × 4 GPUs, 12.8 µs on 2 nodes × 1 GPU.

**What the solver does.** The kernels, their order and the streams are
`cg_graph.py`'s; only the communication changes.

- **Halo.** p lives in a symmetric window. `halo_send_kernel` runs one
  program per neighbour: for a neighbour on the same node it stores the
  border values straight into the neighbour's ghost entries and raises a
  flag there; for one on another node it packs them into the window's send
  area and sends them with one GIN put that increments the neighbour's
  signal. `halo_wait_kernel` waits for every neighbour before the outer
  SpMV.
- **Reductions** (p·t and r·r). With a power of two of ranks (every run
  here), a butterfly: in round j each rank sends its running sum to rank
  XOR 2^j and adds the partner's. Both partners add the same two numbers,
  so every rank ends with the same bits, after log2(ranks) rounds of one
  message each. (For other rank counts, every rank sends to every other and
  sums in rank order.)
- **Reuse without flushes.** The two reductions of an iteration alternate
  between two channels (slots, flags, GIN signals, use counter). A rank can
  overwrite a channel's slots only after every rank has contributed to the
  other channel, so every reader has finished with them; this makes GIN
  flushes unnecessary. Flags and signals count uses, through counters in
  device memory, since a CUDA graph cannot change kernel arguments between
  replays.

The order of the additions in the reductions differs from NCCL's, so on
several ranks the results equal `cg_dist.py`'s to rounding, not bit for
bit.

**A bug found at 16 GPUs, and fixed.** The first butterfly used one GIN
signal per channel and waited for it to reach the round's count. A
partner of a later round can send before the partner of an earlier round,
and its put then satisfied the earlier round's wait, which added a slot not
yet written. This can only happen once two or more rounds cross nodes
(from 16 GPUs at 4 per node). Those runs gave wrong answers (x up to 250
off aCG's on Bump with 32 GPUs) and were discarded. Each round now has its
own GIN signal (as each already had its own LSA flag), and the check below
runs at 16 and 32 ranks as well.

### Correctness

- **Tests** (`test_cg_gin.py`, all pass on 4 A100s): on 1 rank, bit for
  bit `cg_dist.py`'s x and r·r history (eager and graph); on 2 and 4 ranks
  (slabs and scattered rows), the single-GPU `triton-acg` solver's to
  rounding, as `test_cg_dist.py` checks `cg_dist.py`.
- **Across nodes** (`gin/check.sbatch`, 4 ranks per node, a 64³ 3D Poisson
  matrix, `cg_gin.py` against `cg_dist.py` on the same partition, both to
  1e-10):

  | Ranks (nodes) | Partition | Iterations | x difference | r·r history, max relative difference |
  |---|---|---|---|---|
  | 8 (2) | slabs | 181 / 181 | 4.5e-16 | 2.8e-12 |
  | 8 (2) | scattered | 181 / 181 | 6.8e-16 | 4.5e-10 |
  | 16 (4) | slabs | 181 / 181 | 9.6e-16 | 1.4e-11 |
  | 16 (4) | scattered | 181 / 181 | 7.5e-16 | 4.5e-10 |
  | 32 (8) | slabs | 181 / 181 | 1.0e-15 | 2.2e-11 |
  | 32 (8) | scattered | 181 / 181 | 9.6e-16 | 6.4e-11 |

  With scattered rows every rank neighbours every other, so the halo goes
  over both LSA and GIN; with 16 and 32 ranks, two and three butterfly
  rounds cross nodes.
- **Against aCG** (10,000 iterations, relative 2-norm difference of x):

  | Matrix | 1 / 4 / 16 / 32 GPUs (MareNostrum 5) | 2 / 4 GPUs (A100) |
  |---|---|---|
  | Serena | 4.5e-6 / 1.5e-6 / 1.1e-5 / 5.8e-6 | 1.9e-6 / 6.6e-7 |
  | Bump | 2.8e-3 / 1.3e-3 / 3.6e-3 / 2.7e-3 | 1.0e-3 / 7.8e-4 |
  | Queen | 1.9e-3 / 5.7e-4 / 4.7e-4 / 1.1e-3 | 3.2e-4 / 2.2e-4 |

  The same size as the eager solver's (section 7), which is rounding.
  The error against the exact solution is unchanged: 0.081444 on Serena,
  0.8680–0.8683 on Bump, 0.94075–0.94087 on Queen.

### Time per iteration, MareNostrum 5 H100s (10,000 iterations)

| Matrix | GPUs | aCG µs/iter | Triton graph | Triton GIN | GIN / aCG | aCG speedup | GIN speedup |
|---|---|---|---|---|---|---|---|
| Serena | 1 | 644.4 | 655.1 | 657.3 | 1.02 | 1.00 | 1.00 |
| Serena | 4 | 205.2 | 237.6 | 216.5 | 1.06 | 3.14 | 3.04 |
| Serena | 16 | 166.8 | 185.8 | 177.8 | 1.07 | 3.86 | 3.70 |
| Serena | 32 | 169.1 | 174.7 | 157.6 | **0.93** | 3.81 | 4.17 |
| Bump | 1 | 1326.3 | 1306.0 | 1309.3 | 0.99 | 1.00 | 1.00 |
| Bump | 4 | 357.8 | 383.8 | 366.7 | 1.02 | 3.71 | 3.57 |
| Bump | 16 | 200.6 | 226.7 | 212.3 | 1.06 | 6.61 | 6.17 |
| Bump | 32 | 179.6 | 207.7 | 197.1 | 1.10 | 7.39 | 6.64 |
| Queen | 1 | 3055.2 | 3050.1 | 3054.1 | 1.00 | 1.00 | 1.00 |
| Queen | 4 | 791.3 | 811.1 | 796.8 | 1.01 | 3.86 | 3.83 |
| Queen | 16 | 291.3 | 345.3 | 318.7 | 1.09 | 10.49 | 9.58 |
| Queen | 32 | 223.8 | 268.6 | 265.5 | 1.19 | 13.65 | 11.50 |

(The 1-GPU runs predate the butterfly fix, which does not affect one rank:
it has no rounds and no peers. The 4-GPU runs are on one node, where every
round is LSA; the 16- and 32-GPU runs are with the fix.)

### Time per iteration, 4 A100s (10,000 iterations)

| Matrix | GPUs | aCG µs/iter | Triton graph | Triton GIN | GIN / aCG |
|---|---|---|---|---|---|
| Serena | 2 | 478.0 | 516.4 | 476.6 | 1.00 |
| Serena | 4 | 294.3 | 335.5 | 303.6 | 1.03 |
| Bump | 2 | 904.2 | 885.1 | 845.8 | **0.94** |
| Bump | 4 | 494.5 | 531.2 | 485.2 | **0.98** |
| Queen | 2 | 2020 | 2057.1 | 2001.5 | **0.99** |
| Queen | 4 | 1055 | 1088.7 | 1045.5 | **0.99** |

On one node every exchange is LSA, and the GIN variant matches or beats
aCG: from 3% slower (Serena, 4 GPUs) to 6% faster (Bump, 2 GPUs), and
3–10% faster than the CUDA-graph variant.

### Profile: where the 32-GPU iteration goes

Bump on 32 GPUs, 500 iterations, Nsight Systems tracing each node of the
graph (`gin/profile.sbatch`, analysed by `gin/kernel_times.py`). GPU time
per iteration of each kernel, mean over the 32 ranks (largest rank in
brackets); a communication kernel's time includes waiting for its peers.

| Kernel | µs per iteration |
|---|---|
| butterfly reductions (p·t and r·r) | 110.0 (114.7) |
| SpMV, inner and outer | 45.9 (50.6) |
| halo send | 29.0 (36.3) |
| halo wait | 7.3 (12.5) |
| dot products (partials and reduce) | 7.5 |
| daxpy, daxpy, daypx | 6.4 |
| use counters | 0.8 |
| **iteration (wall)** | **217.8** |

(Tracing every graph node slows the iteration from 197 to 218 µs.)

**What this shows.**

1. **GIN is the fastest Triton variant on several GPUs.** On MareNostrum 5
   it is 1–10% faster than the CUDA-graph variant at 4, 16 and 32 GPUs, and
   it beats aCG on Serena at 32 GPUs (157.6 against 169.1 µs). Elsewhere it
   is 1–19% slower than aCG; the gap is largest where aCG scales furthest
   (Queen on 32 GPUs).
2. **The halo is cheaper than aCG's.** Sending and waiting take 36 µs of
   the 32-GPU iteration on Bump, against 68 µs for aCG's NCCL halo
   (section 7).
3. **The reductions are now the cost.** Half of the iteration (110 µs) is
   the two butterfly reductions, 55 µs each, against 33–57 µs for each of
   aCG's NCCL allreduces at the same scale (section 7, including waiting).
   With 4 GPUs per node, three of the five rounds cross nodes, and each
   cross-node round is a GIN put and a wait for the partner's, which the
   device API test timed at about 18 µs between two nodes (`NOTES.md`).
   The first version, where every rank sent to every other, took 304 µs per
   iteration in its reductions (wrong results at that scale too, from the
   signal bug), so the butterfly is a 2.8× improvement, but not yet
   NCCL's latency.

Ways to cut the reductions and launch gap further — inline 8-byte GIN
`putValue`, hierarchical intra-node LSA + inter-node GIN leader butterfly,
and pinned-flag overlap of `daxpy_alpha`/`daypx_beta` with host sync and the
next graph replay — are implemented and measured in section 10. A pipelined
CG with one reduction per iteration (against aCG's `--solver acg-pipelined`)
remains untried.

**Reproduce.** `gin/build.sh` first (bitcode and host library; prefers
Triton's bundled clang++ with CUDA >= 12.8 so DOCA emits native PTX
acquire/release fences, see the script). Locally:
`torchrun --standalone --nproc-per-node N cg_gin.py <parts dir> --b <b.mtx>
--tol 0 --maxiter 10000 --acg-x <aCG x> --out <dir>` (outputs
`~/matrices/<m>/triton-mgpu/np{2,4}-fixed-gin/` and `.log`). On MareNostrum
5: `sbatch ... --export=ALL,GPUS=N,STEPS=triton,PROGRAM=cg_gin.py
mn5/scaling.sbatch` (writes `<m>/np<N>/triton-gin/`), `sbatch --nodes=N
gin/check.sbatch` and `sbatch --nodes=8 --export=ALL,GPUS=32
gin/profile.sbatch`.

## 10. MareNostrum 5 re-run after GIN/graph fixes and optimizations (2026-12-07)

Following a code review of `experiments/cg/` (commit `1665886`, merged in PR
#4), `cg_gin.py`, `cg_graph.py`, `acg_kernels.py`, and `gin/` were updated
and re-measured on MareNostrum 5 across 1, 4, 16, and 32 H100s (preserving
the section 8–9 `triton-graph` / `triton-gin` / `profile-gin` outputs and
writing the new runs to `triton-graph-v2`, `triton-gin-v2`, and
`profile-gin-v2`).

**What changed.**

- **Correctness and bitcode toolchain (`gin/`):** added `__threadfence_system()`
  before `gin.put` in `nt_gin_put_signal`, trailing `__syncthreads()` in
  `nt_lsa_signal` and `nt_gin_put_signal`, explicit teardown of windows,
  `ncclDevComm`, and communicators, `ctypes` `argtypes`, and capability checks.
  `gin/build.sh` now compiles bitcode with Triton's bundled Clang 23 + CUDA 13
  headers so DOCA emits native PTX `fence.acquire`/`fence.release` instead of
  the pre-12.8 fallback.
- **Inline GIN `putValue` + hierarchical reductions (`cg_gin.py`):** added
  `nt_gin_put_value_signal` (8-byte inline RDMA write directly in the WQE, no
  source HBM DMA read) and `allreduce_hierarchical_kernel` for uniform
  multi-node layouts with a power-of-two number of nodes (intra-node LSA gather
  to local rank 0, inter-node `putValue` butterfly among node leaders, then
  intra-node LSA broadcast). Also moved `stream.wait_event(sent)` before
  `allreduce(pdott)` to avoid GIN QP contention with `halo_send_kernel`.
- **Overlapped graph sync (`cg_gin.py`, `cg_graph.py`):** instead of calling
  `stream.synchronize()` after each replay (which drained `daxpy_alpha` and
  `daypx_beta` before waking the host), `copystream` copies a completion
  counter right after `r·r` and the host waits on that pinned flag
  (`nt.wait_host_flag` in `cg_gin.py`, numpy view in `cg_graph.py`),
  overlapping the host check and next `graph.replay()` with the trailing vector
  updates.
- **Compute and tuning cleanups:** capped `acg_kernels.vector_grid` to
  `min(2 * SMs, cdiv(n, BLOCK))`, sized `dot`'s second-stage `reduce_kernel`
  block to `grid[0]` instead of `8192`, guarded division by zero in
  `acg_kernels.py`, and tuned `part.outer` with `accumulate=True`.

### Correctness

- **H100 unit tests** (`test_partition`, `test_cg_dist`, `test_cg_graph`,
  `test_cg_gin`, job `49834461`): all **17/17 pass**, including the new 3-rank
  non-power-of-two test exercising `allreduce_all_kernel` and zero-RHS /
  exact-convergence (`tol=0`, `maxiter > n`) checks.
- **Cross-node `gin/check.sbatch`** (64³ Poisson, tol `1e-10`, `cg_gin.py` vs
  `cg_dist.py`):

  | Ranks (nodes) | Job | Partition | Iterations | x difference | r·r history, max relative difference | `cg_gin` µs/iter |
  |---|---|---|---|---|---|---|
  | 8 (2) | 49833836 | slabs | 181 / 181 | 0.00e+00 | 0.00e+00 | 99.0 |
  | 8 (2) | 49833836 | scattered | 181 / 181 | 6.44e-16 | 3.58e-10 | 139.0 |
  | 32 (8) | 49833847 | slabs | 181 / 181 | 7.95e-16 | 4.48e-11 | 155.4 |
  | 32 (8) | 49833847 | scattered | 181 / 181 | 6.46e-16 | 6.60e-12 | 179.3 |

- **Against aCG** (10,000 iterations, relative 2-norm difference of x for new
  `cg_gin.py` on 1 / 4 / 16 / 32 H100s): Serena `6.97e-7 / 4.13e-6 / 3.01e-6 /
  4.90e-6`, Bump `2.55e-3 / 9.68e-4 / 5.84e-3 / 8.96e-4`, Queen `2.43e-3 /
  1.56e-3 / 1.16e-5 / 4.48e-4` (rounding, matching sections 7 and 9).

### Time per iteration, MareNostrum 5 H100s (10,000 iterations, side by side)

Both Triton columns use CUDA graphs: `cg_graph.py` (Triton graph v2) and
`cg_gin.py` (Triton GIN v2) each capture one iteration as a CUDA graph and
replay it (`solve(..., graph=True)` is the default, and the timed run does not
change it). The profile below confirms it: rank 0 of `profile-gin-v2` shows
502 `cudaGraphLaunch` calls for 500 timed iterations plus 2 in the warm-up.

| Matrix | GPUs | aCG (µs/iter) | Triton graph v2 (µs/iter) | vs old graph | Triton GIN v2 w/Graphs (µs/iter) | vs old GIN | GIN v2 / aCG | aCG speedup | GIN v2 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 644.4 | 647.6 | −7.5 | 648.8 | −8.5 | 1.01× | 1.00 | 1.00 |
| Serena | 4 | 205.2 | 229.4 | −8.2 | 210.6 | −5.9 | 1.03× | 3.14 | 3.08 |
| Serena | 16 | 166.8 | 187.7 | +1.9 | 173.6 | −4.2 | 1.04× | 3.86 | 3.74 |
| Serena | 32 | 169.1 | **161.4** | −13.3 | **143.9** | −13.7 | **0.85×** | 3.81 | **4.51** |
| Bump | 1 | 1326.3 | **1299.3** | −6.7 | **1300.7** | −8.6 | **0.98×** | 1.00 | 1.00 |
| Bump | 4 | 357.8 | 378.6 | −5.2 | 360.6 | −6.1 | 1.01× | 3.71 | 3.61 |
| Bump | 16 | 200.6 | 233.4 | +6.7 | 210.5 | −1.8 | 1.05× | 6.61 | 6.18 |
| Bump | 32 | 179.6 | 191.9 | −15.8 | 182.3 | −14.8 | **1.02×** | 7.39 | **7.14** |
| Queen | 1 | 3055.2 | **3042.9** | −7.2 | **3045.1** | −9.0 | **1.00×** | 1.00 | 1.00 |
| Queen | 4 | 791.3 | 807.1 | −4.0 | **780.2** | −16.6 | **0.99×** | 3.86 | 3.90 |
| Queen | 16 | 291.3 | 342.3 | −3.0 | 316.7 | −2.0 | 1.09× | 10.49 | 9.61 |
| Queen | 32 | 223.8 | 252.8 | −15.8 | 247.0 | −18.5 | 1.10× | 13.65 | **12.33** |

(Jobs `49834461` for 1 and 4 GPUs, `49834333` for 16 GPUs across 4 racks
`as01r1b07,as03r3b13,as06r2b03,as06r5b04`, and `49833955` for 32 GPUs on
`as02r5b[...]`. On 2 idle A100s locally over 2,000 iterations of Serena,
`cg_gin.py` also dropped from 476.6 to **455.6 µs/iter**, 4.7% faster than
aCG's 478.0 µs, and `cg_graph.py` dropped from 516.4 to **507.9 µs/iter**.)

### Profile: 32-GPU Bump before vs after (`profile-gin-v2`, job `49833955`)

500 iterations, `--cuda-graph-trace=node`, mean over the 32 ranks (largest rank
in brackets):

| Kernel | Section 9 `cg_gin` (µs/iter) | **New `cg_gin` (µs/iter)** | Delta |
|---|---|---|---|
| reductions (`butterfly` → **`hierarchical` + `putValue`**) | 110.0 (114.7) | **99.6 (105.3)** | **−10.4** |
| SpMV, inner and outer | 45.9 (50.6) | 45.8 (49.3) | −0.1 |
| halo send (overlapped) | 29.0 (36.3) | 31.0 (36.7) | +2.0 |
| halo wait | 7.3 (12.5) | 8.1 (12.4) | +0.8 |
| dot products (`dot_kernel` + `reduce_kernel`) | 7.5 | **6.6** (3.9 + 2.7) | **−0.9** |
| `daxpy_minus_alpha`, `daxpy_alpha`, `daypx_beta` | 6.4 | 6.3 (2.2 + 2.2 + 1.9) | −0.1 |
| `tick_kernel` | 0.8 | 0.8 | 0.0 |
| **iteration (wall, traced)** | **217.8** | **207.7** | **−10.1** |
| **iteration (wall, untraced 10k iters)** | **197.1** | **182.3** | **−14.8** |

**What this shows.**

1. **`cg_gin.py` improved at every single GPU count and matrix.** On 32 H100s
   it drops **13.7–18.5 µs/iter**: **15% faster than aCG on Serena** (143.9 vs
   169.1 µs, scaling 4.51× vs aCG's 3.81×), within **1.5% on Bump** (182.3 vs
   179.6 µs, down from +9.7%), and **10% slower on Queen** (247.0 vs 223.8 µs,
   down from +18.6%). On 4 H100s it now also beats aCG on Queen (780.2 vs
   791.3 µs).
2. **Hierarchical `putValue` reductions save ~10.4 µs/iter on 32 GPUs**, and
   overlapping the pinned-flag sync/replay with `daxpy_alpha` + `daypx_beta`
   plus tighter `dot`/`vector_grid` sizing accounts for the rest — also
   speeding up `cg_graph.py` by **13.3–15.8 µs/iter** at 32 GPUs (where
   `cg_graph.py` now beats aCG on Serena, 161.4 vs 169.1 µs).

## 11. Pipelined CG with NCCL GIN, no CUDA graph (`cg_pipelined.py`, 2026-12-08)

A second algorithm: aCG's pipelined CG (`acg-cuda --solver acg-pipelined`,
`acgsolvercuda_solve_pipelined` in `acg/cgcuda.c`), which needs **one
reduction per iteration** (of r·r and w·r together) instead of two, at the
cost of more vectors (w, q, z) and one wider vector update. The baseline
here is aCG's pipelined solver on the same matrix, b and partition; aCG's
standard solver (sections 3–10) is listed alongside.

**What the solver does** (`cg_pipelined.py`; the module docstring has the
details). Setup from x0 = 0: b·b (reduced, unused, as in aCG), r = b,
w = A r, z = t = p = 0, γ_prev = α_prev = ∞. Then each pass k:

1. γ = r·r and δ = w·r (two `dot`s, as aCG's two `cublasDdot`s), then
   **one** reduction of the pair;
2. copy γ to the host on a second stream;
3. q = A w: the halo of w (cg_gin's `halo_send_kernel`, LSA stores within a
   node, a GIN put between nodes) next to the inner SpMV, then the outer
   SpMV;
4. the host waits for γ and stops if √γ < tol·√γ₀;
5. aCG's fused update in one kernel: β = γ/γ_prev, α = γ/(δ − βγ/α_prev),
   z = q + βz, t = w + βt, p = r + βp, x += αp, r −= αt, w −= αz.

As the user asked, the iteration is issued **kernel by kernel from Python,
without a CUDA graph**; the communication is NCCL's device API, as in
`cg_gin.py`. Three things differ from aCG, none in the arithmetic:

- **The fused update's scalars.** aCG writes γ_prev and α_prev at the end
  of its fused kernel after a cooperative grid sync, which Triton has no
  equivalent of. The two scalars alternate between two pairs of slots
  instead: each pass reads one pair, and program 0 writes the other.
- **Reductions of a pair.** cg_gin's hierarchical, butterfly and
  all-to-all reductions, each message carrying two numbers (two LSA
  stores, or two inline GIN `putValue`s that both increment the round's
  signal, so a wait is for two increments per use). Reductions alternate
  between cg_gin's two channels, one per pass.
- **When the halo of w may start.** NCCL's send/receive is a rendezvous, so
  aCG's halo for pass k + 1 can start as soon as w is updated. A GIN or LSA
  put has no matching receive, so a rank could overwrite a neighbour's
  ghosts of w while that neighbour is still reading them in pass k's outer
  SpMV. The halo therefore waits for pass k + 1's reduction, which no rank
  can finish before every rank has finished pass k. It still runs alongside
  the inner SpMV.

Like aCG, γ tested in pass k is r_k·r_k, before that pass's update, so a run
of n iterations reports the residual of iteration n − 1 (the true residual
below is recomputed from x, so it is of iteration n).

### Correctness

- **Tests** (`test_cg_pipelined.py`, 6 tests, all pass on 4 A100s and on an
  H100 node, job `49880151`, together with the 5 `test_cg_gin` tests
  after the change to `cg_gin.Exchange` below). The reference is a
  PyTorch transcription of aCG's pipelined CG on the whole matrix (cuSPARSE
  SpMV). On 1 rank and on 2, 3 (all-to-all reduction) and 4 ranks (slabs and
  scattered rows): iterations within one, x to 1e-9, and ‖r_k‖ to 1e-6
  relative or 1e-13·‖r_0‖ absolute. The absolute floor is new: pipelined
  CG's recurrence residual carries rounding of order ε‖r_0‖, which near
  ‖r‖ ≈ 1e-10‖r_0‖ shows as relative differences of up to 2e-5 (the first
  test run, with a relative 1e-6 only, failed on exactly those last few
  entries, as it would for any two correct pipelined solvers). Also: a
  second solve on the same communicator repeats the first bit for bit; a
  zero b returns at once; an exactly converged residual stays finite.
- **Across nodes** (`mn5/check_pipelined.sbatch`, 64³ Poisson, tol 1e-10,
  against the PyTorch reference on one GPU):

  | Ranks (nodes) | Job | Partition | Iterations | x difference | ‖r‖ history, max relative difference |
  |---|---|---|---|---|---|
  | 4 (1) | 49880151 | slabs | 181 / 181 | 9.9e-13 | 1.2e-5 |
  | 4 (1) | 49880151 | scattered | 181 / 181 | 9.1e-13 | 4.7e-6 |
  | 32 (8) | 49880230 | slabs | 181 / 181 | 1.5e-12 | 1.3e-5 |
  | 32 (8) | 49880230 | scattered | 181 / 181 | 9.3e-13 | 4.4e-6 |

  At 32 ranks the reduction is the hierarchical one (three GIN rounds
  between node leaders), and with scattered rows the halo uses LSA and GIN.
- **Against aCG's pipelined solver, 10,000 iterations** (relative 2-norm
  difference of x; aCG's own 1-vs-N difference in brackets):

  | Matrix | 1 / 2 / 4 A100s | 1 / 4 / 16 / 32 H100s (aCG vs aCG on 1 GPU) |
  |---|---|---|
  | Serena | 1.8e-5 / 2.3e-6 / 4.6e-5 | 1.5e-6 / 1.8e-5 / 3.8e-5 / 1.5e-5 (— / 2.3e-5 / 4.5e-5 / 6.4e-6) |
  | Bump | 2.0e-2 / 5.7e-3 / 1.0e-2 | 5.4e-3 / 6.4e-3 / 1.9e-2 / 8.2e-3 (— / 4.6e-3 / 9.7e-3 / 5.7e-3) |
  | Queen | 2.2e-3 / 1.8e-3 / 2.2e-3 | 1.9e-3 / 3.6e-3 / 1.9e-3 / 1.7e-3 (— / 2.8e-3 / 1.8e-3 / 2.7e-3) |

  Pipelined CG amplifies rounding more than standard CG (aCG's own
  pipelined solutions on 1, 2 and 4 A100s differ by up to 1.5e-2 on Bump,
  against 1.3e-3 for its standard solver), and Triton's differences are of
  that size. The error against x = 1 agrees at every scale (Serena 0.08145;
  Bump 0.8782–0.8800 for both solvers; Queen 0.94333–0.94348). Two cases
  were looked at more closely. **Serena on 4 A100s** (4.6e-5, about 3× aCG's
  own 1-vs-N spread): rerunning with three other SpMV block sizes, which
  change only the order of additions, moves Triton's x by 2.2–6.0e-5, and
  those runs are 1.3–2.4e-5 from aCG's, so this is rounding. **Bump on 16
  H100s** (1.9e-2): there aCG's own x is the outlier (error 0.88001 against
  0.8791–0.8794 for aCG on 1, 4 and 32 GPUs), and on the A100s two correct
  pipelined solutions (aCG and Triton on 1 GPU) are 2.0e-2 apart.

### Time per iteration, 4 A100s (10,000 iterations)

| Matrix | GPUs | aCG pipelined, 2-stream | Triton pipelined | Triton / aCG | aCG standard (section 3) |
|---|---:|---:|---:|---:|---:|
| Serena | 1 | 872.2 | 864.2 | 0.99× | 823.7 |
| Serena | 2 | 474.6 | 520.7 | 1.10× | 478.0 |
| Serena | 4 | 268.2 | 364.6 | 1.36× | 294.3 |
| Bump_2911 | 1 | 1743.8 | 1636.0 | 0.94× | 1663.5 |
| Bump_2911 | 2 | 911.9 | 956.6 | 1.05× | 904.2 |
| Bump_2911 | 4 | 481.8 | 542.8 | 1.13× | 494.5 |
| Queen_4147 | 1 | 3954.1 | 3990.6 | 1.01× | 3842.1 |
| Queen_4147 | 2 | 2030.4 | 2120.6 | 1.04× | 2020.0 |
| Queen_4147 | 4 | 1048.7 | 1132.5 | 1.08× | 1055.0 |

### Time per iteration, MareNostrum 5 H100s (10,000 iterations)

| Matrix | GPUs | aCG pipelined, 2-stream | Triton pipelined | Triton / aCG | aCG speedup | Triton speedup | aCG standard | Triton GIN v2 w/Graphs (section 10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 692.0 | 693.0 | 1.00× | 1.00 | 1.00 | 644.4 | 648.8 |
| Serena | 4 | 195.3 | 219.8 | 1.13× | 3.54 | 3.15 | 205.2 | 210.6 |
| Serena | 16 | 112.2 | 189.3 | 1.69× | 6.17 | 3.66 | 166.8 | 173.6 |
| Serena | 32 | 108.2 | 197.6 | 1.83× | 6.40 | 3.51 | 169.1 | 143.9 |
| Bump_2911 | 1 | 1402.3 | 1372.9 | 0.98× | 1.00 | 1.00 | 1326.3 | 1300.7 |
| Bump_2911 | 4 | 367.4 | 408.1 | 1.11× | 3.82 | 3.36 | 357.8 | 360.6 |
| Bump_2911 | 16 | 146.2 | 200.1 | 1.37× | 9.59 | 6.86 | 200.6 | 210.5 |
| Bump_2911 | 32 | 126.9 | 198.2 | 1.56× | 11.05 | 6.93 | 179.6 | 182.3 |
| Queen_4147 | 1 | 3152.6 | 3146.6 | 1.00× | 1.00 | 1.00 | 3055.2 | 3045.1 |
| Queen_4147 | 4 | 811.6 | 851.7 | 1.05× | 3.88 | 3.69 | 791.3 | 780.2 |
| Queen_4147 | 16 | 243.5 | 297.2 | 1.22× | 12.95 | 10.59 | 291.3 | 316.7 |
| Queen_4147 | 32 | 173.7 | 215.0 | 1.24× | 18.15 | 14.64 | 223.8 | 247.0 |

(Jobs `49880376` (1 GPU), `49880529` (4), `49880613` (16, 4 nodes) and
`49880685` (32, 8 nodes). aCG standard and Triton GIN are the section 7 and
10 runs, on other nodes and days.)

### Host time per iteration, Serena on 4 A100s

From an NVTX-only Nsight Systems trace (`--nvtx`, 2,000 iterations, 407
µs per iteration under the trace), mean per rank:

| Step (host) | µs per iteration |
|---|---:|
| two dots (4 launches) | 83.9 |
| halo send (counter tick, event, side-stream launch, event) | 70.1 |
| copy γ to the host (events, copy on the second stream) | 50.4 |
| fused update | 48.6 |
| outer SpMV | 37.5 |
| inner SpMV | 27.2 |
| reduction | 22.6 |
| halo wait | 19.2 |
| **wait for γ** | **14.0** |
| sum of ranges | 373.6 |

### What this shows

1. **On one GPU Triton's pipelined CG is as fast as aCG's** (within 2% on
   MareNostrum 5, 6% faster on Bump on an A100), so its kernels, including
   the fused six-vector update, are as fast as aCG's.
2. **aCG's pipelined solver is the better algorithm at scale.** With one
   reduction instead of two it is 22–36% faster than aCG's standard solver on
   32 H100s (108 vs 169 µs on Serena, 127 vs 180 on Bump, 174 vs 224 on
   Queen) and scales to 6.4×, 11.1× and 18.2×. Each GPU does a little more
   vector work, so on 1 GPU it is 3–7% slower than the standard solver.
3. **Without a CUDA graph, Triton's pipelined CG is limited by the CPU from
   16 GPUs on.** Its time stops falling at about 190–215 µs on 16 and 32
   H100s, whatever the matrix, so on 32 GPUs it is 1.24× (Queen) to 1.83×
   (Serena) slower than aCG's pipelined solver. On 4 A100s (Serena) the CPU
   spends about 375 µs issuing each iteration and waits only 14 µs for the
   GPU: the iteration is the time Python, Triton's launcher and the torch
   event and stream calls take to issue 11 launches and their events. On
   MareNostrum 5's faster CPUs the same work takes about 190 µs (not
   profiled there; this is the plateau). Pipelining in aCG only helps when
   the CPU runs ahead of the GPU: aCG issues the next pass while the GPU
   is still in the SpMV. In Triton the GPU waits for the CPU instead.
4. **It still beats eager standard CG by far** (sections 5 and 7: 844–881
   µs on 32 GPUs, against 198–215 here): the halo and the reduction cost the
   CPU one launch each instead of `torch.distributed`'s bookkeeping, and
   there is one reduction per iteration instead of two. On Queen at 32 GPUs
   it is also faster than the CUDA-graph standard-CG variants (215 vs 247
   µs for `cg_gin.py`, 253 for `cg_graph.py`), the one case where the GPU
   work still exceeds the CPU cost.

The way to close the gap is the one sections 8–10 took for standard CG:
capture a pass as a CUDA graph (with the convergence test reading γ from
a pinned flag as `cg_gin.py` does), or cut the per-launch CPU cost. By
rotating `pipelined_update_kernel` to the start of the next pass and
capturing two alternating graphs (`graph[k % 2]` for the alternating
reduction channel, ghost buffer, and `prev` scalar slot), a pipelined CG
CUDA graph needs **one replay per pass** while preserving exact `x_k` on
convergence and overlapping the host test and next replay with `q = A w`.
Not added yet; first we applied the graph-free (eager) fixes below to
measure how far eager pipelined CG goes on its own.

### After eager optimizations (v2, 2026-12-08)

To attack both GPU work and eager host overhead without adding a CUDA graph
yet, `cg_pipelined.py` was updated with six fixes:

1. **Cached `ri` and `wi` in `pipelined_update_kernel`** so each of the 7
   vectors is loaded once per iteration instead of loading `r` and `w`
   twice (verified in PTX: 11 `ld.global.b64` instructions down from 13).
2. **Fused `dot(r, r)` and `dot(w, r)`** into `dot2_kernel` + `reduce2_kernel`
   (4 launches → 2 launches; reads `r` once instead of twice).
3. **Eliminated `tick_kernel`** by passing the host-side `epoch` (and
   `gin_target = epoch * remote`) directly into `halo_send_eager_kernel`
   and `halo_wait_eager_kernel` (`do_not_specialize=["epoch"]`).
4. **Single 16-byte GIN put per reduction round** (`nt.gin_put_signal` of
   2 × float64) in `allreduce2_{all,butterfly,hierarchical}_kernel`,
   replacing two 8-byte `putValue` puts (1 RDMA write, 1 remote atomic, and
   1 doorbell per cross-node round instead of 2).
5. **Double-buffered `w`'s ghost region** (`ghost_0`, `ghost_1`), send
   buffer (`send_0`, `send_1`), halo flags (`HALO_0`, `HALO_1`), and halo
   GIN signals (`0`, `1`) in `cg_pipelined.Exchange` (`outer_views` offset
   into the same symmetric window so `part.outer` works unchanged).
6. **Concurrent `halo` + `allreduce2` overlapped with `q = A w`**:
   because `w`'s ghost buffer is double-buffered, `halo_send` starts on
   `sidestream` as soon as `w` is ready (no longer waiting for
   `allreduce2`), while `allreduce2` and `host_gamma.copy_` run on
   `reducestream` (dropping the third `copystream`), both overlapping with
   `inner`/`outer` SpMV on the main stream. Also fixed minor edge cases
   (`torch.cuda.current_stream(device)`, `max(host_gamma.item(), 0.0)`,
   skipping initial `w = A r` when `maxiter <= 0`, syncing all streams
   before returning).

**Verification (v2).**
- Local 4 × A100: `test_cg_pipelined` 6/6 pass (1, 2, 3, 4 GPUs; slabs and
  scattered).
- MareNostrum 5 H100 unit tests (job `49886576`): `test_cg_pipelined` +
  `test_cg_gin` 11/11 pass.
- MareNostrum 5 32-GPU (8 nodes) cross-node check (`mn5/check_pipelined.sbatch`,
  job `49886383`, 64³ Poisson, tol 1e-10):
  - `slabs`: PASS, 181/181 iters, `x diff = 1.46e-12`, `‖r‖ max rel diff = 1.31e-5`, `true_res = 9.43e-11` (180.3 µs/iter).
  - `scattered`: PASS, 181/181 iters, `x diff = 9.25e-13`, `‖r‖ max rel diff = 4.41e-6`, `true_res = 9.43e-11` (188.2 µs/iter).
- Against aCG pipelined (10,000 iterations), `x_vs_acg` matches the v1
  rounding envelope at every point (e.g. MN5 1/4/16/32 H100s: Serena
  `1.47e-6 / 1.59e-5 / 5.99e-5 / 1.41e-6`, Bump
  `5.36e-3 / 1.05e-2 / 2.18e-2 / 1.15e-2`, Queen
  `1.87e-3 / 2.15e-3 / 1.38e-3 / 1.89e-3`).

#### Time per iteration, 4 A100s: v1 vs v2 vs aCG pipelined (10,000 iterations, µs/iter)

| Matrix | GPUs | aCG pipelined, 2-stream | Triton pipelined v1 | **Triton pipelined v2** | v2 − v1 | v2 / aCG | `x_vs_acg` (v2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 872.2 | 864.2 | **854.8** | −9.4 | **0.98×** | 1.75e-5 |
| Serena | 2 | 474.6 | 520.7 | 514.3 | −6.4 | 1.08× | 6.98e-6 |
| Serena | 4 | 268.2 | 364.6 | 306.3 | **−58.3** | 1.14× | 1.44e-5 |
| Bump_2911 | 1 | 1743.8 | 1636.0 | **1616.1** | −19.9 | **0.93×** | 1.99e-2 |
| Bump_2911 | 2 | 911.9 | 956.6 | **881.6** | **−75.0** | **0.97×** | 5.56e-3 |
| Bump_2911 | 4 | 481.8 | 542.8 | 528.6 | −14.2 | 1.10× | 1.00e-2 |
| Queen_4147 | 2 | 2030.4 | 2120.6 | 2038.1 | **−82.5** | **1.00×** | 2.45e-3 |
| Queen_4147 | 4 | 1048.7 | 1132.5 | 1094.2 | **−38.3** | 1.04× | 2.25e-3 |

*(Queen_4147 1 GPU on A100 was not re-timed locally; Queen 1 GPU is timed on H100 below.)*

#### Time per iteration, MareNostrum 5 H100s: v1 vs v2 vs aCG pipelined (10,000 iterations, µs/iter)

| Matrix | GPUs | aCG pipelined, 2-stream | Triton pipelined v1 | **Triton pipelined v2** | v2 − v1 | v2 / aCG | v2 speedup | Triton GIN w/Graphs (sec 10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 692.0 | 693.0 | **687.7** | −5.3 | **0.99×** | 1.00 | 648.8 |
| Serena | 4 | 195.3 | 219.8 | 237.9 | +18.1 | 1.22× | 2.89 | 210.6 |
| Serena | 16 | 112.2 | 189.3 | 175.4 | **−13.9** | 1.56× | 3.92 | 173.6 |
| Serena | 32 | 108.2 | 197.6 | 179.8 | **−17.8** | 1.66× | 3.82 | 143.9 |
| Bump_2911 | 1 | 1402.3 | 1372.9 | **1350.9** | **−22.0** | **0.96×** | 1.00 | 1300.7 |
| Bump_2911 | 4 | 367.4 | 408.1 | 387.2 | **−20.9** | 1.05× | 3.49 | 360.6 |
| Bump_2911 | 16 | 146.2 | 200.1 | 187.5 | **−12.6** | 1.28× | 7.20 | 210.5 |
| Bump_2911 | 32 | 126.9 | 198.2 | 201.9 | +3.7 | 1.59× | 6.69 | 182.3 |
| Queen_4147 | 1 | 3152.6 | 3146.6 | **3118.4** | **−28.2** | **0.99×** | 1.00 | 3045.1 |
| Queen_4147 | 4 | 811.6 | 851.7 | 813.0 | **−38.7** | **1.00×** | 3.84 | 780.2 |
| Queen_4147 | 16 | 243.5 | 297.2 | 294.9 | −2.3 | 1.21× | 10.57 | 316.7 |
| Queen_4147 | 32 | 173.7 | 215.0 | 214.5 | −0.5 | 1.23× | 14.54 | 247.0 |

*(MN5 v2 jobs: `49886576` (1 and 4 GPUs + H100 unit tests), `49886531` (16 GPUs, 4 nodes across 3 racks `as02,as06,as07`), and `49886383` (32 GPUs, 8 nodes across 5 racks `as01,as02,as03,as06,as07` + cross-node check). Outputs in `results/<m>/np<N>/triton-pipelined-v2/`.)*

**What v2 shows.**

1. **Strong wins where GPU work or A100 launch count dominates.** Cutting
   the redundant `r`/`w` loads and fusing `dot2`+`reduce2` speeds up every
   1-GPU run so Triton pipelined now **beats aCG pipelined on 1 GPU across
   all three matrices** on both A100 and H100 (0.93–0.99×). On 2–4 A100s,
   eliminating 3 kernel launches per pass and overlapping `halo` +
   `allreduce2` with `q = A w` drops Serena 4-GPU by **58.3 µs** (1.36× →
   1.14×), Bump 2-GPU by **75.0 µs** (now **0.97×**, beating aCG), Queen
   2-GPU by **82.5 µs** (now **1.00×**, matching aCG), and Queen 4-GPU by
   **38.3 µs** (1.04×). On 4 H100s, Bump drops 20.9 µs (1.05×) and Queen
   drops 38.7 µs (matching aCG at **1.00×**, 813.0 vs 811.6 µs).
2. **Serena 4-H100 outlier (`219.8 → 237.9 µs`, +18.1 µs).** On 4 H100s
   Serena's GPU work is small (~150 µs), `tune_spmv` picked different outer
   block shapes across the two jobs, and running `halo` and `allreduce2` on
   two separate side streams adds extra Python stream/event bookkeeping
   when intra-node LSA `allreduce2` is already ~10 µs.
3. **At 16–32 H100s, eager Python launching still caps scaling at ~175–215
   µs.** Serena improves by 13.9 µs at 16 GPUs and 17.8 µs at 32 GPUs, and
   Bump improves by 12.6 µs at 16 GPUs, but at 32 GPUs the remaining 8
   eager Triton launches, 4 CUDA events, 2 side-stream context switches,
   and 32-rank CPU straggler wait at `allreduce2` keep v2 at **179.8 /
   201.9 / 214.5 µs** (1.23–1.66× slower than aCG pipelined's 108.2 /
   126.9 / 173.7 µs). This confirms empirically that **capturing the
   iteration in a rotated two-graph (`graph[k % 2]`) CUDA graph** is the
   necessary next step to match or beat aCG's pipelined solver at 16–32
   GPUs.

**Change to `cg_gin.py`.** `Exchange` takes `values` (default 1), the
numbers per reduction, and sizes its reduction slots by it;
`cg_pipelined.Exchange` passes 2. With the default, the window layout and
every kernel are unchanged (all `test_cg_gin` tests pass).

**Reproduce.** aCG locally: the `mpirun` command in `HANDOFF.md` with
`--solver acg-pipelined` (1 GPU: `-np 1 --comm none`, no partition); outputs
`~/matrices/<m>/acg-pipelined/np{1,2,4}-fixed.log` and `x-np*-fixed.mtx`.
Triton locally: `torchrun --standalone --nproc-per-node N cg_pipelined.py
<parts dir, or the .mtx for 1 GPU> --b <b.mtx> --tol 0 --maxiter 10000
--acg-x <aCG pipelined x> --out <dir>`; outputs
`~/matrices/<m>/triton-mgpu/np{1,2,4}-fixed-pipelined/` and `.log` (Serena's
SpMV-configuration reruns in `np4-fixed-pipelined-cfg-*/`). Tests:
`../../.venv/bin/python -m unittest -v test_cg_pipelined`. On MareNostrum 5:
`sbatch --nodes=N/4 --ntasks-per-node=4 --export=ALL,GPUS=N,STEPS="acg
triton",ACG_SOLVER=acg-pipelined,PROGRAM=cg_pipelined.py mn5/scaling.sbatch`
(1 GPU: `--nodes=1 --ntasks-per-node=1 --gpus-per-node=1`), writing
`<m>/np<N>/acg-pipelined{.log,-x.mtx}` and `triton-pipelined/`; and
`sbatch --nodes=N mn5/check_pipelined.sbatch` (on one node it runs the
unit tests first).

## 12. Pipelined CG with NCCL GIN and CUDA graphs (`cg_pipelined_graph.py`, 2026-12-08)

`cg_pipelined_graph.py` is section 11's eager solver (`cg_pipelined.py` v2:
the same kernels, streams and order) with each pass captured as a CUDA
graph. The host issues one graph launch per pass instead of 8 kernel
launches, 4 events and 2 side-stream switches. A fixed graph cannot take
new arguments or a host decision in the middle, so three things change:

- **The convergence test runs on the GPU.** After the reduction, a
  one-program `check_kernel` on the reduction stream sets the threshold
  tol·sqrt(γ₀) in pass 0 and writes stop = sqrt(γ) < threshold (or
  γ₀ = 0). The fused update reads stop and does nothing when it is set
  (`pipelined_update_kernel` gained an optional `HAS_STOP` flag). So the
  pass that converges leaves x, r and w as aCG's break before the update
  does, and the iteration count is aCG's. The host waits on a pinned pass
  counter that the check kernel advances (as `cg_gin.py` does). It then
  reads (γ, stop) and replays the next pass only if stop is clear: the
  host and the GPU make one decision, the GPU's. Its `sqrt` compiles to
  `sqrt.rn.f64`, the same correctly rounded square root as Python's
  `math.sqrt`.
- **Halo epochs live in device memory.** A one-program `tick_kernel` on the
  main stream advances the ghost slot's epoch before the halo send, and
  the send and wait kernels read it (the eager solver passes the epoch as
  an argument).
- **Two graphs.** Ghost slots, reduction channels and the
  (γ_prev, α_prev) pairs all alternate with period two, so even and odd
  passes replay two graphs. After the solve the `Exchange` is left where
  an eager solve would leave it (channel, ghost slot, epochs), so eager
  and graph solves can share it.

The host wakes when γ reaches pinned memory, which is soon after the
reduction, and queues the next replay behind q = A w and the update. As in
`cg_gin.py`, the graphs are captured inside each solve, so the timed region
includes the capture.

### Correctness

- **Same bits as the eager solver.** On 1 rank (graph, eager, graph again
  on one `Exchange`; an odd and an even number of passes) and on 4 ranks
  with scattered rows under torchrun, `cg_pipelined_graph.py` gives the
  same x and γ history, bit for bit, as `cg_pipelined.py`.
- **Tests:** `test_cg_pipelined_graph.py` runs all of
  `test_cg_pipelined.py`'s tests on the graph solver, against the PyTorch
  transcription of aCG's pipelined CG, and adds the bit-for-bit
  comparisons. 15/15 pass with `test_cg_pipelined` on the 4 local A100s.
  On an MN5 H100 node (job `49890453`) 20/20 pass, `test_cg_gin`
  included.
- **Across nodes** (`mn5/check_pipelined.sbatch` with
  `PROGRAM=cg_pipelined_graph.py`, 64³ Poisson, tol 1e-10, against the
  PyTorch reference):

  | Ranks (nodes) | Job | Partition | Iterations | x difference | ‖r‖ history, max relative difference | µs/iter |
  |---|---|---|---|---|---|---:|
  | 4 (1) | 49890453 | slabs | 181 / 181 | 9.9e-13 | 1.2e-5 | 41.7 |
  | 4 (1) | 49890453 | scattered | 181 / 181 | 9.1e-13 | 4.7e-6 | 69.7 |
  | 32 (8) | 49890568 | slabs | 181 / 181 | 1.5e-12 | 1.3e-5 | 86.7 |
  | 32 (8) | 49890568 | scattered | 181 / 181 | 9.3e-13 | 4.4e-6 | 102.7 |

  These are the eager solver's numbers in section 11, as the bit-for-bit
  tests predict. The eager solver's 32-rank times were 180.3 and 188.2 µs.
- **Against aCG's pipelined solver, 10,000 iterations** (relative 2-norm
  difference of x; on MareNostrum 5 against aCG run in the same job):

  | Matrix | 1 / 2 / 4 A100s | 1 / 4 / 16 / 32 H100s |
  |---|---|---|
  | Serena | 1.8e-5 / 2.3e-6 / 1.7e-5 | 3.8e-6 / 1.5e-5 / 1.9e-5 / 5.8e-5 |
  | Bump | 2.0e-2 / 8.0e-3 / 1.6e-2 | 7.4e-3 / 1.6e-2 / 3.4e-3 / 5.3e-3 |
  | Queen | 2.2e-3 / 2.5e-3 / 1.9e-3 | 1.9e-3 / 1.5e-3 / 2.4e-3 / 9.6e-4 |

  Rounding, of the size section 11 found for the eager solver and for aCG
  against itself. The error against x = 1 agrees at every scale (Serena
  0.08145; Bump 0.8781–0.8794; Queen 0.94333–0.94343). The eager and
  graph runs can differ from each other here because each run tunes its
  SpMV block shapes, which changes the order of additions.

### Time per iteration, MareNostrum 5 H100s (10,000 iterations)

aCG pipelined was rerun in each job (jobs `49890606` (1 GPU), `49890733`
(4), `49890830` (16, 4 nodes) and `49890905` (32, 8 nodes)); its times are
within 0.5% of section 11's except on 32 GPUs: Serena 113.9 against 108.2
µs, Queen 171.4 against 173.7.

| Matrix | GPUs | aCG pipelined, 2-stream | **Triton pipelined, graphs** | graphs / aCG | aCG speedup | graphs speedup | Triton pipelined, eager (section 11 v2) | Triton GIN v2 w/Graphs (section 10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 691.5 | **686.5** | **0.99×** | 1.00 | 1.00 | 687.7 | 648.8 |
| Serena | 4 | 195.4 | **193.2** | **0.99×** | 3.54 | 3.55 | 237.9 | 210.6 |
| Serena | 16 | 112.3 | **83.9** | **0.75×** | 6.16 | 8.18 | 175.4 | 173.6 |
| Serena | 32 | 113.9 | **85.4** | **0.75×** | 6.07 | 8.04 | 179.8 | 143.9 |
| Bump_2911 | 1 | 1402.2 | **1350.2** | **0.96×** | 1.00 | 1.00 | 1350.9 | 1300.7 |
| Bump_2911 | 4 | 367.0 | **359.7** | **0.98×** | 3.82 | 3.75 | 387.2 | 360.6 |
| Bump_2911 | 16 | 146.8 | **118.6** | **0.81×** | 9.55 | 11.38 | 187.5 | 210.5 |
| Bump_2911 | 32 | 127.0 | **106.8** | **0.84×** | 11.04 | 12.64 | 201.9 | 182.3 |
| Queen_4147 | 1 | 3152.0 | **3117.1** | **0.99×** | 1.00 | 1.00 | 3118.4 | 3045.1 |
| Queen_4147 | 4 | 811.3 | **794.8** | **0.98×** | 3.89 | 3.92 | 813.0 | 780.2 |
| Queen_4147 | 16 | 243.8 | **222.7** | **0.91×** | 12.93 | 14.00 | 294.9 | 316.7 |
| Queen_4147 | 32 | 171.4 | **138.8** | **0.81×** | 18.39 | 22.46 | 214.5 | 247.0 |

### Time per iteration, 4 A100s (10,000 iterations)

| Matrix | GPUs | aCG pipelined, 2-stream | **Triton pipelined, graphs** | graphs / aCG | Triton pipelined, eager (section 11 v2) |
|---|---:|---:|---:|---:|---:|
| Serena | 1 | 872.2 | **849.7** | **0.97×** | 854.8 |
| Serena | 2 | 474.6 | **445.2** | **0.94×** | 514.3 |
| Serena | 4 | 268.2 | **257.7** | **0.96×** | 306.3 |
| Bump_2911 | 1 | 1743.8 | **1610.7** | **0.92×** | 1616.1 |
| Bump_2911 | 2 | 911.9 | **842.9** | **0.92×** | 881.6 |
| Bump_2911 | 4 | 481.8 | **451.3** | **0.94×** | 528.6 |
| Queen_4147 | 1 | 3954.1 | **3951.1** | **1.00×** | — |
| Queen_4147 | 2 | 2030.4 | **2008.7** | **0.99×** | 2038.1 |
| Queen_4147 | 4 | 1048.7 | **1024.6** | **0.98×** | 1094.2 |

(aCG pipelined is section 11's run. Triton outputs in
`~/matrices/<m>/triton-mgpu/np{1,2,4}-fixed-pipelined-graph/`.)

### What this shows

1. **With CUDA graphs, Triton's pipelined CG is faster than aCG's
   pipelined solver at every point measured:** by 0–8% on 1 to 4 GPUs,
   and by 9–25% on 16 and 32 H100s. On 32 H100s it takes 85.4, 106.8 and
   138.8 µs per iteration against aCG's 113.9, 127.0 and 171.4. It scales
   to 8.0× (Serena), 12.6× (Bump) and 22.5× (Queen) on 32 GPUs, against
   aCG's 6.1×, 11.0× and 18.4×.
2. **The graphs remove the CPU limit that section 11 found.** At 16 and 32
   GPUs the time drops by 69–95 µs per iteration from the eager solver,
   which stopped at about 175–215 µs. Serena and Bump on 16 and 32 GPUs
   now run below 120 µs per iteration.
3. **It is the fastest Triton CG so far.** On 32 H100s it takes 41%
   (Serena), 41% (Bump) and 44% (Queen) less time per iteration than the
   CUDA-graph standard CG with GIN (`cg_gin.py`, section 10), with one
   reduction per iteration instead of two.
4. **Why it beats aCG at scale was not profiled.** The likely reason is the
   communication: aCG's pipelined solver issues its allreduce and halo
   through NCCL from the host and waits for γ with a stream synchronize,
   while here each reduction is one GPU-initiated kernel and the host only
   queues a graph. On 1 GPU, with no communication, the two are within
   1–4% on H100s.

### aCG with two and three streams (2026-12-09)

"2-stream" in the tables of sections 11 and 12 is aCG run with
`--comm nccl`: a compute stream (the dots, the NCCL allreduce, the SpMV
and the update) and a halo stream (NCCL send/receive), one NCCL
communicator. "3-stream" is `--comm nccl-split`: the allreduce moves to a
third stream (`collective_stream`, highest priority; the halo stream is
middle priority and the compute stream lowest), and the allreduce and the
halo each get their own communicator split from the main one
(`ncclCommSplit`), so that the allreduce can overlap the SpMV. Both also
have a small stream that copies γ to the host, which the names do not
count.

`--comm nccl-split` exists only in the newer aCG of the SC'26 artifact
(`sc26-artifact-v4` on MareNostrum 5, aCG commit `5ff8adb`), and there
only in its pipelined *preconditioned* CG (`--solver
acg-pipelined-preconditioned`, `acgsolvercuda_solve_pipelined_preconditioned`
in `acg/cgcuda.c`). The baseline aCG has neither. So the 3-stream column
is the artifact's MareNostrum 5 binary (`sc26-artifact-v4/bin/acg-cuda`,
NVHPC 25.5, its own NCCL) running that solver with `--preconditioner 0`
(no preconditioner) and the options of the artifact's
PIPE-PCG-nccl-split runs (`--allreduce-cta 1 --p2p-cta 8`). In the CUDA
build those two options are printed but not used: `acgcomm_init_nccl_split`
fixes the split communicators at `maxCTAs` 2 (allreduce) and 4 (halo); only
the AMD (RCCL) path applies them. The artifact's `marenostrum5.patch`
also turns NCCL CollNet off for them. The table also has the same solver
and binary with `--comm nccl` (2-stream), so that the effect of the third
stream is measured on one solver.

All four ran in one job per GPU count, on the same nodes, 10,000
iterations (`mn5/pipelined_compare.sbatch`; jobs `49914248` (1 GPU),
`49914726` (4), `49915362` (16, 4 nodes) and `49916494` (32, 8 nodes)).
µs per iteration:

| Matrix | GPUs | aCG pipelined, 2-stream | aCG pipelined PCG, 2-stream | aCG pipelined PCG, 3-stream | PCG 2-stream / 3-stream | **Triton pipelined, graphs** | Triton / aCG pipelined 2-stream | Triton / aCG PCG 3-stream |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 691.5 | 792.8 | 787.1 | 1.01× | **686.7** | 0.99× | 0.87× |
| Serena | 4 | 195.8 | 279.4 | 259.1 | 1.08× | **190.1** | 0.97× | 0.73× |
| Serena | 16 | 114.8 | 183.4 | 139.5 | 1.31× | **86.8** | 0.76× | 0.62× |
| Serena | 32 | 117.4 | 181.3 | 141.7 | 1.28× | **90.3** | 0.77× | 0.64× |
| Bump_2911 | 1 | 1402.6 | 1577.9 | 1565.9 | 1.01× | **1350.1** | 0.96× | 0.86× |
| Bump_2911 | 4 | 366.8 | 462.8 | 433.8 | 1.07× | **363.5** | 0.99× | 0.84× |
| Bump_2911 | 16 | 148.8 | 226.1 | 184.7 | 1.22× | **117.3** | 0.79× | 0.64× |
| Bump_2911 | 32 | 130.9 | 201.5 | 158.3 | 1.27× | **110.8** | 0.85× | 0.70× |
| Queen_4147 | 1 | 3154.2 | 3391.8 | 3371.3 | 1.01× | **3117.2** | 0.99× | 0.92× |
| Queen_4147 | 4 | 812.2 | 918.6 | 906.9 | 1.01× | **794.7** | 0.98× | 0.88× |
| Queen_4147 | 16 | 245.4 | 328.0 | 290.6 | 1.13× | **227.3** | 0.93× | 0.78× |
| Queen_4147 | 32 | 173.8 | 247.9 | 193.6 | 1.28× | **132.3** | 0.76× | 0.68× |

- **Correctness of the artifact's runs.** Its `acg-cuda` ends the solve
  with `cudaGetLastError()`, which on some ranks returns a leftover CUDA
  error. Those ranks report a CUDA error ("no error" as the text), exit 1
  and skip writing x, so its x could not be compared. Its final relative
  residuals are those of the baseline's pipelined CG on the same matrix
  and GPUs (Serena 1.3–1.6e-6 against 1.4–1.8e-6; Bump 2.9–5.7e-2
  against 2.5–3.8e-2; Queen 6.3–9.4e-2 against 6.5–7.9e-2), as expected of
  an unpreconditioned pipelined CG in rounding. On 1 GPU, 3-stream reports
  an initial residual of 0, but its final residual matches 2-stream's.
  The job script keeps every rank's exit status at 0 so that mpirun does
  not kill the other ranks (and their profiles).
- **The third stream helps from 16 GPUs on:** 1.13–1.31× over the same
  solver with two streams, 1.01–1.08× on 1 and 4 GPUs.
- **The artifact's pipelined PCG does more work per iteration** than the
  baseline's pipelined CG: an identity "preconditioner" copy, a
  `csr_partition_kernel` before each SpMV, and a larger fused update (25
  against 13 µs on 4 GPUs for Serena). So even with three streams it is
  slower than the baseline's 2-stream pipelined CG at every point (by
  11–24% on 16 and 32 GPUs), and Triton's graph version is 1.1–1.6×
  faster than it.
- The baseline's times are within 3% of the section 12 runs, which were on
  other nodes, and Triton's within 6% (Serena on 32 GPUs: 90.3 against
  85.4 µs).

### Profiles: why the Triton version is faster than aCG (2026-12-09)

The same jobs took Nsight Systems traces of 500 iterations on 4, 16 and
32 GPUs, one report per rank:
- **aCG**, both builds: CUDA, NVTX and OS-runtime tracing.
- **Triton**, twice: with each CUDA-graph node traced (`triton-nodes`,
  which shows the kernels but adds up to about 20 µs per iteration), and
  with whole graphs traced (`triton-graphs`, within 7% of the untraced
  run, except Bump on 32 GPUs at 12%).

`profiling/pipelined_profile.py` splits each trace into iterations at the
fused update and averages the middle 400 over ranks:

| Serena, µs per iteration (mean over ranks) | aCG 2-stream, 4 GPUs | Triton, 4 GPUs | aCG 2-stream, 32 GPUs | aCG PCG 3-stream, 32 GPUs | Triton, 32 GPUs |
|---|---:|---:|---:|---:|---:|
| iteration (traced) | 207.5 | 197.3 | 155.3 | 232.5 | 110.2 (graph-level trace: 95.1) |
| **front**: update's end to the SpMV's start | **40.9** | 12.3 | **82.6** | 84.6 | 36.4 |
| SpMV: first SpMV kernel's start to the last one's end | 152.3 | 167.7 | 65.6 | 126.3 | 29.4 |
| tail: last SpMV's end to the update's end | 14.3 | 17.4 | 7.1 | 21.6 | 44.4 |
| GPU idle | 22.2 | 5.5 | 27.4 | 84.6 | 26.5 |
| kernels: SpMV | 148.5 | 158.1 | 26.4 | 32.5 | 16.7 |
| kernels: halo | 65.2 | 58.9 | 53.2 | 97.1 | 22.0 |
| kernels: allreduce | 9.1 | 111.9 | 55.3 | 89.4 | 67.6 |
| kernels: dots | 12.8 | 5.5 | 7.6 | 7.8 | 4.2 |
| kernels: update | 13.0 | 16.9 | 5.8 | 6.7 | 3.3 |
| host blocked in CUDA synchronize calls | 130.2 | 0 (spins on pinned memory) | 59.8 | 51.5 | 0 |
| CUDA launch calls | 13 | 1 (graph) | 13 | 15 | 1 (graph) |

(Kernel times are summed per category, and kernels on different streams
overlap, so they can add up to more than the iteration. Triton's
allreduce kernel spins until the other ranks' values arrive, so its time
includes waiting. Tracing slows aCG more than Triton, because aCG makes
about 46 CUDA calls per iteration against Triton's one: on 32 GPUs aCG
takes 155 µs traced against 117 untraced, Triton 95–110 against 90.)

One iteration on rank 5 of 32 (Serena), times in µs from the previous
update's end:

```
aCG pipelined, 2-stream (141.6 us traced)
    3.3 -  16.6  dot, reduce, dot, reduce                (compute stream)
   19.7 -  88.6  NCCL AllReduce (tree, 32 ranks)  69.0   (compute stream)
   94.4 - 119.8  NCCL SendRecv, halo of w         25.4   (halo stream)
   96.8 - 115.0  inner SpMV                       18.2   (compute stream)
  129.6 - 134.0  outer SpMV                        4.4
  135.3 - 141.6  fused update                      6.4
  host: cudaStreamSynchronize 48.0 - 108.3, waiting for gamma

Triton pipelined, graphs (98.0 us traced with graph nodes)
    0.0 -  34.2  GPU idle: the host launches this pass's graph (17 us call)
                 after it has seen the previous pass's gamma
   35.6 -  45.7  halo_send_kernel                 10.1   (side stream)
   35.8 -  40.4  dot2, reduce2
   40.9 -  91.6  allreduce2_hierarchical_kernel   50.8   (reduce stream)
   41.0 -  64.0  inner SpMV, halo wait, outer SpMV       (main stream)
   91.9 -  94.4  check_kernel
   94.7 -  98.0  fused update
```

**Why Triton is faster.**

1. **aCG's allreduce does not overlap the SpMV.** In aCG's pipelined loop
   (`acg/cgcuda.c`, `acgsolvercuda_solve_pipelined`), the allreduce of
   (γ, δ) is issued on the compute stream (line 1697), and q = A w on the
   same stream after it (line 1724). So the two dots, their reductions and
   the allreduce run *before* the SpMV can start. That is the 40.9 µs
   "front" on 4 GPUs, where the allreduce is 9 µs over NVLink. It grows to
   82.6 µs on 32 GPUs, where the NCCL allreduce of 16 bytes across 8 nodes
   takes 55–70 µs. Pipelined CG exists to hide that reduction behind the
   SpMV, and with two streams aCG does not hide it. In the Triton version
   the reduction is a kernel on its own stream (`reducestream`), which
   starts right after the dots and runs alongside q = A w and the halo.
   Its front on 4 GPUs is 12 µs.
2. **Fewer, cheaper launches and no host round trip on the GPU's path.**
   aCG issues 13 launches per iteration (4 for the two dots) with gaps of
   1–3 µs between them, and its update waits for the host. The host
   blocks in `cudaStreamSynchronize` until γ arrives, then launches the
   cooperative update kernel. Triton replays one graph: its dots are fused
   into two kernels, and the convergence test and the update run on the
   GPU.
3. **A cheaper halo across nodes.** Triton's halo is one kernel per
   neighbour that writes straight into the neighbours' ghost slots, then
   one wait: 10 + 4 µs on 32 GPUs, against 25 µs for NCCL's SendRecv plus
   packing and unpacking.

**The third stream is aCG's fix for (1), but its host still blocks the
GPU.** In the artifact's 3-stream pipelined PCG, the allreduce runs on its
own stream alongside the inner SpMV, and that is where its 1.13–1.31× over
two streams comes from. Two things lose it again:
- **Host sync before the outer SpMV.** The host blocks in
  `cudaStreamSynchronize` for γ (121 µs on rank 5 at 32 GPUs) and makes a
  synchronous `cudaMemcpy` before it launches the outer SpMV and the
  update. So the GPU is idle 85 µs per iteration, waiting for the host.
- **Slower halo.** Its NCCL SendRecv takes about twice as long (58 µs,
  against 25 µs for the 2-stream baseline). Its communicator is capped at
  4 CTAs, and it runs alongside the allreduce; I have not separated the
  two causes.

**Why the baseline's 2-stream solver beats the artifact's 3-stream one,
while 3-stream beats the artifact's own 2-stream.** Two separate effects,
µs per iteration on 32 H100s:

| Matrix | aCG pipelined, 2-stream | aCG PCG, 2-stream | aCG PCG, 3-stream |
|---|---:|---:|---:|
| Serena | 117.4 | 181.3 (+64) | 141.7 (−40 from 2-stream) |
| Bump_2911 | 130.9 | 201.5 (+71) | 158.3 (−43) |
| Queen_4147 | 173.8 | 247.9 (+74) | 193.6 (−54) |

Moving to the artifact's solver costs 64–74 µs per iteration. The third
stream wins back 40–54 µs of that, so 3-stream stays 20–25 µs behind the
baseline. One iteration of the artifact's 2-stream solver (Serena, rank 5
of 32, 238 µs traced) shows where the cost comes from:

```
aCG PCG, 2-stream
   11.6 -  38.0  dot, reduce, dot, reduce          (compute stream)
   59.2 - 120.3  NCCL AllReduce                   61.1
  139.7 - 170.3  csr_partition, SpMV inner        (launched after the sync)
  150.3 - 177.7  NCCL SendRecv                    27.5
  208.0 - 219.4  csr_partition, SpMV outer
  231.1 - 237.9  fused update
  host: cudaStreamSynchronize 61.8 - 145.7, then about 30 more CUDA calls
        (launches and event records, about 3 us each) for the rest
```

1. **The host blocks before the SpMV is queued.**
   - **The baseline** queues the dots, the allreduce and both SpMVs, and
     only then waits for γ (`cudaStreamSynchronize` on the copy stream,
     `acg/cgcuda.c:1759`). The GPU always has work queued; only the
     update waits for the host.
   - **The artifact's solver** blocks right after the allreduce, before
     launching the SpMV. When it wakes up, the GPU has nothing queued and
     follows the host's pace for the rest of the iteration: SpMV, halo,
     outer SpMV and update are issued one call at a time with event
     records between them (64 CUDA calls per iteration, against 46). Its
     GPU is idle 118 µs per iteration, against 27 for the baseline.
2. **More GPU work per iteration:** a `csr_partition_kernel` before each
   SpMV, vector copies for the identity "preconditioner", and a fused
   update that handles more vectors (25 against 13 µs on 4 GPUs). On 1
   GPU, with no communication, this alone makes it 7–15% slower (Serena
   792.8 against 691.5 µs).

**What the third stream fixes.** The allreduce leaves the compute stream,
and the inner SpMV is launched before the host blocks, so the two run
together. The time before the SpMV starts falls from 135 to 85 µs, and
GPU idle from 118 to 85 µs. That is the 1.13–1.31× gain on 16 and 32 GPUs
(1–8% on 1 and 4, where the allreduce is short).

**What it does not fix.**
- **Host wait before the outer SpMV:** the host still waits for γ before
  it launches the outer SpMV and the update (`cudaStreamSynchronize` for
  121 µs, then a synchronous `cudaMemcpy`).
- **Extra GPU work:** cause 2 is unchanged.
- **Slower halo:** see above.

So the third stream is the right fix for the allreduce, applied to a
solver whose host loop already loses more than that fix gains. The
baseline's pipelined CG with an allreduce stream, its host still waiting
for γ only before the update, would probably benefit most, but that
version does not exist and was not tried.

**Kernel by kernel, aCG is faster.** On 4 GPUs cuSPARSE's SpMV takes 148.5
µs per iteration against Triton's 158.1, and aCG's fused update 13.0 µs
against 16.9. Triton wins by overlapping the reduction with the SpMV, not
by faster kernels. That is why it gains little on 1 and 4 GPUs (1–4%),
where the reduction is short, and 7–24% on 16 and 32, where it takes
about as long as the SpMV or longer.

**What still costs Triton time on 32 GPUs.** The GPU waits about 34 µs at
the start of each pass. The host replays the next pass only after it has
seen this pass's γ, and γ now reaches the host only at the end of the
pass, because the reduction is the longest part. The next replay's launch
(17 µs) and the GPU's start-up are then exposed. Since the update does
nothing once stop is set, the host could replay one pass ahead without
waiting, which would hide this (not tried). The tail (44 µs) is the update
waiting for the reduction, which takes 51 µs against the SpMV's 23.

**Where the traces are.** In `~/matrices/<m>/profile-pipelined/np{4,16,32}/`,
one report per rank:
- `acg-2s.<rank>`: baseline aCG, 2-stream.
- `acgpcg-{2s,3s}.<rank>`: the artifact's PCG.
- `triton-nodes.<rank>` and `triton-graphs.<rank>`: Triton, traced by graph
  node and by whole graph.

Each `.nsys-rep` opens in the Nsight Systems GUI. The 4 and 16 GPU
directories also hold the SQLite exports; the 32 GPU ones (10 GB) are on
MareNostrum 5, next to the reports in
`results/<m>/np32/profile-pipelined/`. Each directory has `summary.txt`,
the output of `profiling/pipelined_profile.py`. For a single iteration of
one rank:
`python profiling/pipelined_profile.py <dir> --timeline acg-2s 5`.

**Reproduce.** Locally: `torchrun --standalone --nproc-per-node N
cg_pipelined_graph.py <parts dir, or the .mtx for 1 GPU> --b <b.mtx> --tol 0
--maxiter 10000 --acg-x <aCG pipelined x> --out <dir>`. Tests:
`../../.venv/bin/python -m unittest -v test_cg_pipelined_graph`. On
MareNostrum 5: `sbatch --nodes=N/4 --ntasks-per-node=4
--export=ALL,GPUS=N,STEPS="acg triton",ACG_SOLVER=acg-pipelined,ACG_OUT=acg-pipelined-g,PROGRAM=cg_pipelined_graph.py,TRITON_OUT=triton-pipelined-graph
mn5/scaling.sbatch` (1 GPU: `--nodes=1 --ntasks-per-node=1
--gpus-per-node=1`), and `sbatch --nodes=N
--export=ALL,PROGRAM=cg_pipelined_graph.py mn5/check_pipelined.sbatch`.

## 13. Pipelined BiCGStab with NCCL GIN (`bicgstab_pipelined.py`, `bicgstab_pipelined_graph.py`, 2026-12-09)

(Since section 14, `bicgstab_pipelined.py` replaces the residual as aCG's
`-rr` does by default; this section's plain solver is
`ACG_BICGSTAB_RR_PERIOD=0`, and `mn5/bicgstab_compare.sbatch` runs it with
`VARIANT=plain`.)

**What it is.** A Triton version of the SC'26 aCG's pipelined BiCGStab
(Cools & Vanroose 2017; `acg-cuda --solver acg-pipelined-bicgstab`,
`acgsolvercuda_solve_pipelined_bicgstab` in `acg/cgcuda.c`, aCG `5ff8adb`).
The baseline aCG (`~/repos/aCG`) has no BiCGStab, so the aCG numbers here
come from the artifact's build, run as in section 12's 2-/3-stream
comparison. This is the plain variant. The artifact's own PIPE-BICGSTAB
jobs ran `acg-pipelined-bicgstab-rr`, which every 100 iterations recomputes
r, w, t, s, z and v from x and p with extra SpMVs; that variant is not
implemented.

**It follows aCG in:**
- **the recurrences:** each iteration updates p, s, z, then q, y, then ω,
  then x, r, w, then β, α, ρ, in aCG's order and with its expressions;
- **the two reductions:** R1 = (q·y, y·y) and R2 = (r̂·r, r̂·w, r̂·s, r̂·z,
  r·r);
- **what each reduction hides:** R1 overlaps v = A z and R2 overlaps
  t = A w. The halo of z starts as soon as z is updated, and that of w after
  the update;
- **when the host sees ‖r‖²:** it is copied out as soon as R2 is done, and
  the host decides while t = A w still runs;
- **the stopping test:** it comes after the update, on ‖r‖ < tol·‖r₀‖, with
  aCG's breakdown test when tol > 0 (r·r, ω or the previous ρ zero or not
  finite).

**Where it differs from aCG:**
- **Fewer kernels.** aCG's steps 1–5 and the two R1 dot products are one
  kernel; steps 8–11 and the five R2 dot products are another.
- **The β/α/ρ update moves into the next iteration's first kernel.** In aCG
  it is a one-thread kernel. Here every program computes it, and α and ρ
  alternate between two pairs of slots, as γ_prev and α_prev do in
  `cg_pipelined.py`.
- **z and w live in the NCCL window**, each followed by its ghosts.
- **Device counters** hold the halo epochs and the iteration count, so the
  eager and graph versions run the same code.
- **The graph version** captures two graphs, one per parity of the (α, ρ)
  slots, and needs no GPU-side test: once the host stops, nothing of the
  last iteration remains to be undone.
- **The reductions** are section 11's GIN allreduces generalized from pairs
  to up to 8 values: 64-byte slots, one put of 8·n bytes per round.

A zero right-hand side stops before the first iteration; aCG would divide
by zero there.

### Correctness

BiCGStab amplifies rounding. With only the reference's dot products summed
in another order, its ‖r‖ history agrees to 1e-15 for about 15 iterations.
After that the two runs part by about ten times per iteration, reaching a
factor of 7 by tol = 1e-10. On poisson3d:24 the reference then stops after
59 iterations with one summation order and 52 with the other, while their
x agree to 3e-11. So the tests check what is reproducible
(`test_bicgstab_pipelined.py`):
- the early history agrees to 1e-12 (1e-10 on several ranks);
- iterations are within 25% + 2;
- x agrees to 1e-8 with the PyTorch transcription of aCG's algorithm.

The tests use Poisson grids and an upwinded convection–diffusion matrix
(nonsymmetric values). The graph version is checked bit for bit against
the eager one. On 2×2 Poisson with b = A·1, the first iteration solves the
system exactly and ω = 0/0. As in aCG, x takes the NaN and the breakdown
test stops the solve; the test documents this.

Results:
- The six tests pass on 4 A100s and on an MN5 H100 node (job `49919800`).
- Across two MN5 nodes (`49919883`: 64³ Poisson, slabs and scattered rows,
  tol 1e-10, eager and graph), every run passes. Runs take 122–126
  iterations against the reference's 128, true residuals are 7–9e-11, and
  x agrees with the reference to 2e-9.
- Against aCG on the three matrices, after 1,000 iterations, the relative
  residuals agree in size at every GPU count:

| Matrix | aCG, 2-stream / 3-stream | Triton, eager / graph |
|---|---|---|
| Serena | 0.97–1.46e-4 | 1.05–1.48e-4 |
| Bump | 0.86–1.28e-2 | 0.83–1.16e-2 |
| Queen | 1.27–1.84e-2 | 1.18–2.15e-2 |

aCG itself is not reproducible from run to run: on 1 GPU its 2- and
3-stream runs do the same arithmetic and end at 1.22e-4 and 1.05e-4 on
Serena. aCG's x could not be compared, because the artifact's `acg-cuda`
writes none (section 12). Neither solver reaches 1e-9 in 10,000 iterations
on 4 GPUs. They end at 2.6e-6 / 1.2e-3 / 1.9e-3 (aCG, Serena / Bump /
Queen) and 1.5e-6 / 1.0e-3 / 1.3e-3 (Triton graph).

### Time per iteration, MareNostrum 5 H100s (1,000 iterations, as the artifact's runs)

µs per iteration, one run of each on the same nodes. aCG is the SC'26
artifact: 2-stream is `--comm nccl`, 3-stream is `--comm nccl-split`.
The last column is the graph version's time over the faster aCG.

| Matrix | GPUs | aCG 2-stream | aCG 3-stream | Triton eager | Triton graph | graph / best aCG |
|---|---|---|---|---|---|---|
| Serena | 1 | 1422.4 | 1426.0 | 1335.8 | 1330.6 | 0.94 |
| Serena | 4 | 423.5 | 413.1 | 454.5 | 374.7 | 0.91 |
| Serena | 16 | 230.1 | 189.5 | 291.5 | 157.2 | 0.83 |
| Serena | 32 | 214.6 | 184.8 | 311.7 | 150.5 | 0.81 |
| Bump | 1 | 2887.7 | 2885.2 | 2603.2 | 2598.7 | 0.90 |
| Bump | 4 | 761.3 | 766.6 | 760.7 | 710.1 | 0.93 |
| Bump | 16 | 319.1 | 269.0 | 307.1 | 225.8 | 0.84 |
| Bump | 32 | 256.0 | 208.8 | 315.8 | 197.5 | 0.95 |
| Queen | 1 | 6416.4 | 6419.7 | 6096.2 | 6090.8 | 0.95 |
| Queen | 4 | 1644.0 | 1661.5 | 1602.9 | 1568.6 | 0.95 |
| Queen | 16 | 552.7 | 500.6 | 558.9 | 441.5 | 0.88 |
| Queen | 32 | 363.3 | 300.6 | 344.4 | 254.9 | 0.85 |

### What this shows

- **The graph version is faster than aCG at every point,** by 5–10% on 1–4
  GPUs and by 5–19% on 16–32 GPUs, against whichever aCG variant is faster.
  On 32 GPUs it takes 150.5 / 197.5 / 254.9 µs against aCG 3-stream's
  184.8 / 208.8 / 300.6.
- **On 1 GPU it is 5–10% faster,** with no communication at all. That gain
  comes from the fused kernels: each iteration reads its vectors fewer
  times than aCG's three update kernels and seven `cublasDdot` calls do.
- **In aCG, three streams beat two from 16 GPUs on** (1.10–1.23×), unlike
  pipelined CG in section 12. Here both variants copy the residual on a
  side stream and never block the compute stream, so overlapping the
  allreduce is all that changes. With two streams, aCG enqueues both
  allreduces on the compute stream ahead of the SpMV meant to hide them.
- **The eager version is CPU-bound from 16 GPUs on.** It issues about 15
  launches per iteration, and on Serena and Bump it stays at 290–320 µs from
  16 to 32 GPUs. It is slower than aCG 3-stream at every 16 and 32 GPU
  point, as the eager pipelined CG was slower than aCG (section 11).
- **Caveats.** These are 1,000-iteration runs of 0.15–6.4 s, one of each.
  No profiles were taken; `mn5/bicgstab_compare.sbatch` takes them with
  `STEPS=profile`.

**Reproduce.** Locally: `torchrun --standalone --nproc-per-node N
bicgstab_pipelined_graph.py <parts dir> --b <b.mtx> --tol 0 --maxiter 1000
--out <dir>`. Tests: `../../.venv/bin/python -m unittest -v
test_bicgstab_pipelined`. On MareNostrum 5: `sbatch --nodes=N/4
--ntasks-per-node=4 --export=ALL,GPUS=N,STEPS=time
mn5/bicgstab_compare.sbatch`, adding `VARIANT=plain` since section 14 (jobs `49920088` with the converged runs,
`49920496`, `49920786`, `49920928`); cross-node check: `sbatch --nodes=2
--export=ALL,PROGRAM="bicgstab_pipelined.py
bicgstab_pipelined_graph.py",REFERENCE=test_bicgstab_pipelined
mn5/check_pipelined.sbatch`.

## 14. Pipelined BiCGStab with residual replacement (`-rr`, 2026-12-09)

**What changed.** `bicgstab_pipelined.py` now follows aCG's
`acg-pipelined-bicgstab-rr` (`acgsolvercuda_solve_pipelined_bicgstab_rr`),
the variant the SC'26 artifact's PIPE-BICGSTAB jobs ran. After iteration k
(0-based), when k > 0, k is a multiple of 100 and k < 1001, it recomputes
the vectors the recurrences carry from the primary x and p:
r = b − A x, w = A r, t = A w, s = A p, z = A s, v = A z. α, β, ρ and ω
are kept.
- **Where the schedule comes from:** it mirrors PETSc's KSPPIPEBCGS. The
  defaults are aCG's compile-time `ACG_BICGSTAB_RR_PERIOD` and
  `ACG_BICGSTAB_RR_MAXIT`; the artifact's build uses them too.
- **Settings:** environment variables of the same names override them here.
  `ACG_BICGSTAB_RR_PERIOD=0` gives section 13's plain solver.
- **Solver names** end in `-rr` when replacement is on.
- **Halos:** our halos are one-sided puts with no matching receive, so two
  halos in a row into the same ghosts need a sync in between. Each SpMV that
  reads ghosts in the replacement is therefore followed by a one-value
  allreduce. There are six; they alternate between channels A and B, so R1
  and R2 keep theirs.
- **Window regions:** the halos of x, r, p and s go through z's window
  region; z and w are recomputed anyway.
- **Graph version:** the replacement is a third CUDA graph.

### Correctness

- **Reference and tests:** the PyTorch reference has the replacement. The
  tests run replacement every 100 iterations (aCG's), every 5, every 7 up to
  iteration 30, and never, eagerly and as graphs. On several ranks they
  replace every 10 iterations. The graph version still gives the eager
  one's bits, including a replacement after the last iteration, as aCG
  does.
- **Where the histories part:** after a replacement, r = b − A x carries
  the SpMV's rounding instead of the recurrence's. The histories then part
  from two iterations after the first replacement. The reference against
  itself, with a dense instead of a sparse SpMV, goes from 6e-16 to 3e-14
  and then 2e-9 within 8 iterations; ours goes from 8e-16 to 8e-13 and
  9e-10. So exact agreement is checked up to that point, and iterations
  and x after it.
- **Results:** all tests pass locally on 1–4 A100s. Across two MN5 nodes
  (`49921623`), every run converges in 125–126 iterations against the
  reference's 123, with x within 3.3e-9 and true residuals below 1e-10.
- **Against aCG `-rr` after 1,000 iterations,** at every GPU count:

| Matrix | aCG `-rr`, 2-stream / 3-stream | Triton `-rr`, eager / graph |
|---|---|---|
| Serena | 1.13–1.39e-4 | 0.88–1.53e-4 |
| Bump | 1.00–1.49e-2 | 1.07–1.82e-2 |
| Queen | 1.44–1.73e-2 | 1.26–1.97e-2 |

### Does it fix the iteration counts? No

**Converging to tol = 1e-9.** No solver reaches it in 10,000 iterations,
with or without replacement:
- **4 GPUs:** aCG `-rr` ends at 2.3e-6 / 1.1e-3 / 1.6e-3 (Serena / Bump /
  Queen), Triton `-rr` at 2.6e-6 / 1.2e-3 / 1.5e-3.
- **32 GPUs:** aCG `-rr` ends at 5.5e-7 on Serena, Triton `-rr` at 3.1e-6.

**60,000 iterations on 32 GPUs.** For scale, aCG's CG needs 29,245
iterations on Serena (Baseline). Relative residuals:

| 60,000 iterations, 32 GPUs | Serena | Bump | Queen |
|---|---|---|---|
| aCG `-rr` (recurrence residual) | 2.1e-9 | 1.7e-4 | 1.1e-3 |
| Triton `-rr`, recurrence / true | 5.1e-8 / 2.4e-3 (stopped at 30,020) | 2.2e-4 / 3.5e-2 | 1.1e-3 / 4.3e-2 |
| Triton, replacing every 100 with no cap, recurrence = true | 3.6e-8 | 2.7e-4 | 4.8e-4 |

- **The cap undoes replacement.** With aCG's cap at iteration 1000, the
  recurrence residual drifts far from the true one again: by 4 orders of
  magnitude on Serena and 40× on Queen. aCG reports its recurrence residual
  and writes no x, so its true residual is unknown; it likely drifted the
  same way.
- **Uncapped, the drift goes, but convergence doesn't improve.** The
  recurrence and true residuals stay equal (also locally on 4 A100s:
  1.56e-6 both), but convergence is no faster.
- **Our capped Serena run stopped early,** at 30,020 iterations, on aCG's
  breakdown test (ω or ρ exactly 0 after r stagnated). aCG's run took
  another rounding path and didn't hit it.

**The spread in iteration counts.** This is the 25% the tests allow, and
replacement doesn't change it. Runs of the reference with three dot-product
summation orders, to tol = 1e-10:

| Problem | Plain | `-rr` (every 100) | every 10, no cap |
|---|---|---|---|
| poisson3d:24 | 52–59 | 52–59 (no replacement reached) | 51–55 |
| poisson3d:40 | 80–84 | 80–84 (no replacement reached) | 76–79 |
| convection–diffusion 48² | 104–110 | 105–117 | 109–124 |
| convection–diffusion 96² | 211–227 | 208–226 | 202–232 |
| poisson2d:128 | 195–199 | 195–196 | 193–195 |

**Why replacement doesn't help.** It removes the gap between the recurrence
and true residuals. The iteration count, though, is set by where
BiCGStab's non-monotone residual first dips below the tolerance, and
rounding moves that point whatever the gap. The limit on these matrices is
BiCGStab's slow convergence, not lost accuracy.

### Time per iteration, MareNostrum 5 H100s (1,000 iterations, `-rr`)

µs per iteration, one run of each:
- 1 GPU: job `49921968`; 4 GPUs: `49921661`; 16 GPUs: `49922288`.
- 32 GPUs: `49923565`, which ran `-rr` and plain on the same nodes.
  Plain results are in parentheses.

aCG is the SC'26 artifact's `acg-pipelined-bicgstab-rr`.

| Matrix | GPUs | aCG 2-stream | aCG 3-stream | Triton eager | Triton graph | graph / best aCG |
|---|---|---|---|---|---|---|
| Serena | 1 | 1453.7 | 1457.4 | 1366.9 | 1362.4 | 0.94 |
| Serena | 4 | 432.5 | 442.4 | 472.5 | 390.3 | 0.90 |
| Serena | 16 | 254.3 | 199.9 | 301.0 | 179.1 | 0.90 |
| Serena | 32 | 230.2 (223.8) | 204.5 (209.9) | 308.6 (305.2) | 166.2 (158.7) | 0.81 (0.76) |
| Bump | 1 | 2950.3 | 2945.2 | 2665.6 | 2660.2 | 0.90 |
| Bump | 4 | 780.5 | 780.4 | 777.8 | 725.9 | 0.93 |
| Bump | 16 | 343.7 | 278.6 | 341.7 | 232.0 | 0.83 |
| Bump | 32 | 275.6 (272.1) | 215.6 (212.5) | 328.0 (313.5) | 211.4 (207.9) | 0.98 (0.98) |
| Queen | 1 | 6568.8 | 6569.1 | 6247.9 | 6242.7 | 0.95 |
| Queen | 4 | 1687.1 | 1676.2 | 1646.1 | 1604.8 | 0.96 |
| Queen | 16 | 586.9 | 505.9 | 577.5 | 458.0 | 0.91 |
| Queen | 32 | 385.9 (378.2) | 307.0 (301.4) | 352.2 (339.3) | 268.4 (263.0) | 0.87 (0.87) |

- **Graph version against aCG:** with `-rr` too, the graph version is
  faster than the faster aCG variant at every point: by 4–10% on 1–4 GPUs
  and by 2–19% on 16–32. Bump on 32 GPUs is the closest, at 211.4 against
  215.6 µs.
- **What replacement costs:** nine replacements in 1,000 iterations.
  - On 1 GPU it adds 31 / 62 / 152 µs per iteration (Serena / Bump /
    Queen) to aCG and to the Triton solvers alike, in proportion to the
    SpMV's cost: six SpMVs every 100 iterations.
  - On 32 GPUs, on the same nodes, it adds 3.5–7.5 µs per iteration to the
    graph version and −5 to +8 µs to aCG's two variants.
  - The earlier 32-GPU `-rr` job (`49922379`) ran on other nodes and
    measured 175.2 / 222.9 / 271.7 µs. That spread is node-to-node
    variation; it is why the plain/`-rr` comparison above was rerun on the
    same nodes.
- **The eager version** is still launch-bound from 16 GPUs on.

**Reproduce.** Tests: `../../.venv/bin/python -m unittest -v
test_bicgstab_pipelined`. On MareNostrum 5: `sbatch --nodes=N/4
--ntasks-per-node=4 --export=ALL,GPUS=N,STEPS=time
mn5/bicgstab_compare.sbatch`. `VARIANT` is `rr` by default, `plain`, or
`"rr plain"` for both on the same nodes. `STEPS=converge` with
`MAXITER=60000` runs the converged comparison, including the uncapped
Triton run (`-nocap-tol`).

## 15. aCG's CUDA-graph BiCGStab: eager against eager, graph against graph (2026-12-16)

**Why.** Sections 13 and 14 compared Triton's CUDA-graph BiCGStab with aCG,
which had no graph version, so part of Triton's lead could have been the
graphs. aCG now has one, `acg-pipelined-bicgstab-rr-graph` (uncommitted
changes in `~/repos/aCG`, on top of the SC'26 artifact's source). So eager
can be compared with eager and graph with graph.

### The graph aCG on MareNostrum 5

**Build.** The `~/repos/aCG` working tree (its committed files byte-identical
to the artifact's `src/aCG`; only `acg/cgcuda.c`, `acg/cgcuda.h`,
`cuda/acg-cuda.c` and the README differ) was copied to the MN5 home. It was
built by `mn5/build_acg_graph.sh` with `ACG_SRC` pointing at it: the
artifact's environment, flags and `marenostrum5.patch`, as the artifact's own
binary. The binary is `~/acg-graph-new/bin/acg-cuda`. Its eager solvers are
the artifact's.

**Timing method.** The solver captures its graphs before the timed solve
and reports this "graph setup time" separately. It is 3–26 ms, not included
in "total solver time". Triton's graph solver captures inside its timed
solve. At 32 GPUs that setup is about 2% of a 0.19 s solve, so it favours
aCG slightly in the comparison below.

**Check.** On 16 GPUs (job `50224208`, Serena), eager and graph, 2- and
3-stream, twice each:
- After 5 iterations, all eight runs agree to every printed digit.
- After 10 iterations, eager aCG differs from itself in the 10th digit
  (1.10190980717–1.10190980754e13). The graph runs fall in the same range
  (1.10190980731–1.10190980762e13).
- After 150 iterations, eager spans 3.2–3.6e11 and graph 2.8–4.2e11, the
  spread BiCGStab's rounding amplification gives (section 14).

aCG is not bitwise reproducible across nodes, so this is as close as the
check can get.

### Time per iteration, MareNostrum 5 H100s (1,000 iterations, `-rr`)

µs per iteration, one run each. Eager and graph aCG ran on the same nodes,
in jobs `50224453` (1 GPU), `50224656` (4), `50224876` (16) and `50225118`
(32).

The Triton runs in those jobs failed: the MN5 checkout with Triton's Python
environment (`~/repos/aboleth/.venv`) is gone. So the Triton columns are
from the 2026-12-10 jobs (`49953210`, `49953540`, `49953925`, `49954261`),
on other nodes. Between those jobs and these, eager aCG itself moved by up
to 10% (3-stream Serena on 32 GPUs: 183.7 µs then, 202.2 now). So the
Triton/aCG ratios carry about that uncertainty.

| Matrix | GPUs | aCG eager 2s / 3s | Triton eager | Triton / best aCG, eager | aCG graph 2s / 3s | Triton graph | Triton / best aCG, graph |
|---|---|---|---|---|---|---|---|
| Serena | 1 | 1453.1 / 1459.0 | 1366.8 | 0.94 | 1432.7 / 1433.5 | 1362.0 | 0.95 |
| Serena | 4 | 434.5 / 436.3 | 465.4 | 1.07 | 418.1 / 402.6 | 390.0 | 0.97 |
| Serena | 16 | 236.8 / 202.6 | 299.2 | 1.48 | 272.4 / 183.2 | 163.6 | 0.89 |
| Serena | 32 | 221.1 / 202.2 | 299.8 | 1.48 | 249.2 / 188.2 | 162.0 | 0.86 |
| Bump | 1 | 2947.2 / 2946.9 | 2665.3 | 0.90 | 2924.9 / 2922.7 | 2660.0 | 0.91 |
| Bump | 4 | 782.3 / 763.8 | 779.1 | 1.02 | 758.4 / 747.0 | 725.8 | 0.97 |
| Bump | 16 | 328.2 / 270.3 | 317.2 | 1.17 | 361.7 / 251.3 | 238.4 | 0.95 |
| Bump | 32 | 261.5 / 214.1 | 336.6 | 1.57 | 304.8 / 204.0 | 206.3 | 1.01 |
| Queen | 1 | 6564.1 / 6564.0 | 6248.1 | 0.95 | 6541.5 / 6542.1 | 6242.7 | 0.95 |
| Queen | 4 | 1685.5 / 1674.8 | 1646.8 | 0.98 | 1663.9 / 1661.1 | 1610.4 | 0.97 |
| Queen | 16 | 564.0 / 509.2 | 566.9 | 1.11 | 594.5 / 477.5 | 457.6 | 0.96 |
| Queen | 32 | 378.0 / 304.2 | 349.5 | 1.15 | 420.5 / 283.8 | 270.6 | 0.95 |

- **Graph against graph.** Triton's graph version is faster than the faster
  aCG graph variant at 11 of 12 points: by 3–11% on 1–16 GPUs and 5–14% on
  32. Bump on 32 GPUs is a tie (206.3 against 204.0 µs). So most of section
  14's lead on 16–32 GPUs survives aCG getting graphs; on Queen at 32 GPUs it
  shrinks from 13% to 5%.
- **Eager against eager.**
  - On 1 GPU, Triton is 5–10% faster: there is no communication, and its
    kernels are fused.
  - On 4 GPUs, it is about even (0.98–1.07).
  - From 16 GPUs on, aCG's eager solver is faster, by 11–57%. Triton's eager
    version launches its kernels from Python and is launch-bound there, at
    about 300 µs per iteration whatever the matrix (sections 13 and 14).
- **What graphs do for aCG:**
  - **3-stream:** 0.3–10% faster. Most on Serena (203 → 183 µs on 16 GPUs)
    and Queen (304 → 284 on 32).
  - **2-stream:** 5–17% *slower* on 16–32 GPUs (Bump 261 → 305 on 32),
    though 0.3–4% faster on 1–4. The profiles below show why: inside aCG's
    graphs NCCL's halo exchange starts about 45 µs late. With 2 streams the
    halo, the allreduce and the SpMV run as one chain, so that delay lands
    on the iteration; with 3 streams the allreduce and the local SpMV hide
    it.
- **What graphs do for Triton:** nothing measurable on 1 GPU, 2–16% on 4,
  and 1.2–1.9× on 16–32, where its eager version is launch-bound.

### Profiles

Nsight Systems traces of 500 iterations; the graphs were traced node by
node. Eager and graph aCG were traced on the same nodes in jobs `50408775`
(32 GPUs), `50409680` (16) and `50410076` (4), all three matrices complete.
Triton's traces are from the 2026-12-10 jobs (`49954660`, `49955398`,
`49960205`), on other nodes. Analysis is by `profiling/bicgstab_profile.py`:
iterations 50–449 of the timed solve, mean over ranks, µs per iteration.

**Tracing slows the eager solvers most**, by their 115–123 (aCG) and 51
(Triton) traced API calls per iteration: Serena, 32 GPUs, eager aCG 2-stream
337 µs traced against 221 untraced. The graph versions make 1–2 calls, so
their traced walls are closer to the untraced ones (aCG 3-stream graph 228
against 188, Triton 186 against 162). So compare the solvers by the untraced
table above, and use the profiles for where the time goes.

| Serena, 32 GPUs | aCG 2s | aCG 3s | aCG graph 2s | aCG graph 3s | Triton eager | Triton graph |
|---|---|---|---|---|---|---|
| wall (median) | 337 (295) | 379 (369) | 286 (272) | 228 (214) | 495 (459) | 186 (177) |
| GPU idle | 50 | 68 | 48 | 37 | 185 | 32 |
| SpMV kernels | 51 | 54 | 52 | 51 | 39 | 38 |
| halo kernels | 104 | 129 | 92 | 108 | 38 | 44 |
| allreduce kernels | 121 | 197 | 80 | 113 | 267 | 130 |
| dot products | 30 | 29 | 26 | 27 | 5 | 8 |
| updates and scalars | 9 | 9 | 10 | 9 | 9 | 9 |
| host in CUDA syncs | 96 | 126 | 190 | 135 | 0 | 0 |
| launches / API calls | 34 / 115 | 34 / 123 | 1 / 2 | 1 / 2 | 14 / 51 | 1 / 1 |

Kernel times overlap across streams. The communication kernels' times
include waiting for the other ranks.

The graph aCG columns at the other sizes (traced wall, GPU idle, host in
CUDA syncs; Triton's graph version alongside where traced):

| GPUs | Matrix | aCG graph 2s | aCG graph 3s | Triton graph |
|---|---|---|---|---|
| 32 | Bump | 337 / 52 / 252 | 254 / 33 / 151 | 236 / 32 / 0 |
| 32 | Queen | 456 / 50 / 366 | 302 / 19 / 204 | 284 / 26 / 0 |
| 16 | Serena | 314 / 51 / 227 | 223 / 31 / 122 | 189 / 32 / 0 |
| 16 | Bump | 407 / 52 / 325 | 273 / 19 / 167 | — |
| 16 | Queen | 634 / 47 / 549 | 482 / 21 / 384 | — |
| 4 | Serena | 428 / 20 / 368 | 411 / 16 / 350 | 387 / 9 / 0 |
| 4 | Bump | 768 / 19 / 702 | 756 / 18 / 684 | 734 / 7 / 0 |
| 4 | Queen | 1672 / 19 / 1590 | 1668 / 16 / 1595 | 1611 / 5 / 0 |

**Why the host's sync time is large for graph aCG and 0 for Triton.** Both
hosts wait every iteration for ‖r‖², but in different ways:
- **aCG** blocks in `cudaEventSynchronize` on the event recorded after the
  scalar copy. That is a CUDA call, so it is counted.
- **Triton** spins on a counter that the GPU copies into pinned host memory
  (`nt.wait_host_flag`). No CUDA call is made, so the row reads 0.
- **Why the wait is long:** with one launch per iteration, the host has
  nothing else to do, so most of the iteration's GPU time shows up as host
  waiting. It is not a cost in itself; the GPU idle row is what matters.

**Where the time goes on 16–32 GPUs.**
- **GPU idle time is about the same for the 3-stream graph aCG and Triton's
  graph version:** 37 / 33 / 19 µs against 32 / 32 / 26 on Serena / Bump /
  Queen at 32 GPUs. So Triton's lead there comes from its kernels, not from
  idle gaps:
  - Its dot products cost 8 µs per iteration against aCG's 26–27, which
    uses two cuBLAS kernels for each of 7 dot products.
  - Its SpMV kernels cost 38 µs against 51 on Serena. Each product is two
    kernels (interior rows, then border rows after the halo), against
    cuSPARSE's four (a scaling kernel before each `csrmv`).
  - Per iteration it launches 14 kernels against aCG's 34 (rank 0, Serena,
    32 GPUs): the 7 dot products are fused into its two update kernels,
    which also compute α, β and ω, plus one reduction kernel per allreduce
    (14 cuBLAS kernels and a scalar kernel in aCG); its halo writes
    straight into the neighbours' ghost entries (no unpack kernel).
  - Its halo kernels take 44 µs against 108, and its allreduces 130 against
    113 (both including waiting).
- **Launch overhead, measured on the local A100**
  (`profiling/launch_overhead.{cu,py}`, untraced, empty kernels):

  | | µs on the host |
  |---|---|
  | `cudaLaunchKernel` from C (aCG), 1 or 17 arguments | 2.9–3.1 |
  | Triton launch from Python, 1 argument | 10.2–10.7 |
  | Triton launch from Python, 17 arguments (as the update kernels) | 20.8–21.5 |
  | PyTorch op (`zero_`) | 5.8–6.0 |
  | NVTX range push and pop | 0.34 |
  | `cudaGraphLaunch` from C, 1–100 kernels | 2.5–2.8 |
  | PyTorch `CUDAGraph.replay()`, 1–100 Triton kernels | 4.0–4.3 |

  - The CUDA launch call itself costs the same for both (`cuLaunchKernelEx`
    or `cudaLaunchKernel`, 2.7–3.0 µs median in the eager MN5 traces).
    Triton's extra cost is Python: binding and checking each argument
    (about 0.65 µs per argument) and looking up the compiled kernel.
  - In the eager MN5 traces, consecutive launches are 3.1 µs apart on aCG's
    host (median) and 22 µs apart on Triton's. So eager Triton spends about
    14 × 22 ≈ 300 µs per iteration launching, against aCG's 34 × 3 ≈ 100 µs
    plus its event calls; that is why the eager Triton solver is host-bound
    from 16 GPUs on.
  - On the GPU, empty kernels back to back take 1.0 µs each from a graph
    and 3.0 µs (C) or 10.2 µs (Triton) launched one by one, when the host
    is the limit.
- **Launching a graph costs aCG more, but tracing inflates both.** In the
  traces, each launch of aCG's iteration graph takes 109–170 µs on the host
  (Serena, 32 GPUs, rank 0) against 21 µs for Triton's. Two things add to
  that:
  - **Node-level tracing** adds about 1 µs per kernel node to every launch:
    on the local A100, a graph of 34 empty kernels takes 2.7 µs to launch
    untraced and 36.9 µs traced with `--cuda-graph-trace=node`
    (`profiling/launch_overhead.cu`). aCG's graph has about 34 kernel nodes,
    Triton's 14.
  - **NCCL's host nodes:** capturing aCG's graphs made 15
    `cudaLaunchHostFunc` calls (most likely NCCL's proxy callbacks for
    inter-node operations), so its graph holds host-function nodes.
    Triton's communication is device-initiated (GIN), so its graph holds
    only kernels, copies and event records.

  Untraced, a graph of plain kernels costs 2.6–2.8 µs to launch from C and
  4.0–4.3 µs from PyTorch's `replay()`, whatever its size (1–100 kernels).
  aCG's untraced launch time on MN5 has not been measured. The launch
  overlaps the end of the previous graph, since the host waits only for the
  scalars, so the gap it leaves on the GPU is smaller than the call: on
  Serena at 32 GPUs (traced), about 25–70 µs from the scalar copy to the
  next iteration's first kernel.
- **Why the 2-stream graph is slower than the 2-stream eager solver.** In
  both graph variants NCCL's halo send/recv starts 45–48 µs after its pack
  kernel ends, against about 3 µs eager (rank 0, Serena, 32 GPUs).
  - In 2-stream mode the halo and the allreduce share one communicator,
    which runs them one after the other, and the allreduce sits on the
    compute stream ahead of the SpMV. So halo, allreduce and SpMV form one
    chain, and the late start adds to it: the first allreduce starts at
    112 µs in the graph against 45 µs eager.
  - In 3-stream mode the allreduce, on its own communicator and stream,
    starts meanwhile (57 µs), so the delay is largely hidden.
- **Eager solvers:**
  - Triton's eager version is host-bound: 51 Python API calls per iteration
    leave its GPU idle for 185 of 495 µs.
  - aCG's 34 launches per iteration cost it 50–68 µs of GPU idle time on
    Serena at 32 GPUs.
- **On 4 GPUs (one node)** everything is SpMV-bound: SpMV kernels are
  300–1460 µs of a 390–1720 µs iteration on all three matrices. Graphs cut
  aCG's GPU idle time from 31–53 to 16–20 µs (Triton's from 25–77 to 5–9).

**Reproduce.** Copy the aCG source tree to MN5 and build it once, on a login
node:
`ACG_SRC=<aCG tree> DEST=$HOME/acg-graph-new experiments/cg/mn5/build_acg_graph.sh`.
Then, from the code directory:
- timings: `sbatch --nodes=N/4 --ntasks-per-node=4 --export=ALL,GPUS=N,STEPS=time,ACG_GRAPH_BIN=$HOME/acg-graph-new/bin/acg-cuda mn5/bicgstab_compare.sbatch`.
  `CODE` and `RESULTS` (in `mn5/env.sh`) can point outside scratch: these
  runs used `$HOME/cg-code` and `$HOME/cg-results`, with `--output` in
  `$HOME/cg-logs`.
- the eager/graph check: `STEPS=check`, needing a partition for N (Serena
  has 4, 16 and 32);
- profiles: `STEPS=profile` with `--time=01:30:00`, and
  `PROFILE_SOLVERS=acg:acg-graph` to trace only aCG, then
  `python3 profiling/bicgstab_profile.py <results>/<m>/npN/bicgstab/profile`.

## 16. The cardiac matrix heart12: pipelined BiCGStab on 32 GPUs (2026-12-26)

heart12 (`heart12_uniform_backward_dt0100_fe_A_rcm`, from the cardiac
electrophysiology dataset in `/gpfs/scratch/etur02/dataset/cardiacep`) is
much larger than the SuiteSparse matrices: 139,589,939 rows and
1,142,212,700 stored nonzeros (symmetric, upper triangle), 2,144,835,461
with both triangles; 30–100× the size of Serena, Bump_2911 and Queen_4147.
It exists only in aCG's binary format (`mtxbin32`), with `mtxpartition`
partitions for 2–1,024 parts (64, 128 and 256 unpacked; the others
gzipped).

The runs compare the same eight BiCGStab solvers as section 15, with
residual replacement (`-rr`), on the same nodes, 1,000 iterations each:
aCG eager and with CUDA graphs (2- and 3-stream), and the Triton solver
eager and with CUDA graphs, with NCCL GIN and with Aboleth.

- **The Aboleth versions** (`bicgstab_pipelined_aboleth.py`,
  `bicgstab_pipelined_aboleth_graph.py`; section 17) are the Triton solver
  of sections 14–15 with its halo exchange and reductions written as Aboleth Tier 2
  operations (`aboleth.put`/`signal`/`wait`) inside the Triton kernels
  instead of NCCL device-API calls: the same kernels, order and sums.
- **Same tuning, same bits:** the four Triton runs share one SpMV tuning
  (`--spmv-configs`), so NCCL and Aboleth add up in the same order and
  must give the same bits, which the job checks.
- **Staged doorbells:** MN5 refuses to map the NIC doorbell into the GPU
  (`cudaHostRegister: operation not permitted`), so Aboleth's RDMA between
  nodes runs in staged mode, with a host thread ringing the doorbell the
  kernel prepared. P2P within a node is unaffected.

### Inputs

- **aCG** reads the binary matrix (`--binary`) with the dataset's
  partition, and no `b` file, so b = 1 (its default).
- **Triton** reads per-rank pieces made by `partition.py` from the same
  partition (`mn5/partition_heart.sbatch`), with `--b ones`. Two changes
  made that possible:
  - `matrices.read_mtxbin32` reads the binary format straight into CSR. On
    small test matrices in every storage layout and on Serena it gives
    exactly the text reader's CSR; heart12 reads in about 250 s.
  - `partition.read_partition` parses with NumPy's C text reader (the old
    `np.loadtxt` takes minutes on 139.6 million lines).
- **The pieces check out:** for 32, 64, 128 and 256 parts, a distributed
  SpMV over the pieces matches the global one to 3.1e-16. Building each
  set took about 9 minutes, with a peak of 147 GB of host memory (a GPU
  node, for its 512 GB), and the pieces take 26–27 GB per GPU count, in
  `/gpfs/projects/etur02/sekmekcibasi/matrices/heart12/`.

The partitions are well balanced (from the pieces' `meta.json`):

| GPUs | Rows per GPU | Nonzeros per GPU | Neighbours (mean) | Border rows (max) | Largest halo send |
|---|---|---|---|---|---|
| 32 | 4.36M | 65.4–67.5M | 3–9 (5.9) | 2.6% | 115,308 |
| 64 | 2.18M | 32.6–33.8M | 3–9 (6.1) | 4.2% | 92,596 |
| 128 | 1.09M | 16.3–16.9M | 3–11 (6.6) | 5.6% | 62,835 |
| 256 | 545K | 8.1–8.5M | 3–15 (7.3) | 8.2% | 46,275 |

### Correctness (32 GPUs)

- **All eight solvers exited cleanly** after 1,000 iterations.
- **NCCL GIN and Aboleth gave the same bits**, eager against eager and graph
  against graph (x and the whole r.r history).
- **heart12 converges fast:** Triton's relative residual after 1,000
  iterations is 1.8e-30 (true residual 2.6e-16, limited by rounding).
  aCG's residual 2-norms are 2.5e-27 to 4.1e-26, which with ‖b‖ = 11,815
  is 2e-31 to 3.5e-30 relative: the same order. Both solvers run all 1,000
  iterations, so the times compare equal work.

### Time per iteration, MareNostrum 5 H100s (32 GPUs, 8 nodes, 1,000 iterations, `-rr`)

Original run (2026-12-26, job `50645238`, pre-side-stream Aboleth) and
post-fix re-timing (2026-12-30, job `50844175`, with side streams and
section 20's reduction fixes):

| Solver | 2026-12-26 (`50645238`) | 2026-12-30 (`50844175`) |
|---|---|---|
| aCG eager, 2-stream / 3-stream | 2520 / 2365 | 2505 / 2372 |
| aCG graph, 2-stream / 3-stream | 2502 / 2353 | 2493 / 2355 |
| Triton NCCL GIN, eager / graph | 2113 / **1966** | 2083 / **1965** |
| Triton Aboleth `inplace` (`STREAMS=0`), eager / graph | — | 2124 / 2124 |
| Triton Aboleth `split`, eager / graph | 2149 / 2075 | **1983** / 1969 |

- **Triton is faster than aCG.** Both graph versions (NCCL GIN 1965 µs,
  fixed Aboleth `split` 1969 µs) are **16.4–16.6% faster** than aCG's
  fastest (3-stream graph, 2355 µs); even eager Triton is 12–16% faster.
- **Side streams and reduction fixes close the Aboleth gap on heart12:**
  Aboleth graph drops from 2075 to **1969 µs** (-5.1%, and -7.3% against
  `ABOLETH_CG_STREAMS=0`'s 2124 µs on the same nodes), matching NCCL GIN
  within 0.2%; eager Aboleth drops from 2149 to **1983 µs** (-7.7%),
  beating eager NCCL GIN (2083 µs) by **4.8%**, with identical bits.
- **Communication matters less here.** Each GPU multiplies 66 million
  nonzeros per SpMV, and only 2.6% of its rows border another GPU's, so
  SpMV dominates every iteration. That is why aCG gains little from graphs
  or a third stream (0.5–6%), and why the eager Triton solvers, limited by
  kernel launches on the small matrices from 16 GPUs on (section 15), are
  close to their graph versions here.
- **Each number is one run.** I took no profiles of heart12.

### 64, 128 and 256 GPUs: pending

The same job on 64 GPUs (16 nodes, `acc_ehpc`, job `50844118`), 128 GPUs
(32 nodes, `acc_ehpc`, job `50844119`) and 256 GPUs (64 nodes, `acc_ehpc`,
job `50842107`, replacing the pre-fix `50646065` / `50748300`) are queued
on MareNostrum 5 with the updated Aboleth code (`INPLACE=1`, `STEPS=time`).

## 17. Aboleth Tier 2 communication: pipelined CG and BiCGStab (2026-12-25/26)

The Triton solvers of sections 12 and 15 do all their communication from
inside their kernels, through NCCL's device API (GIN). Here the same
solvers have that communication written as Aboleth Tier 2 operations
instead (`aboleth.put`, `put_inline`, `signal`, `wait`, `wait_signal`;
`docs/TIERS.md`), which Aboleth's compiler plans and lowers:

| Solver | NCCL GIN version | Aboleth version |
|---|---|---|
| Pipelined CG (aCG's `acg-pipelined`) | `cg_pipelined_graph.py` (section 12) | `cg_pipelined_aboleth.py` (graphs; `graph=False` eager) |
| Pipelined BiCGStab with replacement (aCG's `acg-pipelined-bicgstab-rr`) | `bicgstab_pipelined.py`, `bicgstab_pipelined_graph.py` (sections 14–15) | `bicgstab_pipelined_aboleth.py`, `bicgstab_pipelined_aboleth_graph.py` |

### What changed, and what did not

- **Only the communication.** The kernels, streams, order, CUDA graphs,
  convergence test and residual replacement are the NCCL versions'. The
  BiCGStab version passes an Aboleth exchange with the same interface to
  `bicgstab_pipelined.solve` (`make_exchange`).
- **Halo exchange:** a send kernel packs each neighbour's border values
  into a registered arena, `put`s them into the neighbour's ghosts and
  `signal`s the epoch (from device counters, as the graphs need) into its
  flag; a wait kernel `wait_signal`s each neighbour's flag.
- **Reductions:** CG's pair (γ, δ) goes inside the command (`put_inline`);
  BiCGStab's 1, 2 or 5 values are staged in the arena and `put`. On one
  node a butterfly (or all-to-all for a non-power-of-two count); across
  nodes a P2P gather to each node's first rank, an RDMA butterfly between
  those, and a P2P broadcast, as the NCCL kernels. The sums are in the same
  order.
- **One transport per kernel.** Aboleth compiles each kernel for one
  transport, so communication spanning P2P (same node) and RDMA (other
  nodes) is one launch per transport, each inside
  `world.compilation(peers=...)`: the halo send is up to two launches and
  the cross-node reduction three.
- **Staged doorbells on MareNostrum 5.** MN5 refuses to map the NIC's
  doorbell register into the GPU (`cudaHostRegister: operation not
  permitted`; it needs root or a driver option). Aboleth then falls back
  to staged submission: the kernel still builds every RDMA request and
  polls its completion, and a host thread performs the doorbell store.
  NCCL GIN has no such step. P2P within a node is unaffected.
- **Two other changes made the comparison possible:**
  - Each run tunes its SpMV block sizes by timing, so two runs could sum
    rows in different orders: two NCCL runs on the same nodes differed
    from pass 4 on. `cg_dist.py --spmv-configs FILE` lets a second run
    reuse the first's tuning, and the jobs below share one tuning between
    the NCCL and Aboleth runs.
  - Aboleth's device-library build picked up MN5's system `llvm-link`
    (LLVM 14), which cannot read Triton's LLVM 23 bitcode. An `llvm-link`
    of another LLVM version now counts as missing
    (`python/aboleth/device_library.py`).

### Correctness

- **Tests (local, 4 A100s):** `test_cg_pipelined_aboleth` (5 tests) and
  `test_bicgstab_pipelined_aboleth` (5 tests) run the NCCL versions'
  multi-rank tests, against the PyTorch transcription of aCG (and, for
  BiCGStab, graph against eager), and check the bits against the NCCL
  version on 3 and 4 ranks. All pass with P2P, and again with every peer
  over the local RDMA NIC (`ABOLETH_CG_TRANSPORT=rdma`,
  `ABOLETH_RDMA_SUBMIT=staged`).
- **Across nodes (MN5, 16 GPUs on 4 nodes):** `aboleth/test_exchange.py`
  puts, signals and waits between every pair of ranks, 1,000 rounds. Each
  rank reached its 3 same-node peers over P2P and the 12 others over RDMA,
  and every value arrived. Every peer over RDMA was also correct. (Eager,
  one round per launch: 119.1 and 88.9 µs per round.)
- **Same bits as NCCL GIN on MN5, at every point:** x and the whole r.r
  history, for CG (12 runs: 3 matrices × 1, 4, 16, 32 GPUs) and for
  BiCGStab eager and graph (24 pairs), and for heart12 (section 16).
  CG's x agrees with aCG's to 5.8e-6–1.5e-2 (relative), as section 12's
  did; its error against x = 1 is the NCCL version's.

### Pipelined CG: time per iteration, MareNostrum 5 H100s (10,000 iterations)

All four solvers in one job per GPU count, on the same nodes
(`mn5/aboleth_compare.sbatch`; jobs `50587698` (1 GPU), `50585716` (4),
`50586015` (16, 4 nodes), `50587037` (32, 8 nodes)). aCG 2-stream is the
baseline `acg-pipelined`; "PCG 3-stream" is the artifact's pipelined PCG
with `--comm nccl-split` (section 12: slower than the baseline at every
point, kept for reference). µs per iteration:

| Matrix | GPUs | aCG pipelined, 2-stream | aCG PCG, 3-stream | Triton NCCL GIN, graphs | **Triton Aboleth, graphs** | Aboleth / NCCL | Aboleth / aCG |
|---|---:|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 692.1 | 785.3 | 686.7 | **686.4** | 1.00× | 0.99× |
| Serena | 4 | 195.9 | 264.0 | 193.7 | **191.8** | 0.99× | 0.98× |
| Serena | 16 | 114.6 | 141.6 | 87.9 | **103.7** | 1.18× | 0.90× |
| Serena | 32 | 108.7 | 136.5 | 84.6 | **80.4** | 0.95× | 0.74× |
| Bump_2911 | 1 | 1402.3 | 1564.4 | 1350.2 | **1350.3** | 1.00× | 0.96× |
| Bump_2911 | 4 | 366.1 | 447.7 | 363.3 | **361.5** | 1.00× | 0.99× |
| Bump_2911 | 16 | 149.1 | 183.6 | 117.7 | **138.3** | 1.18× | 0.93× |
| Bump_2911 | 32 | 125.6 | 152.3 | 107.6 | **109.2** | 1.01× | 0.87× |
| Queen_4147 | 1 | 3153.4 | 3370.5 | 3117.1 | **3117.1** | 1.00× | 0.99× |
| Queen_4147 | 4 | 812.0 | 906.7 | 794.8 | **793.5** | 1.00× | 0.98× |
| Queen_4147 | 16 | 246.1 | 290.3 | 225.6 | **243.2** | 1.08× | 0.99× |
| Queen_4147 | 32 | 172.7 | 194.9 | 132.2 | **163.3** | 1.24× | 0.95× |

- **Within a node (1 and 4 GPUs) Aboleth matches NCCL GIN** to within 1%.
- **Across nodes it is slower** by 8–18% at 16 GPUs and 1–24% at 32,
  except Serena on 32 (5% faster). It is still faster than aCG at every
  point (by 1–26%).
- The NCCL GIN numbers repeat section 12's within 5%.

### Pipelined BiCGStab: time per iteration, MareNostrum 5 H100s (1,000 iterations, `-rr`)

All eight solvers in one job per GPU count, on the same nodes
(`mn5/bicgstab_compare.sbatch`; jobs `50643401` (1 GPU), `50642280` (4),
`50642659` (16), `50642929` (32)): aCG eager and aCG's own CUDA-graph
solver (section 15), 2- and 3-stream, and Triton eager and graph with
NCCL GIN and with Aboleth. µs per iteration:

| Matrix | GPUs | aCG eager 2s / 3s | aCG graph 2s / 3s | NCCL GIN eager / graph | Aboleth eager / graph |
|---|---:|---:|---:|---:|---:|
| Serena | 1 | 1456 / 1458 | 1434 / 1435 | 1367 / 1362 | 1368 / 1363 |
| Serena | 4 | 432 / 434 | 417 / 402 | 465 / 392 | 521 / **387** |
| Serena | 16 | 234 / 188 | 272 / 184 | 298 / **166** | 814 / 197 |
| Serena | 32 | 228 / 205 | 261 / 193 | 328 / **167** | 826 / 169 |
| Bump_2911 | 1 | 2946 / 2949 | 2927 / 2924 | 2664 / 2660 | 2666 / 2661 |
| Bump_2911 | 4 | 781 / 764 | 758 / 747 | 778 / 726 | 850 / **723** |
| Bump_2911 | 16 | 323 / 278 | 364 / **251** | 314 / 253 | 852 / 276 |
| Bump_2911 | 32 | 277 / 217 | 312 / **208** | 336 / 215 | 907 / 235 |
| Queen_4147 | 1 | 6569 / 6566 | 6544 / 6544 | 6247 / 6243 | 6249 / 6244 |
| Queen_4147 | 4 | 1685 / 1697 | 1663 / 1662 | 1646 / 1609 | 1726 / **1607** |
| Queen_4147 | 16 | 564 / 506 | 592 / 473 | 570 / **464** | 841 / 494 |
| Queen_4147 | 32 | 379 / 309 | 421 / 283 | 360 / **273** | 889 / 344 |

- **Graph against graph:** Aboleth matches NCCL GIN on 1 and 4 GPUs (within
  1.5%) and is 3–4% faster than aCG's fastest on 4. Across nodes it is
  1–26% slower than NCCL GIN, and against aCG's fastest it is 12% faster
  on Serena at 32 GPUs and 4–22% slower at the other five points.
- **Eager against eager, Aboleth is much slower:** 12% slower than eager
  NCCL GIN on 4 GPUs (521 against 465 µs on Serena) and 814–907 µs across
  nodes, 1.5–2.7× eager NCCL. The likely cause is host time per launch:
  each Aboleth launch goes through a `world.compilation` scope in Python,
  and across nodes a reduction is three launches and a halo send two. A
  graph replays them without Python, which is why the graph versions do
  not show it. Not measured yet.
- **The NCCL GIN graph numbers are within 1–4% of section 15's** at 32
  GPUs (167 / 215 / 273 against 162.0 / 206.3 / 270.6 µs, earlier jobs on
  other nodes).

### What this shows, and what it does not

- **The port is exact.** Aboleth gives NCCL GIN's results bit for bit on
  1–32 GPUs (and on heart12's 32), with the same kernels and order.
- **On one node, Aboleth costs nothing** with graphs: it matches NCCL
  GIN, and so beats aCG by what sections 12 and 15 found. Eager BiCGStab
  is the exception (12% slower on 4 GPUs).
- **Across nodes it is slower than NCCL GIN, by up to 26%.** The likely
  cause is the staged doorbell, a host round trip per RDMA submission
  that NCCL GIN does not make; heart12 (section 16), where communication
  is a small share of the iteration, shows only a 5% gap. Not profiled:
  the cause is not confirmed. *(Section 18 profiled it: the cause is the
  per-transport launches waiting for the SpMV, not the doorbell.)*
- **No Aboleth optimization was studied** (section 18 checks which apply). These runs use Aboleth's
  default pass pipeline (`docs/COMPILER_SEMANTICS.md`); which passes fire
  on these kernels, and what turning them off or adding new ones does, is
  not measured.
- **Each number is one run.** The 1-GPU columns, with no communication,
  show the run-to-run noise is small on one GPU; across nodes it was
  10% between jobs on different nodes in section 15.

## 18. Why Aboleth was slower across nodes, and side streams that fix it (2026-12-28)

Section 17 found the Aboleth versions 1–26% slower than NCCL GIN across
nodes and guessed the staged doorbell. The profiles below show a
different cause, and a change to how the solvers launch Aboleth's
kernels (no change to the kernels or to Aboleth) removes most of it.

### The doorbell is not the cause

On the local A100s, with every peer forced over the RDMA NIC (Serena, 4
GPUs, graph BiCGStab, 500 iterations), Aboleth's communication kernels
took (µs per call):

| Kernel | NCCL GIN (its own single-node path) | Aboleth P2P | Aboleth RDMA, host rings the doorbell (MN5's mode) | Aboleth RDMA, GPU rings it |
|---|---:|---:|---:|---:|
| halo send | 60–67 | 56–63 | 80–83 | 95–104 |
| 2-value reduction | 29–31 | 18–26 | 58–67 | 72–77 |
| iteration | 520 | 513 | 514 | 512 |

Letting the GPU ring the doorbell was *slower* than MN5's host-rung
(staged) mode, so the staged doorbell is not what costs time. (The
iteration time does not move because the 197 µs SpMV hides all of it on
4 GPUs.)

### The cause: launches queued behind the SpMV

Aboleth compiles each kernel for one transport, so across nodes the halo
send is two launches (P2P peers, then RDMA peers) and the reduction three
(a P2P gather to each node's first rank, an RDMA exchange between those,
a P2P broadcast). They were launched one after another on the solver's
stream. Nsight Systems traces of NCCL GIN and Aboleth on the same nodes
(`mn5/bicgstab_compare.sbatch` STEPS=profile, PROFILE_SOLVERS=triton:aboleth;
jobs `50735361` (32 GPUs) and `50736618` (16), 500 iterations, graphs
traced node by node) show what that does. One iteration of rank 0,
Queen, 32 GPUs (µs from its start):

| | NCCL GIN | Aboleth |
|---|---|---|
| halo send | one kernel, 0.6–22 | P2P part 0.6–24, RDMA part **91–109** |
| interior SpMV (other stream) | 5–95 | 5–94 |
| reduction | one kernel from 5 | gather 5–13, leaders' RDMA exchange **91–144**, broadcast 144–153 |

The second launch of each chain started only when the interior SpMV
ended (Serena and Bump on rank 5, two other iterations: the RDMA send
starts at 11 and 38 µs, as their SpMVs end at 15 and 44). The SpMV fills
every SM, and NCCL GIN's single kernel is already on the GPU when it
starts; Aboleth's second kernel, queued behind the first, is not, so it
waits, and the overlap the pipelined solvers are built on is lost. Once
it runs, Aboleth's RDMA halo send takes 18–19 µs, against 19–22 µs for
NCCL's whole send. Per iteration (graph versions, mean over ranks), the
halo kernels took 50→108 (Serena), 74→169 (Bump) and 78→189 µs (Queen)
at 32 GPUs, NCCL GIN → Aboleth, while the SpMV, dot and update kernels
were the same. The communication kernels are small: one block per
neighbour (2–16 at 32 GPUs, from the partitions) for the halo, one block
for each reduction kernel.

### The fix: side streams

`cg_pipelined_aboleth.SideStreams` (used by the CG and BiCGStab
exchanges) runs each group of Aboleth launches on its own stream with the
GPU's highest priority, forked from the solver's current stream and
joined back into it, so the solver sees the same order:

- the halo send: one stream per transport part, the cross-node part
  launched first;
- the reduction chain: its own stream.

`ABOLETH_CG_STREAMS=0` launches in place, as before. The first version
(commit `b3ce9b8`) gave the halo and the reduction the same streams, so
the reduction queued behind the RDMA halo send (Serena, 32 GPUs: its
first kernel started at 22.6 µs instead of 3.1). Its timings (jobs
`50740016`, `50740699`, `50740953`, `50741306`) and profiles (`50741786`,
`50742240`) are superseded; the corrected version (`ee058b0`) gives each
its own streams, and with it the reduction starts at 4.1 µs. Tests pass
over P2P and RDMA, and every MN5 run below gives NCCL GIN's bits.

### Results (corrected fix, 2026-12-28)

NCCL GIN, Aboleth with side streams and Aboleth in place, one job per
GPU count and solver, all on the same nodes (jobs `50743544` BiCGStab 32
GPUs, `50744557` CG 32, `50745201` BiCGStab 16, `50745585` CG 16; graph
versions; BiCGStab `-rr` 1,000 iterations, CG 10,000), µs per iteration,
NCCL GIN / Aboleth, side streams / Aboleth, in place:

| | Serena | Bump | Queen |
|---|---|---|---|
| CG, 16 GPUs | 85.5 / **81.9** / 97.4 | 116.0 / **112.3** / 135.0 | 224.9 / **223.3** / 237.8 |
| CG, 32 GPUs | 88.1 / **82.3** / 83.2 | 110.4 / **99.8** / 114.9 | 138.9 / **128.9** / 168.9 |
| BiCGStab, 16 GPUs | **172.7** / 182.8 / 207.4 | 241.9 / **235.8** / 289.6 | **455.1** / 455.5 / 502.4 |
| BiCGStab, 32 GPUs | **177.0** / 185.7 / 179.5 | 226.5 / **224.7** / 244.2 | 271.1 / **268.4** / 354.0 |

- **CG with Aboleth is now faster than NCCL GIN at all six points**
  (1–10%); BiCGStab ties or beats it on Bump and Queen and is 5–6% slower
  on Serena.
- **Side streams against in place:** faster at 11 of 12 points, by up to
  24% (BiCGStab, Queen, 32 GPUs: 354 → 268 µs); 3% slower on BiCGStab,
  Serena, 32 GPUs. They help most where the SpMV is long (Queen: 100 µs
  per CG iteration, 206 per BiCGStab), as there is more to overlap.
- **Serena's remaining BiCGStab gap** is the cross-node reduction itself:
  the leaders' RDMA exchange takes about 55 µs a call, and Serena's
  interior SpMV (11 µs at 32 GPUs) cannot hide it.
- **Eager BiCGStab gets slower with side streams** (about 1,000 against
  850 µs per iteration): each fork and join costs host time, which the
  graphs do not pay. The side streams are for the graph versions.
- **Noise between node sets is large:** the same run differed by up to
  85% between jobs (CG, Serena, 32 GPUs, Aboleth with the first fix: 150.2
  µs in one job, 81.4 in another; in place: 97.5 and 73.6); only rows from
  one job compare. Each number is one run.

### Which Aboleth optimizations apply

Each of Aboleth's 20 `ABOLETH_PASSES` switches was flipped from its
default and our 9 communication kernels (CG and BiCGStab halo send and
wait, reductions) compiled and compared with the defaults' (local, 2
ranks, P2P and forced RDMA; 80 builds). Only two change them, and only
over RDMA: `invariant-descriptors` (on by default; 4 kernels) and
`vector-wqe-stores` (off; 3 kernels if on). Over P2P none does. The other
passes need repeated sends inside one kernel (a loop of rounds, declared
reuse, several sends to one peer), which is where Aboleth's own benchmarks
measure them (README, `docs/figures/pass-ablation.png`: 8.4–23.9× on
in-kernel streams, 1.1–1.2× on all-to-all). Our solvers launch a kernel
per exchange with one put and one signal per peer and wait for each with
a plain `aboleth.wait(s)`. The optimizations to try next are listed in
`HANDOFF.md`, "Next: Aboleth optimizations to try" (declared reuse first).

## 19. Declared reuse on the Aboleth halo send (2026-12-28)

**What reuse does.** After an RDMA write the sender must not overwrite
its send buffer until the network card reports the write complete. So far
the halo send waited for that completion in every launch
(`aboleth.wait(s)`), keeping the kernel running until the write had
crossed the network. Declared reuse gives each halo slot several send
buffers, used in turn (`epoch % R`), and tells Aboleth so:
`aboleth.wait(s, iteration=epoch, reuse=R)`. A buffer is then only
rewritten R sends later, and Aboleth's completion planning (the
`completion-planning` pass) waits for completion only every R-th send
(R = 4: when `epoch % 4 == 3`, checked in the scheduled IR); the other
sends return as soon as the write is posted. `close()` drains what is
still outstanding. It changes no values: only when the sender waits.

`ABOLETH_CG_REUSE=R` turns it on (`cg_pipelined_aboleth.py`, also used by
the BiCGStab version; default 1, off). With it, each halo slot gets its
own endpoint per peer and the reductions a third
(`connect_all(endpoints_per_peer=3)`): with one endpoint shared by these
kernels the RDMA solve hung, most likely because one kernel's poll took a
completion another was waiting for (not confirmed). Tests pass over P2P
and RDMA with R = 4 and R = 1.

**Locally** (4 A100s, Serena, graph BiCGStab, every peer over RDMA,
traced): the halo send kernel's median fell from 98 to 58 µs (90th
percentile 114 → 106: every fourth send still waits); the iteration time
did not change, as the SpMV hides the halo on 4 GPUs.

**Across nodes** (MareNostrum 5; NCCL GIN and Aboleth with side streams,
with R = 4 and with R = 1, on the same nodes in each job; graph
versions; jobs `50753140` BiCGStab 32 GPUs, `50753599` CG 32, `50753866`
BiCGStab 16, `50754241` CG 16; run from a copy of the code in
`/gpfs/projects/etur02/sekmekcibasi/cg-reuse`, where R = 4 was then the
default), µs per iteration, NCCL GIN / Aboleth R = 4 / Aboleth R = 1:

| | Serena | Bump | Queen |
|---|---|---|---|
| CG, 16 GPUs | 90.9 / 90.7 / 88.7 | 117.0 / 111.6 / 112.5 | 227.8 / 223.8 / 225.7 |
| CG, 32 GPUs | 94.3 / 98.1 / 99.1 | 117.6 / 107.9 / 124.8 | 140.4 / 136.9 / 140.1 |
| BiCGStab, 16 GPUs | 178.5 / 189.1 / 188.1 | 234.9 / 237.4 / 237.3 | 467.1 / 464.7 / 459.9 |
| BiCGStab, 32 GPUs | 173.5 / 173.6 / 175.4 | 220.9 / 217.5 / 214.0 | 269.7 / 268.6 / 265.6 |

- **No measurable gain:** R = 4 and R = 1 are within 2.3% at 11 of 12
  points (CG, Bump, 32 GPUs: 13% faster with reuse, one run). Every run
  gives NCCL GIN's bits.
- **Why, most likely (not profiled on MN5):** since section 18 the halo
  send runs on its own stream alongside the SpMV, so a shorter send helps
  only if something waits for it, and little does. What still limits
  Aboleth across nodes is the cross-node reduction, which reuse does not
  touch.
- **Eager BiCGStab** is 4–11% slower with reuse on 32 GPUs, 0–3% on 16.
- So reuse stays off by default; the next candidate is the reduction (one
  kernel for both transports, `HANDOFF.md`).

## 20. Aboleth reduction fixes and one-kernel test (2026-12-29)

**Why one kernel.** Across nodes, the hierarchical reduction is three
Aboleth launches (`ABOLETH_CG_REDUCE=split`, default): gather within the
node (P2P), exchange between node leaders (RDMA), broadcast within the
node (P2P). An Aboleth kernel compiles for one backend only: its lowering
turns every `put`, `signal` and `wait` into either P2P or RDMA code, and
`world.compilation` rejects a peer set that mixes them (`docs/TIERS.md`).
So the three steps cannot be one kernel that uses P2P within the node and
RDMA between nodes without a compiler change.

**The quick test.** Before changing the compiler, a test of whether one
launch helps at all: `ABOLETH_CG_REDUCE=rdma` (`onekernel`) runs the three
steps in one kernel over a second Aboleth World that reaches every peer
over RDMA, same-node peers too, through the network card (`RdmaReduction`
in `cg_pipelined_aboleth.py`, sharing the main World's `Runtime` with its
own small arena; the halo exchange stays on the first World). The steps
and their order are unchanged, so the sums are the same bits. The test
changes two things at once: two fewer launches, but same-node steps over
the network card instead of GPU memory.

**Reduction and stream fixes.** An audit of the initial Aboleth
implementations turned up four communication/host bottlenecks that were
fixed and re-timed alongside the pre-fix code (`cg-reuse/`) on the same
nodes:

- **Parallel multi-peer sends in broadcast and all-to-all:** the original
  `_send_pair` / `_send_values` helpers called `aboleth.wait(s)` inside
  each loop iteration, so over RDMA the broadcast waited for three serial
  RDMA round-trips (one per local peer) instead of posting all peers
  first and waiting on their tokens afterward.
- **Overlapped butterfly completions:** in the butterfly and node-leader
  kernels, deferring `aboleth.wait(tokens[j])` past `wait_signal` and the
  round's accumulation lets outgoing RDMA ACKs overlap the butterfly
  rounds instead of stalling the next round on the sender's CQE.
- **Inline small reductions in BiCGStab:** 1-value (residual-replacement
  barriers) and 2-value (R1) reductions now use `aboleth.put_inline` over
  P2P and RDMA instead of staging through global memory (the `proxy`
  backend keeps staged `aboleth.put`, which also fixes
  `ABOLETH_CG_TRANSPORT=proxy` in CG).
- **Pre-allocated `SideStreams` events:** `SideStreams.run()` now reuses
  pre-allocated CUDA events instead of allocating and destroying temporary
  events on every call, cutting eager-mode host overhead.

**Across nodes** (MareNostrum 5; NCCL GIN, Aboleth `split` and Aboleth
`onekernel` with side streams, all on the same nodes and shared SpMV
tuning in each job; jobs `50803380` (16 GPUs, 4 nodes) and `50803867`
(32 GPUs, 8 nodes); code copy `cg-fixed/`), graph versions, µs per
iteration, NCCL GIN / Aboleth `split` (three launches) / Aboleth
`onekernel` (all-RDMA):

| | Serena | Bump | Queen |
|---|---|---|---|
| CG, 16 GPUs | 89.5 / **77.5** / 81.9 | 114.6 / **110.2** / 110.3 | 224.6 / 223.2 / **222.3** |
| CG, 32 GPUs | 85.0 / **71.0** / 75.5 | 107.5 / **91.5** / 97.9 | 132.4 / 126.2 / **126.0** |
| BiCGStab, 16 GPUs | 167.0 / **162.2** / 166.5 | 237.7 / **232.9** / 233.2 | 460.3 / 461.6 / **459.3** |
| BiCGStab, 32 GPUs | 163.5 / **147.2** / 155.4 | 213.9 / **190.1** / 206.8 | 273.8 / 268.7 / **268.1** |

Same-node before → after comparison against the pre-fix code (`cg-reuse/`,
run in the same jobs `50803380` and `50803867`):

- **`split` (three launches, graph):** faster wherever reductions are
  exposed — Serena CG **81.5 → 77.5 µs** (-4.9%) at 16 GPUs and
  **75.2 → 71.0 µs** (-5.6%) at 32; Bump CG **97.6 → 91.5 µs** (-6.2%) at
  32; Serena BiCGStab **174.2 → 162.2 µs** (-6.9%) at 16 and
  **161.7 → 147.2 µs** (-9.0%) at 32; Bump BiCGStab **207.7 → 190.1 µs**
  (-8.5%) at 32; flat on Queen (SpMV-dominated).
- **`onekernel` (all-RDMA, graph):** drops **14–24%** on Serena and Bump
  once the 3× serialized broadcast is parallelized — Serena CG
  **95.7 → 81.9** (-14.4%) and **91.3 → 75.5** (-17.3%), Bump CG
  **117.1 → 110.3** (-5.8%) and **115.0 → 97.9** (-14.9%), Serena
  BiCGStab **206.1 → 166.5** (-19.2%) and **203.8 → 155.4** (-23.7%,
  -48.4 µs/iter), Bump BiCGStab **253.6 → 233.2** (-8.0%) and
  **251.4 → 206.8** (-17.7%, -44.6 µs/iter), Queen BiCGStab at 32 GPUs
  **278.6 → 268.1** (-3.8%).
- **Eager BiCGStab:** `split` drops **3.5–14.5%** (e.g. Serena 32 GPUs
  1059.0 → **915.0 µs**, Queen 32 GPUs 1077.3 → **921.0 µs**) and
  `onekernel` drops **5.8–11.0%** (769–816 µs across 16–32 GPUs, 10–15%
  faster than eager `split`).
- **Every run** (all 72 Aboleth runs across 16 and 32 GPUs, plus
  `aboleth/test_exchange.py` over `auto` and `rdma` on 16 GPUs) gives
  NCCL GIN's exact bits.
- **Aboleth against NCCL GIN:** `split` now beats NCCL GIN at 11 of 12
  graph points and ties on Queen BiCGStab at 16 GPUs (+0.3%), reaching
  **10.0–16.5% faster** on Serena and **11.1–14.9% faster** on Bump at 32
  GPUs (closing the earlier 4% Serena 16-GPU BiCGStab gap). `onekernel`
  now also beats NCCL GIN at all 12 graph points (0.2–11.2% faster),
  though `split` stays 4–8 µs faster on Serena and Bump because same-node
  P2P gather/broadcast remains cheaper than RDMA loopback; `split`
  therefore remains the default and no mixed-backend compiler change was
  made.

## 21. Final comparison: aCG baseline vs latest Triton (NCCL GIN and Aboleth)

MareNostrum 5 H100s, µs per iteration. Every row is a **same-node**
comparison on one job allocation (with shared SpMV tuning across all
Triton/Aboleth runs): 1 and 4 GPUs from section 17's single-node jobs
(`50587698`, `50585716` for CG; `50643401`, `50642280` for BiCGStab),
and 16 and 32 GPUs from the combined same-node jobs of 2026-12-30
(`50846347` on 4 nodes, `50844175` on 8 nodes; all Triton and Aboleth
runs give identical bits). *Note:* `50844175` landed 7 of 8 nodes on one
rack (`as07r1b[26-32],as07r2b24`), giving 1-hop leaf-switch RDMA latency;
for the post-optimization apples-to-apples comparison (after P2P compiler
optimizations #01–#03) on one shared allocation per GPU count, see
section 23.

### Pipelined CG (10,000 iterations, CUDA graphs for Triton)

| Matrix | GPUs | aCG 2-stream | aCG PCG 3-stream | Triton NCCL GIN | **Triton Aboleth `split`** | Triton Aboleth `onekernel` | Aboleth `split` / aCG | Aboleth `split` / NCCL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 692.1 | 785.3 | 686.7 | **686.4** | — | 0.99× | 1.00× |
| Serena | 4 | 195.9 | 264.0 | 193.7 | **191.8** | — | 0.98× | 0.99× |
| Serena | 16 | 113.6 | 137.8 | 84.5 | **74.3** | 80.5 | **0.65×** | **0.88×** |
| Serena | 32 | 106.4 | 137.2 | 82.6 | **66.8** | 71.8 | **0.63×** | **0.81×** |
| Bump_2911 | 1 | 1402.3 | 1564.4 | **1350.2** | 1350.3 | — | 0.96× | 1.00× |
| Bump_2911 | 4 | 366.1 | 447.7 | 363.3 | **361.5** | — | 0.99× | 1.00× |
| Bump_2911 | 16 | 148.1 | 183.4 | 115.1 | 112.5 | **111.4** | **0.76×** | **0.98×** |
| Bump_2911 | 32 | 121.8 | 153.7 | 104.6 | **87.2** | 93.2 | **0.72×** | **0.83×** |
| Queen_4147 | 1 | 3153.4 | 3370.5 | **3117.1** | **3117.1** | — | 0.99× | 1.00× |
| Queen_4147 | 4 | 812.0 | 906.7 | 794.8 | **793.5** | — | 0.98× | 1.00× |
| Queen_4147 | 16 | 245.1 | 293.4 | 226.4 | **222.8** | **222.8** | **0.91×** | **0.98×** |
| Queen_4147 | 32 | 169.0 | 196.2 | 131.5 | 125.9 | **125.2** | **0.74×** | **0.96×** |

### Pipelined BiCGStab `-rr` (1,000 iterations, eager / graph)

| Matrix | GPUs | aCG eager 2s / 3s | aCG graph 2s / 3s | NCCL GIN eager / graph | **Aboleth `split` eager / graph** | Aboleth `onekernel` eager / graph | Aboleth `split` / best aCG (graph) | Aboleth `split` / NCCL (graph) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Serena | 1 | 1456 / 1458 | 1434 / 1435 | 1367 / **1362** | 1368 / 1363 | — | 0.95× | 1.00× |
| Serena | 4 | 432 / 434 | 417 / 402 | 465 / 392 | 521 / **387** | — | 0.96× | 0.99× |
| Serena | 16 | 236.4 / 196.5 | 274.8 / 184.0 | 333.3 / **166.7** | 948.0 / 166.8 | 790.5 / 170.2 | **0.91×** | 1.00× |
| Serena | 32 | 218.8 / 189.3 | 252.7 / 181.8 | 335.5 / 161.7 | 1012.2 / **138.7** | 838.2 / 147.9 | **0.76×** | **0.86×** |
| Bump_2911 | 1 | 2946 / 2949 | 2927 / 2924 | 2664 / **2660** | 2666 / 2661 | — | 0.91× | 1.00× |
| Bump_2911 | 4 | 781 / 764 | 758 / 747 | 778 / 726 | 850 / **723** | — | 0.97× | 1.00× |
| Bump_2911 | 16 | 334.7 / 273.0 | 362.6 / 251.6 | 331.4 / 234.7 | 958.8 / 235.1 | 758.6 / **233.4** | **0.93×** | 1.00× |
| Bump_2911 | 32 | 256.1 / 209.8 | 296.8 / 203.5 | 341.2 / 205.6 | 979.2 / **181.7** | 833.2 / 198.0 | **0.89×** | **0.88×** |
| Queen_4147 | 1 | 6569 / 6566 | 6544 / 6544 | 6247 / **6243** | 6249 / 6244 | — | 0.95× | 1.00× |
| Queen_4147 | 4 | 1685 / 1697 | 1663 / 1662 | 1646 / 1609 | 1726 / **1607** | — | 0.97× | 1.00× |
| Queen_4147 | 16 | 572.9 / 505.7 | 601.2 / 471.4 | 577.4 / 459.7 | 936.5 / 460.8 | 772.9 / **459.0** | **0.98×** | 1.00× |
| Queen_4147 | 32 | 374.8 / 308.7 | 413.9 / 286.4 | 357.3 / 274.0 | 954.4 / **267.8** | 801.8 / 268.1 | **0.94×** | **0.98×** |

With CUDA graphs, on the exact same nodes, Triton + Aboleth `split` is
faster than the fastest aCG variant at **every point from 1 to 32 GPUs**:
**26–37% faster** (1.34×–1.59×) on pipelined CG and **6–24% faster**
(1.07×–1.31×) on pipelined BiCGStab `-rr` at 32 H100s, while also beating
Triton + NCCL GIN across all six 32-GPU points by **4.3–19.1%** (CG) and
**2.3–14.2%** (BiCGStab) with identical bits.

## 22. `vector-wqe-stores` ablation and post-fix 32-GPU profiles (2026-12-30)

### `ABOLETH_PASSES=+vector-wqe-stores`

Item 3 of `HANDOFF.md`'s Aboleth optimization list: 16-byte RDMA-write
WQE stores (off by default; changes 3 of our RDMA kernels). Timed on the
same nodes as default passes in jobs `50846347` (16 GPUs) and `50844175`
(32 GPUs, including `heart12`), graph versions, µs per iteration,
default / `+vector-wqe-stores`:

| Benchmark | GPUs | Aboleth `split` | Aboleth `onekernel` |
|---|---:|---|---|
| CG Serena | 16 / 32 | 74.3 / 74.5 · 66.8 / 67.0 | 80.5 / 80.2 · 71.8 / 71.9 |
| CG Bump_2911 | 16 / 32 | 112.5 / 112.4 · 87.2 / 87.4 | 111.4 / 111.3 · 93.2 / 93.2 |
| CG Queen_4147 | 16 / 32 | 222.8 / 223.1 · 125.9 / 126.1 | 222.8 / 222.9 · 125.2 / 125.5 |
| BiCGStab Serena | 16 / 32 | 166.8 / 165.5 · 138.7 / 139.2 | 170.2 / 171.2 · 147.9 / 147.3 |
| BiCGStab Bump_2911 | 16 / 32 | 235.1 / 234.5 · 181.7 / 181.7 | 233.4 / 233.3 · 198.0 / 199.1 |
| BiCGStab Queen_4147 | 16 / 32 | 460.8 / 462.1 · 267.8 / 267.8 | 459.0 / 459.0 · 268.1 / 267.5 |
| BiCGStab `heart12` | 32 | 1969.3 / 1969.6 | — |

- **No measurable gain:** every completed graph pair matches bit-for-bit
  and differs by ±0.3 µs (noise), except a 1.3 µs fluctuation on Serena
  16-GPU BiCGStab.
- **Reliability issue in eager BiCGStab:** `triton-bicgstab-aboleth-wqe-rr`
  hung twice after peer setup — on `heart12` at 32 GPUs (step
  `50844175.92`, >15 min) and on `Queen_4147` at 16 GPUs (step
  `50846347.57`, >6.5 min) — whereas default passes never hung across all
  runs. `vector-wqe-stores` therefore stays **off**.

### Post-fix 16- and 32-GPU Nsight Systems profiles

Node-level CUDA-graph traces (`--cuda-graph-trace=node`, 500 iterations,
399 middle iterations kept; 16 GPUs job `50883379` on 4 nodes, 32 GPUs job
`50844175` on 8 nodes; analysed with `profiling/pipelined_profile.py` and
`profiling/bicgstab_profile.py`), mean per iteration across all ranks (µs):

**16 GPUs (4 nodes, job `50883379`):**

| Benchmark | Metric | NCCL GIN | Aboleth `split` | Aboleth `onekernel` |
|---|---|---:|---:|---:|
| **CG Serena** | wall / `GPU idle` / `allreduce` / `halo` | 104.8 / 25.2 / 60.5 / 22.6 | **97.1** / 27.2 / **48.5** / 36.5 | 101.1 / 26.7 / 55.7 / 36.0 |
| **CG Bump** | wall / `GPU idle` / `allreduce` / `halo` | 125.6 / 15.5 / 78.5 / 44.1 | 125.6 / 20.2 / **72.0** / 70.7 | 126.9 / 20.7 / 78.2 / 71.0 |
| **CG Queen** | wall / `GPU idle` / `allreduce` / `halo` | 227.2 / 9.5 / 170.7 / 53.7 | 227.6 / 12.6 / 165.2 / 83.5 | **225.3** / 10.2 / **164.7** / 83.2 |
| **BiCGStab Serena** | wall / `GPU idle` / `allreduce` / `halo` | 191.3 / 31.5 / 127.0 / 49.7 | **189.4** / 37.8 / **113.7** / 78.7 | 189.6 / 35.6 / 119.5 / 77.6 |
| **BiCGStab Bump** | wall / `GPU idle` / `allreduce` / `halo` | 249.9 / 25.5 / 160.4 / 100.5 | **247.0** / 29.7 / **138.8** / 154.6 | 251.8 / 31.9 / 160.0 / 152.3 |
| **BiCGStab Queen** | wall / `GPU idle` / `allreduce` / `halo` | 462.1 / 11.8 / 296.5 / 115.7 | 461.0 / 15.8 / **292.0** / 181.3 | **456.6** / 15.0 / 298.4 / 178.8 |

**32 GPUs (8 nodes, job `50844175`):**

| Benchmark | Metric | NCCL GIN | Aboleth `split` | Aboleth `onekernel` |
|---|---|---:|---:|---:|
| **CG Serena** | wall / `GPU idle` / `allreduce` | 102.4 / 26.3 / 60.0 | **89.0** / 29.7 / **43.1** (-28%) | 90.6 / 27.7 / 46.8 (-22%) |
| **CG Bump** | wall / `GPU idle` / `allreduce` | 122.9 / 25.4 / 78.1 | **109.2** / 28.5 / **61.1** (-22%) | 112.7 / 26.8 / 67.3 (-14%) |
| **CG Queen** | wall / `GPU idle` / `allreduce` | 136.9 / 14.2 / 90.0 | 139.1 / 20.7 / **87.1** (-3%) | 137.7 / 18.9 / 87.9 (-2%) |
| **BiCGStab Serena** | wall / `GPU idle` / `allreduce` | 176.7 / 31.3 / 121.2 | **160.8** / 38.0 / **94.6** (-22%) | 165.5 / 35.5 / 103.0 (-15%) |
| **BiCGStab Bump** | wall / `GPU idle` / `allreduce` | 224.3 / 31.7 / 160.1 | **205.2** / 38.4 / **130.2** (-19%) | 216.5 / 35.9 / 146.6 (-8%) |
| **BiCGStab Queen** | wall / `GPU idle` / `allreduce` | 278.9 / 22.3 / 189.3 | **270.2** / 22.5 / **154.5** (-18%) | 274.3 / 25.6 / 174.6 (-8%) |

- **Where Aboleth wins:** Reduction kernel time is **10–20% shorter** than
  NCCL GIN at 16 GPUs and **18–28% shorter** at 32 GPUs on Serena and Bump
  (and 18% shorter on 32-GPU Queen BiCGStab), and `halo_wait_kernel` drops
  from **6–17 µs** (NCCL GIN) to **1.4–2.5 µs** (Aboleth).
- **Why 16-GPU BiCGStab `split` tied NCCL GIN despite faster reductions:**
  At 16 GPUs, SpMV is 2× longer than at 32 GPUs and overlaps most of the
  allreduce, while `split`'s extra CUDA graph nodes add **~6–10 µs** to
  `cudaGraphLaunch` (29.2–33.3 µs vs 19.5 µs for NCCL GIN on Serena),
  offsetting the 13–22 µs reduction advantage until 32 GPUs.
- **P2P overhead exposed in 16-GPU timelines & H100 Lowered TTIR (`OPTIMIZATION_IDEAS.md` items 10–11):**
  `reduce_broadcast_kernel` spends **8.7–13.4 µs** per call over NVLink
  (3 `tt.atomic_rmw exch, release, sys` + 3 `bar.sync`s instead of plain
  `st.release.sys`), and `kernels: halo` is **55–60% longer** than NCCL
  GIN's (70.7 vs 44.1 µs on Bump CG; 154.6 vs 100.5 µs on Bump BiCGStab)
  because P2P `halo_send_kernel` packs into local HBM, barriers, and copies
  back out over NVLink (double copy + 2 SASS register spills).
- **SM contention is already gone:** In the rank-0 timelines,
  `reduce_leaders_kernel` starts within ~1–4 µs of `reduce_gather_kernel`
  *while* `spmv_dot_kernel` is running — it is no longer waiting for SpMV
  to finish. Capping the SpMV grid (`HANDOFF.md` item 6) is therefore
  unlikely to help.
- **Next bottleneck — the inter-graph replay gap:** On Serena and Bump,
  `GPU idle` is **27–30 µs** on CG (33% of 32-GPU Serena's traced wall)
  and **30–38 µs** on BiCGStab, dominated by the end-of-iteration check
  memcpy, host poll and `cudaGraphLaunch` (**19–20 µs** CG, **27–33 µs**
  BiCGStab for `split`, vs 15–16 / 19–22 µs for NCCL GIN because `split`
  has more graph nodes). Multi-iteration graph unrolling (checking
  convergence every *k* iterations) or a persistent kernel directly
  targets this 20–38 µs gap; a true mixed-transport single kernel (P2P +
  RDMA in one kernel) would trim both the intra-reduction stage gaps and
  the extra graph-launch node overhead.

## 23. Same-node comparison after P2P compiler optimizations #01–#03 (2026-12-31)

To compare aCG, Triton + NCCL GIN, and the full P2P compiler optimization
progression without InfiniBand rack/switch placement variance, every solver
variant was run back-to-back in a **single Slurm allocation** at 16 GPUs
(job `50908202`, 4 nodes: `as01r4b[10,12],as05r4b23,as06r2b26`) and 32 GPUs
(job `50908835`, 8 nodes: `as01r2b28,as01r4b31,as01r5b[05,08-10],as05r1b[04-05]`),
sharing the same SpMV tuning files across all Triton/Aboleth runs. Every
Triton and Aboleth run matched NCCL GIN bit-for-bit (`bits=SAME`).

The four Aboleth `split` columns step through the three P2P compiler passes
documented in `experiments/cg/optimizations/` (`01_p2p_release_store_and_wide_inline.md`,
`02_p2p_staging_elision.md`, `03_p2p_shared_fence.md`):
- **orig:** all three P2P passes disabled (`-p2p-release-store,-p2p-wide-inline,-p2p-elide-staging,-p2p-shared-fence`)
- **+Opt #01:** `p2p-release-store` + `p2p-wide-inline`
- **+Opt #01+#02:** adding `p2p-elide-staging`
- **latest (#01–#03):** default compiler pipeline (all three P2P passes enabled)

### Pipelined CG (10,000 iterations, CUDA graphs for Triton, µs/iter)

| Matrix | GPUs | aCG 2s | aCG 3s | NCCL GIN | Aboleth orig | +Opt #01 | +Opt #01+#02 | **Aboleth latest (#01–#03)** | Aboleth `onekernel` | latest vs orig | latest / aCG | latest / NCCL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Serena | 16 | 121.09 | 141.18 | 88.14 | 78.70 | 78.51 | 78.55 | **76.70** | 85.42 | **-2.54%** | **0.63×** | **0.87×** |
| Bump_2911 | 16 | 155.01 | 186.14 | 115.25 | 112.50 | 112.27 | 112.06 | 112.28 | **111.25** | -0.19% | **0.72×** | **0.97×** |
| Queen_4147 | 16 | 248.46 | 291.43 | 226.68 | 223.20 | 223.09 | 222.74 | **222.81** | 223.04 | -0.18% | **0.90×** | **0.98×** |
| Serena | 32 | 108.94 | 138.82 | 87.68 | 73.05 | 71.71 | 71.96 | **69.70** | 78.61 | **-4.58%** | **0.64×** | **0.79×** |
| Bump_2911 | 32 | 130.09 | 159.06 | 109.87 | 93.02 | 91.84 | 91.89 | **90.16** | 99.77 | **-3.07%** | **0.69×** | **0.82×** |
| Queen_4147 | 32 | 176.05 | 193.99 | 130.08 | 125.82 | 125.90 | 126.11 | 125.61 | **124.85** | -0.17% | **0.71×** | **0.97×** |

### Pipelined BiCGStab `-rr` (1,000 iterations, CUDA graphs for Triton, µs/iter)

| Matrix | GPUs | aCG eager 2s / 3s | aCG graph 2s / 3s | NCCL GIN | Aboleth orig | +Opt #01 | +Opt #01+#02 | **Aboleth latest (#01–#03)** | Aboleth `onekernel` | latest vs orig | latest / best aCG | latest / NCCL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Serena | 16 | 253.3 / 195.1 | 291.5 / 189.0 | 176.54 | 173.29 | 172.27 | 168.97 | **165.38** | 177.71 | **-4.57%** | **0.88×** | **0.94×** |
| Bump_2911 | 16 | 345.2 / 277.5 | 378.5 / 257.2 | 235.74 | 236.21 | 234.35 | 233.83 | **231.85** | 234.35 | **-1.85%** | **0.90×** | **0.98×** |
| Queen_4147 | 16 | 591.1 / 510.8 | 620.1 / 473.9 | 460.84 | 459.39 | 459.58 | 457.26 | 457.36 | **455.17** | -0.44% | **0.97×** | **0.99×** |
| Serena | 32 | 225.0 / 200.1 | 253.9 / 190.4 | 169.42 | 151.97 | 149.58 | 148.60 | **145.03** | 157.57 | **-4.56%** | **0.76×** | **0.86×** |
| Bump_2911 | 32 | 272.5 / 220.3 | 314.5 / 213.1 | 220.88 | 194.85 | 192.80 | 191.34 | **187.08** | 207.44 | **-3.98%** | **0.88×** | **0.85×** |
| Queen_4147 | 32 | 394.6 / 302.6 | 434.3 / 285.9 | 275.98 | 267.79 | 267.64 | 265.60 | 265.26 | **263.93** | -0.94% | **0.93×** | **0.96×** |

Key takeaways:
- **Consistent cumulative gain on the exact same nodes:** Enabling P2P
  optimizations #01–#03 improves `split` by **-2.5% to -4.6%** on Serena
  (both 16 and 32 GPUs, CG and BiCGStab) and **-3.1% to -4.0%** on 32-GPU
  Bump, turning 16-GPU BiCGStab from a tie with NCCL GIN (`orig`: 236.21 vs
  235.74 µs on Bump, 173.29 vs 176.54 µs on Serena) into a clear win across
  all 12 points.
- **Widened lead over baselines at 32 H100s:** Latest Aboleth `split` beats
  NCCL GIN by **20.5%** on Serena CG (`0.79×`), **17.9%** on Bump CG
  (`0.82×`), **14.4%** on Serena BiCGStab (`0.86×`), and **15.3%** on Bump
  BiCGStab (`0.85×`), and beats the fastest aCG variant by **29–36%** on CG
  and **7–24%** on BiCGStab.
- **Intra-node P2P is now effectively solved; RDMA is the remaining
  communication target:** With broadcast down to 3.7–4.4 µs and P2P halo at
  parity with NCCL GIN (see `experiments/cg/optimizations/02_*.md` and
  `03_*.md`), the multi-node communication latency is now dominated by the
  inter-node RDMA kernels (`allreduce2_leaders_kernel`, `reduce_leaders_kernel`,
  and RDMA `halo_send_kernel`).

## Where the data is, and how to reproduce

All outputs live under `~/matrices/` (not in the repo).
`~/matrices/Bump_2911/Bump_2911.mtx` is a symbolic link to
`/DATA/sekmekcibasi23/sc26-ae-suitesparse-mtx/mtx/Bump_2911.mtx`, which is
byte-for-byte the file in SuiteSparse's `Bump_2911.tar.gz` (checked with
`cmp`). The SuiteSparse download host is blocked from this machine.

| Result | Files |
|---|---|
| Single-GPU, converged | `~/matrices/compare-serena-3way.json`, `compare-bump-3way-1e-2.json`, `compare-queen-3way-1e-2.json` |
| Single-GPU, 10,000 iterations | `~/matrices/fixed-10000-Serena.json`, `fixed-10000-Bump_2911.json`, `fixed-10000-Queen_4147.json` (`fixed-10000-serena.json`, lowercase, is an older run with a different b; ignore it) |
| Partitions | `~/matrices/<m>/parts/<m>-parts{2,4}.mtx`, pieces and `meta.json` in `<m>-parts{2,4}/` |
| aCG, several GPUs | `~/matrices/<m>/acg-mgpu/np{2,4}-nccl[-tol*].log`, x in `x-np*.mtx` |
| Triton, several GPUs | `~/matrices/<m>/triton-mgpu/np{2,4}-{fixed,tol*}/` (`result.json`, `history.npy`, `x.npy`) and `.log`; Bump's SpMV-configuration reruns in `np4-fixed-cfg-*/` |
| Profiles (section 6) | `~/matrices/Bump_2911/profile/` (Nsight Systems traces of both solvers, aCG's log) |
| CUDA-graph variant (section 8) | 4 A100s: `~/matrices/<m>/triton-mgpu/np{2,4}-fixed-graph/` and `.log`; MareNostrum 5: `~/matrices/mn5-scaling/<m>/np{1,4,16,32}/triton-graph/` and `triton-graph.log` |
| NCCL GIN variant (sections 9 and 10) | 4 A100s: `~/matrices/<m>/triton-mgpu/np{2,4}-fixed-gin/` and `.log`; MareNostrum 5: `/gpfs/scratch/etur02/koc037305/cg-scaling/results/<m>/np{1,4,16,32}/triton-{gin,gin-v2,graph-v2}/`, 32-GPU profiles in `Bump_2911/np32/profile-gin/` and `profile-gin-v2/`, cross-node checks in `gin-check-*/`, job logs in `logs/` (`49833836`, `49833847`, `49833955`, `49834333`, `49834461`) |
| Pipelined CG (section 11) | 4 A100s: aCG `~/matrices/<m>/acg-pipelined/`, Triton `~/matrices/<m>/triton-mgpu/np{1,2,4}-fixed-pipelined[-cfg-*]/` and `.log`; MareNostrum 5: `/gpfs/scratch/etur02/koc037305/cg-scaling/results/<m>/np{1,4,16,32}/acg-pipelined{.log,-x.mtx}`, `triton-pipelined/`, `triton-pipelined-v2/`, and (section 12) `acg-pipelined-g{.log,-x.mtx}` and `triton-pipelined-graph/`, cross-node checks in `pipelined-check-{49880151,49880230}/` and `49886383`, job logs in `logs/` (`49880151`, `49880230`, `49880376`, `49880529`, `49880613`, `49880685`, `49886383`, `49886531`, `49886576`; section 12: `49890453`, `49890568`, `49890606`, `49890733`, `49890830`, `49890905`); section 12 locally: `~/matrices/<m>/triton-mgpu/np{1,2,4}-fixed-pipelined-graph/`; 2-/3-stream comparison (2026-12-09): `results/<m>/np{1,4,16,32}/{acg-2s,acgpcg-2s,acgpcg-3s}.log`, `acg-2s-x.mtx`, `triton-pipelined-graph-c/`, jobs `49914248`, `49914726`, `49915362`, `49916494`; profiles in `results/<m>/np{4,16,32}/profile-pipelined/` and copied to `~/matrices/<m>/profile-pipelined/np{4,16,32}/` (np32 without the SQLite exports) |
| aCG's CUDA-graph BiCGStab (section 15) | MareNostrum 5 home `/home/koc/koc037305`: binary and source in `acg-graph-new/`, outputs in `cg-results/<m>/np{1,4,16,32}/bicgstab/` (`acgbicg-rr[-graph]-{2s,3s}.log`; `check-*.log` at 16 GPUs for Serena), job logs in `cg-logs/` (`50224208`, `50224453`, `50224656`, `50224876`, `50225118`; profiles `50408775`, `50409680`, `50410076`, with `summary.txt` in `cg-results/<m>/np{4,16,32}/bicgstab/profile/`, traces deleted on MN5, summaries and rank-0 traces copied to `~/matrices/<m>/bicgstab/acg-graph-new/np{4,16,32}/profile/`). The Triton numbers and the profiles are the 2026-12-10 jobs' in scratch `results/<m>/np{1,4,16,32}/bicgstab/` (`49953210`, `49953540`, `49953925`, `49954261`; profiles `49954660`, `49955398`, `49960205`; traces deleted on MN5, `summary.txt` kept; logs, summaries and rank-0 traces copied to `~/matrices/<m>/bicgstab/np{1,4,16,32}/`); the new aCG logs also copied to `~/matrices/<m>/bicgstab/acg-graph-new/np{1,4,16,32}/` |
| Same-node post-P2P-opt comparison (section 23) | MareNostrum 5 project folder: `cg-results/same-node-compare/np{16-job50908202,32-job50908835}/` (jobs `50908202` on 4 nodes, `50908835` on 8 nodes; logs `cg-logs/same-node-np16-50908202.out`, `cg-logs/same-node-np32-50908835.out`; build in `aboleth-p2p-opt/`) |
| Same-node aCG vs Aboleth, `vector-wqe-stores` & 16/32-GPU profiles + H100 IR dumps (sections 21–22) | MareNostrum 5 project folder: `cg-results/quick-exp/np{16,32}/` (`cg/`, `bicgstab/`, 16- and 32-GPU `profile/summary.txt` + rank-0 `.nsys-rep`, `np16/h100-dumps/`, and `np32/heart12/`; jobs `50846347` and `50883379` on 16 GPUs, `50844175` on 32 GPUs, logs `cg-logs/quick-np{16,32}-{50846347,50844175}.out` and `cg-logs/prof-np16-50883379.out`) |
| Aboleth reduction fixes & one-kernel (section 20) | MareNostrum 5 project folder: `cg-results/audit-before-after/np{16,32}/` (code copy `cg-fixed/` vs `cg-reuse/`; jobs `50803380` on 16 GPUs, `50803867` on 32 GPUs, logs `cg-logs/audit-np{16,32}-{50803380,50803867}.out`) |
| Aboleth declared reuse (section 19) | MareNostrum 5 project folder: `cg-results/<m>/np{16,32}/bicgstab-reuse/` and `aboleth-reuse/` (code copy `cg-reuse/`; jobs `50753140`, `50753599`, `50753866`, `50754241`, logs in `cg-logs/`); logs copied to `~/matrices/<m>/aboleth/{bicgstab,aboleth}-reuse/np{16,32}/` and `~/matrices/aboleth-logs/` |
| Aboleth side streams (section 18) | MareNostrum 5 project folder: `cg-results/<m>/np{16,32}/bicgstab-streams2/` and `aboleth-streams2/` (corrected fix; `profile/` with `summary.txt` at 32 GPUs), `*-streams/` (first fix, superseded), `bicgstab/profile/summary-aboleth.txt` (NCCL GIN against Aboleth, jobs `50735361`, `50736618`); job logs in `cg-logs/`; logs, summaries and rank-0 traces copied to `~/matrices/<m>/aboleth/{bicgstab,aboleth}-streams{,2}/np{16,32}/` and `~/matrices/<m>/aboleth/bicgstab/np{16,32}/profile/` |
| Aboleth Tier 2 (section 17) | MareNostrum 5 project folder `/gpfs/projects/etur02/sekmekcibasi/`: Aboleth build in `aboleth/` (logs in `aboleth/logs/`), CG outputs in `cg-results/<m>/np{1,4,16,32}/aboleth/`, BiCGStab outputs in `cg-results/<m>/np{1,4,16,32}/bicgstab/` (`triton-bicgstab[-aboleth]-rr[-graph]/` and `.log`, `spmv-configs-rr.json`), job logs in `cg-logs/` (check `50585633`; CG `50587698`, `50585716`, `50586015`, `50587037`; BiCGStab `50643401`, `50642280`, `50642659`, `50642929`); logs and results (no x) copied to `~/matrices/<m>/aboleth/{cg,bicgstab}/np{1,4,16,32}/`, job logs to `~/matrices/aboleth-logs/` |
| heart12 (section 16) | MareNostrum 5 project folder `/gpfs/projects/etur02/sekmekcibasi/`: pieces in `matrices/heart12/heart12-parts{32,64,128,256}/` (logs beside them), original 32-GPU outputs in `cg-results/heart12/np32/bicgstab/` (job `50645238`), post-fix 32-GPU re-timing in `cg-results/quick-exp/np32/heart12/` (job `50844175`, log `cg-logs/quick-np32-50844175.out`), partition job `50643931`; pending 64/128/256-GPU jobs `50844118`, `50844119`, `50842107`; original logs, results and `meta.json` copied to `~/matrices/heart12/` |
| Pipelined BiCGStab with replacement (section 14) | MareNostrum 5: `results/<m>/np{1,4,16,32}/bicgstab/` (`acgbicg-rr-{2s,3s}.log`, `triton-bicgstab-rr[-graph]/` and `.log`; at 4 and 32 GPUs the runs to 1e-9, `*-rr-2s-tol.log`, `triton-bicgstab-rr-graph[-nocap]-tol/`, which at 32 GPUs hold the 60,000-iteration runs, the 10,000-iteration ones only in job log `49922379`; at 32 GPUs the plain files are now job `49923565`'s), cross-node check `pipelined-check-49921623/`, job logs in `logs/` (`49921623`, `49921661`, `49921968`, `49922288`, `49922379`, `49923340`, `49923565`); copied without x to `~/matrices/<m>/bicgstab/np{1,4,16,32}/`, section 13's 32-GPU plain runs moved to `np32-job49920928/` |
| Pipelined BiCGStab (section 13) | MareNostrum 5: `/gpfs/scratch/etur02/koc037305/cg-scaling/results/<m>/np{1,4,16,32}/bicgstab/` (`acgbicg-{2s,3s}.log`, `triton-bicgstab[-graph]/` and `.log`; at 4 GPUs also the runs to 1e-9, `*-tol*`), cross-node checks in `pipelined-check-{49919800,49919883}/`, job logs in `logs/`; copied without x to `~/matrices/<m>/bicgstab/np{1,4,16,32}/` |
| MareNostrum 5 scaling (section 7) | `~/matrices/mn5-scaling/<m>/np{1,4,16,32}/` (aCG log and x, Triton `triton/result.json` and log, `profile/` with one Nsight Systems report per rank and solver), `scaling.json`, job logs in `logs/`; SQLite exports only on MareNostrum 5, `/gpfs/scratch/etur02/koc037305/cg-scaling/results/` |

Commands are in `HANDOFF.md` (aCG under `mpirun`; Triton with
`torchrun --standalone --nproc-per-node N cg_dist.py <parts dir> --b <b.mtx> …`;
single-GPU comparisons with `compare_acg.py`; partitions with
`mtxpartition --parts=N -v <m>.mtx > <m>-partsN.mtx`, then `partition.py`).
The tests run with
`cd experiments/cg && ../../.venv/bin/python -m unittest -v test_partition test_cg_dist test_cg_graph test_cg_gin test_cg_pipelined test_cg_pipelined_graph test_bicgstab_pipelined`
(`test_cg_gin` and the `test_cg_pipelined*` and `test_bicgstab_pipelined` tests need `gin/build.sh` to have been run).
The Aboleth versions' tests (section 17) are `test_cg_pipelined_aboleth`
and `test_bicgstab_pipelined_aboleth`; add `ABOLETH_CG_TRANSPORT=rdma
ABOLETH_RDMA_SUBMIT=staged` to run them with every peer over RDMA.
