# Results: Triton CG against aCG, on 1, 2 and 4 GPUs

Every measurement made so far in `experiments/cg/`, with what each one shows.
aCG's CUDA CG (`acg-cuda --solver acg`) is the baseline throughout. For the
plan, the code layout and how to continue, read `HANDOFF.md`. Last updated
2026-11-30.

## Summary

- **The Triton CG gives the same answers as aCG, on 1, 2 and 4 GPUs.** On one
  GPU the multi-GPU solver reproduces the single-GPU `triton-acg` solver bit
  for bit. On 2 and 4 GPUs it agrees with aCG to within rounding, which is
  the most that can be expected (see "What correct means on several GPUs").
- **On one GPU, the Triton solver is as fast as aCG**: 1–1.3% slower
  (833 vs 822 µs per iteration on Serena, 3893 vs 3839 on Queen).
- **On several GPUs, it does not speed up yet.** On 4 GPUs aCG is 2.5× faster
  on Serena and 1.3× faster on Queen. The cause is measured: Python and
  `torch.distributed` spend about 570 µs of CPU time per iteration, and the
  CPU waits for the GPU once per iteration, so that time adds directly to
  every iteration. The GPU work itself is not the problem.

## Setup

**Machine.** One node with 4 × NVIDIA A100-SXM4-40GB, every pair of GPUs
connected by NVLink. PyTorch 2.13 (CUDA 12.6), NCCL 2.29.3. Other users'
processes were resident on the GPUs but idle (0% utilization) during the
timed runs.

**Matrices** (symmetric positive definite, from the SuiteSparse collection):

| Matrix | Rows | Nonzeros | Nonzeros per row |
|---|---|---|---|
| Serena | 1,391,349 | 64,531,701 | 46 |
| Queen_4147 | 4,147,110 | 329,499,284 | 79 |

Queen is about 5× more work per iteration than Serena. It is also much harder
to solve: in the same number of iterations its residual falls far less (see
below).

**The problem solved.** b = A·1, written once to a file with 17 significant
digits and read by every solver, so all solvers solve the same system and the
exact solution is x = 1. Start from x0 = 0. Stop when ‖r‖ < tol·‖r0‖, tested on
the CPU every iteration (aCG's rule), or run a fixed number of iterations.

**The solvers.**

| Name | What it is |
|---|---|
| aCG | The baseline, `acg-cuda --solver acg`. One MPI process per GPU, NCCL for communication, cuSPARSE and cuBLAS for the math. |
| `triton-acg` | Single-GPU Triton CG that issues aCG's kernels in aCG's order, one for one. |
| `triton` | Single-GPU Triton CG with the iteration fused into 5 kernels, scalars kept on the GPU, convergence tested every 50 iterations. |
| `triton-acg-dist` | Multi-GPU version of `triton-acg` (`cg_dist.py`): one process per GPU under `torchrun`, NCCL through `torch.distributed`, and aCG's multi-GPU structure (halo exchange overlapped with the local SpMV, two allreduces per iteration). |

**The partition.** Both solvers split the matrix rows with the same METIS
partition file, made by aCG's `mtxpartition`, so each GPU owns the same rows
in both.

**What the columns mean.**

- *Residual*: ‖r‖/‖b‖, the recurrence residual the solver stopped on.
- *True residual*: ‖b − A·x‖/‖b‖, recomputed afterwards from the returned x.
- *Error*: ‖x − 1‖/‖1‖, the distance from the exact solution.
- *x diff*: ‖x_Triton − x_aCG‖/‖x_aCG‖, how far two solvers' answers are apart.
- *µs/iter*: solve time divided by iterations, excluding setup. On several
  GPUs it is the slowest process's time.

A note on the error: Serena's error stays at 0.0814 and Queen's near 0.81
even after the residual has converged. Both matrices are badly conditioned,
so a small residual does not mean x is close to 1. All solvers show the same
values, so this is a property of the problems, not of any solver.

## 1. Single GPU: the Triton solvers against aCG

### Run to convergence (Serena tol 1e-9, Queen tol 1e-2)

| Matrix | Solver | Iterations | µs/iter | vs aCG | True residual | Error | x diff vs aCG |
|---|---|---|---|---|---|---|---|
| Serena | aCG | 29,245 | 822.4 | — | 9.823e-10 | 0.08143930 | — |
| Serena | `triton-acg` | 29,229 | 833.0 | +1.3% | 9.871e-10 | 0.08143930 | 1.5e-8 |
| Serena | `triton` | 29,259 | 926.1 | +12.6% | 9.859e-10 | 0.08143930 | 2.1e-9 |
| Queen | aCG | 34,971 | 3838.9 | — | 9.759e-3 | 0.8132 | — |
| Queen | `triton-acg` | 34,783 | 3893.4 | +1.4% | 9.546e-3 | 0.8142 | 4.5e-3 |
| Queen | `triton` | 34,848 | 4261.5 | +11.0% | 9.683e-3 | 0.8137 | 2.2e-3 |

**What this shows.** Both Triton solvers converge in the same number of
iterations as aCG, to within 0.1% on Serena and 0.5% on Queen. The true
residual equals the recurrence residual, so the solvers' internal residual
can be trusted. On Serena the error is identical to 8 digits.

`triton-acg`, which mirrors aCG kernel for kernel, is within 1.4% of aCG's
speed. The cuSPARSE SpMV and cuBLAS dot products are replaced with Triton
kernels at almost no cost. The fused `triton` solver launches fewer kernels
but is 11–13% slower. Fusing does not pay off on matrices this large: each
iteration takes 0.8–4 ms of GPU work, so a few launches saved are a small
fraction of it.

The iteration counts are not identical because each solver adds the same
numbers in a different order. In floating point that changes the last bits,
and over thousands of CG iterations those bits change when the stopping test
first passes.

### Exactly 10,000 iterations

| Matrix | Solver | µs/iter | True residual | Error | x diff vs aCG |
|---|---|---|---|---|---|
| Serena | aCG | 823.7 | 9.709e-7 | 0.08144406 | — |
| Serena | `triton-acg` | 832.4 | 9.550e-7 | 0.08144402 | 7.1e-6 |
| Queen | aCG | 3842.1 | 5.819e-2 | 0.94076 | — |
| Queen | `triton-acg` | 3892.3 | 6.393e-2 | 0.94079 | 5.7e-4 |

**What this shows.** This is a better accuracy test than the converged runs,
because every solver does the same amount of work and the comparison does not
depend on when a tolerance happened to be crossed. The errors agree to 5–6
digits on Serena and 4 digits on Queen.

The residuals differ by up to 10% on Queen. That is not an error. CG's
residual is not monotone: from one iteration to the next it moves up and down
by up to a factor of 2 on Queen (and about 2 on Serena near iteration 10,000),
so two correct solvers that round slightly differently are at different points
of that oscillation. These single-GPU numbers set the scale of differences
the multi-GPU runs can show and still be correct.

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
| Queen | 2 | 0 | 2,040,945 | 32,610 | 32,628 | 1 | 261 KB |
| Queen | 2 | 1 | 2,040,927 | 32,628 | 32,610 | 0 | 261 KB |
| Queen | 4 | 0 | 996,351 | 40,426 | 41,096 | 1, 3 | 327 KB |
| Queen | 4 | 1 | 992,124 | 44,654 | 45,469 | 0, 2, 3 | 365 KB |
| Queen | 4 | 2 | 995,913 | 40,864 | 41,429 | 1, 3 | 330 KB |
| Queen | 4 | 3 | 994,755 | 42,023 | 42,784 | 0, 1, 2 | 344 KB |

**What this shows.** METIS splits both matrices evenly (owned rows per GPU
within 1%) with small borders: 2.5–5.5% of a GPU's rows on Serena and 1.6–4.3%
on Queen. The data exchanged per iteration is 124–365 KB per GPU. Over NVLink,
at hundreds of GB/s, moving that takes a few microseconds, so on this machine
the halo's cost is its latency and per-call overhead, not its bandwidth.

**Checked against aCG.** `partition.py` numbers rows and builds the halo
exactly as aCG does. For all 12 rank layouts above, the number of values each
GPU sends and receives, and the number of messages, equal the
`rank N sends/receives … B/it` lines in aCG's own logs. A simulated
distributed SpMV on the CPU equals the undistributed one to 5e-16 (Serena) and
1e-17 (Queen).

## 3. aCG on several GPUs (the baseline)

### Exactly 10,000 iterations

| Matrix | GPUs | µs/iter | Speedup | Residual | Error | x diff vs aCG on 1 GPU |
|---|---|---|---|---|---|---|
| Serena | 1 | 823.7 | 1.00 | 9.709e-7 | 0.08144 | — |
| Serena | 2 | 478.0 | 1.72 | 1.025e-6 | 0.08144 | 9.9e-6 |
| Serena | 4 | 294.3 | 2.80 | 1.025e-6 | 0.08144 | 1.0e-5 |
| Queen | 1 | 3842 | 1.00 | 5.819e-2 | 0.9408 | — |
| Queen | 2 | 2020 | 1.90 | 6.219e-2 | 0.9408 | 8.1e-4 |
| Queen | 4 | 1055 | 3.64 | 6.498e-2 | 0.9408 | 4.7e-4 |

### Run to convergence

| Matrix | GPUs | Iterations | µs/iter | Speedup | Residual | Error | x diff vs aCG on 1 GPU |
|---|---|---|---|---|---|---|---|
| Serena | 1 | 29,245 | 822.4 | 1.00 | 9.823e-10 | 0.08144 | — |
| Serena | 2 | 29,265 | 478.6 | 1.72 | 9.998e-10 | 0.08144 | 6.3e-9 |
| Serena | 4 | 29,257 | 293.5 | 2.80 | 9.865e-10 | 0.08144 | 4.7e-9 |
| Queen | 1 | 34,971 | 3839 | 1.00 | 9.759e-3 | 0.8132 | — |
| Queen | 2 | 34,731 | 2015 | 1.92 | 9.516e-3 | 0.8144 | 5.6e-3 |
| Queen | 4 | 34,860 | 1056 | 3.65 | 9.509e-3 | 0.8138 | 2.5e-3 |

**What this shows.**

- **Scaling.** aCG reaches 3.65× on 4 GPUs for Queen but only 2.80× for
  Serena. Each iteration has fixed costs that do not shrink with more GPUs:
  the halo exchange's latency, two allreduces of one number each, and the
  CPU-side convergence test. On Serena, each GPU's share of the work is small
  enough (about 200 µs on 4 GPUs) that these fixed costs are a large fraction
  of an iteration. Queen has 5× more work per GPU, which hides them.
- **aCG does not agree with itself bit for bit** across GPU counts. Its 4-GPU
  x differs from its 1-GPU x by 1e-5 (Serena) and 5e-4 (Queen) after 10,000
  iterations, and its converged iteration count changes by up to 0.7%. This
  is the rounding effect described above: splitting the matrix changes the
  order of additions in the dot products and the SpMV. It sets the scale of
  "agreement" for our multi-GPU solver.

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
2. With a fixed iteration count, the error matches aCG's to about 4 digits,
   and the x difference from aCG is no larger than aCG's own 1-GPU vs N-GPU
   difference.
3. When run to convergence, both meet the tolerance, and the iteration count
   agrees within the spread seen in sections 1 and 3, as long as the residual
   crosses the tolerance cleanly (see the Queen caveat below).

### One GPU: identical to the single-GPU solver

Serena, 10,000 iterations, the same SpMV configuration and the same b:

| Solver | µs/iter | Final r·r | Residual history | x |
|---|---|---|---|---|
| `triton-acg` | 831.7 | 41068536500259912 | — | — |
| `triton-acg-dist`, 1 GPU | 851.9 | 41068536500259912 | bitwise equal | bitwise equal |

**What this shows.** All 10,001 residuals and all 1.39 million entries of x
are identical, so the multi-GPU code adds nothing that changes the arithmetic
when there is nothing to exchange. The extra 20 µs per iteration is the cost
of the two NCCL allreduce calls, which are still made on one GPU.

### Two and four GPUs, 10,000 iterations

True residual and error recomputed with one global cuSPARSE SpMV on the
gathered x, for our x and for aCG's x on the same number of GPUs. This check
does not use any of our partitioning or halo code.

| Matrix | GPUs | True residual (aCG) | Error (aCG) | x diff vs aCG | aCG's own 1-vs-N x diff |
|---|---|---|---|---|---|
| Serena | 2 | 1.081e-6 (1.025e-6) | 0.081444 (0.081444) | 3.8e-6 | 9.9e-6 |
| Serena | 4 | 1.013e-6 (1.025e-6) | 0.081444 (0.081444) | 2.1e-6 | 1.0e-5 |
| Queen | 2 | 6.506e-2 (6.220e-2) | 0.940777 (0.940801) | 4.3e-4 | 8.1e-4 |
| Queen | 4 | 6.365e-2 (6.498e-2) | 0.940818 (0.940782) | 6.5e-4 | 4.7e-4 |

**What this shows.** The errors agree with aCG's to 6 digits on Serena and 4
on Queen. Our x is closer to aCG's on the same GPU count than aCG's 1-GPU and
N-GPU answers are to each other (Serena), or the same size (Queen, 4–7e-4
against 5–8e-4). The residuals are within the normal up-and-down oscillation
described in section 1. The true residual equals the residual the solver
reported to 4 digits, so the distributed SpMV is right. The halo moves exactly
as many bytes per GPU as aCG's logs report.

### Two and four GPUs, run to convergence

| Matrix | GPUs | Iterations (aCG) | Difference | True residual | Error (aCG) | x diff vs aCG |
|---|---|---|---|---|---|---|
| Serena, 1e-9 | 2 | 29,229 (29,265) | −0.12% | 9.766e-10 | 0.081439 (0.081439) | 8.2e-9 |
| Serena, 1e-9 | 4 | 29,315 (29,257) | +0.20% | 9.657e-10 | 0.081439 (0.081439) | 5.5e-10 |
| Queen, 1e-2 | 2 | 34,457 (34,731) | −0.79% | 9.788e-3 | 0.8156 (0.8144) | 5.4e-3 |
| Queen, 1e-2 | 4 | 33,817 (34,860) | −3.0% | 9.711e-3 | 0.8186 (0.8138) | 2.3e-2 |

**What this shows.** On Serena the iteration counts agree within 0.2%, the
error is identical to 6 digits, and x agrees with aCG's to 1e-8 or better.

On Queen the 4-GPU run stopped about 1,000 iterations (3%) before aCG did, so
its x is slightly less converged: error 0.8186 against aCG's 0.8138, and x
differs by 2.3e-2. This is not an arithmetic error; it is when the stopping
test happened to pass:

| Queen, 4 GPUs | Residual / tolerance, lowest | median | highest |
|---|---|---|---|
| Last 4,000 iterations before stopping | 1.05 | 1.65 | 2.67 |
| Last 1,000 iterations | 1.05 | 1.54 | 2.21 |
| Last 200 iterations | 1.05 | 1.53 | 2.15 |

For thousands of iterations the residual swings between just above the
tolerance and more than twice it, while its typical value falls only slowly
(about 1.65× to 1.5× the tolerance over 4,000 iterations). The solver stops
at the first downward swing that crosses the line, which can come anywhere in
a window thousands of iterations wide. Any rounding difference, including the
one between aCG on 1 and 2 GPUs (0.7%), shifts that moment. For Queen at this
tolerance the fixed-iteration comparison above is the meaningful one, and
there the solvers agree.

### Automated tests (`test_cg_dist.py`, all pass)

- 1 GPU, on two Poisson grids, one run to a tolerance and one for a fixed
  count: residual history and x bitwise equal to `triton-acg`.
- 2 and 4 GPUs on a 3D Poisson grid split into contiguous slabs: the
  iteration count is within 1 of the single-GPU solver's, the residual history
  agrees to 1e-6 relative, and x to 1e-9.
- 4 GPUs with rows assigned to GPUs at random, so most rows are border rows
  and every GPU exchanges data with every other: the same checks pass. This
  exercises the halo far harder than METIS partitions do.

## 5. Triton on several GPUs: speed

| Matrix | GPUs | aCG µs/iter | Triton µs/iter | Triton / aCG | aCG speedup | Triton speedup |
|---|---|---|---|---|---|---|
| Serena | 1 | 823.7 | 832.4 | 1.01 | 1.00 | 1.00 |
| Serena | 2 | 478.0 | 730.2 | 1.53 | 1.72 | 1.14 |
| Serena | 4 | 294.3 | 745.9 | 2.53 | 2.80 | 1.12 |
| Queen | 1 | 3842 | 3892 | 1.01 | 1.00 | 1.00 |
| Queen | 2 | 2020 | 2151 | 1.06 | 1.90 | 1.81 |
| Queen | 4 | 1055 | 1365 | 1.29 | 3.64 | 2.85 |

(Fixed 10,000 iterations. The 1-GPU Triton row is `triton-acg`. The converged
runs give the same per-iteration times within 2%.)

**What this shows.** The Triton solver stops getting faster beyond 2 GPUs on
Serena, and loses about 300 µs per iteration to aCG on Queen at 4 GPUs.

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
near 730–750 µs on 2 and 4 GPUs. Queen has 5× the GPU work per iteration, so
the same overhead costs a smaller fraction and Queen still reaches 2.85×.
aCG issues the same sequence from C, where each call costs a few microseconds.

This is a property of driving the GPU from Python, not of the GPU work
(which is aCG's, kernel for kernel) or of NCCL's data transfer (a few µs at
these sizes). The proposed fix, not yet approved, is to record one
iteration's GPU work, including the halo exchange and both allreduces, as a
CUDA graph and replay it each iteration. That keeps the same operations on
the GPU and cuts the CPU cost per iteration to one replay and the convergence
test.

## Where the data is, and how to reproduce

All outputs live under `~/matrices/` (not in the repo).

| Result | Files |
|---|---|
| Single-GPU, converged | `~/matrices/compare-serena-3way.json`, `compare-queen-3way-1e-2.json` |
| Single-GPU, 10,000 iterations | `~/matrices/fixed-10000-Serena.json`, `fixed-10000-Queen_4147.json` (`fixed-10000-serena.json`, lowercase, is an older run with a different b; ignore it) |
| Partitions | `~/matrices/<m>/parts/<m>-parts{2,4}.mtx`, pieces and `meta.json` in `<m>-parts{2,4}/` |
| aCG, several GPUs | `~/matrices/<m>/acg-mgpu/np{2,4}-nccl[-tol*].log`, x in `x-np*.mtx` |
| Triton, several GPUs | `~/matrices/<m>/triton-mgpu/np{2,4}-{fixed,tol*}/` (`result.json`, `history.npy`, `x.npy`) and `.log` |

Commands are in `HANDOFF.md` (aCG under `mpirun`; Triton with
`torchrun --standalone --nproc-per-node N cg_dist.py <parts dir> --b <b.mtx> …`).
The tests run with
`cd experiments/cg && ../../.venv/bin/python -m unittest -v test_partition test_cg_dist`.
