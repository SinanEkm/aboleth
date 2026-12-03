# Notes: questions and answers

Short answers to questions that came up along the way, with the evidence
behind them. Measurements are in `RESULTS.md`; the plan is in `HANDOFF.md`.

## Why does issuing the same NCCL operations cost so much more in Triton than in aCG? (2026-12-03)

Both solvers start every communication from the CPU through NCCL, and the
NCCL call itself costs the same (one kernel launch, 5–9 µs). The difference
is what surrounds it. Per step of a Bump iteration on 4 A100s (medians,
host times under CUDA tracing):

| Step | Triton host time | of which in CUDA calls | CUDA calls | aCG host time / calls |
|---|---|---|---|---|
| halo send/recv (3 neighbours) | 277 µs | 49 µs | 42 | 28 µs / ~8 |
| one allreduce | 95 µs | 25 µs | 14 | 21 µs / ~6 |
| one Triton kernel launch | 37–45 µs | 7–9 µs | 1 | 6–7 µs / 1 |

- **CPU code around each call.** Only 20–25% of Triton's host time is in
  CUDA calls; the rest is Python, Triton's Python launcher (argument binding
  and cache lookup on every launch), torch's dispatcher and
  `ProcessGroupNCCL`'s bookkeeping. aCG makes the same calls from C.
- **Extra CUDA calls in torch.distributed.** `ProcessGroupNCCL` runs NCCL on
  its own stream, so each operation records an event and makes that stream
  wait, creates a work object with completion events for its watchdog, and
  checks for graph capture (21 checks per halo); `work.wait()` adds more.
  aCG calls `ncclGroupStart`, the sends and receives, and `ncclGroupEnd` on
  its own stream, nothing else.
- **Per neighbour.** This repeats for each send and receive, about 10 µs per
  operation on MareNostrum 5, so the halo grows from 100 to 231 µs between 4
  and 32 GPUs (3 → 10.9 neighbours), while aCG's stays at 11–19 µs.

None of it overlaps with GPU work, because the CPU waits for r·r once per
iteration, and at every allreduce all ranks wait for the slowest CPU.

## How can the Triton side issue communication more cheaply? (2026-12-03)

Roughly from the largest gain to the smallest:

1. **CUDA graphs**: capture one iteration (Triton kernels and NCCL calls)
   and replay it with one CPU call; removes Python, the launcher, torch's
   bookkeeping and the per-neighbour cost. The per-iteration convergence
   test stays. Tried as `cg_graph.py`: bit for bit the same results, CPU
   time per iteration 750 → 20 µs, and within 20% of aCG up to 32 GPUs
   (`RESULTS.md` section 8).
2. **NCCL directly** (`ncclGroupStart`/`ncclSend`/`ncclRecv`/`ncclGroupEnd`
   on our own stream, through ctypes or a binding) instead of
   `torch.distributed`.
3. **Cheaper launches**: the compiled kernel's low-level launcher with
   prepared arguments; fusing kernels where the arithmetic is unchanged.
4. **The halo as one collective** (`all_to_all_single` with zero sizes for
   non-neighbours) instead of one operation per send and receive.
5. **One allreduce per iteration** (pipelined or Chronopoulos–Gear CG),
   compared against aCG's `--solver acg-pipelined`.
6. **GPU-initiated communication**, which takes the CPU out entirely.

## Can we have GPU-initiated communication with NCCL GIN here? (2026-12-03)

NCCL 2.28+ has a device API, and the NCCL both solvers use (2.29.3, from
the venv) includes it: **LSA** (loads and stores to peers over NVLink,
through windows registered with `ncclCommWindowRegister`), **multimem**
(NVLink SHARP) and **GIN** (GPU-initiated networking between nodes), with
two GIN backends: **GDAKI** (the GPU writes work requests and rings the
NIC's doorbell; needs the doorbell page mapped into the GPU) and **proxy**
(the GPU queues requests that an NCCL host thread posts).

- **This machine**: one node, 4 A100s all connected by NVLink, its one mlx5
  NIC's link down. GIN does not apply; LSA is the GPU-initiated path.
  Multimem needs NVLink SHARP hardware, which the A100 lacks.
- **MareNostrum 5**: LSA within a node and GIN between nodes. Before the
  test I expected GDAKI to be unavailable, since MN5 maps no NIC doorbell
  (UAR) page for unprivileged users (why Aboleth uses staged submission
  there). That was wrong: NCCL picks GDAKI there (below).
- **From Triton**: NCCL's device API is C++ header templates that expect a
  cooperating thread group. Using it from Triton needs C wrappers compiled
  to LLVM bitcode (as Aboleth's Tier 1 library is) and care with Triton
  running an extern call on every lane. torch 2.13 has an NCCL symmetric
  memory backend that could handle registration.

### Checked: `nccl_device/devapi_test.cu`

One MPI process per GPU. It prints what `ncclCommQueryProperties` reports,
then on a symmetric window (`ncclMemAlloc`, `ncclCommWindowRegister`) runs
1,000 exchanges of 8 KB per peer from a kernel: **LSA** (stores to every
NVLink peer through `ncclGetLsaPointer`, then an LSA barrier) and **GIN**
(`put` with a signal to every peer on another node, wait for the peers'
signals, flush). Every value is checked, and the time per exchange is
compared with the same exchange issued from the host as an NCCL group of
`ncclSend`/`ncclRecv`. Built with `nccl_device/build.sh` against the
venv's NCCL 2.29.3; on MareNostrum 5 run with `nccl_device/mn5.sbatch`.

| Machine | Device API | Multimem | GIN type | LSA: GPU / host | GIN: GPU / host |
|---|---|---|---|---|---|
| 4 A100 (one node) | yes | no | GDAKI | 4.7 / 16.6 µs, correct | — (one node) |
| MareNostrum 5, 2 nodes × 4 H100 | yes | no | GDAKI | 3.0 / 11.9 µs, correct | 28.7 / 45.2 µs (4 remote peers), correct |
| MareNostrum 5, 2 nodes × 1 H100 | yes | no | GDAKI | — | 18.1 / 20.2 µs (1 remote peer), correct |

NCCL's log on MareNostrum 5 says "Assigned GIN plugin GIN_IB_GDAKI to comm",
so there the GPU itself posts to the InfiniBand NIC, without a proxy
thread. Exchanges started from the GPU are 1.1–4.0× faster than the same
exchanges started from the host, before any CPU overhead from Python or
torch, which is what the CG pays on top.

For Triton, the headers already declare C entry points for the device API
(`ncclGinPut`, `ncclGin_C`, ..., marked `NCCL_IR_EXTERN_C`) and guard host
code with `__clang_llvm_bitcode_lib__`: NCCL is set up to be built as an
LLVM bitcode library, the form Triton links. This wheel ships no such
bitcode file, so we would build one from the headers.

## Can the Triton CG communicate from the GPU through NCCL's device API? (2026-12-03)

Yes: `cg_gin.py`, results in `RESULTS.md` section 9.

- **Bridge** (`gin/`): seven C wrappers around the device API
  (`nccl_triton.cu`: LSA pointers, LSA flag raise and wait, GIN put with
  signal, signal wait, flush), compiled by clang to LLVM bitcode for
  sm_80 and sm_90 and linked into Triton kernels through `extern_libs`.
  Triton runs an extern call on every thread, so each wrapper acts from
  thread 0 between `__syncthreads()`. Setup (communicator, symmetric
  windows, device communicator) is a small host library, `nccl_host.cu`,
  loaded with ctypes.
- **Build gotchas**: clang needs CUDA 12 headers (CUDA 13 dropped
  `texture_fetch_functions.h`, which clang's wrapper includes);
  `-std=gnu++17` for `typeof` in NCCL's headers; clang has no `__stwt`, so
  `nccl_triton.cu` defines one; and `-fgpu-flush-denormals-to-zero`,
  because Triton refuses to link bitcode whose `nvvm-reflect-ftz` differs
  from its own (1).
- **Signals count, they do not identify the sender.** A wait for "signal
  ≥ n" is satisfied by any put to that signal. In a butterfly reduction a
  later round's partner can send before an earlier round's, so one signal
  for all rounds gave wrong sums once two rounds crossed nodes (16 GPUs at
  4 per node). Each round needs its own signal (or flag).
- **No flushes needed when buffers alternate.** The two reductions of an
  iteration use two channels in turn; a rank can rewrite one only after
  every rank has contributed to the other, so every reader is done with it.
- **Result**: on 2 and 4 A100s it matches aCG (6% faster to 3% slower); on
  MareNostrum 5 it is the fastest Triton variant from 4 GPUs on and beats
  aCG on Serena at 32 GPUs, but the butterfly reductions (three of five
  rounds across nodes, about 18 µs each) take half of the 32-GPU
  iteration.
