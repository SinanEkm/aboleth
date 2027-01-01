# Optimization #04: RDMA Lazy Cumulative CQE Polling for Inline Sends

- **Status:** Implemented, verified (177/177 MLIR IR tests, 314/314 Python unit tests, 4×A100 RDMA stress/bitwise tests, 16×H100 and 32×H100 MareNostrum 5 benchmarks + Nsight Systems profiles), enabled by default.
- **Compiler pass & switches:** `rdma-lazy-inline-cqe` in `python/aboleth/compiler.py` → `lazy-inline-cqe` (`lazy-inline-cqe-stride=128`) in `AbolethLowerRDMAPass` (`compiler/lib/Target/RDMA/LowerRDMA.cpp`).
- **Source files:**
  - `src/runtime/aboleth_runtime_internal.h` (+8 bytes in `kCompletionAllocationBytes` for word 5 `cq_producer`)
  - `compiler/include/aboleth/Target/TargetPasses.td`
  - `compiler/Plugin.cpp`
  - `compiler/lib/Target/RDMA/LowerRDMA.cpp`
  - `python/aboleth/compiler.py`
  - `test/compiler/lower-rdma-lazy-inline-cqe.mlir` & `test/compiler/CMakeLists.txt`

---

## 1. Motivation & Profiling Evidence

After P2P Optimizations #01–#03 reduced intra-node NVLink broadcasts to `3.7–4.4 µs` and brought P2P halo sends to parity with NCCL GIN, the 32-GPU MareNostrum 5 Nsight Systems timelines showed that **inter-node RDMA butterfly reductions** dominated the critical path:

- In 32-GPU Serena BiCGStab (`164.2 µs/iter`), the two `reduce_leaders_kernel` calls took **`37.1 + 37.2 = 74.3 µs`** (**45%** of the entire iteration), completely exposed after SpMV finished.
- In 32-GPU Serena CG, `allreduce2_leaders_kernel` took **`35.7 µs` mean** (`32.2 µs` on iteration 100) for a 3-round butterfly of 2 doubles (16 bytes).

Inspecting the lowered `sm_90a` IR/PTX of `allreduce2_leaders_kernel` (3 rounds on 32 GPUs) showed that **every single butterfly round** requested a NIC Completion Queue Entry (`requestCompletion = true`, `kCqUpdateWord = 0x08000000`) and then executed a full `aboleth.wait(tokens[j])` CQE poll loop at kernel exit:

1. **Trailing InfiniBand ACK stall on the critical path:** On the final butterfly round (Round 2), the leader has *already* received its partner's data, added it, and stored the final global sum to `value`—yet the kernel cannot return to launch `broadcast_kernel` until its own outgoing Round-2 packet completes on the remote NIC, the InfiniBand ACK travels back across the switch fabric, and the local NIC DMAs the CQE into memory.
2. **Repeated GPU + PCIe overhead on all 3 rounds:** Every round spins on `completed_tail`, polls the CQ ring with `ld.volatile.global` + `%clock64` timeout reads, checks error codes, writes `cq_consumer`, rings the system-scope CQ doorbell (`st.relaxed.sys.global.L1::no_allocate.b32`), and updates `completed_tail`.

---

## 2. Why `put_inline` Is Fundamentally Different from DMA `put`

A sender normally waits for an RDMA CQE for **two** reasons:

1. **Source-buffer lifetime (DMA safety):** For `aboleth.put(ep, dst, src_buf, N)` (e.g., `halo_send_kernel`), the NIC asynchronously reads `src_buf` over PCIe/NVLink after the doorbell rings. Overwriting `src_buf` before the CQE arrives would corrupt the message in flight.
2. **Send Queue (SQ) slot reclamation:** Each mlx5 RC queue pair has a finite circular Send Queue (`send_wqe_count = 256` WQEBBs in Aboleth's runtime). Each `put_inline + signal` consumes 2 WQEBBs; slots must eventually be retired so `waitForQueueCapacity` does not stall.

For **`aboleth.put_inline(ep, dst, a, b)`**, reason #1 **does not exist**: the entire payload is copied directly into the 64-byte WQE descriptor itself before the doorbell rings. No user memory buffer is ever read by the NIC.

Furthermore, InfiniBand RC completions are **strictly ordered and cumulative**: posting `K - 1` unsignaled batches (`CQE = 0`) followed by 1 signaled batch (`CQE = 1`) causes the NIC to execute all `K` batches silently and emit **one single CQE** whose `wqe_counter` retires all `2K` Send Queue slots at once. On errors, InfiniBand RC hardware still generates an error CQE automatically even when `CQE = 0`.

![Before vs After Protocol and Shared-Endpoint Ticket](figures/04_rdma_lazy_cqe_before_after.svg)

---

## 3. Compiler Design & Deadlock-Freedom Proof

### 3.1 Static Eligibility (`isLazyInlineBatch`)
In `AbolethLowerRDMAPass`, an ungrouped `SubmitOp` + `PollOp` is eligible for lazy cumulative CQE polling when:
1. All transfers in `submission.getTransfers()` are `PostInlineOp` or `PostSignalOp`, with **at least one `PostInlineOp`** and **zero `PostPutOp`** (no DMA source buffer).
2. `PollOp` is unconditional (`!poll.getPredicate()`), not `selfReclaim`, and the batch uses no trailing completion NOP, group, or external/head publication.
3. The module is lowered through the direct emitter (`!deviceLibrary && !detachedFragment && !reclaimModule`).

### 3.2 Dynamic Stride Predicate Without User Counters (CUDA-Graph Safe)
Rather than requiring the user to thread an iteration counter or declare a fake `reuse` distance, `LowerRDMA` already reserves a monotonically increasing 64-bit Send Queue range `[batchBase, batchEnd)` for every submission. From `sendWqeCount` (loaded from descriptor word 8) and the configured power-of-two stride `S = 128`:

```text
stride     = min(pow2(configuredStride), sendWqeCount >> 1)   // 128 on 256-slot SQ
smallQueue = (stride <= batchBlocks)                           // safety fallback on tiny QPs
mask       = 0 - stride                                        // ~(stride - 1)
due        = smallQueue || ((batchBase & mask) != (batchEnd & mask))
```

Whenever `[batchBase, batchEnd)` reaches or crosses any multiple of `stride` WQE slots (even if odd-sized batches shift alignment), `due` evaluates to `true`:
- **63 out of 64 sends (`98.4%`):** `requestCompletion = false`, no CQE is generated by the NIC, and `lowerCompletion` is skipped completely (`if (due)` is false).
- **1 out of 64 sends (`1.6%`):** `requestCompletion = true`, and a single cumulative CQE retires all 128 WQE slots (well below `sendWqeCount = 256`, making SQ overflow impossible).
- Because `batchBase`/`batchEnd` live in GPU memory and advance on every replay, this works transparently inside **captured CUDA graphs**.

### 3.3 The Shared-Endpoint Concurrency Trap & `cq_producer` Ticket Protocol
In default solver runs (`REUSE = 1`), `halo_send_kernel` (`PostPutOp`, eager `CQE = 1`, stream 7) and `allreduce2_leaders_kernel` (`PostInlineOp`, lazy `CQE = 0/1`, stream 164/173) **overlap concurrently on the same RDMA endpoint** for any peer that is both a halo neighbor and a butterfly partner.

In the baseline lowering, `lowerCompletion` serialized pollers with `waitUntilEqual(completed_tail, batchBase)`. If an inline batch `[10, 12)` skips its CQE (leaving `completed_tail = 10`) and a concurrent `halo_send` `[12, 14)` waits for `completed_tail == 12`, **`halo_send` would deadlock**. Conversely, simply dropping the wait allows two concurrent `halo_send` pollers to race on the same `cq_consumer` index.

**Solution — Word 5 (`cq_producer`) Ticket Serialization:**
We allocate one extra 8-byte zero-initialized word at offset `+40` inside the existing `completion_consumer` device buffer (`src/runtime/aboleth_runtime_internal.h`; zero change to `RdmaEndpointDescriptor`, `kCompletionStateWords = 4`, or `kRdmaAtomicResultOffset = 32`):

1. **Ticket assignment (zero atomics!):** Every RDMA submission already enters a mutually exclusive critical section ordered by `waitUntilEqual(ready_head, batchBase)` before `releaseStore64(ready_head, batchEnd, ReleaseGpu)`. Inside that section, **only thread 0 and only when `signalCompletion == true`** executes:
   ```text
   acquireLoad64(ready_head, gpu)
   myCqe = acquireLoad64(cq_producer, gpu)
   releaseStore64(cq_producer, myCqe + 1, RelaxedGpu)
   ```
   Unsignaled inline batches (`63/64` sends) skip this branch completely—zero extra memory traffic.
2. **Ordered single-thread polling (`lowerCompletion`):** Only thread 0 enters the poll body, waits for `waitUntilEqual(cq_consumer, myCqe)` + `acquireLoad64(cq_consumer, gpu)`, polls `CQ[myCqe]` for `(batchEnd - 1) & 0xffff`, writes `completionDbrec` (`RelaxedSys`), `completed_tail` (`RelaxedGpu`), and `error_code`, and finally hands off the CQ turn with a **single** `releaseStore64(cq_consumer, myCqe + 1, ReleaseGpu)`.
3. **Dead trailing CTA barrier elision (`pollNeedsTrailingBarrier`):** When a multi-warp kernel performs memory accesses *after* `aboleth.wait`, a trailing `bar.sync 0` ensures non-zero warps wait for thread 0's CQE poll. When only trailing `PollOp`s and `tt.return` remain at top level (as in `halo_send_kernel`, `allreduce2_leaders_kernel`, and `reduce_leaders_kernel`), the compiler elides `bar.sync 0` completely—preserving the exact baseline barrier count (`bar: 5 → 5`).
4. **Uniform handling of `DrainOp` and `WaitGroupOp`:** Both acquire a `cq_producer` ticket inside `ready_head`, so draining an endpoint with outstanding unsignaled inline WQEs retires them cleanly.

---

## 4. Iterative Discovery: Stride `32` vs `128` + Barrier Elision Ablation

Our first 32-GPU H100 run (`50938341`, `stride = 32` = 16 sends, unconditional trailing `bar.sync 0`, two `st.release.gpu` fences) already gave `-5.18%` on CG Bump and `-5.81%` on CG `onekernel` Bump, but revealed two insightful effects:

1. **Cross-node phase desynchronization at `stride = 32`:** Across 8 node leaders × 3 butterfly partners = 24 endpoints, shared halo neighbors advance `producer_index` at different rates than non-neighbor butterfly partners. At `stride = 32` (1 poll per 16 sends), the probability that *at least one* of the 24 endpoints hits a CQE boundary on any given iteration is `1 - (15/16)^24 ≈ 79%` (higher with shared halo traffic), causing out-of-phase barrier stalls that limited CG Serena to `-1.88%` even though non-poll iteration 100 dropped `-26.7%` (`28.8 → 21.1 µs`). Raising `stride` to **`128`** (still `≤ send_wqe_count / 2`) cut CQE poll frequency 4× and jumped CG Serena from **`-1.88% → -5.15%`** and BiCGStab Serena from **`-1.41% → -3.54%`**.
2. **Halo-heavy `Queen_4147` overhead:** Unconditional `bar.sync 0` + dual `st.release.gpu` + unconditional `acquireLoad64(completedState)` on `PostPutOp` `halo_send_kernel` caused `+0.77%` (CG) / `+2.07%` (BiCGStab) overhead on `Queen_4147`. Eliding dead trailing barriers and folding the dual release into one eliminated the regression completely (`-0.08%` CG, `-0.07%` BiCGStab).

---

## 5. Experimental Results (100% Bitwise `SAME`)

![32-GPU H100 Per-Kernel and End-to-End Results](figures/04_rdma_lazy_cqe_results.svg)

### 5.1 32-GPU MareNostrum 5 H100 Same-Node Wall-Time Results (Job `50939163`)
Allocation: 8 nodes (`as03r2b[14,16],as07r1b14,as07r2b[23,29-30,32],as07r3b30`), CG 10,000 iterations, BiCGStab `-rr` 1,000 iterations, CUDA graphs, shared SpMV tuning.

| Benchmark (32 H100s) | Before (`-rdma-lazy-inline-cqe`) | After (`+rdma-lazy-inline-cqe`) | Delta | Bits |
|---|---:|---:|---:|---|
| **CG `split` Serena** | `69.21 µs/it` | **`65.64 µs/it`** | **`-5.15%` (`-3.56 µs`)** | `SAME` |
| **CG `split` Bump_2911** | `90.00 µs/it` | **`85.20 µs/it`** | **`-5.34%` (`-4.81 µs`)** | `SAME` |
| **CG `split` Queen_4147** | `125.85 µs/it` | **`125.74 µs/it`** | `-0.08%` (`-0.10 µs`) | `SAME` |
| **BiCGStab `-rr` `split` Serena** | `145.13 µs/it` | **`139.99 µs/it`** | **`-3.54%` (`-5.13 µs`)** | `SAME` |
| **BiCGStab `-rr` `split` Bump_2911** | `187.27 µs/it` | **`183.13 µs/it`** | **`-2.21%` (`-4.13 µs`)** | `SAME` |
| **BiCGStab `-rr` `split` Queen_4147** | `265.27 µs/it` | **`265.09 µs/it`** | `-0.07%` (`-0.19 µs`) | `SAME` |
| **CG `onekernel` Serena** | `77.88 µs/it` | **`74.47 µs/it`** | **`-4.38%` (`-3.41 µs`)** | `SAME` |
| **CG `onekernel` Bump_2911** | `99.76 µs/it` | **`93.51 µs/it`** | **`-6.27%` (`-6.25 µs`)** | `SAME` |
| **BiCGStab `-rr` `onekernel` Serena** | `158.07 µs/it` | **`155.11 µs/it`** | **`-1.88%` (`-2.96 µs`)** | `SAME` |
| **BiCGStab `-rr` `onekernel` Bump_2911** | `206.49 µs/it` | **`202.14 µs/it`** | **`-2.11%` (`-4.36 µs`)** | `SAME` |

**10 of 10 benchmarks improved with zero regressions and identical bits.**

### 5.2 Per-Kernel Nsight Systems Breakdown (Serena, 500 iters, middle 60% steady state)

| Scale & Solver | Kernel / Metric | Before | After | Delta |
|---|---|---:|---:|---:|
| **32 H100s (`50939163`) CG** | `allreduce2_leaders_kernel` (rank 0, iter 100) | `32.2 µs` | **`20.7 µs`** | **`-35.7%` (`-11.5 µs`)** |
| **32 H100s (`50939163`) CG** | `allreduce2_leaders_kernel` (rank 0, steady mean) | `35.71 µs` | **`30.90 µs`** | **`-13.5%` (`-4.81 µs`)** |
| **32 H100s (`50939163`) CG** | `kernels: allreduce` (32-rank mean) | `46.7 µs` | **`42.2 µs`** | **`-9.6%` (`-4.5 µs`)** |
| **32 H100s (`50939163`) BiCGStab** | `reduce_leaders_kernel` (rank 0, steady mean) | `38.57 µs` | **`33.45 µs`** | **`-13.3%` (`-5.12 µs`)** |
| **32 H100s (`50939163`) BiCGStab** | `kernels: allreduce` (32-rank mean) | `107.6 µs` | **`95.8 µs`** | **`-11.0%` (`-11.8 µs`)** |
| **32 H100s (`50939163`) BiCGStab** | `kernels: halo` (32-rank mean) | `60.9 µs` | **`59.1 µs`** | `-3.0%` (no halo penalty) |
| **16 H100s (`50937826`) CG** | `allreduce2_leaders_kernel` (rank 0, steady med) | `29.31 µs` | **`22.56 µs`** | **`-23.0%` (`-6.75 µs`)** |
| **16 H100s (`50937826`) CG** | `CG onekernel Serena` (wall) | `79.51 µs` | **`75.90 µs`** | **`-4.54%` (`-3.61 µs`)** |

*(At 16 GPUs, `split` wall time is flat because `spmv_dot_kernel` takes `42.5 µs` and already hides the allreduce—with Optimization #04, the allreduce now finishes `5.2 µs` before SpMV ends. At 32 GPUs, where SpMV halves to `11.6 µs` and the 3-round RDMA butterfly is fully exposed, the full reduction saving translates directly into `-5.2%` to `-6.3%` end-to-end wall-time speedup.)*

### 5.3 Local 4×A100 Verification (`ABOLETH_CG_TRANSPORT=rdma ABOLETH_RDMA_SUBMIT=staged`)
- 200-iteration stress test crossing multiple `stride=128` boundaries across `CG split (REUSE=1)`, `CG split (REUSE=4)`, `CG onekernel`, `BiCGStab split (graph & eager)`, and `BiCGStab onekernel`: **100% bitwise `SAME`**, zero deadlocks, CG `onekernel` `84.1 → 76.6 µs` (`-8.9%`), BiCGStab `onekernel` `163.6 → 140.6 µs` (`-14.1%`).

---

## 6. Follow-Up Opportunities Uncovered

1. **BiCGStab 3/5-double reductions (`VALUES > 2`):** In `bicgstab_pipelined_aboleth.py:424`, `_inline_for` caps inline payloads at `values <= 2`, so BiCGStab's 2nd reduction (3–5 doubles = 24–40 bytes, well inside mlx5's 256/972-byte inline limit) uses `aboleth.put` instead of `aboleth.put_inline` and therefore could not benefit from Optimization #04 yet. Extending `ForwardInlinePayloads` (or BiCGStab's inline threshold) unlocks the second half of BiCGStab's RDMA reductions automatically.
2. **Remaining RDMA latency inside `allreduce2_leaders_kernel` (`~20.7–30.9 µs`):** Now that per-round CQE waits are gone on 98.4% of iterations, the two remaining costs inside `leaders` are **RDMA Atomic CAS (`0x11`)** (Idea #6) and **multi-CTA ticket locks on single-CTA endpoints** (Idea #8).
