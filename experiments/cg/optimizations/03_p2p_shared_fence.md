# Optimization #03: P2P Shared-Fence Fan-Out

**Status:** Implemented, verified (bitwise `SAME` across 4×A100, 16×H100, and 32×H100), enabled by default.  
**Compiler switch:** `p2p-shared-fence` (disable for A/B benchmarking via `ABOLETH_PASSES=-p2p-shared-fence`).  
**Origin:** Idea #12 in [`../OPTIMIZATION_IDEAS.md`](../OPTIMIZATION_IDEAS.md) (follow-up to Optimization #01).

---

## 1. Executive Summary

After Optimization #01 (`p2p-release-store` + `p2p-wide-inline`) replaced NVLink
`atom.release.sys.exch` + `bar.sync 0` with one-way `st.release.sys` and 64-bit
inline payload stores, 32-GPU H100 Nsight Systems timelines revealed a remaining
anomaly: even on a completely idle H100, `allreduce2_broadcast_kernel` (1 warp
sending 16 bytes + an 8-byte flag to 3 local NVLink peers) still took **6.37–6.65 µs**
(and BiCGStab's `reduce_broadcast_kernel` took **7.55–8.72 µs**).

The root cause was **3 sequential system-scope release drains**: because the
broadcast lowers three separate `aboleth.submit`s one after another
(`put_inline(p1) -> st.release.sys(p1) -> put_inline(p2) -> st.release.sys(p2) -> put_inline(p3) -> st.release.sys(p3)`),
the SM drained its memory pipeline out to L2/NVLink **three times back-to-back**
and prevented the 3 peers' payload writes from overlapping.

We implement **P2P Shared-Fence Fan-Out (`p2p-shared-fence` / `--shared-fence`)**
inside `AbolethLowerP2PPass`. Whenever a basic block contains a maximal run of
`≥ 2` consecutive independent P2P submissions, the compiler restructures them
into three phases:
1. **Phase 1 (Parallel payloads):** Issue all peers' payload stores (`6× st.global.b64`)
   in flight simultaneously across NVLink.
2. **Phase 2 (Shared release fence):** Emit **one** `@first fence.acq_rel.sys;`
   covering every peer's payload writes at once (paying the max-of-3 drain once
   instead of the sum-of-3).
3. **Phase 3 (Parallel relaxed signals):** Fire all peers' flags back-to-back as
   `@first st.relaxed.sys.global.L1::no_allocate.b64`.

**Headline Impact (100% bitwise `SAME`, measured on top of Optimizations #01 & #02):**
- **Per-kernel broadcast speedup:**
  - 32-GPU H100 CG `allreduce2_broadcast_kernel`: `6.37 → 3.66 µs` (**`1.74×` faster, `-42.5%`**; **`2.25×` faster** than original `8.22 µs` baseline).
  - 32-GPU H100 BiCGStab `reduce_broadcast_kernel`: `8.72 → 4.37 µs` (**`2.00×` faster, `-49.9%`**; **`2.04×` faster** than original `8.90 µs` baseline).
  - 16-GPU H100 CG / BiCGStab broadcast: `7.05 → 3.87 µs` (**`1.82×`**) / `8.22 → 4.50 µs` (**`1.83×`**).
  - 4×A100 CUDA-graph 3-peer broadcast: `9.76 → 4.64 µs` (**`2.10×`** on top of Opt #01; **`2.50×`** vs. original `11.60 µs` baseline).
- **End-to-end 32-GPU H100 solver wall-time (same 8 nodes, job `50906543`):**
  - CG `Serena`: `73.68 → 71.47 µs/it` (**`-2.21 µs/it`, `-2.99%`**)
  - CG `Bump_2911`: `91.44 → 89.13 µs/it` (**`-2.32 µs/it`, `-2.53%`**)
  - BiCGStab `-rr` `Serena`: `152.79 → 148.64 µs/it` (**`-4.15 µs/it`, `-2.72%`**)
  - BiCGStab `-rr` `Bump_2911`: `191.54 → 187.08 µs/it` (**`-4.46 µs/it`, `-2.33%`**)
- **Cumulative 32-GPU H100 speedup across P2P Optimizations #01 + #02 + #03**
  (purely compiler-driven, zero user kernel edits):
  - CG `Serena`: `75.68 → 71.47 µs/it` (**`-5.6%`**) · CG `Bump_2911`: `94.33 → 89.13 µs/it` (**`-5.5%`**)
  - BiCGStab `-rr` `Serena`: `157.72 → 148.64 µs/it` (**`-5.8%`**) · BiCGStab `-rr` `Bump_2911`: `196.39 → 187.08 µs/it` (**`-4.7%`**)

![Before vs. After P2P Shared-Fence Fan-Out Protocol](figures/03_p2p_shared_fence_before_after.svg)

---

## 2. Motivation & Discovery

When we examined the 32-GPU H100 Nsight Systems rank-0 timeline after
Optimization #01 (`01_p2p_release_store_and_wide_inline.md`), `spmv_dot_kernel`
had already finished at `t = 60.8 µs` — leaving the GPU **100% idle** when
`allreduce2_broadcast_kernel` ran at `t = 83.8 → 90.5 µs` (`6.7 µs`).

With zero `atom.exch`, zero `bar.sync`, and zero competing kernels, why did
writing 16 bytes + an 8-byte flag to 3 NVLink peers still cost `6.4–8.7 µs`?
Because `LowerP2P` lowered each `aboleth.submit` independently, interleaving
**3 system-scope release stores (`st.release.sys`)** — each acting as a
~2 µs system-scope memory drain before the next peer's payload stores could be
published. An isolated 4×A100 CUDA-graph benchmark confirmed the hypothesis
immediately: fusing the 3 drains into 1 dropped the kernel from `9.76 → 4.64 µs`
(`-5.12 µs`, `2.10×` faster).

---

## 3. PTX Memory-Model Correctness & Compiler Safety Rules

### 3.1 Formal PTX Ordering Guarantee (PTX ISA §8.9)
Under the PTX Memory Consistency Model, a **release pattern** consists of either:
1. A strong release store (`st.release.sys`), **or**
2. A **fence (`fence.acq_rel.sys`)** followed in program order by a **strong relaxed
   system-scope store (`st.relaxed.sys`)**.

When any receiving GPU (GPU 1, GPU 2, or GPU 3) executes `aboleth.wait_signal`
(`ld.acquire.sys.global.L1::no_allocate.u64`) and observes the epoch written by
its `st.relaxed.sys`, that acquire load **synchronizes-with the shared
`fence.acq_rel.sys`**. Every payload store issued before `fence.acq_rel.sys`
therefore **happens-before** every payload read after `ld.acquire.sys` on every
receiving GPU. Because the same thread (`tid == 0`) executes all three phases
(and any cooperative `post_put` already executed `bar.sync 0` before Phase 2),
zero extra barriers are needed.

### 3.2 Compiler Grouping & Safety Rules (`findSharedFenceGroups`)
Before invoking `runQueueLowering`, `LowerP2P` scans each basic block for
maximal runs of `≥ 2` consecutive `aboleth.submit`s that satisfy:
1. **CUDA Tier-2 P2P with `p2p-release-store` active** (`sharedFence && releaseStoreSignal && !detached && hipDeviceLibrary.empty()`).
2. **Fusible submission shape (`isFusibleFanoutSubmission`):**
   - Not `externalPublication`.
   - Contains at least one plain `PostSignalOp` (no explicit CAS `expected`).
   - All other transfers in the submission are `PostInlineOp` or `PostPutOp`, and
     **no payload transfer appears after a `PostSignalOp`** inside the same
     submission (preserving intra-submission ordering).
3. **No conflicting intervening ops (`isSafeBetweenFanoutSubmissions`):**
   - Subsequent submissions `S_1 .. S_{k-1}` in a run must not carry
     `producerBarrier` (`S_0` may carry `producerBarrier`, which runs before `S_0`).
   - Operations strictly between `S_{i-1}` and `S_i` in the block must have no
     regions and must be either pure (`isMemoryEffectFree`), read-only
     `triton::LoadOp` (e.g., loading `arena_table[peer]`), or Aboleth
     descriptor/transfer/vacuous-poll ops (`EndpointOp`, `BindRemoteRegionOp`,
     `BindLocalRegionOp`, `PostPutOp`, `PostInlineOp`, `PostSignalOp`, `PollOp`).
   - Any `WaitSignalOp`, `StoreOp`, `DrainOp`, `ttg.barrier`, or control-flow
     region immediately flushes the current run (verified by
     `@bailout_intervening_wait_signal`).
4. **SSA dominance by construction:** Because all submissions `S_0 .. S_{k-1}`
   lie in the same basic block with `S_i` before `S_{k-1}`, every deferred
   `PostSignalOp`'s destination pointer and signal value from `S_0 .. S_{k-2}`
   already strictly dominates `S_{k-1}` — requiring **zero IR hoisting**.
5. **Single-peer invariance:** Runs of length 1 (e.g., `gather` or `halo_send`)
   are untouched and keep a single `st.release.sys` with zero `fence.acq_rel.sys`
   (verified by `@single_peer_keeps_release`).

---

## 4. Before vs. After Lowered TTIR (`allreduce2_broadcast_kernel`, H100 `sm_90a`)

**Before (`ABOLETH_PASSES=-p2p-shared-fence`):**
```mlir
L  30: tt.store %t,    %t_3 : !tt.ptr<i64>                   // Peer 1 payload
L  32: tt.store %t_5,  %t_4 : !tt.ptr<i64>
L  33: @first st.release.sys.global.L1::no_allocate.b64 ...  // System drain #1
L  39: tt.store %t_10, %t_3 : !tt.ptr<i64>                   // Peer 2 payload
L  41: tt.store %t_12, %t_4 : !tt.ptr<i64>
L  42: @first st.release.sys.global.L1::no_allocate.b64 ...  // System drain #2
L  48: tt.store %t_17, %t_3 : !tt.ptr<i64>                   // Peer 3 payload
L  50: tt.store %t_19, %t_4 : !tt.ptr<i64>
L  51: @first st.release.sys.global.L1::no_allocate.b64 ...  // System drain #3
L  52: tt.store %use,  %use_1 : !tt.ptr<i64>
```

**After (default `+p2p-shared-fence`):**
```mlir
L  30: tt.store %t,    %t_3 : !tt.ptr<i64>                   // Phase 1: Peer 1 payload
L  32: tt.store %t_5,  %t_4 : !tt.ptr<i64>
L  38: tt.store %t_9,  %t_3 : !tt.ptr<i64>                   //          Peer 2 payload
L  40: tt.store %t_11, %t_4 : !tt.ptr<i64>
L  46: tt.store %t_15, %t_3 : !tt.ptr<i64>                   //          Peer 3 payload
L  48: tt.store %t_17, %t_4 : !tt.ptr<i64>
L  49: @first fence.acq_rel.sys;                             // Phase 2: ONE shared fence!
L  50: @first st.relaxed.sys.global.L1::no_allocate.b64 ...  // Phase 3: Peer 1 flag
L  51: @first st.relaxed.sys.global.L1::no_allocate.b64 ...  //          Peer 2 flag
L  52: @first st.relaxed.sys.global.L1::no_allocate.b64 ...  //          Peer 3 flag
L  53: tt.store %use,  %use_1 : !tt.ptr<i64>
```

---

## 5. Compiler Implementation & Verification

| File | Role |
|---|---|
| `compiler/include/aboleth/Target/TargetPasses.td` | Added `sharedFence` (`shared-fence`, default `false`) option to `AbolethLowerP2PPass`. |
| `compiler/Plugin.cpp` | Parsed `"shared-fence"` in `addLowerP2P`. |
| `compiler/lib/Target/P2P/LowerP2P.cpp` | Added `StoreOrder` parameter to `lowerPostSignal`, implemented `emitSingleLaneSystemFence`, `isFusibleFanoutSubmission`, `isSafeBetweenFanoutSubmissions`, `findSharedFenceGroups`, and deferred-signal emission in `LowerP2P::runOnOperation`. Reuses existing `emit::StoreOrder::RelaxedSys` in `TritonEmit.h`. |
| `python/aboleth/compiler.py` | Added `"p2p-shared-fence": True` to `OPTIMIZATIONS` and forwarded `"shared-fence"` when `selected == "p2p"`. |
| `test/compiler/lower-p2p-shared-fence.mlir` & `test/compiler/CMakeLists.txt` | Added FileCheck test `ir.lower-p2p.shared-fence` covering `@fanout_three_peers`, `@single_peer_keeps_release`, and `@bailout_intervening_wait_signal`. |

**Verification:** 8/8 `ir.lower-p2p.*` MLIR tests on both `sm_80` and `sm_90a`,
21/21 Python compiler/cache-key tests, `smoke.p2p-triton`, 4/4 local 4×A100
multi-rank CG/BiCGStab bitwise tests against NCCL GIN, 3-peer CUDA-graph
follower value verification, and 100% `bits=SAME` across all 12 H100 solver
benchmarks (16 & 32 GPUs).

---

## 6. Experimental Evaluation

![Optimization #03 Broadcast Progression and 32-GPU Wall-Time Savings](figures/03_p2p_shared_fence_results.svg)

### 6.1 Per-Kernel Broadcast Latency (Nsight Systems & CUDA Graph)

| Platform & Kernel | Original Baseline (`atom.exch`) | After Opt #01 (`-p2p-shared-fence`) | **After Opt #03 (`+p2p-shared-fence`)** | Gain over Opt #01 | **Total Speedup vs. Baseline** |
|---|---:|---:|---:|---:|---:|
| **4×A100 CUDA graph** CG `allreduce2_broadcast_kernel` | 11.60 µs | 9.76 µs | **4.64 µs** | **2.10× (-52.5%)** | **2.50× (-60.0%)** |
| **16×H100 `Serena`** CG `allreduce2_broadcast_kernel` | 8.63 µs | 7.05 µs | **3.87 µs** | **1.82× (-45.1%)** | **2.23× (-55.2%)** |
| **16×H100 `Serena`** BiCG `reduce_broadcast_kernel` | 9.50 µs | 8.22 µs | **4.50 µs** | **1.83× (-45.3%)** | **2.11× (-52.6%)** |
| **32×H100 `Serena`** CG `allreduce2_broadcast_kernel` | 8.22 µs | 6.37 µs | **3.66 µs** | **1.74× (-42.5%)** | **2.25× (-55.5%)** |
| **32×H100 `Serena`** BiCG `reduce_broadcast_kernel` | 8.90 µs | 8.72 µs | **4.37 µs** | **2.00× (-49.9%)** | **2.04× (-50.9%)** |

On 32-GPU `Serena` Nsight Systems summaries (mean over all 32 ranks, 399 steady-state iterations):
- **CG `kernels: allreduce`:** `49.9 → 46.2 µs` (**`-3.7 µs`**), `tail`: `33.2 → 30.5 µs` (`-2.7 µs`), profiled `wall`: `95.9 → 91.9 µs` (`-4.0 µs`).
- **BiCGStab `-rr` `kernels: allreduce`:** `109.7 → 104.8 µs` (**`-4.9 µs`**), profiled `wall` median: `168.5 → 163.1 µs` (`-5.4 µs`).

### 6.2 End-to-End Same-Node Solver Wall-Time (H100, 10k CG / 1k BiCGStab)

| Solver & Matrix | 16 H100s Before → After (`50906134`) | 32 H100s Before → After (`50906543`) | Bits |
|---|---|---|:---:|
| **CG `Serena`** | `73.88 → 74.52 µs/it` (`+0.87%`, SpMV-overlapped) | `73.68 → 71.47 µs/it` (**`-2.21 µs`, `-2.99%`**) | SAME |
| **CG `Bump_2911`** | `112.08 → 112.10 µs/it` (`+0.02%`, SpMV-overlapped) | `91.44 → 89.13 µs/it` (**`-2.32 µs`, `-2.53%`**) | SAME |
| **BiCGStab `-rr` `Serena`** | `157.31 → 155.89 µs/it` (**`-1.42 µs`, `-0.90%`**) | `152.79 → 148.64 µs/it` (**`-4.15 µs`, `-2.72%`**) | SAME |
| **BiCGStab `-rr` `Bump_2911`** | `231.44 → 231.46 µs/it` (`+0.01%`) | `191.54 → 187.08 µs/it` (**`-4.46 µs`, `-2.33%`**) | SAME |
| CG `Queen_4147` | `222.78 → 222.79 µs/it` (`0.00%`) | `125.67 → 125.77 µs/it` (`+0.08%`) | SAME |
| BiCGStab `-rr` `Queen_4147` | `458.64 → 458.48 µs/it` (`-0.03%`) | `274.15 → 274.66 µs/it` (`+0.18%`) | SAME |

*(As with Optimization #01, the speedup converts straight into end-to-end wall-time whenever the reduction sticks out past SpMV — which holds on both `Serena` and `Bump_2911` at 32 GPUs, delivering `-2.3%` to `-3.0%` wall-time savings across all four runs!)*

---

## 7. Reproducibility Commands

```bash
# 1. Run compiler IR tests
.venv/bin/ctest --test-dir build --output-on-failure -j 8 -R '^ir\.lower-p2p'

# 2. Run A/B solver comparison by toggling only p2p-shared-fence
ABOLETH_PASSES=-p2p-shared-fence ... cg_pipelined_aboleth.py ...
                                 ... cg_pipelined_aboleth.py ...

# 3. Regenerate the SVG figures in this write-up
.venv/bin/python experiments/cg/optimizations/figures/generate_03_figures.py
```
