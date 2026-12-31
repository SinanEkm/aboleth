# Optimization #02: P2P Staging Elision (Zero-Copy Direct NVLink Packing)

**Status:** Implemented, verified (bitwise `SAME` across 4×A100, 16×H100, and 32×H100), enabled by default.  
**Compiler switch:** `p2p-elide-staging` (disable for A/B benchmarking via `ABOLETH_PASSES=-p2p-elide-staging`).  
**Origin:** Idea #11 in [`../OPTIMIZATION_IDEAS.md`](../OPTIMIZATION_IDEAS.md).

---

## 1. Executive Summary

In distributed sparse linear solvers (pipelined CG and BiCGStab), halo exchange
gathers irregular boundary entries `w[send_index[k]]` from the local vector `w`
and transmits them to each neighboring GPU's ghost buffer. Because cross-node
InfiniBand RDMA NICs can only DMA contiguous local HBM regions, the portable
Triton kernel (`halo_send_kernel`) packs boundary values into a contiguous local
staging buffer `out` before issuing `aboleth.put(remote_ghost, out, bytes)`.

When Aboleth specialized that exact same kernel for **intra-node NVLink P2P**
peers (`AbolethLowerP2PPass`), it previously lowered both steps literally:
1. Write packed boundary values into local HBM (`out`),
2. Synchronize the threadblock (`ttg.barrier all`),
3. Read the exact same bytes **back out of local HBM** and copy them over NVLink
   using a 2048-element cooperative copy loop plus 8-byte and 1-byte fallback
   loops (causing **2 SASS register spills** on H100 `sm_90a`),
4. Synchronize the threadblock a second time (`bar.sync 0`), and
5. Signal the remote peer (`@first st.release.sys`).

We implement **P2P Staging Elision (`p2p-elide-staging` / `--elide-staging`)**
inside `AbolethLowerP2PPass`. When the compiler statically proves that an
exclusive producer store or contiguous packing loop fills the exact `[0, bytes)`
range of an unconditional P2P `aboleth.post_put` and the remote destination
pointer can be hoisted ahead of the producer, it redirects the producer's stores
**directly to remote NVLink memory**, deleting the local HBM write/read
round-trip, the second barrier, the cooperative copy loop, the 8-byte loop, and
both H100 SASS register spills — with **zero changes to the user's portable
Triton kernel**.

**Headline Impact (MareNostrum 5 H100, `sm_90a`, 100% bitwise `SAME`):**
- **P2P `halo_send_kernel` latency:**
  - 16-GPU `Bump_2911` CG: `41.78 → 15.34 µs` (**`2.72×` faster, `-63.3%`**)
  - 16-GPU `Bump_2911` BiCGStab `-rr`: `49.07 → 20.49 µs` (**`2.40×` faster, `-58.2%`**)
  - 32-GPU `Bump_2911` CG / BiCGStab: `14.66 → 6.69 µs` (**`2.19×`**) / `19.53 → 9.89 µs` (**`1.97×`**)
  - 16-GPU `Serena` CG / BiCGStab: `11.63 → 7.12 µs` (**`1.63×`**) / `13.35 → 7.29 µs` (**`1.83×`**)
- **Closes the entire 60% halo gap vs. NCCL GIN (`Bump_2911`, 16 H100s):**
  - CG `kernels: halo`: **`71.1 → 44.4 µs`** (`-37.6%`, vs. NCCL GIN **`44.1 µs`** — parity!)
  - BiCGStab `-rr` `kernels: halo`: **`171.9 → 101.5 µs`** (`-41.0%`, `-70.4 µs/iter`, vs. NCCL GIN **`100.5 µs`** — parity!)
- **End-to-end solver wall-time (on top of Optimization #01, same nodes):**
  - 32-GPU BiCGStab `-rr` `Serena`: `154.57 → 149.60 µs/it` (**`-4.97 µs/it`, `-3.21%`**)
  - 32-GPU BiCGStab `-rr` `Queen_4147`: `267.92 → 264.99 µs/it` (**`-2.93 µs/it`, `-1.10%`**)
  - 32-GPU BiCGStab `-rr` `Bump_2911`: `192.16 → 190.33 µs/it` (**`-1.83 µs/it`, `-0.95%`**)
  - 16-GPU BiCGStab `-rr` `Serena`: `167.19 → 163.94 µs/it` (**`-3.25 µs/it`, `-1.94%`**)
- **Code quality (`sm_90a` `halo_send_kernel`):** PTX lines `756 → 506` (`-33%`),
  `bar.sync` `2 → 1` (theoretical minimum), stores `25 → 8` (`-68%`), and
  **SASS `LDL`/`STL` register spills `2 → 0`**.

![Before vs. After P2P Staging Elision](figures/02_p2p_staging_before_after.svg)

---

## 2. Motivation & Paper Narrative

In 16- and 32-GPU Nsight Systems profiles (`RESULTS.md` section 22), Aboleth's
total `kernels: halo` time was **55–60% slower than NCCL GIN** on halo-heavy
matrices (`70.7 vs 44.1 µs` on 16-GPU `Bump_2911` CG; `154.6 vs 100.5 µs` on
16-GPU `Bump_2911` BiCGStab).

This highlights a fundamental tension in portable GPU-initiated communication:
- **Inter-node RDMA requires a local staging buffer:** InfiniBand mlx5 NICs
  cannot scatter/gather arbitrary indirect indices (`w[send_index[k]]`); the GPU
  must pack into a contiguous local HBM buffer first.
- **Intra-node NVLink P2P does not:** Remote peer memory is directly mapped into
  the sender GPU's load/store address space.

With a library API (such as NCCL GIN or NVSHMEM), achieving zero-copy P2P while
retaining RDMA portability forces the application author to maintain two
divergent kernels (direct-store P2P vs. staged RDMA). Because Aboleth compiles
the **same** Triton kernel separately per transport (`world.compilation(peers=...)`
dispatches to `AbolethLowerP2PPass` for intra-node peers and `AbolethLowerRdmaPass`
for inter-node peers), **staging elision becomes a purely automatic compiler
transformation**: write one RDMA-portable kernel, get zero-copy NVLink stores
for free.

### Contrast with Aboleth's Existing `ForwardInlinePayloads` Pass
Aboleth already contains `ForwardInlinePayloads.cpp`, which removes staging
buffers for **small constant-size (`≤ 64 B`) scalar payloads** (such as 2–3
allreduce doubles) by forwarding register values into `aboleth.post_inline`. It
cannot handle halo exchanges, which transfer **dynamic-size multi-KB buffers**
(20–160 KB) packed by **vectorized `scf.for` loops** (`tensor<1024xf64>`).
`p2p-elide-staging` complements `ForwardInlinePayloads` for arbitrarily large
P2P buffers by redirecting the producer's memory stores rather than moving
payloads through registers.

---

## 3. Compiler Analysis, Safety Conditions & Correctness

A compiler optimization must never guess: whenever any precondition cannot be
statically proven, `tryElideStagedP2PPut` bails out and falls back to the
original staged `lowerPostPut`. Five conditions are verified:

### 3.1 Target & Predicate Safety
- Runs only inside `AbolethLowerP2PPass` for CUDA Tier-2 in-kernel lowering
  (`elideStaging && !detached && copyMode.empty() && !hipDeviceLibrary`).
- `aboleth.post_put`'s predicate must be statically constant `true`. If a put is
  dynamically predicated, redirecting the unconditional packing loop would
  corrupt remote memory when the predicate evaluates to `false` (tested by
  `@bailout_predicated`).

### 3.2 Exact Coverage Proof (`[0, bytes)`)
The pass matches two canonical Triton packing idioms targeting `srcBase` (element
type `T` with width `elemBytes ∈ {1, 2, 4, 8}`):
1. **Looped vectorized pack (`halo_send_kernel`):** An `scf.for %j = 0 to %ub step V`
   in the same block as `aboleth.submit` containing a `tt.store` of a 1D tensor
   of length `V`:
   - Address is either `addptr(splat(srcBase), addi(splat(%j), make_range(0, V)))`
     or `addptr(splat(addptr(srcBase, %j)), make_range(0, V))`.
   - Store is masked by `idx < splat(%ub)` (or unmasked when `%ub` is a positive
     constant multiple of `V`).
   - `put.getBytes()` symbolically matches `%ub * elemBytes` (via `arith.muli`,
     `arith.shli`, or constant equality across `trunci`/`extui`/`extsi`).
2. **Single-block vectorized pack (`test_exchange.py`'s `put_values`):** A single
   vector `tt.store` at `addptr(splat(srcBase), make_range(0, V))` with
   `put.getBytes() == V * elemBytes` (or masked by `range < C` with constant
   `C ≤ V` and `bytes == C * elemBytes`).

### 3.3 Exclusive Staging & Non-Aliasing (`verifyExclusiveStaging`)
- `bind_local_region` must feed *only* this `post_put`.
- Every use of `srcBase` (transitively through `tt.bitcast`) must be either the
  matched producer store or the `bind_local_region` feeding this `post_put`.
- No operation after the producer in the enclosing block may read from a pointer
  that could alias `srcBase` (`rootPointer` checks distinct function
  `BlockArgument`s; any load from the same base or unknown memory-reading op
  causes a conservative bailout — tested by `@bailout_local_read`).

### 3.4 Backward-Slice Hoisting of the Remote Destination Pointer (`collectHoistableSlice`)
In `halo_send_kernel`, the remote ghost pointer (`remote_dst = arena_table[peer] + offset`)
is computed *after* the packing loop. Before redirecting the loop's store
pointer, `collectHoistableSlice` walks the backward def-use slice of
`remote_dst` back to `hoistAnchor` (the earlier of the producer or its base
`tt.splat`):
- Rejects any op with regions, any Aboleth op, or any memory-writing op.
- Allows a `tt.load` (e.g., reading `arena_table[peer]`) only if its
  `rootPointer` is a distinct function `BlockArgument` from every store in or
  between `hoistAnchor` and the load (e.g., `%arg1` `arena_table` vs. `%arg2`
  `arena`).
- Sorts the slice in original block order and moves every op before `hoistAnchor`,
  preserving SSA dominance.

### 3.5 Alignment Safety Without Loop Duplication (`arith.select`) & PTX Ordering
Because Triton's `aboleth.remote(arena_table, peer)` defaults to byte-typed
`!tt.ptr<i8>` with a dynamic byte `offset`, blindly bitcasting to `!tt.ptr<f64>`
would risk a misaligned-address trap if a caller ever passed an unaligned offset:
- **Statically aligned remote pointer** (`elemBytes == 1`, or remote pointee
  bitwidth `≥ elemBytes * 8`, e.g., `!tt.ptr<f64>`): bitcast directly and emit
  **zero** runtime branches or fallback loops (tested by `@single_block_aligned_f64`).
- **Dynamic byte-typed remote pointer** (e.g., `halo_send_kernel`): compute
  `aligned = (ptr_to_int(remote_dst) & (elemBytes - 1)) == 0` once before the
  loop and form:
  ```mlir
  %target_addr = arith.select %aligned, %remote_addr, %src_addr : i64
  %target_ptr  = tt.int_to_ptr %target_addr : i64 -> !tt.ptr<f64>
  ```
  The single packing loop writes to `%target_ptr` (**zero loop duplication**):
  - **Fast path (`aligned == true`, 100% of `halo_send_kernel`):** all 128 threads
    write directly to remote NVLink memory → `ttg.barrier all` (`bar.sync 0`,
    emitted by `QueueLowering` from `producerBarrier`) → skip `scf.if (!aligned)`
    → lane 0 executes `@first st.release.sys`. PTX cumulative release–acquire
    ordering guarantees all 128 threads' remote stores happen-before `bar.sync 0`,
    which happens-before `st.release.sys`, which synchronizes-with the peer's
    `ld.acquire.sys`. **Total barriers = 1 (theoretical minimum).**
  - **Fallback path (`aligned == false`):** all 128 threads pack into local
    aligned `srcBase` → `ttg.barrier all` → lane 0 copies byte-by-byte via
    `emitCopyLoop(..., step=1, i8)` → lane 0 executes `@first st.release.sys`
    (same-thread program order guarantees visibility).
  - If `!publishedBySignal` (a standalone `put` without a trailing `signal`), an
    explicit system fence (`emitCooperativeFence(..., systemFence=true)`) is
    emitted after the `put`.

---

## 4. Before vs. After Compiler Lowering (`halo_send_kernel`)

### 4.1 Lowered TTIR (`halo_send_kernel`, P2P)

**Before (`ABOLETH_PASSES=-p2p-elide-staging`):**
```mlir
L  43: scf.for %j = %c0_i64 to %count_5 step %c1024_i64 : i64 {
L  59:   tt.store %1, %4, %live_27 : tensor<1024x!tt.ptr<f64>>   // 1) Write local HBM staging
L  71: ttg.barrier all                                            // Barrier #1
L  79: scf.if %t_22 {
L  81:   scf.if %t_24 {
L  82:     scf.for %t_26 = %c0_i32 to %t_14 step %c16384_i32 {
L  98:       tt.store %t_40, %t_41, %t_31 : tensor<2048x!tt.ptr<i64>> // 2) Read local HBM -> NVLink
L 100:     bar.sync 0                                             // Barrier #2
L 102:   scf.for %t_25 = %c0_i32 to %t_14 step %c8_i32 { ... }   // 8-byte scalar loop
L 113: scf.for %t_24 = %c0_i32 to %t_14 step %c1_i32 { ... }     // 1-byte fallback loop
L 123: @first st.release.sys.global.L1::no_allocate.b64
```

**After (default `+p2p-elide-staging`):**
```mlir
L  50: scf.for %j = %c0_i64 to %count_5 step %c1024_i64 : i64 {
L  66:   tt.store %1, %4, %live_27 : tensor<1024x!tt.ptr<f64>>   // Direct NVLink store (target=select(aligned, remote, local))
L  72: ttg.barrier all                                            // Single barrier (theoretical minimum)
L  74: scf.if %unaligned {                                        // Never taken on aligned ghost slots
L  75:   scf.for ... step %c1_i32 { tt.store ... : !tt.ptr<i8> }
L  85: @first st.release.sys.global.L1::no_allocate.b64
```

### 4.2 H100 (`sm_90a`, 16-GPU `Bump_2911`) Compiler Scorecard

| Kernel (`sm_90a`, rank 0) | Variant | PTX lines | `atom.*` | `bar.sync` | `st.release.sys` | Stores | **SASS spills** |
|---|---|---:|---:|---:|---:|---:|---:|
| `halo_send_kernel` (P2P, 128 threads) | Before | 756 | 0 | 2 | 1 | 25 | **2** |
| `halo_send_kernel` (P2P, 128 threads) | **After** | **506 (-33%)** | 0 | **1 (-50%)** | 1 | **8 (-68%)** | **0 (eliminated!)** |

---

## 5. Compiler Implementation & Verification

| File | Role |
|---|---|
| `compiler/include/aboleth/Target/TargetPasses.td` | Added `elideStaging` (`elide-staging`, default `false`) option to `AbolethLowerP2PPass`. |
| `compiler/Plugin.cpp` | Parsed `"elide-staging"` in `addLowerP2P`. |
| `compiler/lib/Target/P2P/LowerP2P.cpp` | Implemented `matchStagedProducer`, `verifyExclusiveStaging`, `collectHoistableSlice`, and `tryElideStagedP2PPut` (called from `lowerPostPut`). |
| `python/aboleth/compiler.py` | Added `"p2p-elide-staging": True` to `OPTIMIZATIONS` (automatically hashed into `_pipeline_key()`) and forwarded `"elide-staging"` for `selected == "p2p"`. |
| `test/compiler/lower-p2p-elide-staging.mlir` & `test/compiler/CMakeLists.txt` | Added FileCheck test `ir.lower-p2p.elide-staging` covering `@halo_loop_dynamic_i8`, `@single_block_aligned_f64`, `@bailout_local_read`, and `@bailout_predicated`. |

**Verification:** 174/174 MLIR tests (7/7 `ir.lower-p2p.*` on both `sm_80` and
`sm_90a`), 21/21 Python compiler/cache-key tests, `smoke.p2p-triton`, 4-GPU
`test_exchange.py` (2,000 rounds), 5/5 multi-rank CG/BiCGStab bitwise-equality
tests against NCCL GIN (including `REUSE=4` and `FAKE_LSA=2`), and 100%
`bits=SAME` across all 18 solver runs on 4×A100, 16×H100, and 32×H100.

---

## 6. Experimental Evaluation

![MareNostrum 5 H100 P2P Staging Elision Results](figures/02_p2p_staging_h100_results.svg)

### 6.1 Kernel-Level Halo Speedup & Parity with NCCL GIN (Nsight Systems, H100)

| Benchmark & Scale | Metric | Before (`-p2p-elide-staging`) | After (default) | Speedup / Delta | NCCL GIN Reference (`RESULTS.md` §22) |
|---|---|---:|---:|---:|---:|
| **`Bump_2911` CG (16 H100s)** | P2P `halo_send_kernel` (rank 0) | 41.78 µs | **15.34 µs** | **2.72× (-63.3%)** | — |
| **`Bump_2911` CG (16 H100s)** | Total `kernels: halo` mean (max) | 71.1 (91.6) µs | **44.4 (53.9) µs** | **-37.6% (-41.2% max)** | **44.1 µs (parity!)** |
| **`Bump_2911` BiCGStab (16 H100s)** | P2P `halo_send_kernel` (rank 0) | 49.07 µs | **20.49 µs** | **2.40× (-58.2%)** | — |
| **`Bump_2911` BiCGStab (16 H100s)** | Total `kernels: halo` mean (max) | 171.9 (220.6) µs | **101.5 (130.9) µs** | **-41.0% (-70.4 µs/it)** | **100.5 µs (parity!)** |
| **`Bump_2911` CG (32 H100s)** | P2P `halo_send_kernel` (rank 0) | 14.66 µs | **6.69 µs** | **2.19× (-54.4%)** | — |
| **`Bump_2911` CG (32 H100s)** | Total `kernels: halo` mean (max) | 48.0 (60.6) µs | **36.8 (41.5) µs** | **-23.3% (-31.5% max)** | — |
| **`Bump_2911` BiCGStab (32 H100s)** | P2P `halo_send_kernel` (rank 0) | 19.53 µs | **9.89 µs** | **1.97× (-49.4%)** | — |
| **`Bump_2911` BiCGStab (32 H100s)** | Total `kernels: halo` mean (max) | 98.6 (122.0) µs | **84.7 (95.8) µs** | **-14.1% (-21.5% max)** | — |
| **`Serena` CG (16 H100s)** | P2P `halo_send_kernel` (rank 0) | 11.63 µs | **7.12 µs** | **1.63× (-38.8%)** | — |
| **`Serena` BiCGStab (16 H100s)** | P2P `halo_send_kernel` (rank 0) | 13.35 µs | **7.29 µs** | **1.83× (-45.4%)** | — |
| **`Serena` BiCGStab (32 H100s)** | P2P `halo_send_kernel` (rank 0) | 7.95 µs | **5.93 µs** | **1.34× (-25.4%)** | — |
| **`Serena` BiCGStab (32 H100s)** | Total `kernels: halo` mean (max) | 73.0 (90.3) µs | **59.4 (71.4) µs** | **-18.6% (-20.9% max)** | — |

*(Note: RDMA `halo_send_kernel` on stream 7 remained unchanged at ~26.1–26.5 µs on `Bump_2911` and ~20.2–23.4 µs on `Serena`, confirming 100% of the kernel gain comes from P2P staging elision. Eliminating local HBM staging traffic also reduced contention for concurrent streams, trimming `kernels: dots` by `0.8–1.8 µs` and `kernels: allreduce` by `11.2–12.3 µs` in BiCGStab.)*

### 6.2 End-to-End Same-Node Wall-Time (H100, On Top of Optimization #01)

| Solver & Matrix | 16 H100s Before → After (Job `50903113`) | 32 H100s Before → After (Job `50903772`) | Bits |
|---|---|---|:---:|
| **BiCGStab `-rr` `Serena`** | `167.19 → 163.94 µs/it` (**`-3.25 µs`, `-1.94%`**) | `154.57 → 149.60 µs/it` (**`-4.97 µs`, `-3.21%`**) | SAME |
| **BiCGStab `-rr` `Bump_2911`** | `233.67 → 231.83 µs/it` (**`-1.84 µs`, `-0.79%`**) | `192.16 → 190.33 µs/it` (**`-1.83 µs`, `-0.95%`**) | SAME |
| **BiCGStab `-rr` `Queen_4147`** | `461.22 → 458.48 µs/it` (**`-2.74 µs`, `-0.59%`**) | `267.92 → 264.99 µs/it` (**`-2.93 µs`, `-1.10%`**) | SAME |
| **CG `Serena`** | `75.05 → 75.33 µs/it` (`+0.37%`) | `72.74 → 72.06 µs/it` (**`-0.68 µs`, `-0.93%`**) | SAME |
| CG `Bump_2911` | `112.20 → 111.99 µs/it` (`-0.19%`) | `91.17 → 91.46 µs/it` (`+0.32%`) | SAME |
| CG `Queen_4147` | `223.25 → 223.17 µs/it` (`-0.03%`) | `125.73 → 126.36 µs/it` (`+0.50%`) | SAME |

*(Why does a 2.72× faster P2P `halo_send_kernel` produce larger wall-time gains in BiCGStab (`-1.0%` to `-3.2%`) than CG (`-0.9%`)? In CG, P2P `halo_send_kernel` runs in parallel with both the inner SpMV and the 20–26 µs RDMA `halo_send_kernel`, so once P2P drops below RDMA, RDMA halo and `allreduce2_leaders_kernel` become the critical path. In BiCGStab, two halo exchanges per iteration run alongside `reduce_partials`, `spmv_dot`, and `allreduce`, so cutting 70 µs of redundant HBM traffic directly reduces both halo latency and HBM/SM contention.)*

### 6.3 Local 4×A100 NVLink Verification
- **Isolated `halo_send_kernel` (3 peers × 160 KB = 480 KB/launch):** `40.02 → 36.65 µs/call` (`-8.4%`)
- **`test_exchange.py` (2,000 rounds, 3 peers × 8 KB):** `111.8 → 108.5 µs/round` (`correct`)
- **BiCGStab `-rr` (1,000 iters, bitwise `SAME`):** `Serena` `558.04 → 544.45 µs/it` (`-2.44%`), `Bump_2911` `930.26 → 916.97 µs/it` (`-1.43%`).

---

## 7. Reproducibility Commands

```bash
# 1. Inspect before vs. after Lowered TTIR and scorecard locally
TRANSPORT=auto PASSES=-p2p-elide-staging \
  experiments/cg/ir_analysis/dump_local_ir.sh /tmp/staging-before
TRANSPORT=auto \
  experiments/cg/ir_analysis/dump_local_ir.sh /tmp/staging-after
.venv/bin/python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/staging-before --lowered halo_send_kernel --limit 1
.venv/bin/python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/staging-after  --lowered halo_send_kernel --limit 1

# 2. Run compiler IR tests
.venv/bin/ctest --test-dir build --output-on-failure -j 8 -R '^ir\.lower-p2p'

# 3. Regenerate the SVG figures in this write-up
.venv/bin/python experiments/cg/optimizations/figures/generate_02_figures.py
```
