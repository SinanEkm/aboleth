# Optimization #01: P2P Release-Store Signal & Wide Inline Stores

**Status:** Implemented, verified (bitwise `SAME` across 4×A100, 16×H100, and 32×H100), enabled by default.  
**Compiler switches:** `p2p-release-store`, `p2p-wide-inline` (disable for A/B benchmarking via `ABOLETH_PASSES=-p2p-release-store,-p2p-wide-inline`).  
**Origin:** Idea #10 in [`../OPTIMIZATION_IDEAS.md`](../OPTIMIZATION_IDEAS.md).

---

## 1. Executive Summary

In multi-node hierarchical Krylov reductions (pipelined CG and pipelined
BiCGStab) and intra-node halo exchanges over NVLink, Aboleth's P2P lowering pass
(`AbolethLowerP2PPass`) previously lowered every CUDA P2P `aboleth.signal` to
`tt.atomic_rmw exch, release, sys` and split every `aboleth.put_inline` payload
into 32-bit `tt.store : !tt.ptr<i32>` instructions.

Because `tt.atomic_rmw` returns the previous remote value, NVLink had to execute
a **round-trip read-modify-write** per peer, and Triton's scalar-atomic lowering
wrapped every `tt.atomic_rmw` in a shared-memory broadcast and **`bar.sync 0`**,
serializing multi-peer NVLink broadcasts (e.g., 3 atomics + 3 CTA barriers + 12
32-bit stores just to broadcast 16 bytes to 3 same-node H100s).

We replace this with two orthogonal, toggleable P2P lowering optimizations:
1. **`p2p-release-store` (`--release-store-signal`):** Lowers P2P
   `aboleth.signal` to a one-way posted PTX release store
   (`@first st.release.sys.global.L1::no_allocate.b64`), eliminating both the
   NVLink atomic round-trip and Triton's per-atomic `bar.sync 0` while
   preserving the exact PTX release–acquire memory ordering.
2. **`p2p-wide-inline` (`--wide-inline-stores`):** Emits direct 64-bit
   `tt.store : !tt.ptr<i64>` instructions for 8-byte-aligned P2P inline
   destinations (`!tt.ptr<i64>` / `!tt.ptr<f64>`), halving remote payload store
   instructions while safely falling back to 32-bit/narrow stores on unaligned
   or byte-typed pointers.

**Headline Impact (MareNostrum 5 H100, `sm_90a`, 32 GPUs / 8 nodes, bitwise `SAME`):**
- **P2P broadcast kernel (`allreduce2_broadcast_kernel` / `reduce_broadcast_kernel`):**
  `-19.1%` CG (`8.22 → 6.65 µs`), `-15.2%` BiCGStab (`8.90 → 7.55 µs`).
- **P2P gather kernel (`allreduce2_gather_kernel` / `reduce_gather_kernel`):**
  `-15.3%` CG (`3.85 → 3.26 µs`), `-13.8%` BiCGStab (`3.76 → 3.24 µs`).
- **P2P halo send (`halo_send_kernel`, stream 163):** `-22.1%` (`6.8 → 5.3 µs`).
- **End-to-end solver wall-time (32 H100s, same nodes):**
  - CG `Serena`: `75.68 → 74.22 µs/it` (**`-1.46 µs/it`, `-1.93%`**; ablation shows
    both sub-passes contribute additively: `-0.87 µs` release-store + `-0.61 µs`
    wide-inline).
  - BiCGStab `-rr` `Serena`: `157.72 → 154.89 µs/it` (**`-2.83 µs/it`, `-1.80%`**).
  - CG `Bump_2911`: `94.33 → 93.14 µs/it` (**`-1.18 µs/it`, `-1.25%`**).

![Before vs. After P2P Broadcast Protocol](figures/01_p2p_protocol_before_after.svg)

---

## 2. Motivation & Discovery

The bottleneck was discovered by combining **Nsight Systems per-kernel timelines**
with our **Aboleth IR/PTX/SASS compiler scorecard**
([`../ir_analysis/inspect_aboleth_ir.py`](../ir_analysis/inspect_aboleth_ir.py))
on MareNostrum 5 (16 and 32 H100s):

1. **Profiler anomaly:** On 16- and 32-GPU H100 traces (`RESULTS.md` section 22),
   the intra-node NVLink broadcast kernel (`allreduce2_broadcast_kernel` in CG,
   `reduce_broadcast_kernel` in BiCGStab) took **8.2–13.4 µs per call**
   (summing to ~25 µs/iter across BiCGStab's 2–3 reductions) despite sending
   only **16–24 bytes** to **3 same-node NVLink peers** (a 1-warp kernel whose
   NVLink transfer floor is ~1–2 µs).
2. **Compiler scorecard confirmation:** Running `inspect_aboleth_ir.py` on the
   H100 `sm_90a` dumps immediately flagged `P2P(EXCH)` on every P2P sender
   kernel: `allreduce2_broadcast_kernel` contained **`atm = 3`**, **`bar = 3`**,
   and **`13` scalar stores** (12× 32-bit payload stores + 1 epoch counter
   update). Inspecting its Lowered TTIR (`--lowered`) exposed the exact code
   pattern in 15 lines.

---

## 3. Root Cause & Memory-Model Correctness Analysis

### 3.1 Why `tt.atomic_rmw exch` Was Expensive (and Unnecessary)

Before this optimization, `lowerPostSignal` in `LowerP2P.cpp` emitted:

```mlir
%old = tt.atomic_rmw exch, release, sys, %flag_ptr, %epoch : (!tt.ptr<i64>, i64) -> i64
```

Even though the return value `%old` was **immediately discarded**, using
`tt.atomic_rmw` triggered two hidden costs:

1. **Hardware (NVLink round-trip):** `atom.global.sys.release.exch.b64` is a
   read-modify-write atomic returning a register result (`%old`). Across NVLink,
   the requesting SM cannot retire the dependent sequence without receiving the
   remote memory controller's response.
2. **Compiler (Triton scalar-atomic broadcast):** Because `tt.atomic_rmw`
   produces a scalar SSA value visible to all threads in the CTA, Triton's
   LLVM/PTX lowering implements it as:
   - lane 0 executes `atom.global.sys.release.exch.b64`,
   - lane 0 writes `%old` to shared memory (`st.shared::cta.b64`),
   - **all threads synchronize at `bar.sync 0`**,
   - all threads read `%old` back from shared memory (`ld.shared.b64`).

   In a 3-peer broadcast loop, this inserted **3 NVLink atomic round-trips and 3
   CTA barriers**, strictly serializing peer 1 → peer 2 → peer 3.

### 3.2 PTX Memory-Model Proof: Why One-Way `st.release.sys` Is Equally Reliable

Replacing `atom.release.sys.exch` with a posted release store:

```ptx
@first st.release.sys.global.L1::no_allocate.b64 [%flag_ptr], %epoch;
```

**does not weaken ordering or reliability** under the PTX memory consistency
model (PTX ISA, Memory Consistency Model — Release/Acquire patterns):

- **Release–Acquire synchronization:** On the receiving GPU, `aboleth.wait_signal`
  spins on `ld.acquire.sys.global.L1::no_allocate.u64`. In PTX, a
  `st.release.sys` on GPU A that is observed by a `ld.acquire.sys` on GPU B
  establishes the exact same **system-scope synchronizes-with (`happens-before`)
  edge** as `atom.release.sys.exch`. Every store preceding `st.release.sys` in
  program order on the releasing thread (and every store preceding a CTA barrier
  observed by that thread) is guaranteed to be globally visible to GPU B before
  GPU B reads the payload after its acquire load succeeds.
- **Case 1 — Inline / scalar P2P payloads (`allreduce2_broadcast_kernel`,
  `allreduce2_gather_kernel`, small `<256 B` `put`):** We verified in the
  emitted PTX (`sm_80` and `sm_90a`) that Triton predicates every scalar
  `tt.store` on `(warpId | laneId) == 0` (i.e., strictly `tid == 0`, even when
  `num_warps > 1`). Because **the exact same thread (`tid == 0`)** executes both
  the payload stores (`st.global.b64`) and `@first st.release.sys`, PTX
  single-thread program order guarantees every payload store happens-before the
  release store with **zero `bar.sync`**.
- **Case 2 — Cooperative multi-warp P2P payloads (`halo_send_kernel`, `≥256 B`
  `put`):** All 128 threads cooperatively copy chunks of the halo buffer over
  NVLink, then `lowerPostPut` emits `emitCooperativeFence(..., systemFence=false)`
  which inserts **`bar.sync 0`**. Thread 0 then executes `@first st.release.sys`.
  By PTX cumulativity, all 128 threads' stores happen-before `bar.sync 0`, which
  happens-before thread 0's `st.release.sys`, which synchronizes-with the peer's
  `ld.acquire.sys`.
- **Consistency with the rest of Aboleth:** `emit::releaseStore64` already
  existed in `compiler/include/aboleth/Target/TritonEmit.h` and was already used
  by RDMA, Proxy, EFA, AMD HIP P2P, and Aboleth's own Tier-1 P2P device library
  (`test/python/test_tier1.py:223`). Only Tier-2 CUDA P2P in `LowerP2P.cpp` was
  still using `tt.atomic_rmw exch`.

### 3.3 Why Inline Payloads Were Split into 32-Bit Stores (and Alignment Safety)

`aboleth.put_inline` is shared across transports. On mlx5 RDMA, inline WQE
segments pack payloads as 32-bit big-endian/little-endian words
(`emit::packInlinePayload`), so `lowerPostInline` in `LowerP2P.cpp` reused that
32-bit word packer verbatim. Writing 2 `float64` values (16 bytes) therefore
emitted bit-shifting + truncation + **4× 32-bit `st.global.b32`** transactions
per peer (12 stores across 3 peers).

Over NVLink P2P, there is no WQE format — the GPU writes directly to remote
memory. However, emitting 64-bit `st.global.b64` requires **8-byte address
alignment** (an unaligned `st.global.b64` triggers a misaligned-address trap on
CUDA GPUs). Therefore, `p2p-wide-inline` checks the destination pointer's MLIR
pointee type:
- If the destination pointer has pointee width `≥ 64` bits (`!tt.ptr<i64>` or
  `!tt.ptr<f64>`), CUDA's type alignment guarantees 8-byte alignment:
  - Fast path: if every inline value is `i64` and `payloadBytes == values.size() * 8`,
    emit `emit::store64` directly per value with zero bit-packing.
  - General aligned path (e.g., mixed `i32`/`f64` values): combine consecutive
    32-bit words into 64-bit `store64` pairs while `remaining >= 8`, handling
    any 4/2/1-byte tail with narrower stores.
- If the destination pointer is byte- or 32-bit-typed (`!tt.ptr<i8>`,
  `!tt.ptr<i32>`), alignment is not proven 8-byte, so it safely falls back to
  the existing 32-bit / narrow store path.

---

## 4. Before vs. After Compiler Lowering

### 4.1 Lowered TTIR (`allreduce2_broadcast_kernel`, per peer)

**Before (`ABOLETH_PASSES=-p2p-release-store,-p2p-wide-inline`):**
```mlir
tt.store %t_15, %t_9  : !tt.ptr<i32>
tt.store %t_16, %t_11 : !tt.ptr<i32>
tt.store %t_17, %t_12 : !tt.ptr<i32>
tt.store %t_18, %t_14 : !tt.ptr<i32>
%s_19 = tt.atomic_rmw exch, release, sys, %s_8, %use_3 : (!tt.ptr<i64>, i64) -> i64
```

**After (default `+p2p-release-store,+p2p-wide-inline`):**
```mlir
tt.store %t_3, %t_4 : !tt.ptr<i64>
tt.store %t_7, %t_5 : !tt.ptr<i64>
%s_8 = tt.elementwise_inline_asm
  "{ .reg .pred first; .reg .u32 tid; mov.u32 tid, %tid.x; setp.eq.u32 first, tid, 0; mov.b64 $0, $2; @first st.release.sys.global.L1::no_allocate.b64 [$1], $2; }"
  {constraints = "=l,l,l", packed_element = 1 : i32, pure = false}
  %s_6, %use_1 : !tt.ptr<i64>, i64 -> i64
```

### 4.2 H100 (`sm_90a`, 16-GPU Serena) Instruction Scorecard Comparison

| Kernel (`sm_90a`) | Variant | `atom.*` | `bar.sync` | `st.release.sys` | Scalar stores |
|---|---|---:|---:|---:|---:|
| CG `allreduce2_broadcast_kernel` (rank 0, 3 peers) | Before → **After** | 3 → **0** | 3 → **0** | 0 → **3** | 13 → **7** |
| CG `allreduce2_gather_kernel` (rank 1, 1 peer) | Before → **After** | 1 → **0** | 1 → **0** | 0 → **1** | 4 → **2** |
| BiCGStab `reduce_broadcast_kernel` (1-double, rank 0) | Before → **After** | 3 → **0** | 3 → **0** | 0 → **3** | 7 → **4** |
| BiCGStab `reduce_broadcast_kernel` (2-double, rank 0) | Before → **After** | 3 → **0** | 3 → **0** | 0 → **3** | 13 → **7** |
| BiCGStab `reduce_gather_kernel` (2-double, rank 1) | Before → **After** | 1 → **0** | 1 → **0** | 0 → **1** | 4 → **2** |
| CG / BiCGStab `halo_send_kernel` (P2P, 128 threads) | Before → **After** | 1 → **0** | 3 → **2** | 0 → **1** | 25 → 25 |

---

## 5. Compiler Implementation Architecture

| File | Role |
|---|---|
| `compiler/include/aboleth/Target/TargetPasses.td` | Added `releaseStoreSignal` (`release-store-signal`, default `false`) and `wideInlineStores` (`wide-inline-stores`, default `false`) TableGen options to `AbolethLowerP2PPass`. Keeping C++ defaults `false` preserves backward compatibility for existing standalone `aboleth-opt` IR tests. |
| `compiler/Plugin.cpp` | Extended `addLowerP2P` to parse optional named flags `"release-store-signal"` and `"wide-inline-stores"` in `args[3..]` (failing loudly on unknown flags) while preserving positional `args[0..2]`. |
| `compiler/lib/Target/P2P/LowerP2P.cpp` | Updated `lowerPostSignal(..., bool releaseStoreSignal)` to call `emit::releaseStore64(..., /*firstLaneOnly=*/!detached)` and `lowerPostInline(..., bool wideInlineStores)` to emit direct `emit::store64` for 8-byte-aligned destinations (`>= 64`-bit pointee type) with safe fallback for unaligned/byte pointers. |
| `python/aboleth/compiler.py` | Added `"p2p-release-store": True` and `"p2p-wide-inline": True` to `OPTIMIZATIONS` and forwarded them to `add_aboleth_lower_p2p` when `selected == "p2p"`. Because `_pipeline_key()` hashes `OPTIMIZATIONS`, `ABOLETH_PASSES`, and `libAbolethPlugin.so`, Triton's disk/memory cache automatically separates baseline and optimized artifacts. |
| `test/compiler/lower-p2p-release-store.mlir` & `test/compiler/CMakeLists.txt` | Added FileCheck test `ir.lower-p2p.release-store` verifying (1) `@pair_i64` emits direct `tt.store : !tt.ptr<i64>` + `@first st.release.sys.global.L1::no_allocate.b64` with zero `tt.atomic_rmw` and zero `!tt.ptr<i32>`, and (2) `@unaligned_i8` falls back safely to `!tt.ptr<i32>` while still using `st.release.sys`. |
| `experiments/python/aboleth_p2p_triton.py` | Updated `smoke.p2p-triton` to verify `st.release.sys.global.L1::no_allocate.b64` (and absence of `tt.atomic_rmw`) when `p2p-release-store` is enabled, while keeping the `atom.global.sys.release.exch.b64` check when disabled, and verifying `last_store < copy_barrier < publication` in both modes. |

### Verification Suite
- **MLIR/FileCheck compiler suite:** 173/173 passed (`ctest --test-dir build -R '^ir\.'`), plus 6/6 P2P IR tests on MareNostrum 5 H100 (`sm_90a`).
- **Python compiler / cache-key / Tier-1 / device-library tests:** 74/74 passed (`test_pipeline_key.py`, `test_compilation_surface.py`, `test_tier1.py`, `test_device_library.py`).
- **P2P GPU smoke tests:** `smoke.p2p-triton` passed both with default passes and with `ABOLETH_PASSES=-p2p-release-store`; `hardware.backend-p2p` and `hardware.pingpong-p2p` passed; 4-GPU `test_exchange.py` (2,000 rounds) passed.
- **Bitwise solver equivalence:** All multi-rank CG (`test_cg_pipelined_aboleth.py`) and BiCGStab (`test_bicgstab_pipelined_aboleth.py`) tests matched NCCL GIN bit-for-bit, and every A/B benchmark across 4×A100, 16×H100, and 32×H100 verified `np.array_equal(x_before, x_after)` and `np.array_equal(history_before, history_after)` (`bits=SAME`).

---

## 6. Experimental Evaluation

![MareNostrum 5 32-GPU H100 Kernel Latency and End-to-End Ablation](figures/01_p2p_h100_results.svg)

### 6.1 MareNostrum 5 H100 — 32 GPUs (8 Nodes, Job `50890360`)

Same-node A/B comparison (10,000 iterations for CG, 1,000 iterations for
BiCGStab `-rr`, identical `spmv-configs.json`, CUDA graphs, split hierarchical
allreduce):

| Solver & Matrix (32 H100s) | Before (`µs/it`) | After (`µs/it`) | Delta | Bits |
|---|---:|---:|---:|:---:|
| **CG `Serena`** | 75.68 | **74.22** | **-1.46 µs (-1.93%)** | SAME |
| **BiCGStab `-rr` `Serena`** | 157.72 | **154.89** | **-2.83 µs (-1.80%)** | SAME |
| **CG `Bump_2911`** | 94.33 | **93.14** | **-1.18 µs (-1.25%)** | SAME |
| BiCGStab `-rr` `Bump_2911` | 196.39 | 196.29 | -0.10 µs (-0.05%) | SAME |
| CG `Queen_4147` | 125.86 | 125.74 | -0.12 µs (-0.09%) | SAME |
| BiCGStab `-rr` `Queen_4147` | 268.57 | 267.91 | -0.66 µs (-0.25%) | SAME |

**Ablation on `Serena` (32 H100s, same 8 nodes):**

| Configuration | CG (`µs/it`) | CG Delta | BiCGStab `-rr` (`µs/it`) | BiCGStab Delta |
|---|---:|---:|---:|---:|
| Baseline (`-p2p-release-store,-p2p-wide-inline`) | 75.68 | — | 157.72 | — |
| `+p2p-wide-inline` only (`-p2p-release-store`) | 75.07 | -0.61 µs (-0.81%) | 156.60 | -1.12 µs (-0.71%) |
| `+p2p-release-store` only (`-p2p-wide-inline`) | 74.81 | -0.87 µs (-1.15%) | 154.57 | -3.15 µs (-2.00%) |
| **Both combined (default)** | **74.22** | **-1.46 µs (-1.93%)** | **154.89** | **-2.83 µs (-1.80%)** |

**Nsight Systems Per-Kernel Breakdown (`Serena`, 32 H100s, 500 iters, node-level CUDA graph trace):**

| Kernel | Before (`µs`) | After (`µs`) | Delta |
|---|---:|---:|---:|
| CG `allreduce2_broadcast_kernel` (rank 0, 3 peers) | 8.22 | **6.65** | **-1.57 µs (-19.1%)** |
| CG `allreduce2_gather_kernel` (rank 1, 1 peer) | 3.85 | **3.26** | **-0.59 µs (-15.3%)** |
| CG `halo_send_kernel` P2P (iter 100, stream 163) | 6.80 | **5.30** | **-1.50 µs (-22.1%)** |
| CG total `kernels: allreduce` (mean over 32 ranks) | 52.1 | **50.4** | **-1.7 µs (-3.3%)** |
| BiCGStab `reduce_broadcast_kernel` (rank 0, ×2–3/it) | 8.90 | **7.55** | **-1.35 µs (-15.2%)** |
| BiCGStab `reduce_gather_kernel` (rank 1, ×2–3/it) | 3.76 | **3.24** | **-0.52 µs (-13.8%)** |

### 6.2 MareNostrum 5 H100 — 16 GPUs (4 Nodes, Job `50889776`)

| Solver & Matrix (16 H100s) | Before (`µs/it`) | After (`µs/it`) | Delta | Bits |
|---|---:|---:|---:|:---:|
| CG `Serena` | 74.57 | 74.24 | -0.33 µs (-0.44%) | SAME |
| BiCGStab `-rr` `Serena` | 165.66 | 164.53 | **-1.14 µs (-0.69%)** | SAME |
| CG `Bump_2911` | 112.33 | 112.22 | -0.11 µs (-0.10%) | SAME |
| BiCGStab `-rr` `Bump_2911` | 235.86 | 234.80 | **-1.06 µs (-0.45%)** | SAME |
| CG `Queen_4147` | 223.03 | 223.19 | +0.16 µs (+0.07%) | SAME |
| BiCGStab `-rr` `Queen_4147` | 460.41 | 460.52 | +0.11 µs (+0.02%) | SAME |

Kernel-level Nsight Systems measurements on 16-GPU `Serena` showed the **exact
same ~15–20% per-kernel reduction** (`allreduce2_broadcast_kernel`: `8.63 → 6.89 µs`,
`-20.2%`; `allreduce2_gather_kernel`: `3.80 → 3.17 µs`, `-16.6%`; CG total
`kernels: allreduce`: `48.9 → 45.5 µs`, `-3.4 µs`).

**Critical-Path vs. Overlap Insight (why 32 GPUs gained 4.4× more wall-time than 16 GPUs):**
In pipelined CG, the allreduce runs concurrently with the local SpMV on a
high-priority side stream:
- At **16 GPUs**, `Serena` SpMV takes `49.2 µs` mean (`58.1 µs` max rank),
  which overlaps the `48.9 → 45.5 µs` allreduce. Almost all of the `-3.4 µs`
  allreduce speedup was hidden in the overlap shadow of SpMV (`-0.33 µs` wall-time).
- At **32 GPUs**, `Serena` SpMV shrinks to `16.6 µs` and finishes ~30 µs
  *before* `allreduce2_broadcast_kernel` starts. The broadcast sits 100% exposed
  on the critical path, so its `-1.57 µs` drop translates directly into `-1.46 µs`
  wall-time savings (and `-2.83 µs` on BiCGStab across its multiple reductions).

### 6.3 Local 4×A100 NVLink Verification (Single Node)

| Benchmark (4×A100 NVLink) | Before (`µs/it`) | After (`µs/it`) | Delta | Bits |
|---|---:|---:|---:|:---:|
| CG `poisson3d:32` flat (latency-exposed) | 49.28 | **48.16** | **-1.12 µs (-2.28%)** | SAME |
| CG `poisson3d:32` `FAKE_LSA=2` | 54.81 | **54.03** | **-0.78 µs (-1.43%)** | SAME |
| BiCGStab `-rr` `Serena` (1k iters) | 558.54 | **540.73** | **-17.81 µs (-3.19%)** | SAME |
| BiCGStab `-rr` `Bump_2911` (1k iters) | 938.29 | **928.18** | **-10.11 µs (-1.08%)** | SAME |
| CG `Serena` / `Bump` / `Queen` (SpMV-bound, 256–1038 µs/it) | 256–1038 | 257–1040 | +0.07% to +0.26% | SAME |

---

## 7. Reproducibility Commands

```bash
# 1. Inspect before vs. after Lowered TTIR and scorecard locally
TRANSPORT=auto PASSES=-p2p-release-store,-p2p-wide-inline \
  experiments/cg/ir_analysis/dump_local_ir.sh /tmp/p2p-before
TRANSPORT=auto \
  experiments/cg/ir_analysis/dump_local_ir.sh /tmp/p2p-after
.venv/bin/python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/p2p-before --lowered allreduce2_broadcast_kernel --limit 2
.venv/bin/python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/p2p-after  --lowered allreduce2_broadcast_kernel --limit 2

# 2. Run compiler IR + P2P smoke tests
.venv/bin/ctest --test-dir build --output-on-failure -j 8 -R '^ir\.lower-p2p'
.venv/bin/ctest --test-dir build --output-on-failure -R '^smoke\.p2p-triton$'
ABOLETH_PASSES=-p2p-release-store .venv/bin/ctest --test-dir build --output-on-failure -R '^smoke\.p2p-triton$'

# 3. Regenerate the SVG figures in this write-up
.venv/bin/python experiments/cg/optimizations/figures/generate_01_figures.py
```

---

## 8. Remaining Headroom & Follow-Up

Even with `atom.exch` and `bar.sync` eliminated, `allreduce2_broadcast_kernel`
still takes **6.65 µs** on an idle H100 at 32 GPUs because the 3-peer loop emits
**3 back-to-back `st.release.sys` instructions**, triggering three separate
system-scope L2/NVLink release drains. Hoisting all three peers' `put_inline`
stores ahead of a **single shared `fence.acq_rel.sys`** followed by three
relaxed `st.relaxed.sys.global.L1::no_allocate.b64` flag writes (tracked as
**Idea #12** in [`../OPTIMIZATION_IDEAS.md`](../OPTIMIZATION_IDEAS.md)) is a
direct follow-up to cut 3 system-scope drains down to 1.
