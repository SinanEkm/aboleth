# Workload-Specific Compiler Optimization Ideas (CG / BiCGStab / HPC)

Captured 2026-12-31 from the MareNostrum 5 audit, manual solver fixes
(`RESULTS.md` section 20), and post-fix 32-GPU Nsight Systems profiles
(`RESULTS.md` section 22).

Most of Aboleth's 20 existing `ABOLETH_PASSES` switches (`python/aboleth/compiler.py`)
target MoE/KV-cache patterns (many sends per kernel to the same peer, structured
loops, record domains); 18 of 20 did not change our CG/BiCGStab kernels. The
five ideas below come directly from measured bottlenecks and manual rewrites
that produced 5–24% speedups in `experiments/cg/`.

---

## 1. Automatic completion-wait sinking (`aboleth.wait` code motion)

- **Evidence:** Hand-sinking `aboleth.wait(token)` across butterfly rounds and
  hoisting `aboleth.wait` out of multi-peer broadcast/all-to-all loops
  (commit `d85d3c9`, `RESULTS.md` section 20) delivered **5–9%** on `split` and
  **14–24%** (up to 48 µs/iter) on `onekernel`.
- **Pass idea:** Using Aboleth's effect analysis (`docs/EFFECT_ANALYSIS.md`),
  automatically sink each `aboleth.wait(tok)` as late as legal—right before the
  source buffer is overwritten, a dependent barrier, or kernel exit—and hoist
  waits out of independent multi-peer fan-out loops.
- **Value:** Lets users write clean, sequential `put + signal + wait` code and
  get overlapped execution automatically without manual token tuples.
- **Where to look:** `docs/EFFECT_ANALYSIS.md`, `python/aboleth/compiler.py`
  (scheduling pass pipeline).

---

## 2. Mixed-transport single-kernel lowering (per-peer P2P + RDMA dispatch)

- **Evidence:** Because an Aboleth kernel compiles for only one backend today
  (`world.compilation(peers=...)`), our multi-node solvers must either:
  - split communication across 2–3 launches (`split`: +2–4 µs inter-stage gaps
    and +4–7 µs extra `cudaGraphLaunch` overhead in section 22's profiles), or
  - route same-node traffic over RDMA loopback (`onekernel`: +4–8 µs slower on
    Serena and Bump).
- **Pass idea:** Support mixed P2P + RDMA peers inside a single compiled kernel
  (via device-function lowering per transport, or static peer-set partitioning
  in the IR so intra-node steps lower to P2P and inter-node steps lower to
  RDMA).
- **Value:** Combines `split`'s fast NVLink intra-node path with `onekernel`'s
  single launch and smaller CUDA graph—benefiting every multi-node HPC solver
  (CG, BiCGStab, stencils, MD).
- **Where to look:** `docs/TIERS.md`, `docs/transport-control.md`,
  `python/aboleth/world.py`, `python/aboleth/compiler.py`.

---

## 3. WQE / doorbell coalescing for `put + signal` (especially under staged submission)

- **Evidence:** Every halo send and reduction round issues `put` followed by
  `signal` to the same peer. On clusters like MareNostrum 5 where GPU doorbell
  mapping is refused (`cudaHostRegister: operation not permitted`), every RDMA
  submission goes through the host staged doorbell agent. In section 22's
  32-GPU traces, 3 butterfly rounds in `allreduce2_leaders_kernel` still take
  25–38 µs (vs ~10–12 µs raw IB RTT floor).
- **Pass idea:**
  - Fuse a dependent `put` + `signal` into one WQE chain with a **single**
    doorbell ring (or `RDMA_WRITE_WITH_IMM` when the signal fits in 32 bits).
  - Coalesce multiple peer submissions within a CTA/loop into a single
    staged-doorbell agent wake-up.
  - Also check the existing `TODO` in `python/aboleth/compiler.py:425`:
    endpoint-descriptor loads are currently emitted per use instead of cached
    per endpoint and hoisted out of loops.
- **Where to look:** `docs/RDMA_ABI.md`, `python/aboleth/compiler.py`,
  `python/aboleth/emit/`.

---

## 4. Compute–communication epilogue/prologue fusion

- **Evidence:** In section 22's 32-GPU Serena CG timeline, tiny glue kernels
  chain sequentially: `dot2_kernel` (2.1 µs) → `reduce2_kernel` (1.2 µs) →
  `allreduce2_gather_kernel` (5.1 µs), and `halo_wait_kernel` (1.4 µs) → outer
  `spmv_dot_kernel` (3.3 µs). Meanwhile `GPU idle` + `cudaGraphLaunch` is
  28–38 µs per iteration—the #1 remaining bottleneck on Serena and Bump.
- **Pass idea:**
  - **Epilogue fusion:** Let the last CTA finishing a reduction/dot kernel
    (using Aboleth's issuer analysis / atomic tile counter) directly issue
    `put_inline + signal` without a separate launch or global-memory round-trip.
  - **Prologue fusion:** Inline `wait_signal` at the start of the consumer
    kernel (e.g., outer `spmv_dot_kernel` or `check_kernel`).
- **Value:** Eliminates launch gaps, global memory traffic for scalars, and
  graph node count (shrinking `cudaGraphLaunch`).
- **Where to look:** `python/aboleth/compiler.py` (`analyze-issuers`),
  `experiments/cg/cg_pipelined_aboleth.py`, `experiments/cg/bicgstab_pipelined_aboleth.py`.

---

## 5. Chunked pack-and-put pipelining for large halos (`heart12` / FEM / MD)

- **Evidence:** `halo_send_kernel` currently packs an entire neighbor's border
  into the staging buffer, synchronizes, and only then issues a single
  `aboleth.put`. For small matrices this is fine, but for large halos
  (`heart12` at 32–256 GPUs, 3D stencils, molecular dynamics) GPU gather/pack
  and NIC DMA serialize.
- **Pass idea:** Tile the pack loop into chunks (e.g., 16–64 KB) and emit an
  asynchronous `aboleth.put` as soon as each chunk is packed, issuing one final
  `aboleth.signal` after the last chunk.
- **Value:** Overlaps memory-bandwidth-bound packing with NIC transfer; pairs
  naturally with `endpoint-fanout` (`HANDOFF.md` item 4) at high GPU counts.
- **Where to look:** `experiments/cg/cg_pipelined_aboleth.py` (`halo_send_kernel`),
  `experiments/cg/bicgstab_pipelined_aboleth.py`, `python/aboleth/compiler.py`
  (`endpoint-fanout`).

---

## Bonus: Checking why existing passes didn't match

Before writing brand-new passes, audit why existing ones did not fire on our
kernels:
- `forward-inline-payloads` (`python/aboleth/compiler.py:87`) already exists,
  yet BiCGStab's 8/16-byte `tl.store` + `aboleth.put` was not automatically
  promoted to `put_inline`.
- `coalesce-submissions` / `share-producer-fence` / `order-publications` did
  not fire on our `static_range` communication loops.
Relaxing pattern-matching preconditions on existing passes may deliver wins
with far less code.
