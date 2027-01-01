# Workload-Specific Compiler Optimization Ideas (CG / BiCGStab / HPC)

Captured 2026-12-31 from the MareNostrum 5 audit, manual solver fixes
(`RESULTS.md` section 20), and post-fix 32-GPU Nsight Systems profiles
(`RESULTS.md` section 22).

## How to reproduce and inspect locally

All analysis scripts and full usage documentation live in
`experiments/cg/ir_analysis/` (see `ir_analysis/README.md`):

```bash
# 1. Dump Scheduled TTIR, Lowered TTIR, PTX, and SASS locally on 4 GPUs
#    (defaults: SOLVER=cg TRANSPORT=rdma REDUCE=split FAKE_LSA=2)
experiments/cg/ir_analysis/dump_local_ir.sh /tmp/aboleth-ir-dump

#    Or inspect P2P lowering locally:
TRANSPORT=auto experiments/cg/ir_analysis/dump_local_ir.sh /tmp/aboleth-ir-p2p

# 2. Inspect any local or MN5 dump without reading raw PTX:
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-dump
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-dump --scheduled allreduce2_leaders_kernel
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-dump --lowered allreduce2_leaders_kernel
python experiments/cg/ir_analysis/inspect_aboleth_ir.py /tmp/aboleth-ir-dump --ptx allreduce2_leaders_kernel

# 3. Reproduce multi-node H100 dumps + Nsight Systems profiles on MareNostrum 5:
#    sbatch --nodes=4 --ntasks-per-node=4 --output=$LOGS/%x-%j.out \
#      --export=ALL,GPUS=16 ir_analysis/profile_dump_aboleth.sbatch
#    Then analyse exported profiles with:
#      python profiling/pipelined_profile.py <dir> [--timeline aboleth-nodes 0]
#      python profiling/bicgstab_profile.py  <dir> [--timeline aboleth-nodes-rr 0]
```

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

## 3. WQE / doorbell lowering for `put + signal` (especially under staged submission)

- **Evidence:** Every halo send and reduction round issues `put` followed by
  `signal` to the same peer. On clusters like MareNostrum 5 where GPU doorbell
  mapping is refused (`cudaHostRegister: operation not permitted`), every RDMA
  submission goes through the host staged doorbell agent. In section 22's
  32-GPU traces, 3 butterfly rounds in `allreduce2_leaders_kernel` still take
  25–38 µs (vs ~10–12 µs raw IB RTT floor).
- **What the scheduled TTIR dump showed (2026-12-31):** Aboleth **already**
  batches `put` + `signal` into one `aboleth.submit {batchSize = 2}` (one
  doorbell ring per peer/round):
  ```mlir
  %17 = aboleth.post_inline %7, %16, [%14, %15], %true : (!aboleth.endpoint, !aboleth.remote_region, i64, i64, i1) -> !aboleth.token
  %20 = aboleth.post_signal %7, %19, %2, %17 : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
  %21 = aboleth.submit %7, %17, %20 {batchSize = 2 : i32} : (!aboleth.endpoint, !aboleth.token, !aboleth.token) -> !aboleth.token
  ```
  The real per-round overhead found in PTX is instead the **RDMA Atomic CAS
  (`0x11`)** used for `signal` (Idea 6 below), **per-round CQE polling + CQ
  doorbell** (Idea 7), and **multi-CTA ticket locks** on single-CTA endpoints
  (Idea 8).
- **Remaining pass ideas:**
  - Coalesce multiple peer submissions within a CTA/loop into a single
    staged-doorbell agent wake-up.
  - Check the existing `TODO` in `python/aboleth/compiler.py:425`:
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

---

# PTX-Level Findings from Lowered RDMA Kernels (2026-12-31)

Inspected by dumping scheduled TTIR, PTX, and SASS on 4×A100 (`sm_80`) using
the exact staged RDMA lowering path used on MareNostrum 5:

```bash
TRITON_CACHE_DIR=/tmp/aboleth_cache_rdma \
TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=/tmp/aboleth_dump_rdma \
ABOLETH_DUMP_SCHEDULED_TTIR=1 \
ABOLETH_CG_TRANSPORT=rdma ABOLETH_RDMA_SUBMIT=staged ABOLETH_CG_FAKE_LSA=2 \
  .venv/bin/torchrun --standalone --master-addr=127.0.0.1 --nproc-per-node 4 \
  experiments/cg/cg_pipelined_aboleth.py poisson2d:24 --partition slabs \
  --maxiter 5 --tol 0 --out /tmp/aboleth_dump_out
```

**Confirmed already working well in PTX/SASS:**
- **0 register spills** (`LDL`/`STL` = 0 in both `allreduce2_leaders_kernel.sass`
  and `halo_send_kernel.sass`).
- **0 heavy `membar.sys` / `fence.sys` instructions** (uses `st.relaxed.sys`,
  `st.release.gpu`, `ld.acquire.sys`).
- **`put` + `signal` batched into 1 `aboleth.submit {batchSize = 2}`** (1
  doorbell ring per peer/round).

---

## 6. `aboleth.signal` lowers to an RDMA Atomic Compare-And-Swap (`0x11`)

- **Finding:** Every `aboleth.signal(ep, rflags, use, after=t)` in CG and
  BiCGStab emits an `MLX5_OPCODE_ATOMIC_CS` (opcode `0x11` = `285212672` in
  big-endian control word; see `write_atomic_signal` in
  `include/aboleth/Target/RdmaDevice.cuh:338-375`).
- **Why:** Per `docs/RDMA_ABI.md:49-56`, because our arena is registered with
  relaxed ordering (for bulk halo bandwidth), `plan-publication` uses a
  same-QP remote PCIe atomic CAS (plus an 8-byte atomic reply packet back to
  the sender) so the signal cannot bypass prior writes—even for a 16-byte
  `put_inline` reduction.
- **Optimization ideas:**
  1. Register a small **strictly-ordered reduction buffer** so
     `plan-publication` lowers `signal` to a cheap 8-byte inline RDMA `WRITE`
     instead of an RDMA Atomic CAS.
  2. **Fused payload+flag `put_inline`:** for small contiguous reductions
     (`[v0, v1, epoch]` = 24 bytes), emit **one 24-byte `put_inline` WQE**
     instead of two 64-byte WQEs, eliminating the second WQE and the remote
     PCIe atomic altogether.
- **Relevant PTX (`allreduce2_leaders_kernel.ptx`, lines 280–376):**
  ```ptx
  	.loc	1 396 13                        // cg_pipelined_aboleth.py:396:13 (aboleth.signal)
  	add.s64 	%rd4, %rd1, 1;
  	add.s64 	%rd52, %rd32, 88;               // endpoint.atomic_result_lkey
  	ld.global.nc.b64 %rd51, [%rd52];
  	add.s64 	%rd74, %rd122, 32;              // atomic result sink address
  	and.b64 	%rd75, %rd71, %rd4;
  	mad.lo.s64 	%rd53, %rd75, %rd73, %rd31;     // WQE #2 slot address
  	cvt.u32.u64 	%r33, %rd4;
  	and.b32 	%r34, %r33, 65280;
  	shl.b32 	%r35, %r33, 16;
  	and.b32 	%r36, %r35, 16711680;
  	or.b32 	%r37, %r34, %r36;
  	or.b32 	%r13, %r37, 285212672;          // 0x11000000 = MLX5_OPCODE_ATOMIC_CS (be32)
  	...
  	@%p13 st.global.b32 [ %rd53 + 0 ], { %r13 };  // ctrl.opmod_idx_opcode (0x11)
  	@%p13 st.global.b32 [ %rd54 + 0 ], { %r6 };   // ctrl.qpn_ds (ds = 4)
  	@%p13 st.global.b32 [ %rd55 + 0 ], { %r14 };  // ctrl.signature_dci_fm (0x08000000 = CQE)
  	@%p13 st.global.b32 [ %rd56 + 0 ], { %r7 };   // 0
  	@%p13 st.global.b64 [ %rd58 + 0 ], { %rd57 }; // remote flag addr (be64)
  	@%p13 st.global.b32 [ %rd59 + 0 ], { %r15 };  // remote rkey (be32)
  	@%p13 st.global.b32 [ %rd60 + 0 ], { %r7 };   // 0
  	// Atomic segment: swap = use (epoch), compare = use - 1
  	@%p13 st.global.b64 [ %rd62 + 0 ], { %rd61 }; // swap_add = be64(epoch)
  	@%p13 st.global.b64 [ %rd64 + 0 ], { %rd63 }; // compare  = be64(epoch - 1)
  	// Data segment: 8-byte atomic reply sink on sender
  	@%p13 st.global.b32 [ %rd65 + 0 ], { %r14 };  // byte_count = be32(8)
  	@%p13 st.global.b32 [ %rd66 + 0 ], { %r16 };  // atomic_result_lkey (be32)
  	@%p13 st.global.b64 [ %rd68 + 0 ], { %rd67 }; // atomic_result_sink addr (be64)
  ```

---

## 7. [IMPLEMENTED] Full CQE poll + `%clock64` timeout + CQ doorbell on every `put_inline` round

- **Status:** **Implemented and verified** (`rdma-lazy-inline-cqe`, enabled by
  default in `AbolethLowerRDMAPass` and `python/aboleth/compiler.py`, with
  per-endpoint `cq_producer` ticket serialization in word 5 of
  `completion_consumer`, default stride `128` WQE slots = 1 cumulative CQE
  every 64 two-WQE sends, dead trailing `bar.sync 0` elision, and single
  `st.release.gpu` handoff). Full write-up, deadlock-freedom proof, stride
  ablation (`32` vs `128`), 16/32-GPU H100 results, and SVG figures in
  [`optimizations/04_rdma_lazy_inline_cqe.md`](optimizations/04_rdma_lazy_inline_cqe.md).
- **Measured results (MareNostrum 5 H100, 100% bitwise `SAME`, same nodes, job `50939163`):**
  - Per-kernel speedup (32 H100s, Serena): `allreduce2_leaders_kernel` mean
    **`35.71 → 30.90 µs` (`-13.5%`, `-4.81 µs`)** and clean non-poll iteration
    **`32.2 → 20.7 µs` (`-35.7%`, `-11.5 µs`)**; BiCGStab
    `reduce_leaders_kernel` mean **`38.57 → 33.45 µs` (`-13.3%`, `-5.12 µs`)**;
    total `kernels: allreduce` dropped `46.7 → 42.2 µs` (`-9.6%`) CG and
    `107.6 → 95.8 µs` (`-11.0%`) BiCGStab. On 16 H100s (`50937826`), CG
    `allreduce2_leaders_kernel` median dropped **`29.31 → 22.56 µs` (`-23.0%`)**.
  - End-to-end wall-time speedup (32 H100s, same nodes, 10/10 pairs improved,
    zero regressions):
    - **CG `split`:** `Serena` **`-5.15%`** (`69.21 → 65.64 µs/it`),
      `Bump_2911` **`-5.34%`** (`90.00 → 85.20 µs/it`), `Queen_4147` `-0.08%`.
    - **BiCGStab `-rr` `split`:** `Serena` **`-3.54%`** (`145.13 → 139.99 µs/it`),
      `Bump_2911` **`-2.21%`** (`187.27 → 183.13 µs/it`), `Queen_4147` `-0.07%`.
    - **CG `onekernel`:** `Serena` **`-4.38%`** (`77.88 → 74.47 µs/it`),
      `Bump_2911` **`-6.27%`** (`99.76 → 93.51 µs/it`).
    - **BiCGStab `onekernel`:** `Serena` **`-1.88%`** (`158.07 → 155.11 µs/it`),
      `Bump_2911` **`-2.11%`** (`206.49 → 202.14 µs/it`).
- **Original finding:** Every butterfly round in `allreduce2_leaders_kernel` (3 rounds
  at 32 GPUs, 6 rounds at 256 GPUs) executed a full CQE poll loop (with a
  `%clock64` read on every iteration), reloaded CQE + WQE counter, computed and
  stored a 4-way error status, updated CQ consumer index, and rang the CQ
  doorbell (`st.relaxed.sys`).
- **Why it is unnecessary:** Unlike `aboleth.put`, `aboleth.put_inline` copies
  the 16-byte payload directly into the WQE—**there is no source buffer to
  protect**. The only reason to poll a CQE is send-queue reclamation (SQ depth
  is 64–256 entries vs 2 WQEs per round).
- **Optimization idea:** Extend `completion-planning` / `self-reclaim` to
  automatically elide per-round `aboleth.poll` on `put_inline` sends (reclaiming
  CQEs only every *K* calls or lazily when SQ space runs low), with zero
  extra reuse buffers required.
- **Relevant PTX (`allreduce2_leaders_kernel.ptx`, lines 522–609):**
  ```ptx
  	mov.u64 %rd110, %clock64;
  	setp.ne.b64 	%p6, %rd6, 0;
  $L__BB0_9:                              // CQE spin loop (every butterfly round)
  	mov.u16 %rs1, 0x0;
  	ld.volatile.global.b8 { %rs1 }, [ %rd119 + 0 ]; // CQE owner/opcode byte
  	and.b16 	%rs2, %rs1, 255;
  	and.b16 	%rs3, %rs1, 1;
  	setp.ne.b16 	%p7, %rs3, 0;
  	xor.pred 	%p8, %p6, %p7;
  	setp.gt.u16 	%p9, %rs2, 239;
  	or.pred 	%p10, %p9, %p8;
  	mov.u64 %rd117, %clock64;                       // clock64 read every spin iter
  	sub.s64 	%rd118, %rd117, %rd110;
  	setp.lt.u64 	%p11, %rd118, %rd108;           // timeout check
  	and.pred 	%p12, %p10, %p11;
  	@%p12 bra 	$L__BB0_9;
  // %bb.10: reload CQE + WQE counter, advance CQ consumer, ring CQ doorbell, store status
  	ld.volatile.global.b8  { %rs4 }, [ %rd119 + 0 ];
  	ld.volatile.global.b16 { %rs5 }, [ %rd120 + 0 ];
  	...
  	@%p13 st.global.b64 [ %rd122 + 0 ], { %rd121 }; // update cq_consumer
  	...
  	{ .reg .pred first; .reg .u32 tid; mov.u32 tid, %tid.x; setp.eq.u32 first, tid, 0;
  	  mov.b32 %r59, %r60;
  	  @first st.relaxed.sys.global.L1::no_allocate.b32 [%rd123], %r60; } // CQ doorbell (sys!)
  	selp.b64 	%rd126, %rd1, %rd85, %p19;
  	{ .reg .pred first; .reg .u32 tid; mov.u32 tid, %tid.x; setp.eq.u32 first, tid, 0;
  	  mov.b64 %rd124, %rd126;
  	  @first st.release.gpu.global.L1::no_allocate.b64 [%rd125], %rd126; } // completed_tail
  	...
  	@%p13 st.global.b64 [ %rd128 + 0 ], { %rd127 }; // error status store
  ```

---

## 8. Multi-CTA synchronization emitted on single-CTA-per-endpoint kernels

- **Finding:** Even on `allreduce2_leaders_kernel` (launched with `grid=(1,)`,
  1 warp `.reqntid 32`) and `halo_send_kernel` (1 CTA per unique peer), where
  two CTAs **never** contend on the same endpoint, Aboleth emits the full
  multi-CTA ticket-lock protocol on every round:
  1. `atom.global.gpu.relaxed.add.u64` (ticket reservation)
  2. `st.shared::cta.b64` + `bar.sync 0` + `ld.shared.b64`
  3. Queue-space spin-wait (`$L__BB0_1`)
  4. `doorbell_turn` ticket spin-wait (`$L__BB0_3`)
  5. `completed_tail` ticket spin-wait (`$L__BB0_7`)
- **Optimization idea:** Prove (or annotate) single-CTA endpoint ownership
  (`exclusive` lowering—partially sketched in `RdmaDevice.cuh:168-183` and
  `ionic_device.cpp`), replacing the global atomic, `bar.sync`, and ticket
  spin-waits with a plain non-atomic producer-index load+add.
- **Relevant PTX (`allreduce2_leaders_kernel.ptx`, lines 109–151, 377–387, 488–497):**
  ```ptx
  	// 1. Global atomic ticket reserve + shared-mem broadcast + bar.sync (on a 1-warp kernel!)
  	mov.u32 	%r4, %tid.x;
  	and.b32 	%r1, %r4, 31;
  	setp.eq.b32 	%p13, %r1, 0;
  	mov.b64 	%rd21, 2;
  	mov.u64 %rd22, 0x0;
  	@%p13 atom.global.gpu.relaxed.add.u64 %rd22, [ %rd20 + 0 ], %rd21;
  	mov.b32 	%r3, global_smem;
  	@%p13 st.shared::cta.b64 [ %r3 + 0 ], %rd22;
  	bar.sync 	0;
  	ld.shared.b64 	%rd1, [global_smem];

  	// 2. Queue-space spin-wait
  $L__BB0_1:
  	ld.volatile.global.b64 { %rd29 }, [ %rd125 + 0 ];
  	add.s64 	%rd30, %rd29, %rd2;
  	setp.gt.u64 	%p1, %rd85, %rd30;
  	@%p1 bra 	$L__BB0_1;

  	// 3. Doorbell-turn ticket spin-wait (before ringing doorbell)
  	add.s64 	%rd84, %rd122, 16;
  $L__BB0_3:
  	ld.volatile.global.b64 { %rd76 }, [ %rd84 + 0 ];
  	setp.ne.b64 	%p2, %rd76, %rd1;
  	@%p2 bra 	$L__BB0_3;

  	// 4. Completed-tail ticket spin-wait (before polling CQE)
  $L__BB0_7:
  	ld.volatile.global.b64 { %rd106 }, [ %rd125 + 0 ];
  	setp.ne.b64 	%p4, %rd106, %rd1;
  	@%p4 bra 	$L__BB0_7;
  ```

---

## 9. All threads execute WQE math & `ld.volatile.global` spin-loops, plus 27 scalar WQE stores

- **Finding:**
  1. In both `allreduce2_leaders_kernel` (32 threads) and `halo_send_kernel`
     (128 threads = 4 warps), **only the final `st.global` stores** are
     predicated on `tid == 0` (`@%p13` / `@%p23` / `@first`). All 4 warps in
     `halo_send_kernel` execute the entire WQE byte-swapping arithmetic **and**
     all 4 warps issue `ld.volatile.global` inside the spin-loops (`$L__BB0_4`,
     `$L__BB0_6`, CQE poll), hammering the same global cache line simultaneously.
  2. With default `vector-wqe-stores=False`, building `put_inline` + `signal`
     emits **27 separate scalar `st.global.b32`/`b64` instructions** (15 for
     `put_inline` + 12 for `signal`, including 6 separate stores of literal `0`),
     whereas `RdmaDevice.cuh` emits 7 `int4` (16-byte) stores.
- **Optimization ideas:**
  1. Guard the RDMA WQE-build + submit + poll block under a uniform lane-0 /
     warp-0 branch so idle warps do not spin on `ld.volatile.global`.
  2. Debug and fix the eager-BiCGStab hang observed with
     `ABOLETH_PASSES=+vector-wqe-stores` (`RESULTS.md` section 22) so 16-byte
     WQE stores can be enabled safely.
- **Relevant PTX (`allreduce2_leaders_kernel.ptx` lines 198–278; `halo_send_kernel.ptx` lines 391–402, 621–631):**
  ```ptx
  	// allreduce2_leaders_kernel.ptx: 15 scalar stores for WQE #1 (put_inline of 2 doubles)
  	@%p13 st.global.b32 [ %rd35 + 0 ], { %r5 };   // ctrl.opmod_idx_opcode
  	@%p13 st.global.b32 [ %rd36 + 0 ], { %r6 };   // ctrl.qpn_ds
  	mov.b32 	%r7, 0;
  	@%p13 st.global.b32 [ %rd37 + 0 ], { %r7 };   // 0
  	@%p13 st.global.b32 [ %rd38 + 0 ], { %r7 };   // 0
  	@%p13 st.global.b64 [ %rd40 + 0 ], { %rd39 }; // remote addr (be64)
  	@%p13 st.global.b32 [ %rd41 + 0 ], { %r15 };  // remote rkey (be32)
  	@%p13 st.global.b32 [ %rd42 + 0 ], { %r7 };   // 0
  	mov.b32 	%r8, 268435584;               // inline header (16 bytes)
  	@%p13 st.global.b32 [ %rd43 + 0 ], { %r8 };
  	@%p13 st.global.b32 [ %rd44 + 0 ], { %r9 };   // v0 lo
  	@%p13 st.global.b32 [ %rd45 + 0 ], { %r10 };  // v0 hi
  	@%p13 st.global.b32 [ %rd46 + 0 ], { %r11 };  // v1 lo
  	@%p13 st.global.b32 [ %rd47 + 0 ], { %r12 };  // v1 hi
  	@%p13 st.global.b32 [ %rd48 + 0 ], { %r7 };   // 0 (padding)
  	@%p13 st.global.b32 [ %rd49 + 0 ], { %r7 };   // 0 (padding)
  	@%p13 st.global.b32 [ %rd50 + 0 ], { %r7 };   // 0 (padding)
  ```
  ```ptx
  	// halo_send_kernel.ptx (.reqntid 128 = 4 warps): all 128 threads execute these spin loops
  $L__BB0_4:
  	ld.volatile.global.b64 { %rd104 }, [ %rd188 + 0 ]; // unguarded: all 4 warps poll!
  	add.s64 	%rd105, %rd104, %rd5;
  	setp.gt.u64 	%p11, %rd157, %rd105;
  	@%p11 bra 	$L__BB0_4;
  ...
  $L__BB0_6:
  	ld.volatile.global.b64 { %rd148 }, [ %rd156 + 0 ]; // unguarded: all 4 warps poll!
  	setp.ne.b64 	%p13, %rd148, %rd4;
  	@%p13 bra 	$L__BB0_6;
  ```

---

# Multi-Node H100 (`sm_90a`) Scorecard & P2P Lowered-TTIR Findings (2026-12-31)

Captured on MareNostrum 5 across 4 nodes / 16 H100s (job `50883379`,
`ir_analysis/profile_dump_aboleth.sbatch`, Serena, real mixed P2P + 4-node
RDMA). Generated with `ir_analysis/inspect_aboleth_ir.py` on rank 0 (node
leader: 2 RDMA butterfly rounds + 3 local NVLink peers):

| Kernel (`sm_90a`, rank 0) | Threads | Transport / Signal | `atom.*` | `bar.sync` | `scf.while` | `%clock64` | `st.*.sys` | Scalar WQE st | SASS spills |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| CG `allreduce2_leaders_kernel` (`split`) | 32 | `RDMA(CAS)` | 2 | 3 | 10 | 4 | 4 | 60 | 0 |
| CG `allreduce2_broadcast_kernel` (`split`) | 32 | **`P2P(EXCH)`** | **3** | **3** | 0 | 0 | 0 | 13 | 0 |
| CG `allreduce2_hier_kernel` (`onekernel`) | 32 | `RDMA(CAS)` | **5** | **10** | **25** | **10** | **10** | **150** | 0 |
| BiCGStab `reduce_leaders_kernel` (`split`) | 32 | `RDMA(CAS)` | 2 | 3–4 | 10 | 4 | 4 | 51–59 | 0 |
| BiCGStab `reduce_hier_kernel` (`onekernel`) | 32 | `RDMA(CAS)` | **5** | **10–12** | **25** | **10** | **10** | **126–148** | 0 |
| CG/BiCGStab `halo_send_kernel` (P2P) | 128 | **`P2P(EXCH)`** | 1 | **3** | 0 | 0 | 0 | 25 | **2** |
| CG/BiCGStab `halo_wait_kernel` | 32 | `P2P` | 0 | 0 | 1 | 0 | 0 | 0 | 0 |

This confirmed that the RDMA overhead from Ideas #6–#9 scales linearly with
the number of sends per kernel (`onekernel` on 4 nodes already hits 25 spin
loops, 10 `bar.sync`s, 10 `%clock64` reads, 10 `st.relaxed.sys` doorbells,
5 RDMA Atomic CAS, and 150 scalar WQE stores) and revealed **two new P2P
findings** directly corroborated by the 16-GPU Nsight Systems timelines:

---

## 10. [IMPLEMENTED] P2P `aboleth.signal` emits `tt.atomic_rmw exch, release, sys` (+ `bar.sync`) and splits inline stores into `i32`

- **Status:** **Implemented and verified** (`p2p-release-store` + `p2p-wide-inline`,
  enabled by default in `AbolethLowerP2PPass` and `python/aboleth/compiler.py`).
  Full write-up, memory-model proof, ablations, and SVG figures in
  [`optimizations/01_p2p_release_store_and_wide_inline.md`](optimizations/01_p2p_release_store_and_wide_inline.md).
- **Measured results (MareNostrum 5 H100, 100% bitwise `SAME`):**
  - `sm_90a` scorecard (`allreduce2_broadcast_kernel`): `atm: 3 → 0`,
    `bar: 3 → 0`, `stS: 0 → 3`, `stW: 13 → 7`.
  - Per-kernel speedup (32 H100s, Serena): `allreduce2_broadcast_kernel`
    `-19.1%` (`8.22 → 6.65 µs`), `reduce_broadcast_kernel` `-15.2%`
    (`8.90 → 7.55 µs`), `allreduce2_gather_kernel` `-15.3%` (`3.85 → 3.26 µs`),
    P2P `halo_send_kernel` `-22.1%` (`6.8 → 5.3 µs`).
  - Wall-time speedup (32 H100s, same nodes): CG Serena `-1.93%` (`-1.46 µs/it`),
    BiCGStab Serena `-1.80%` (`-2.83 µs/it`), CG Bump `-1.25%` (`-1.18 µs/it`).
- **Original evidence:** In 16- and 32-GPU Nsight Systems timelines (`RESULTS.md`
  section 22), intra-node NVLink `allreduce2_broadcast_kernel` /
  `reduce_broadcast_kernel` took **8.7–13.4 µs** per call (**25.5 µs/iter**
  on Bump BiCGStab) just to send 2–3 doubles to 3 same-node peers.
- **Original finding in Lowered TTIR (`allreduce2_broadcast_kernel.ttir`):**
  ```mlir
  // Repeated 3x (once per local NVLink peer):
  tt.store %t_11, %t_5 : !tt.ptr<i32>       // 2 doubles split into 4x 32-bit stores!
  tt.store %t_12, %t_7 : !tt.ptr<i32>
  tt.store %t_13, %t_8 : !tt.ptr<i32>
  tt.store %t_14, %t_10 : !tt.ptr<i32>
  %s_15 = tt.atomic_rmw exch, release, sys, %s, %use_1 : (!tt.ptr<i64>, i64) -> i64
  ```

---

## 11. [IMPLEMENTED] P2P `halo_send_kernel` double-copies through a local HBM staging buffer (+ `ttg.barrier` + byte tail loops + 2 SASS spills)

- **Status:** **Implemented and verified** (`p2p-elide-staging`, enabled by
  default in `AbolethLowerP2PPass` and `python/aboleth/compiler.py`). Full
  write-up, safety conditions, before/after Lowered TTIR, 4×A100 & 16/32×H100
  results, and SVG figures in
  [`optimizations/02_p2p_staging_elision.md`](optimizations/02_p2p_staging_elision.md).
- **Measured results (MareNostrum 5 H100, 100% bitwise `SAME`, on top of #10):**
  - `sm_90a` `halo_send_kernel` scorecard: PTX lines `756 → 506` (`-33%`),
    `bar.sync: 2 → 1`, stores `25 → 8`, **SASS register spills `2 → 0`**.
  - Per-kernel speedup: 16-GPU `Bump_2911` P2P `halo_send_kernel` **`41.78 → 15.34 µs`
    (`2.72×`)** CG / **`49.07 → 20.49 µs` (`2.40×`)** BiCGStab; total
    `kernels: halo` dropped `71.1 → 44.4 µs` (`-37.6%`, matching NCCL GIN's
    `44.1 µs`) CG and `171.9 → 101.5 µs` (`-41.0%`, matching NCCL GIN's
    `100.5 µs`) BiCGStab. On 32 H100s, `Bump_2911` P2P `halo_send_kernel`
    dropped `14.66 → 6.69 µs` (`2.19×`) CG / `19.53 → 9.89 µs` (`1.97×`) BiCGStab.
  - Wall-time speedup (32 H100s, same nodes): BiCGStab Serena `-3.21%`
    (`-4.97 µs/it`), BiCGStab Queen `-1.10%` (`-2.93 µs/it`), BiCGStab Bump
    `-0.95%` (`-1.83 µs/it`), CG Serena `-0.93%` (`-0.68 µs/it`).
- **Original finding in Lowered TTIR (`halo_send_kernel.ttir`, P2P):**
  ```mlir
  L 59: tt.store %1, %4, %live_27 : tensor<1024x!tt.ptr<f64>>   // 1) Pack w[send_index] into local HBM staging buffer
  L 71: ttg.barrier all
  L 98: tt.store %t_40, %t_41, %t_31 : tensor<2048x!tt.ptr<i64>> // 2) Read staging buffer BACK from HBM & copy over NVLink
  L100: bar.sync 0
  L109: tt.store %t_30, %t_31 : !tt.ptr<i64>                     // 8B tail loop
  L120: tt.store %t_29, %t_30 : !tt.ptr<i8>                      // 1B byte tail loop
  L123: %s_23 = tt.atomic_rmw exch, release, sys, %s_15, %epoch_8 // 3) NVLink atomic exch signal
  ```

---

## 12. [IMPLEMENTED] Shared system fence across multi-peer P2P fan-out broadcasts (follow-up to #10)

- **Status:** **Implemented and verified** (`p2p-shared-fence`, enabled by
  default in `AbolethLowerP2PPass` and `python/aboleth/compiler.py`). Full
  write-up, PTX memory-model proof, 4×A100 & 16/32×H100 results, and SVG
  figures in [`optimizations/03_p2p_shared_fence.md`](optimizations/03_p2p_shared_fence.md).
- **Measured results (MareNostrum 5 H100, 100% bitwise `SAME`, on top of #10 & #11):**
  - Per-kernel speedup: 32-GPU `Serena` CG `allreduce2_broadcast_kernel`
    **`6.37 → 3.66 µs` (`1.74×`, `-42.5%`**, `2.25×` vs. original `8.22 µs`);
    BiCGStab `reduce_broadcast_kernel` **`8.72 → 4.37 µs` (`2.00×`, `-49.9%`)**;
    16-GPU CG/BiCGStab `7.05 → 3.87 µs` (`1.82×`) / `8.22 → 4.50 µs` (`1.83×`);
    4×A100 CUDA graph `9.76 → 4.64 µs` (`2.10×`, `2.50×` vs. original `11.60 µs`).
  - Wall-time speedup (32 H100s, same nodes, job `50906543`): CG `Serena`
    `-2.99%` (`-2.21 µs/it`), CG `Bump_2911` `-2.53%` (`-2.32 µs/it`),
    BiCGStab `-rr` `Serena` `-2.72%` (`-4.15 µs/it`), BiCGStab `-rr`
    `Bump_2911` `-2.33%` (`-4.46 µs/it`).

---

# Future Work: Translating Optimizations to Tier 1 (CUDA Device Library)

Because Aboleth Tier 1 (`python/aboleth/tier1.py`, `python/aboleth/artifact.py`)
compiles its `extern "C"` CUDA device functions through the same MLIR lowering
passes (`LowerP2P.cpp` / `LowerRDMA.cpp`), pure single-op transport-lowering
optimizations can be ported directly to Tier 1 CUDA:

- **Wire Optimization #01 (`release-store-signal`, `wide-inline-stores`) into Tier-1 P2P:**
  `python/aboleth/artifact.py:764` currently passes only `["", "detached"]` to
  `AbolethLowerP2PPass`. Enabling `release-store-signal` and `wide-inline-stores`
  there gives CUDA Tier-1 `aboleth::signal` and `aboleth::put_inline_{16,24}`
  `st.release.sys` + 64-bit stores instead of `atom.exch` + 32-bit splits
  (update `test/python/test_tier1.py` shape expectations and benchmark CUDA Tier-1).
- **Explore Tier-1 multi-peer fan-out / split-fence API (Optimization #03):**
  Expose `fence_sys()` + `signal_relaxed()` or `signal_many()` in Tier 1 so
  hand-written CUDA kernels can share one `fence.acq_rel.sys` across fan-out peers.
- **Evaluate Tier-1 CUDA benchmarks:** Measure whether pure transport-lowering
  gains (#01 and upcoming RDMA #6) translate similarly to the CUDA Tier-1 solver
  path, while using #02 (staging elision), #03 (automatic cross-peer fence fusion),
  and #04 (automatic lazy CQE on `aboleth.wait`) to quantify what whole-kernel
  Tier-2 compilation unlocks beyond black-box device libraries.
