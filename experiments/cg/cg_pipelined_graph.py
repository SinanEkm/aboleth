"""Multi-GPU pipelined CG in Triton with GPU-initiated communication through
NCCL's device API, each pass replayed as a CUDA graph.

    torchrun --standalone --nproc-per-node 4 \\
        experiments/cg/cg_pipelined_graph.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

cg_pipelined.py's solver (aCG's `--solver acg-pipelined`, same kernels,
streams and order) with each pass captured as a CUDA graph, so the host
issues one graph launch per pass instead of about fifteen kernel launches.
Three things change so that a fixed graph can do what the host did:

  convergence test   moves to the GPU. A one-program check kernel after the
                     reduction sets the threshold tol sqrt(gamma_0) in pass
                     0 and writes stop = sqrt(gamma) < threshold (or
                     gamma_0 = 0); the fused update does nothing when stop
                     is set, so the pass that converges leaves x, r, w as
                     aCG's break before its update does. The host reads
                     (gamma, stop) from pinned memory, after waiting for a
                     pass counter the check kernel advances, and replays
                     the next pass only if stop is clear. The host and the
                     GPU therefore make one decision, the GPU's.
  halo epochs        come from counters in device memory, advanced by a
                     one-program kernel on the main stream before w's halo
                     (a graph cannot change kernel arguments).
  alternation        ghost slots, reduction channels and the gamma_prev /
                     alpha_prev pairs alternate with period two, so two
                     graphs are captured, for even and odd passes.

As in cg_gin.py, the graphs are captured in each solve (inside the timed
region) and replayed on the main stream.
"""

from __future__ import annotations

import math
import pathlib
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "gin"))

import acg_kernels  # noqa: E402
import cg  # noqa: E402
import cg_dist  # noqa: E402
import cg_pipelined  # noqa: E402
import nccl_triton as nt  # noqa: E402
from cg_dist import Spmv, nvtx  # noqa: E402
from cg_gin import CHANNEL_A, CHANNEL_B, SEND_BLOCK, tick_kernel  # noqa: E402
from cg_pipelined import close_exchanges, exchange_for  # noqa: E402,F401

PASSES = 2  # counters: [halo epoch of ghost slot 0, of slot 1, passes]


@triton.jit
def halo_send_kernel(comm, win, rank, counters, w, send_index, table,
                     send_area, SLOT: tl.constexpr,
                     SEND_OFFSET: tl.constexpr, FLAGS: tl.constexpr,
                     SIGNAL: tl.constexpr, BLOCK: tl.constexpr):
    """cg_pipelined's halo send with the epoch read from counters[SLOT]."""
    cg_pipelined.halo_send(comm, win, rank, tl.load(counters + SLOT), w,
                           send_index, table, send_area, SEND_OFFSET, FLAGS,
                           SIGNAL, BLOCK)


@triton.jit
def halo_wait_kernel(comm, win, counters, table, neighbours, remote,
                     SLOT: tl.constexpr, FLAGS: tl.constexpr,
                     SIGNAL: tl.constexpr):
    """cg_pipelined's halo wait with the epoch read from counters[SLOT]."""
    epoch = tl.load(counters + SLOT)
    cg_pipelined.halo_wait(comm, win, epoch, epoch * remote, table,
                           neighbours, remote, FLAGS, SIGNAL)


@triton.jit
def check_kernel(gamma, threshold, tol, result, counters,
                 PASS: tl.constexpr):
    """result = (gamma, stop); threshold < 0 means pass 0, which sets it to
    tol sqrt(gamma_0) and stops if gamma_0 = 0, as aCG's host does. Then
    counters[PASS] += 1 (the host waits for it)."""
    g = tl.load(gamma)
    norm = tl.sqrt(g)  # sqrt.rn.f64, as math.sqrt
    thr = tl.load(threshold)
    first = thr < 0.0
    thr = tl.where(first, tl.load(tol) * norm, thr)
    tl.store(threshold, thr)
    stop = (norm < thr) | (first & (g == 0.0))
    tl.store(result, g)
    tl.store(result + 1, tl.where(stop, 1.0, 0.0))
    tl.store(counters + PASS, tl.load(counters + PASS) + 1)


def solve(spmv: Spmv, b, tol, maxiter, graph=True):
    """Pipelined CG from x0 = 0; returns (x[:owned], iterations, history of
    gamma = r.r) as cg_pipelined.solve does. Each pass is a CUDA graph
    replay, or with graph=False, issued kernel by kernel."""
    part = spmv.part
    owned = part.owned
    device = b.device
    ex = exchange_for(part, device)
    grid = acg_kernels.vector_grid(device, owned)
    sidestream = torch.cuda.Stream(device)
    reducestream = torch.cuda.Stream(device)
    w_ready, halo_sent = torch.cuda.Event(), torch.cuda.Event()
    dots_ready, reduce_done = torch.cuda.Event(), torch.cuda.Event()
    received = torch.cuda.Event()

    ex.wg.zero_()
    w = ex.w
    x = torch.zeros(owned, dtype=torch.float64, device=device)
    r = torch.empty_like(x)
    q = torch.zeros_like(x)
    z, t, p = (torch.zeros_like(x) for _ in range(3))
    partials_rr = torch.empty(grid[0], dtype=torch.float64, device=device)
    partials_wr = torch.empty(grid[0], dtype=torch.float64, device=device)
    # [gamma, delta, bb, 0, (gamma_prev, alpha_prev) x 2, threshold, tol,
    #  result: gamma, stop]
    s = torch.zeros(12, dtype=torch.float64, device=device)
    gamma_delta, bnrm2sqr = s[0:2], s[2:4]
    prev = (s[4:6], s[6:8])
    threshold, tolerance, result = s[8:9], s[9:10], s[10:12]
    counters = torch.tensor(ex.halo_epoch + [0], dtype=torch.int64,
                            device=device)
    host_result = torch.empty(2, dtype=torch.float64, pin_memory=True)
    host_passes = torch.zeros(1, dtype=torch.int64, pin_memory=True)

    # Ghost slots and channels: the setup's halo uses slot0 and its
    # reduction channel0; pass k uses the other slot and channel when k is
    # even, the same ones when k is odd.
    slot0, channel0 = ex.hslot, ex.channel
    other = {CHANNEL_A: CHANNEL_B, CHANNEL_B: CHANNEL_A}

    def start_halo(slot: int):
        """Advance slot's epoch, then send w's border into it on
        sidestream."""
        stream = torch.cuda.current_stream()
        tick_kernel[(1,)](counters, CHANNEL=slot)
        w_ready.record(stream)
        sidestream.wait_event(w_ready)
        with torch.cuda.stream(sidestream):
            halo_send_kernel[(ex.neighbours,)](
                ex.comm.dev_comm, ex.window.handle, ex.comm.rank, counters,
                w, ex.send_index, ex.tables[slot], ex.send_areas[slot],
                SLOT=slot, SEND_OFFSET=ex.send_offsets[slot] * 8,
                FLAGS=ex.halo_flags[slot], SIGNAL=ex.halo_signals[slot],
                BLOCK=SEND_BLOCK, num_warps=4, extern_libs=ex.libs)
            halo_sent.record(sidestream)

    def spmv_window(out, slot: int):
        """out = A w using ghost slot `slot` (halo started by start_halo)."""
        cg.spmv(part.inner, spmv.inner, w, out)
        if part.border:
            halo_wait_kernel[(1,)](
                ex.comm.dev_comm, ex.window.handle, counters,
                ex.tables[slot], ex.neighbours, ex.remote_neighbours,
                SLOT=slot, FLAGS=ex.halo_flags[slot],
                SIGNAL=ex.halo_signals[slot], num_warps=1,
                extern_libs=ex.libs)
            cg.spmv(part.outer, spmv.outer, ex.outer_views[slot],
                    out[part.interior:], accumulate=True)

    # Setup, as cg_pipelined.solve (bb is computed and reduced, not used).
    acg_kernels.dot(b, b, bnrm2sqr[0:1], partials_rr, grid)
    ex.allreduce2(bnrm2sqr)
    r.copy_(b)
    if maxiter <= 0:
        acg_kernels.dot(r, r, gamma_delta[0:1], partials_rr, grid)
        gamma0 = ex.allreduce2(gamma_delta)[0].item()
        torch.cuda.current_stream().synchronize()
        return x, 0, torch.tensor([gamma0], dtype=torch.float64)

    w.copy_(r)  # w = A r, through the window vector
    if ex.neighbours:
        start_halo(slot0)
        spmv_window(t, slot0)
        torch.cuda.current_stream().wait_event(halo_sent)
    else:
        spmv_window(t, slot0)
    w.copy_(t)
    t.zero_()
    prev[0].fill_(math.inf)
    threshold.fill_(-1.0)
    tolerance.fill_(tol)

    def one_pass(parity: int):
        stream = torch.cuda.current_stream()
        slot = (slot0 + 1 + parity) % 2
        if ex.neighbours:
            start_halo(slot)
        cg_pipelined.dot2(r, w, gamma_delta, partials_rr, partials_wr, grid)
        dots_ready.record(stream)
        # allreduce2, the test and the copies to the host on reducestream,
        # concurrently with q = A w.
        reducestream.wait_event(dots_ready)
        with torch.cuda.stream(reducestream):
            ex.channel = other[channel0] if parity == 0 else channel0
            ex.allreduce2(gamma_delta)
            check_kernel[(1,)](gamma_delta, threshold, tolerance, result,
                               counters, PASS=PASSES, num_warps=1)
            reduce_done.record(reducestream)
            host_result.copy_(result, non_blocking=True)
            host_passes.copy_(counters[PASSES:PASSES + 1],
                              non_blocking=True)
            received.record(reducestream)
        spmv_window(q, slot)
        stream.wait_event(reduce_done)
        if ex.neighbours:
            stream.wait_event(halo_sent)  # halo_send has read w
        cg_pipelined.pipelined_update_kernel[grid](
            owned, gamma_delta[0:1], gamma_delta[1:2],
            prev[parity][0:1], prev[parity][1:2],
            prev[1 - parity][0:1], prev[1 - parity][1:2],
            q, p, r, t, x, z, w, result[1:2], BLOCK=acg_kernels.BLOCK,
            num_warps=acg_kernels.NUM_WARPS, HAS_STOP=True)
        stream.wait_event(received)

    replays = [lambda: one_pass(0), lambda: one_pass(1)]
    if graph:
        torch.cuda.synchronize(device)
        for parity in range(min(2, maxiter)):
            g = torch.cuda.CUDAGraph()
            with nvtx("capture"):
                with torch.cuda.graph(g, capture_error_mode="thread_local"):
                    one_pass(parity)
            replays[parity] = g.replay

    history = []
    k = 0
    while k < maxiter:
        with nvtx("replay"):
            replays[k % 2]()
        with nvtx("wait for gamma"):
            # Wakes when reducestream delivers gamma, while q = A w and the
            # update still run, so the next replay is queued behind them.
            nt.wait_host_flag(host_passes, k + 1)
        history.append(host_result[0].item())
        if host_result[1].item() != 0.0:
            break
        k += 1

    torch.cuda.synchronize(device)
    # Leave the Exchange where an eager solve would have left it.
    passes = len(history)
    ex.channel = channel0 if passes % 2 else other[channel0]
    if ex.neighbours:
        ex.hslot = (slot0 + 1 + passes) % 2
        ex.halo_epoch = [int(v) for v in counters[:2].tolist()]
    return x, k, torch.tensor(history, dtype=torch.float64)


def warmup(spmv, b, tol, maxiter):
    """Compile the kernels and connect NCCL kernel by kernel, then capture
    and replay, outside the timed solve."""
    solve(spmv, b, tol, maxiter, graph=False)
    solve(spmv, b, tol, 2)


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, warmup=warmup,
                          solver="triton-acg-pipelined-graph",
                          cleanup=close_exchanges))
