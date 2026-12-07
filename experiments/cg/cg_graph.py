"""Multi-GPU Triton CG with each iteration replayed as one CUDA graph.

    torchrun --standalone --nproc-per-node 4 experiments/cg/cg_graph.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

The same solver as cg_dist.py (same kernels, same NCCL operations through
torch.distributed, same order, same arguments and outputs), but one
iteration's GPU work is captured once into a CUDA graph and each iteration
is a single replay, so the CPU no longer issues the kernels, the halo
exchange and the allreduces one by one. The host still reads r.r after
every iteration and stops as aCG does, so iteration counts are unchanged.

Inside the graph the iteration starts by recording "p ready" on the main
stream (the halo's stream waits on it, as in cg_dist), and the copy of r.r
to the host joins back into the main stream at the end, because a capture
must end with every forked stream joined. Neither changes the order of the
arithmetic, so with the same SpMV configurations the results are
cg_dist.solve's bit for bit.
"""

from __future__ import annotations

import math
import sys

import torch
import triton
import triton.language as tl

import acg_kernels
import cg_dist
from cg_dist import Halo, Spmv, allreduce, nvtx


@triton.jit
def _tick_kernel(counter):
    tl.store(counter, tl.load(counter) + 1)


def solve(spmv: Spmv, b, tol, maxiter):
    """CG from x0 = 0; returns (x[:owned], executed iterations, r.r history)
    as cg_dist.solve does."""
    part = spmv.part
    owned = part.owned
    device = b.device
    grid = acg_kernels.vector_grid(device, owned)
    x = torch.zeros(owned, dtype=torch.float64, device=device)
    r = torch.empty_like(x)
    pg = torch.zeros(owned + part.ghosts, dtype=torch.float64, device=device)
    p = pg[:owned]
    t = torch.empty_like(x)
    partials = torch.empty(grid[0], dtype=torch.float64, device=device)
    bnrm2sqr, rnrm2sqr, rnrm2sqr_prev, pdott = torch.zeros(
        4, 1, dtype=torch.float64, device=device)
    done_dev = torch.zeros(1, dtype=torch.int64, device=device)
    host_rnrm2sqr = torch.empty(1, dtype=torch.float64, pin_memory=True)
    host_done = torch.zeros(1, dtype=torch.int64, pin_memory=True)
    copystream = torch.cuda.Stream(device)
    copied = torch.cuda.Event()
    received = torch.cuda.Event()
    p_ready = torch.cuda.Event()
    halo = Halo(part, pg)

    acg_kernels.dot(b, b, bnrm2sqr, partials, grid)
    allreduce(bnrm2sqr).item()  # as in aCG; not used
    r.copy_(b)
    p.copy_(r)
    acg_kernels.dot(r, r, rnrm2sqr, partials, grid)
    history = [allreduce(rnrm2sqr).item()]
    threshold = tol * math.sqrt(history[0])
    if history[0] == 0.0 or math.sqrt(history[0]) < threshold:
        return x, 0, torch.tensor(history, dtype=torch.float64)
    if maxiter <= 0:
        return x, 0, torch.tensor(history, dtype=torch.float64)

    def iteration():
        stream = torch.cuda.current_stream()
        p_ready.record(stream)
        halo.start(p_ready)
        spmv(pg, t, halo)
        acg_kernels.dot(p, t, pdott, partials, grid)
        allreduce(pdott)
        rnrm2sqr_prev.copy_(rnrm2sqr)
        acg_kernels.daxpy_minus_alpha(rnrm2sqr, pdott, t, r, grid)
        acg_kernels.dot(r, r, rnrm2sqr, partials, grid)
        allreduce(rnrm2sqr)
        _tick_kernel[(1,)](done_dev)
        copied.record(stream)
        copystream.wait_event(copied)
        with torch.cuda.stream(copystream):
            host_rnrm2sqr.copy_(rnrm2sqr, non_blocking=True)
            host_done.copy_(done_dev, non_blocking=True)
            received.record(copystream)
        acg_kernels.daxpy_alpha(rnrm2sqr_prev, pdott, p, x, grid)
        acg_kernels.daypx_beta(rnrm2sqr, rnrm2sqr_prev, p, r, grid)
        stream.wait_event(received)

    # Compile _tick_kernel eagerly before entering graph capture.
    _tick_kernel[(1,)](done_dev)
    done_dev.zero_()

    # The NCCL watchdog thread queries events while we capture, so only this
    # thread's calls may end the capture ("thread_local").
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with nvtx("capture"):
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            iteration()
    stream = torch.cuda.current_stream()
    done_view = host_done.numpy()

    k = 0
    while k < maxiter:
        with nvtx("replay"):
            graph.replay()
        target = k + 1
        with nvtx("wait for r.r"):
            # Wake as soon as copystream delivers r.r, while daxpy_alpha and
            # daypx_beta still run on `stream`.
            while int(done_view[0]) < target:
                pass
        k += 1
        history.append(host_rnrm2sqr.item())
        if math.sqrt(history[-1]) < threshold:
            break
    stream.synchronize()
    return x, k, torch.tensor(history, dtype=torch.float64)


def warmup(spmv, b, tol, maxiter):
    """Compile the kernels and connect NCCL eagerly (cg_dist's solver), then
    capture and replay once, outside the timed solve."""
    cg_dist.solve(spmv, b, tol, maxiter)
    solve(spmv, b, tol, 2)


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, warmup=warmup,
                          solver="triton-acg-dist-graph"))
