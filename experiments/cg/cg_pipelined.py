"""Multi-GPU pipelined CG in Triton with GPU-initiated communication through
NCCL's device API (LSA within a node, GIN between nodes), issued kernel by
kernel (no CUDA graph).

    torchrun --standalone --nproc-per-node 4 experiments/cg/cg_pipelined.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

Follows aCG's pipelined CG (`acg-cuda --solver acg-pipelined`,
acgsolvercuda_solve_pipelined in acg/cgcuda.c, and
acgsolvercuda_pipelined_daxpy_fused_kernel in acg/cg-kernels-cuda.cu) step
for step. Setup, from x0 = 0:

  bb = b.b (allreduced, as aCG does; not used)
  r = b                        (b - A x0, with x0 = 0)
  w = A r                      (halo of r, inner SpMV, outer SpMV)
  z = t = p = 0, alpha_prev = gamma_prev = inf

and then, for k = 0, 1, ..., maxiter - 1:

  gamma = r.r, delta = w.r     (two dots, then ONE reduction of both)
  copy gamma to the host on a second stream
  q = A w                      (halo of w overlapped with the inner SpMV)
  wait for gamma; stop if sqrt(gamma) < tol sqrt(gamma_0)
  fused update:  beta = gamma / gamma_prev
                 alpha = gamma / (delta - beta gamma / alpha_prev)
                 z = q + beta z; t = w + beta t; p = r + beta p
                 x += alpha p;   r -= alpha t;   w -= alpha z
                 gamma_prev = gamma; alpha_prev = alpha

As in aCG, gamma tested at pass k is r_k.r_k, the residual before that
pass's update, so the iteration count is the number of updates and a fixed
run of n iterations reports r_{n-1}. aCG updates gamma_prev and alpha_prev
in the fused kernel after a grid-wide sync; Triton cannot sync a grid, so
the two scalars alternate between two pairs of slots instead (read one
pair, program 0 writes the other), with the same arithmetic.

Communication is cg_gin.py's: w lives in the symmetric window, its border
values go to each neighbour by LSA stores or a GIN put (halo_send_kernel,
halo_wait_kernel), and the reductions are cg_gin's hierarchical / butterfly
/ all-to-all schemes, here combining two numbers per message (two inline
GIN putValues, or two LSA stores, per round). Reductions alternate between
two channels, one per iteration.

Unlike NCCL's halo, a GIN or LSA put has no matching receive, so the halo
of w for pass k + 1 may only start once every neighbour has finished
reading w's ghosts in pass k. The reduction of pass k + 1 guarantees that
(a rank contributes to it only after its outer SpMV of pass k), so the halo
send waits for the reduction, where aCG's NCCL halo can start as soon as w
is updated.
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
import cg_gin  # noqa: E402
import nccl_triton as nt  # noqa: E402
from cg_dist import Spmv, nvtx  # noqa: E402
from cg_gin import CHANNEL_A, CHANNEL_B, HALO, tick_kernel  # noqa: E402

VALUES = 2  # numbers per reduction: gamma = r.r and delta = w.r


@triton.jit
def pipelined_update_kernel(n, gamma, delta, gamma_prev, alpha_prev,
                            gamma_next, alpha_next, q, p, r, t, x, z, w,
                            BLOCK: tl.constexpr):
    """aCG's acgsolvercuda_pipelined_daxpy_fused_kernel; program 0 stores
    gamma and alpha to gamma_next and alpha_next (aCG: after a grid sync,
    into gamma_prev and alpha_prev). A zero denominator, which only an
    exactly converged residual gives, makes its quotient 0 instead of NaN
    (as acg_kernels does); otherwise the arithmetic is aCG's."""
    g = tl.load(gamma)
    gp = tl.load(gamma_prev)
    ap = tl.load(alpha_prev)
    beta = tl.where(gp != 0.0, g / gp, 0.0)
    den = tl.load(delta) - tl.where(ap != 0.0, beta * g / ap, 0.0)
    alpha = tl.where(den != 0.0, g / den, 0.0)
    for start in range(tl.program_id(0) * BLOCK, n,
                       tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        live = i < n
        zi = (tl.load(q + i, mask=live, other=0.0)
              + beta * tl.load(z + i, mask=live, other=0.0))
        ti = (tl.load(w + i, mask=live, other=0.0)
              + beta * tl.load(t + i, mask=live, other=0.0))
        pi = (tl.load(r + i, mask=live, other=0.0)
              + beta * tl.load(p + i, mask=live, other=0.0))
        tl.store(z + i, zi, mask=live)
        tl.store(t + i, ti, mask=live)
        tl.store(p + i, pi, mask=live)
        tl.store(x + i, tl.load(x + i, mask=live, other=0.0) + alpha * pi,
                 mask=live)
        tl.store(r + i, tl.load(r + i, mask=live, other=0.0) - alpha * ti,
                 mask=live)
        tl.store(w + i, tl.load(w + i, mask=live, other=0.0) - alpha * zi,
                 mask=live)
    if tl.program_id(0) == 0:
        tl.store(gamma_next, g)
        tl.store(alpha_next, alpha)


# The reductions below are cg_gin's, for two numbers (value[0], value[1])
# instead of one: each slot holds a pair, each message is two stores (LSA)
# or two inline puts (GIN) that both increment the round's signal, so a GIN
# wait is for 2 increments per use.


@triton.jit
def allreduce2_all_kernel(comm, win, rank, size, counters, lsa_of, value,
                          remote, CHANNEL: tl.constexpr, SIGNAL: tl.constexpr,
                          SLOTS: tl.constexpr, FLAGS: tl.constexpr):
    """cg_gin.allreduce_all_kernel for a pair (any number of ranks)."""
    epoch = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, epoch)
    a = tl.load(value)
    b = tl.load(value + 1)
    slots = nt.local_pointer(win, SLOTS).to(tl.pointer_type(tl.float64))
    tl.store(slots + 2 * rank, a)
    tl.store(slots + 2 * rank + 1, b)
    for q in range(size):
        if q != rank:
            lsa = tl.load(lsa_of + q)
            if lsa >= 0:
                dst = nt.lsa_pointer(win, SLOTS + rank * 16, lsa).to(
                    tl.pointer_type(tl.float64))
                tl.store(dst, a)
                tl.store(dst + 1, b)
                nt.lsa_signal(nt.lsa_pointer(win, FLAGS + rank * 8, lsa),
                              epoch)
            else:
                nt.gin_put_value_signal(comm, q, win, SLOTS + rank * 16, a,
                                        SIGNAL)
                nt.gin_put_value_signal(comm, q, win, SLOTS + rank * 16 + 8,
                                        b, SIGNAL)
    for q in range(size):
        if q != rank:
            if tl.load(lsa_of + q) >= 0:
                nt.lsa_wait(nt.local_pointer(win, FLAGS + q * 8), epoch)
    if remote > 0:
        nt.gin_wait(comm, SIGNAL, 2 * epoch * remote)
    ta = tl.load(slots, volatile=True)
    tb = tl.load(slots + 1, volatile=True)
    for q in range(1, size):
        ta += tl.load(slots + 2 * q, volatile=True)
        tb += tl.load(slots + 2 * q + 1, volatile=True)
    tl.store(value, ta)
    tl.store(value + 1, tb)


@triton.jit
def allreduce2_butterfly_kernel(comm, win, rank, counters, lsa_of, value,
                                CHANNEL: tl.constexpr, SIGNALS: tl.constexpr,
                                SLOTS: tl.constexpr, FLAGS: tl.constexpr,
                                ROUNDS: tl.constexpr):
    """cg_gin.allreduce_butterfly_kernel for a pair (a power of two of
    ranks; every rank ends with the same bits)."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    a = tl.load(value)
    b = tl.load(value + 1)
    slots = nt.local_pointer(win, SLOTS).to(tl.pointer_type(tl.float64))
    for j in tl.static_range(ROUNDS):
        partner = rank ^ (1 << j)
        tag = (use - 1) * ROUNDS + j + 1
        lsa = tl.load(lsa_of + partner)
        if lsa >= 0:
            dst = nt.lsa_pointer(win, SLOTS + j * 16, lsa).to(
                tl.pointer_type(tl.float64))
            tl.store(dst, a)
            tl.store(dst + 1, b)
            nt.lsa_signal(nt.lsa_pointer(win, FLAGS + j * 8, lsa), tag)
            nt.lsa_wait(nt.local_pointer(win, FLAGS + j * 8), tag)
        else:
            nt.gin_put_value_signal(comm, partner, win, SLOTS + j * 16, a,
                                    SIGNALS + j)
            nt.gin_put_value_signal(comm, partner, win, SLOTS + j * 16 + 8,
                                    b, SIGNALS + j)
            nt.gin_wait(comm, SIGNALS + j, 2 * use)
        a = a + tl.load(slots + 2 * j, volatile=True)
        b = b + tl.load(slots + 2 * j + 1, volatile=True)
    tl.store(value, a)
    tl.store(value + 1, b)


@triton.jit
def allreduce2_hierarchical_kernel(comm, win, node_id, lsa_rank, counters,
                                   value, CHANNEL: tl.constexpr,
                                   SIGNALS: tl.constexpr,
                                   SLOTS: tl.constexpr, FLAGS: tl.constexpr,
                                   LSA_SIZE: tl.constexpr,
                                   NODE_ROUNDS: tl.constexpr):
    """cg_gin.allreduce_hierarchical_kernel for a pair: LSA gather to local
    rank 0, inline GIN butterfly among node leaders, LSA broadcast."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    a = tl.load(value)
    b = tl.load(value + 1)
    slots = nt.local_pointer(win, SLOTS).to(tl.pointer_type(tl.float64))
    if lsa_rank != 0:
        dst = nt.lsa_pointer(win, SLOTS + lsa_rank * 16, 0).to(
            tl.pointer_type(tl.float64))
        tl.store(dst, a)
        tl.store(dst + 1, b)
        nt.lsa_signal(nt.lsa_pointer(win, FLAGS + lsa_rank * 8, 0), use)
        nt.lsa_wait(nt.local_pointer(win, FLAGS), use)
        a = tl.load(slots, volatile=True)
        b = tl.load(slots + 1, volatile=True)
    else:
        for local in tl.static_range(1, LSA_SIZE):
            nt.lsa_wait(nt.local_pointer(win, FLAGS + local * 8), use)
            a = a + tl.load(slots + 2 * local, volatile=True)
            b = b + tl.load(slots + 2 * local + 1, volatile=True)
        for j in tl.static_range(NODE_ROUNDS):
            partner = (node_id ^ (1 << j)) * LSA_SIZE
            nt.gin_put_value_signal(comm, partner, win,
                                    SLOTS + (LSA_SIZE + j) * 16, a,
                                    SIGNALS + j)
            nt.gin_put_value_signal(comm, partner, win,
                                    SLOTS + (LSA_SIZE + j) * 16 + 8, b,
                                    SIGNALS + j)
            nt.gin_wait(comm, SIGNALS + j, 2 * use)
            a = a + tl.load(slots + 2 * (LSA_SIZE + j), volatile=True)
            b = b + tl.load(slots + 2 * (LSA_SIZE + j) + 1, volatile=True)
        for local in tl.static_range(1, LSA_SIZE):
            dst = nt.lsa_pointer(win, SLOTS, local).to(
                tl.pointer_type(tl.float64))
            tl.store(dst, a)
            tl.store(dst + 1, b)
            nt.lsa_signal(nt.lsa_pointer(win, FLAGS, local), use)
    tl.store(value, a)
    tl.store(value + 1, b)


class Exchange(cg_gin.Exchange):
    """cg_gin's window and tables, with room for pairs in the reduction
    slots; the window vector (cg_gin's `p`) holds w here."""

    def __init__(self, part, device):
        super().__init__(part, device, values=VALUES)
        self.channel = CHANNEL_A

    def allreduce2(self, value):
        """value[0:2] = the sums over ranks; channels alternate per call.
        Nothing to do on one rank (as aCG, which skips its allreduce)."""
        channel = self.channel
        self.channel = CHANNEL_B if channel == CHANNEL_A else CHANNEL_A
        if self.comm.size == 1:
            return value
        common = dict(CHANNEL=channel, SLOTS=self.slots[channel],
                      FLAGS=self.flags[channel], num_warps=1,
                      extern_libs=self.libs)
        if self.hier is not None:
            node_id, lsa_size, node_rounds = self.hier
            allreduce2_hierarchical_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, node_id,
                self.comm.lsa_rank, self.counters, value,
                SIGNALS=self.signals[channel], LSA_SIZE=lsa_size,
                NODE_ROUNDS=node_rounds, **common)
        elif self.rounds is not None:
            allreduce2_butterfly_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, self.comm.rank,
                self.counters, self.lsa_of, value,
                SIGNALS=self.signals[channel], ROUNDS=self.rounds, **common)
        else:
            allreduce2_all_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, self.comm.rank,
                self.comm.size, self.counters, self.lsa_of, value,
                self.remote_ranks, SIGNAL=self.signals[channel], **common)
        return value


_exchanges: dict[int, tuple[object, Exchange]] = {}


def exchange_for(part, device) -> Exchange:
    entry = _exchanges.get(id(part))
    if entry is not None and entry[0] is part:
        return entry[1]
    ex = Exchange(part, device)
    _exchanges[id(part)] = (part, ex)
    return ex


def close_exchanges() -> None:
    """Destroy every cached Exchange (collective)."""
    while _exchanges:
        _, (_, ex) = _exchanges.popitem()
        ex.close()


def solve(spmv: Spmv, b, tol, maxiter):
    """Pipelined CG from x0 = 0; returns (x[:owned], iterations, history of
    gamma = r.r) as cg_dist.solve does. history[k] is r_k.r_k for every
    pass k made, so a run stopped by maxiter ends at r_{maxiter-1}.r, as
    aCG's does."""
    part = spmv.part
    owned = part.owned
    device = b.device
    ex = exchange_for(part, device)
    grid = acg_kernels.vector_grid(device, owned)
    stream = torch.cuda.current_stream()
    sidestream = torch.cuda.Stream(device)
    copystream = torch.cuda.Stream(device)
    ready, sent = torch.cuda.Event(), torch.cuda.Event()
    copied, received = torch.cuda.Event(), torch.cuda.Event()

    wg = ex.p  # w, owned + ghosts, in the symmetric window
    wg.zero_()
    w = wg[:owned]
    x = torch.zeros(owned, dtype=torch.float64, device=device)
    r = torch.empty_like(x)
    q = torch.zeros_like(x)
    z, t, p = (torch.zeros_like(x) for _ in range(3))
    partials = torch.empty(grid[0], dtype=torch.float64, device=device)
    # [gamma, delta, bb, 0, gamma_prev, alpha_prev (pair 0), (pair 1)]
    s = torch.zeros(8, dtype=torch.float64, device=device)
    gamma_delta, bnrm2sqr = s[0:2], s[2:4]
    prev = (s[4:6], s[6:8])
    host_gamma = torch.empty(1, dtype=torch.float64, pin_memory=True)

    def halo():
        """Start the halo of the window vector on sidestream."""
        tick_kernel[(1,)](ex.counters, CHANNEL=HALO)
        ready.record(stream)
        sidestream.wait_event(ready)
        with torch.cuda.stream(sidestream):
            ex.halo_send()
            sent.record(sidestream)

    def spmv_window(out):
        """out = A w (window vector, halo started by halo())."""
        with nvtx("spmv inner"):
            cg.spmv(part.inner, spmv.inner, wg, out)
        if part.border:
            with nvtx("halo wait"):
                ex.halo_wait()
            with nvtx("spmv outer"):
                cg.spmv(part.outer, spmv.outer, wg[part.interior:],
                        out[part.interior:], accumulate=True)

    # Setup, as aCG (bb is computed and reduced but not used).
    acg_kernels.dot(b, b, bnrm2sqr[0:1], partials, grid)
    ex.allreduce2(bnrm2sqr)
    r.copy_(b)
    w.copy_(r)  # w = A r, through the window vector
    if ex.neighbours:
        halo()
    spmv_window(t)
    if ex.neighbours:
        stream.wait_event(sent)
    w.copy_(t)
    t.zero_()
    prev[0].fill_(math.inf)

    history = []
    threshold = 0.0
    k = 0
    while k < maxiter:
        with nvtx("dots"):
            acg_kernels.dot(r, r, gamma_delta[0:1], partials, grid)
            acg_kernels.dot(w, r, gamma_delta[1:2], partials, grid)
        with nvtx("allreduce"):
            ex.allreduce2(gamma_delta)
        with nvtx("copy gamma"):
            copied.record(stream)
            copystream.wait_event(copied)
            with torch.cuda.stream(copystream):
                host_gamma.copy_(gamma_delta[0:1], non_blocking=True)
                received.record(copystream)
        if ex.neighbours:
            with nvtx("halo send"):
                halo()
        spmv_window(q)
        with nvtx("wait for gamma"):
            received.synchronize()
        history.append(host_gamma.item())
        if k == 0:
            threshold = tol * math.sqrt(history[0])
            if history[0] == 0.0:
                break
        if math.sqrt(history[-1]) < threshold:
            break
        if ex.neighbours:
            stream.wait_event(sent)  # halo_send has read w
        with nvtx("update"):
            pipelined_update_kernel[grid](
                owned, gamma_delta[0:1], gamma_delta[1:2],
                prev[k % 2][0:1], prev[k % 2][1:2],
                prev[1 - k % 2][0:1], prev[1 - k % 2][1:2],
                q, p, r, t, x, z, w, BLOCK=acg_kernels.BLOCK,
                num_warps=acg_kernels.NUM_WARPS)
        k += 1
    if not history:  # maxiter == 0
        acg_kernels.dot(r, r, gamma_delta[0:1], partials, grid)
        history.append(ex.allreduce2(gamma_delta)[0].item())
    if ex.neighbours:
        stream.wait_event(sent)  # the last halo_send has finished
    stream.synchronize()
    return x, k, torch.tensor(history, dtype=torch.float64)


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, solver="triton-acg-pipelined",
                          cleanup=close_exchanges))
