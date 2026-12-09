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

  halo of w       on sidestream (double-buffered ghosts, starts as soon as w
                  is ready, overlapping dot2 + allreduce2 + inner SpMV)
  gamma = r.r, delta = w.r     (fused dot2 + reduce2, reading r once)
  allreduce(gamma, delta) + copy gamma to host   on reducestream (single
                  16-byte GIN put per cross-node round, overlapping q = A w)
  q = A w         on main stream (inner SpMV, wait halo, outer SpMV)
  wait for gamma; stop if sqrt(gamma) < tol sqrt(gamma_0)
  fused update:   wait for allreduce and halo_send, then
                  beta = gamma / gamma_prev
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

Double-buffering w's ghost slots (and send area, flags and GIN signals) lets
pass k's halo start as soon as pass k - 1 updates w, and lets pass k's
allreduce run on reducestream concurrently with q = A w on the main stream:
pass k + 2 can reuse slot (k % 2) only after pass k + 1's allreduce finishes,
by which time every rank has finished pass k's outer SpMV and update.
"""

from __future__ import annotations

import math
import pathlib
import sys

import torch
import torch.distributed as dist
import triton
import triton.language as tl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "gin"))

import acg_kernels  # noqa: E402
import cg  # noqa: E402
import cg_dist  # noqa: E402
import cg_gin  # noqa: E402
import kernels  # noqa: E402
import nccl_triton as nt  # noqa: E402
from cg_dist import Spmv, nvtx  # noqa: E402
from cg_gin import CHANNEL_A, CHANNEL_B, COLUMNS, SEND_BLOCK  # noqa: E402

VALUES = 2  # numbers per reduction: gamma = r.r and delta = w.r


@triton.jit
def dot2_kernel(r, w, partials_rr, partials_wr, n, BLOCK: tl.constexpr):
    """partials_rr[pid] = share of r.r, partials_wr[pid] = share of w.r
    (reads r once instead of twice)."""
    pid = tl.program_id(0)
    acc_rr = tl.zeros([BLOCK], dtype=tl.float64)
    acc_wr = tl.zeros([BLOCK], dtype=tl.float64)
    for start in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        live = i < n
        ri = tl.load(r + i, mask=live, other=0.0)
        wi = tl.load(w + i, mask=live, other=0.0)
        acc_rr += ri * ri
        acc_wr += wi * ri
    tl.store(partials_rr + pid, tl.sum(acc_rr, axis=0))
    tl.store(partials_wr + pid, tl.sum(acc_wr, axis=0))


@triton.jit
def reduce2_kernel(partials_rr, partials_wr, n, out, BLOCK: tl.constexpr):
    """out[0] = sum(partials_rr[:n]), out[1] = sum(partials_wr[:n])."""
    acc_rr = tl.zeros([BLOCK], dtype=tl.float64)
    acc_wr = tl.zeros([BLOCK], dtype=tl.float64)
    for start in range(0, n, BLOCK):
        i = start + tl.arange(0, BLOCK)
        live = i < n
        acc_rr += tl.load(partials_rr + i, mask=live, other=0.0)
        acc_wr += tl.load(partials_wr + i, mask=live, other=0.0)
    tl.store(out, tl.sum(acc_rr, axis=0))
    tl.store(out + 1, tl.sum(acc_wr, axis=0))


def dot2(r, w, out, partials_rr, partials_wr, grid):
    """out[0] = r.r, out[1] = w.r in two launches."""
    dot2_kernel[grid](r, w, partials_rr, partials_wr, r.numel(),
                      BLOCK=acg_kernels.BLOCK, num_warps=acg_kernels.NUM_WARPS)
    n = grid[0]
    block = min(kernels.REDUCE_BLOCK, max(256, triton.next_power_of_2(n)))
    warps = 4 if block <= 512 else 8 if block <= 2048 else kernels.REDUCE_WARPS
    reduce2_kernel[(1,)](partials_rr, partials_wr, n, out,
                         BLOCK=block, num_warps=warps)


@triton.jit
def pipelined_update_kernel(n, gamma, delta, gamma_prev, alpha_prev,
                            gamma_next, alpha_next, q, p, r, t, x, z, w,
                            stop, BLOCK: tl.constexpr,
                            HAS_STOP: tl.constexpr = False):
    """aCG's acgsolvercuda_pipelined_daxpy_fused_kernel; program 0 stores
    gamma and alpha to gamma_next and alpha_next (aCG: after a grid sync,
    into gamma_prev and alpha_prev). Loads each of the 7 vectors once.
    With HAS_STOP, does nothing if stop[0] != 0 (the convergence test made
    on the GPU, for cg_pipelined_graph.py)."""
    if HAS_STOP:
        go = tl.load(stop) == 0.0
        n = tl.where(go, n, 0)
    else:
        go = True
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
        qi = tl.load(q + i, mask=live, other=0.0)
        wi = tl.load(w + i, mask=live, other=0.0)
        ri = tl.load(r + i, mask=live, other=0.0)
        zi = qi + beta * tl.load(z + i, mask=live, other=0.0)
        ti = wi + beta * tl.load(t + i, mask=live, other=0.0)
        pi = ri + beta * tl.load(p + i, mask=live, other=0.0)
        tl.store(z + i, zi, mask=live)
        tl.store(t + i, ti, mask=live)
        tl.store(p + i, pi, mask=live)
        tl.store(x + i, tl.load(x + i, mask=live, other=0.0) + alpha * pi,
                 mask=live)
        tl.store(r + i, ri - alpha * ti, mask=live)
        tl.store(w + i, wi - alpha * zi, mask=live)
    if (tl.program_id(0) == 0) & go:
        tl.store(gamma_next, g)
        tl.store(alpha_next, alpha)


@triton.jit(do_not_specialize=["epoch"])
def halo_send_eager_kernel(comm, win, rank, epoch, w, send_index, table,
                           send_area, SEND_OFFSET: tl.constexpr,
                           FLAGS: tl.constexpr, SIGNAL: tl.constexpr,
                           BLOCK: tl.constexpr):
    """Program i sends neighbour i its border values of w into the active
    ghost slot (epoch passed directly, no tick_kernel needed)."""
    halo_send(comm, win, rank, epoch, w, send_index, table, send_area,
              SEND_OFFSET, FLAGS, SIGNAL, BLOCK)


@triton.jit
def halo_send(comm, win, rank, epoch, w, send_index, table, send_area,
              SEND_OFFSET: tl.constexpr, FLAGS: tl.constexpr,
              SIGNAL: tl.constexpr, BLOCK: tl.constexpr):
    row = table + tl.program_id(0) * 5
    peer = tl.load(row)
    lsa = tl.load(row + 1)
    start = tl.load(row + 2)
    count = tl.load(row + 3)
    offset = tl.load(row + 4)  # bytes into the neighbour's window
    if lsa >= 0:
        out = nt.lsa_pointer(win, offset, lsa).to(tl.pointer_type(tl.float64))
    else:
        out = send_area + start
    for j in range(0, count, BLOCK):
        k = j + tl.arange(0, BLOCK)
        live = k < count
        rows = tl.load(send_index + start + k, mask=live, other=0)
        tl.store(out + k, tl.load(w + rows, mask=live), mask=live)
    if lsa >= 0:
        nt.lsa_signal(nt.lsa_pointer(win, FLAGS + rank * 8, lsa), epoch)
    else:
        nt.gin_put_signal(comm, peer, win, offset, win,
                          SEND_OFFSET + start * 8, count * 8, SIGNAL)


@triton.jit(do_not_specialize=["epoch", "gin_target"])
def halo_wait_eager_kernel(comm, win, epoch, gin_target, table, neighbours,
                           remote, FLAGS: tl.constexpr, SIGNAL: tl.constexpr):
    """Wait until every neighbour's border values have arrived in the active
    ghost slot."""
    halo_wait(comm, win, epoch, gin_target, table, neighbours, remote,
              FLAGS, SIGNAL)


@triton.jit
def halo_wait(comm, win, epoch, gin_target, table, neighbours, remote,
              FLAGS: tl.constexpr, SIGNAL: tl.constexpr):
    for i in range(neighbours):
        if tl.load(table + i * 5 + 1) >= 0:
            peer = tl.load(table + i * 5)
            nt.lsa_wait(nt.local_pointer(win, FLAGS + peer * 8), epoch)
    if remote > 0:
        nt.gin_wait(comm, SIGNAL, gin_target)


# Pair reductions: each slot holds a 16-byte (a, b) pair, and each cross-node
# round sends both doubles in ONE 16-byte GIN put with ONE signal increment
# (half the WQEs, doorbells and remote RDMA atomics of two 8-byte putValues).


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
                nt.gin_put_signal(comm, q, win, SLOTS + rank * 16, win,
                                  SLOTS + rank * 16, 16, SIGNAL)
    for q in range(size):
        if q != rank:
            if tl.load(lsa_of + q) >= 0:
                nt.lsa_wait(nt.local_pointer(win, FLAGS + q * 8), epoch)
    if remote > 0:
        nt.gin_wait(comm, SIGNAL, epoch * remote)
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
            src_slot = ROUNDS + j
            tl.store(slots + 2 * src_slot, a)
            tl.store(slots + 2 * src_slot + 1, b)
            nt.gin_put_signal(comm, partner, win, SLOTS + j * 16, win,
                              SLOTS + src_slot * 16, 16, SIGNALS + j)
            nt.gin_wait(comm, SIGNALS + j, use)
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
    rank 0, single 16-byte GIN put butterfly among node leaders, LSA
    broadcast."""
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
            dst_slot = LSA_SIZE + j
            src_slot = LSA_SIZE + NODE_ROUNDS + j
            tl.store(slots + 2 * src_slot, a)
            tl.store(slots + 2 * src_slot + 1, b)
            nt.gin_put_signal(comm, partner, win, SLOTS + dst_slot * 16, win,
                              SLOTS + src_slot * 16, 16, SIGNALS + j)
            nt.gin_wait(comm, SIGNALS + j, use)
            a = a + tl.load(slots + 2 * dst_slot, volatile=True)
            b = b + tl.load(slots + 2 * dst_slot + 1, volatile=True)
        for local in tl.static_range(1, LSA_SIZE):
            dst = nt.lsa_pointer(win, SLOTS, local).to(
                tl.pointer_type(tl.float64))
            tl.store(dst, a)
            tl.store(dst + 1, b)
            nt.lsa_signal(nt.lsa_pointer(win, FLAGS, local), use)
    tl.store(value, a)
    tl.store(value + 1, b)


class Exchange:
    """Symmetric window, device communicator and tables for pipelined CG.

    Window (float64 elements; every region sized to the max across ranks):
      [w: owned][ghost_0: ghosts][ghost_1: ghosts]   (total w_size)
      [send_0: send_size][send_1: send_size]
      [channel A slots: 2 * size][channel B slots: 2 * size]
      [flags: halo_0, halo_1, A, B — size uint64s each]

    Because part.outer only indexes columns in [border, border + ghosts),
    window[interior : owned + ghosts] and
    window[interior + ghosts : owned + 2 * ghosts] address ghost_0 and
    ghost_1 directly with zero changes to part.outer or spmv_dot_kernel.
    """

    def __init__(self, part, device):
        self.comm = comm = nt.Comm(device)
        rank, size = comm.rank, comm.size
        h = part.halo
        sizes = torch.tensor([part.owned + 2 * part.ghosts,
                              max(1, int(h.send_counts.sum()))],
                             device=device)
        dist.all_reduce(sizes, op=dist.ReduceOp.MAX)
        w_size, send_size = (int(v) for v in sizes.tolist())
        self.send_offsets = (w_size, w_size + send_size)
        slots_a = w_size + 2 * send_size
        slots_b = slots_a + VALUES * size
        flags = slots_b + VALUES * size
        self.slots = {CHANNEL_A: slots_a * 8, CHANNEL_B: slots_b * 8}
        self.halo_flags = (flags * 8, (flags + size) * 8)
        self.flags = {CHANNEL_A: (flags + 2 * size) * 8,
                      CHANNEL_B: (flags + 3 * size) * 8}
        self.window = comm.window(flags + 4 * size)
        self.wg = self.window.tensor[:part.owned + 2 * part.ghosts]
        self.w = self.window.tensor[:part.owned]
        self.outer_views = (
            self.window.tensor[part.interior:part.owned + part.ghosts],
            self.window.tensor[part.interior + part.ghosts:
                               part.owned + 2 * part.ghosts],
        )
        self.send_areas = (
            self.window.tensor[w_size:w_size + send_size],
            self.window.tensor[w_size + send_size:w_size + 2 * send_size],
        )

        # Where this rank's block goes in each neighbour's ghost_0 / ghost_1.
        offsets = {int(q): part.owned + int(h.recv_offsets[i])
                   for i, q in enumerate(h.neighbours)}
        everyone = [None] * size
        dist.all_gather_object(everyone, (offsets, part.ghosts))
        table0, table1 = [], []
        for i, q in enumerate(h.neighbours):
            qi = int(q)
            peer_offsets, peer_ghosts = everyone[qi]
            base = peer_offsets[rank]
            lsa = int(comm.lsa_of[qi])
            start = int(h.send_offsets[i])
            count = int(h.send_counts[i])
            table0.append((qi, lsa, start, count, 8 * base))
            table1.append((qi, lsa, start, count, 8 * (base + peer_ghosts)))
        self.neighbours = len(table0)
        self.tables = (
            torch.tensor(table0 or [[0] * COLUMNS], dtype=torch.int64,
                         device=device),
            torch.tensor(table1 or [[0] * COLUMNS], dtype=torch.int64,
                         device=device),
        )
        self.remote_neighbours = sum(1 for t in table0 if t[1] < 0)
        self.remote_ranks = int((comm.lsa_of < 0).sum())
        self.hier = cg_gin._hierarchical_layout(comm)
        if self.hier is not None:
            self.rounds = None
            per_channel = self.hier[2]
        elif cg_gin._is_power_of_two(size):
            self.rounds = size.bit_length() - 1
            per_channel = self.rounds or 1
        else:
            self.rounds = None
            per_channel = 1
        # GIN signals: 0, 1 for halo_0/halo_1; then per_channel per reduction
        # channel.
        self.halo_signals = (0, 1)
        self.signals = {CHANNEL_A: 2, CHANNEL_B: 2 + per_channel}
        self.send_index = torch.from_numpy(h.send_index).to(device)
        self.lsa_of = torch.tensor(comm.lsa_of, device=device)
        self.counters = torch.zeros(3, dtype=torch.int64, device=device)
        comm.create_dev_comm(
            gin_signals=2 + 2 * per_channel if self.remote_ranks else 0)
        self.libs = nt.extern_libs(device)
        self.channel = CHANNEL_A
        self.hslot = 0
        self.halo_epoch = [0, 0]

    def close(self):
        self.comm.close()

    def next_halo(self) -> tuple[int, int]:
        """Claim the next alternating halo slot (0 or 1) and its epoch."""
        slot = self.hslot
        self.hslot = 1 - slot
        self.halo_epoch[slot] += 1
        return slot, self.halo_epoch[slot]

    def halo_send(self, slot: int, epoch: int):
        if self.neighbours:
            halo_send_eager_kernel[(self.neighbours,)](
                self.comm.dev_comm, self.window.handle, self.comm.rank,
                epoch, self.w, self.send_index, self.tables[slot],
                self.send_areas[slot],
                SEND_OFFSET=self.send_offsets[slot] * 8,
                FLAGS=self.halo_flags[slot], SIGNAL=self.halo_signals[slot],
                BLOCK=SEND_BLOCK, num_warps=4, extern_libs=self.libs)

    def halo_wait(self, slot: int, epoch: int):
        if self.neighbours:
            halo_wait_eager_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, epoch,
                epoch * self.remote_neighbours, self.tables[slot],
                self.neighbours, self.remote_neighbours,
                FLAGS=self.halo_flags[slot], SIGNAL=self.halo_signals[slot],
                num_warps=1, extern_libs=self.libs)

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
    stream = torch.cuda.current_stream(device)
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
    # [gamma, delta, bb, 0, gamma_prev, alpha_prev (pair 0), (pair 1)]
    s = torch.zeros(8, dtype=torch.float64, device=device)
    gamma_delta, bnrm2sqr = s[0:2], s[2:4]
    prev = (s[4:6], s[6:8])
    host_gamma = torch.empty(1, dtype=torch.float64, pin_memory=True)

    def start_halo() -> tuple[int, int]:
        """Start the halo of w into the next ghost slot on sidestream."""
        slot, epoch = ex.next_halo()
        sidestream.wait_event(w_ready)
        with torch.cuda.stream(sidestream):
            ex.halo_send(slot, epoch)
            halo_sent.record(sidestream)
        return slot, epoch

    def spmv_window(out, slot: int, epoch: int):
        """out = A w using ghost slot `slot` (halo started by start_halo)."""
        with nvtx("spmv inner"):
            cg.spmv(part.inner, spmv.inner, w, out)
        if part.border:
            with nvtx("halo wait"):
                ex.halo_wait(slot, epoch)
            with nvtx("spmv outer"):
                cg.spmv(part.outer, spmv.outer, ex.outer_views[slot],
                        out[part.interior:], accumulate=True)

    # Setup, as aCG (bb is computed and reduced but not used).
    acg_kernels.dot(b, b, bnrm2sqr[0:1], partials_rr, grid)
    ex.allreduce2(bnrm2sqr)
    r.copy_(b)
    if maxiter <= 0:
        acg_kernels.dot(r, r, gamma_delta[0:1], partials_rr, grid)
        gamma0 = ex.allreduce2(gamma_delta)[0].item()
        stream.synchronize()
        return x, 0, torch.tensor([gamma0], dtype=torch.float64)

    w.copy_(r)  # w = A r, through the window vector
    w_ready.record(stream)
    slot, epoch = start_halo() if ex.neighbours else (0, 0)
    spmv_window(t, slot, epoch)
    if ex.neighbours:
        stream.wait_event(halo_sent)
    w.copy_(t)
    w_ready.record(stream)
    t.zero_()
    prev[0].fill_(math.inf)

    history = []
    threshold = 0.0
    k = 0
    while k < maxiter:
        # Start w's halo immediately (double-buffered ghosts) so it overlaps
        # dot2, allreduce2, and the inner SpMV.
        if ex.neighbours:
            with nvtx("halo send"):
                slot, epoch = start_halo()
        else:
            slot, epoch = 0, 0
        with nvtx("dot2"):
            dot2(r, w, gamma_delta, partials_rr, partials_wr, grid)
            dots_ready.record(stream)
        # Run allreduce2 + host copy on reducestream concurrently with q = A w.
        with nvtx("allreduce"):
            reducestream.wait_event(dots_ready)
            with torch.cuda.stream(reducestream):
                ex.allreduce2(gamma_delta)
                reduce_done.record(reducestream)
                host_gamma.copy_(gamma_delta[0:1], non_blocking=True)
                received.record(reducestream)
        spmv_window(q, slot, epoch)
        with nvtx("wait for gamma"):
            received.synchronize()
        g_val = max(host_gamma.item(), 0.0)
        history.append(g_val)
        if k == 0:
            threshold = tol * math.sqrt(g_val)
            if g_val == 0.0:
                break
        if math.sqrt(g_val) < threshold:
            break
        stream.wait_event(reduce_done)
        if ex.neighbours:
            stream.wait_event(halo_sent)  # halo_send has read w
        with nvtx("update"):
            pipelined_update_kernel[grid](
                owned, gamma_delta[0:1], gamma_delta[1:2],
                prev[k % 2][0:1], prev[k % 2][1:2],
                prev[1 - k % 2][0:1], prev[1 - k % 2][1:2],
                q, p, r, t, x, z, w, gamma_delta, BLOCK=acg_kernels.BLOCK,
                num_warps=acg_kernels.NUM_WARPS)
            w_ready.record(stream)
        k += 1

    if ex.neighbours:
        sidestream.synchronize()
    reducestream.synchronize()
    stream.synchronize()
    return x, k, torch.tensor(history, dtype=torch.float64)


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, solver="triton-acg-pipelined",
                          cleanup=close_exchanges))
