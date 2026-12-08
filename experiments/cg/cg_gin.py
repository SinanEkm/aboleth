"""Multi-GPU Triton CG with GPU-initiated communication through NCCL's
device API: NVLink stores (LSA) within a node, GIN puts between nodes.

    torchrun --standalone --nproc-per-node 4 experiments/cg/cg_gin.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

cg_graph.py's solver (same kernels, order and CUDA graph per iteration)
with the NCCL calls of torch.distributed replaced by Triton kernels that
communicate themselves (gin/nccl_triton.py):

  halo:      p lives in a symmetric window. One program per neighbour
             gathers the border values and stores them straight into the
             neighbour's ghost slots (LSA) and raises a flag there, or packs
             them into the window's send area and puts them with one GIN put
             that increments the neighbour's signal. Before the outer SpMV a
             one-program kernel waits for every neighbour.
  reduction: after the dot product, a one-program kernel combines the
             ranks' values. Across nodes with uniform LSA teams and a power
             of two of nodes, a hierarchical reduction gathers within each
             node over NVLink to local rank 0, runs a power-of-two butterfly
             between node leaders using inline GIN puts (putValue, no HBM DMA
             read), and broadcasts back over NVLink. On a single node (or 1
             GPU per node) with a power of two of ranks, a flat butterfly is
             used; otherwise every rank sends to every other and sums in rank
             order. In all cases every rank gets the exact same bits. The two
             reductions of an iteration use two channels (slots, flags,
             signals and counter each), alternating: a rank can write the
             next value of a channel only after every rank has contributed to
             the other one, and so has read this one. Inline puts also have
             no source buffer to flush.

The order of the additions in the reductions differs from NCCL's ring
allreduce, so on several ranks the results equal cg_dist's and cg_graph's
to rounding; on one rank, bit for bit. Flags and signals count uses: a
counter per channel in device memory (a CUDA graph cannot change kernel
arguments) is incremented on the main stream before each use.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "gin"))

import acg_kernels  # noqa: E402
import cg  # noqa: E402
import cg_dist  # noqa: E402
import nccl_triton as nt  # noqa: E402
from cg_dist import Spmv, nvtx  # noqa: E402

HALO, CHANNEL_A, CHANNEL_B = 0, 1, 2  # counters (and GIN signal bases)
SEND_BLOCK = 1024
COLUMNS = 5  # neighbour table: peer, LSA rank, send start, count, offset


@triton.jit
def tick_kernel(counters, CHANNEL: tl.constexpr):
    tl.store(counters + CHANNEL, tl.load(counters + CHANNEL) + 1)


@triton.jit
def halo_send_kernel(comm, win, rank, counters, p, send_index, table,
                     send_area, SEND_OFFSET: tl.constexpr,
                     FLAGS: tl.constexpr, BLOCK: tl.constexpr):
    """Program i sends neighbour i its border values of p."""
    row = table + tl.program_id(0) * 5
    peer = tl.load(row)
    lsa = tl.load(row + 1)
    start = tl.load(row + 2)
    count = tl.load(row + 3)
    offset = tl.load(row + 4)  # bytes into the neighbour's window
    epoch = tl.load(counters + 0)
    if lsa >= 0:
        out = nt.lsa_pointer(win, offset, lsa).to(tl.pointer_type(tl.float64))
    else:
        out = send_area + start
    for j in range(0, count, BLOCK):
        k = j + tl.arange(0, BLOCK)
        live = k < count
        rows = tl.load(send_index + start + k, mask=live, other=0)
        tl.store(out + k, tl.load(p + rows, mask=live), mask=live)
    if lsa >= 0:
        nt.lsa_signal(nt.lsa_pointer(win, FLAGS + rank * 8, lsa), epoch)
    else:
        nt.gin_put_signal(comm, peer, win, offset, win,
                          SEND_OFFSET + start * 8, count * 8, 0)


@triton.jit
def halo_wait_kernel(comm, win, counters, table, neighbours, remote,
                     FLAGS: tl.constexpr):
    """Wait until every neighbour's border values have arrived."""
    epoch = tl.load(counters + 0)
    for i in range(neighbours):
        if tl.load(table + i * 5 + 1) >= 0:
            peer = tl.load(table + i * 5)
            nt.lsa_wait(nt.local_pointer(win, FLAGS + peer * 8), epoch)
    if remote > 0:
        nt.gin_wait(comm, 0, epoch * remote)


@triton.jit
def allreduce_all_kernel(comm, win, rank, size, counters, lsa_of, value,
                         remote, CHANNEL: tl.constexpr, SIGNAL: tl.constexpr,
                         SLOTS: tl.constexpr, FLAGS: tl.constexpr):
    """value[0] = the sum over ranks of value[0], added in rank order: every
    rank sends its value to every other rank (any number of ranks)."""
    epoch = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, epoch)
    v = tl.load(value)
    slots = nt.local_pointer(win, SLOTS).to(tl.pointer_type(tl.float64))
    tl.store(slots + rank, v)
    for q in range(size):
        if q != rank:
            lsa = tl.load(lsa_of + q)
            if lsa >= 0:
                dst = nt.lsa_pointer(win, SLOTS + rank * 8, lsa)
                tl.store(dst.to(tl.pointer_type(tl.float64)), v)
                nt.lsa_signal(nt.lsa_pointer(win, FLAGS + rank * 8, lsa),
                              epoch)
            else:
                nt.gin_put_value_signal(comm, q, win, SLOTS + rank * 8, v,
                                        SIGNAL)
    for q in range(size):
        if q != rank:
            if tl.load(lsa_of + q) >= 0:
                nt.lsa_wait(nt.local_pointer(win, FLAGS + q * 8), epoch)
    if remote > 0:
        nt.gin_wait(comm, SIGNAL, epoch * remote)
    total = tl.load(slots, volatile=True)
    for q in range(1, size):
        total += tl.load(slots + q, volatile=True)
    tl.store(value, total)


@triton.jit
def allreduce_butterfly_kernel(comm, win, rank, counters, lsa_of, value,
                               CHANNEL: tl.constexpr, SIGNALS: tl.constexpr,
                               SLOTS: tl.constexpr, FLAGS: tl.constexpr,
                               ROUNDS: tl.constexpr):
    """value[0] = the sum over ranks of value[0] (a power of two of them):
    in round j, exchange the running sum with rank ^ 2**j and add. Partners
    add the same two numbers, and a + b == b + a, so every rank ends with
    the same bits. Each round has its own flag and GIN signal (SIGNALS + j),
    which its partner raises once per use: a partner of a later round may
    send before an earlier round's partner has."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    v = tl.load(value)
    slots = nt.local_pointer(win, SLOTS).to(tl.pointer_type(tl.float64))
    for j in tl.static_range(ROUNDS):
        partner = rank ^ (1 << j)
        tag = (use - 1) * ROUNDS + j + 1
        lsa = tl.load(lsa_of + partner)
        if lsa >= 0:
            dst = nt.lsa_pointer(win, SLOTS + j * 8, lsa)
            tl.store(dst.to(tl.pointer_type(tl.float64)), v)
            nt.lsa_signal(nt.lsa_pointer(win, FLAGS + j * 8, lsa), tag)
            nt.lsa_wait(nt.local_pointer(win, FLAGS + j * 8), tag)
        else:
            nt.gin_put_value_signal(comm, partner, win, SLOTS + j * 8, v,
                                    SIGNALS + j)
            nt.gin_wait(comm, SIGNALS + j, use)
        v = v + tl.load(slots + j, volatile=True)
    tl.store(value, v)


@triton.jit
def allreduce_hierarchical_kernel(comm, win, node_id, lsa_rank, counters,
                                  value, CHANNEL: tl.constexpr,
                                  SIGNALS: tl.constexpr, SLOTS: tl.constexpr,
                                  FLAGS: tl.constexpr,
                                  LSA_SIZE: tl.constexpr,
                                  NODE_ROUNDS: tl.constexpr):
    """Hierarchical allreduce for uniform multi-node LSA teams with a power
    of two of nodes: LSA gather to local rank 0, inline GIN butterfly among
    node leaders (1 NIC stream per node), then LSA broadcast back."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    v = tl.load(value)
    slots = nt.local_pointer(win, SLOTS).to(tl.pointer_type(tl.float64))
    if lsa_rank != 0:
        dst = nt.lsa_pointer(win, SLOTS + lsa_rank * 8, 0)
        tl.store(dst.to(tl.pointer_type(tl.float64)), v)
        nt.lsa_signal(nt.lsa_pointer(win, FLAGS + lsa_rank * 8, 0), use)
        nt.lsa_wait(nt.local_pointer(win, FLAGS), use)
        v = tl.load(slots, volatile=True)
    else:
        for local in tl.static_range(1, LSA_SIZE):
            nt.lsa_wait(nt.local_pointer(win, FLAGS + local * 8), use)
            v = v + tl.load(slots + local, volatile=True)
        for j in tl.static_range(NODE_ROUNDS):
            partner = (node_id ^ (1 << j)) * LSA_SIZE
            nt.gin_put_value_signal(comm, partner, win,
                                    SLOTS + (LSA_SIZE + j) * 8, v,
                                    SIGNALS + j)
            nt.gin_wait(comm, SIGNALS + j, use)
            v = v + tl.load(slots + LSA_SIZE + j, volatile=True)
        for local in tl.static_range(1, LSA_SIZE):
            dst = nt.lsa_pointer(win, SLOTS, local)
            tl.store(dst.to(tl.pointer_type(tl.float64)), v)
            nt.lsa_signal(nt.lsa_pointer(win, FLAGS, local), use)
    tl.store(value, v)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _hierarchical_layout(comm: nt.Comm):
    """Return (node_id, lsa_size, node_rounds) if ranks form uniform
    contiguous LSA teams across a power-of-two number of nodes (> 1), else
    None."""
    lsa_size = comm.lsa_size
    size = comm.size
    if lsa_size <= 1 or size <= lsa_size or size % lsa_size != 0:
        return None
    nodes = size // lsa_size
    if not _is_power_of_two(nodes):
        return None
    base = (comm.rank // lsa_size) * lsa_size
    expected = np.full(size, -1, dtype=np.int32)
    expected[base:base + lsa_size] = np.arange(lsa_size, dtype=np.int32)
    local_ok = bool(comm.lsa_rank == comm.rank % lsa_size
                    and np.array_equal(comm.lsa_of, expected))
    all_ok = [None] * size
    dist.all_gather_object(all_ok, local_ok)
    if not all(all_ok):
        return None
    return comm.rank // lsa_size, lsa_size, nodes.bit_length() - 1


class Exchange:
    """The symmetric window, device communicator and tables of one rank.

    Window (float64 elements; every region as large as the largest rank's):
    [p: owned + ghosts][send area][channel A slots: values * size][channel B
    slots: values * size][flags: halo, A, B, size each]. `values` is how
    many numbers one reduction combines (1 here; 2 in cg_pipelined.py).
    Created once per partition and kept, so flags and counters keep
    counting across solves; call `close()` (or `close_exchanges()`) before
    destroying the process group.
    """

    def __init__(self, part, device, values=1):
        self.comm = comm = nt.Comm(device)
        rank, size = comm.rank, comm.size
        h = part.halo
        sizes = torch.tensor([part.owned + part.ghosts,
                              max(1, int(h.send_counts.sum()))],
                             device=device)
        dist.all_reduce(sizes, op=dist.ReduceOp.MAX)
        p_size, send_size = (int(v) for v in sizes.tolist())
        self.send_offset = p_size
        slots_a = p_size + send_size
        slots_b = slots_a + values * size
        flags = slots_b + values * size
        self.slots = {CHANNEL_A: slots_a * 8, CHANNEL_B: slots_b * 8}
        self.flags = {HALO: flags * 8, CHANNEL_A: (flags + size) * 8,
                      CHANNEL_B: (flags + 2 * size) * 8}
        self.window = comm.window(flags + 3 * size)
        self.p = self.window.tensor[:part.owned + part.ghosts]
        self.send_area = self.window.tensor[p_size:p_size + send_size]

        # Where this rank's block goes in each neighbour's p.
        offsets = {int(q): part.owned + int(h.recv_offsets[i])
                   for i, q in enumerate(h.neighbours)}
        everyone = [None] * size
        dist.all_gather_object(everyone, offsets)
        table = [(int(q), int(comm.lsa_of[q]), int(h.send_offsets[i]),
                  int(h.send_counts[i]), 8 * everyone[int(q)][rank])
                 for i, q in enumerate(h.neighbours)]
        self.neighbours = len(table)
        self.table = torch.tensor(table or [[0] * COLUMNS], dtype=torch.int64,
                                  device=device)
        self.remote_neighbours = sum(1 for t in table if t[1] < 0)
        self.remote_ranks = int((comm.lsa_of < 0).sum())
        self.hier = _hierarchical_layout(comm)
        if self.hier is not None:
            self.rounds = None
            per_channel = self.hier[2]  # node_rounds GIN signals per channel
        elif _is_power_of_two(size):
            self.rounds = size.bit_length() - 1
            per_channel = self.rounds or 1
        else:
            self.rounds = None
            per_channel = 1
        # GIN signals: 0 for the halo, then per_channel per reduction channel.
        self.signals = {CHANNEL_A: 1, CHANNEL_B: 1 + per_channel}
        self.send_index = torch.from_numpy(h.send_index).to(device)
        self.lsa_of = torch.tensor(comm.lsa_of, device=device)
        self.counters = torch.zeros(3, dtype=torch.int64, device=device)
        comm.create_dev_comm(
            gin_signals=1 + 2 * per_channel if self.remote_ranks else 0)
        self.libs = nt.extern_libs(device)

    def close(self):
        self.comm.close()

    def halo_send(self):
        if self.neighbours:
            halo_send_kernel[(self.neighbours,)](
                self.comm.dev_comm, self.window.handle, self.comm.rank,
                self.counters, self.p, self.send_index, self.table,
                self.send_area, SEND_OFFSET=self.send_offset * 8,
                FLAGS=self.flags[HALO], BLOCK=SEND_BLOCK, num_warps=4,
                extern_libs=self.libs)

    def halo_wait(self):
        if self.neighbours:
            halo_wait_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, self.counters,
                self.table, self.neighbours, self.remote_neighbours,
                FLAGS=self.flags[HALO], num_warps=1, extern_libs=self.libs)

    def allreduce(self, value, channel):
        if self.hier is not None:
            node_id, lsa_size, node_rounds = self.hier
            allreduce_hierarchical_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, node_id,
                self.comm.lsa_rank, self.counters, value, CHANNEL=channel,
                SIGNALS=self.signals[channel], SLOTS=self.slots[channel],
                FLAGS=self.flags[channel], LSA_SIZE=lsa_size,
                NODE_ROUNDS=node_rounds, num_warps=1, extern_libs=self.libs)
        elif self.rounds is not None:
            allreduce_butterfly_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, self.comm.rank,
                self.counters, self.lsa_of, value, CHANNEL=channel,
                SIGNALS=self.signals[channel], SLOTS=self.slots[channel],
                FLAGS=self.flags[channel], ROUNDS=self.rounds, num_warps=1,
                extern_libs=self.libs)
        else:
            allreduce_all_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, self.comm.rank,
                self.comm.size, self.counters, self.lsa_of, value,
                self.remote_ranks, CHANNEL=channel,
                SIGNAL=self.signals[channel], SLOTS=self.slots[channel],
                FLAGS=self.flags[channel], num_warps=1, extern_libs=self.libs)
        return value


_exchanges: dict[int, tuple[object, Exchange]] = {}


def exchange_for(spmv: Spmv, device) -> Exchange:
    key = id(spmv.part)
    entry = _exchanges.get(key)
    if entry is not None and entry[0] is spmv.part:
        return entry[1]
    ex = Exchange(spmv.part, device)
    _exchanges[key] = (spmv.part, ex)
    return ex


def close_exchanges() -> None:
    """Destroy every cached Exchange (collective)."""
    while _exchanges:
        _, (_, ex) = _exchanges.popitem()
        ex.close()


def solve(spmv: Spmv, b, tol, maxiter, graph=True):
    """CG from x0 = 0; returns (x[:owned], executed iterations, r.r history)
    as cg_dist.solve does. Each iteration is a CUDA graph replay, or with
    graph=False, issued kernel by kernel."""
    part = spmv.part
    owned = part.owned
    device = b.device
    ex = exchange_for(spmv, device)
    grid = acg_kernels.vector_grid(device, owned)
    x = torch.zeros(owned, dtype=torch.float64, device=device)
    r = torch.empty_like(x)
    pg = ex.p
    pg.zero_()
    p = pg[:owned]
    t = torch.empty_like(x)
    partials = torch.empty(grid[0], dtype=torch.float64, device=device)
    bnrm2sqr, rnrm2sqr, rnrm2sqr_prev, pdott = torch.zeros(
        4, 1, dtype=torch.float64, device=device)
    host_rnrm2sqr = torch.empty(1, dtype=torch.float64, pin_memory=True)
    host_done = torch.zeros(1, dtype=torch.int64, pin_memory=True)
    sidestream = torch.cuda.Stream(device)
    copystream = torch.cuda.Stream(device)
    p_ready, sent = torch.cuda.Event(), torch.cuda.Event()
    copied, received = torch.cuda.Event(), torch.cuda.Event()

    # Channels alternate A, B, A, B, ... (see the module docstring).
    acg_kernels.dot(b, b, bnrm2sqr, partials, grid)
    ex.allreduce(bnrm2sqr, CHANNEL_A).item()  # as in aCG; not used
    r.copy_(b)
    p.copy_(r)
    acg_kernels.dot(r, r, rnrm2sqr, partials, grid)
    history = [ex.allreduce(rnrm2sqr, CHANNEL_B).item()]
    threshold = tol * math.sqrt(history[0])
    if history[0] == 0.0 or math.sqrt(history[0]) < threshold:
        return x, 0, torch.tensor(history, dtype=torch.float64)

    def iteration():
        stream = torch.cuda.current_stream()
        if ex.neighbours:
            tick_kernel[(1,)](ex.counters, CHANNEL=HALO)
            p_ready.record(stream)
            sidestream.wait_event(p_ready)
            with torch.cuda.stream(sidestream):
                ex.halo_send()
                sent.record(sidestream)
        cg.spmv(part.inner, spmv.inner, pg, t)
        if part.border:
            ex.halo_wait()
            cg.spmv(part.outer, spmv.outer, pg[part.interior:],
                    t[part.interior:], accumulate=True)
        acg_kernels.dot(p, t, pdott, partials, grid)
        # Ensure halo_send has finished using p and the GIN QP before allreduce.
        if ex.neighbours:
            stream.wait_event(sent)
        ex.allreduce(pdott, CHANNEL_A)
        rnrm2sqr_prev.copy_(rnrm2sqr)
        acg_kernels.daxpy_minus_alpha(rnrm2sqr, pdott, t, r, grid)
        acg_kernels.dot(r, r, rnrm2sqr, partials, grid)
        ex.allreduce(rnrm2sqr, CHANNEL_B)
        copied.record(stream)
        copystream.wait_event(copied)
        with torch.cuda.stream(copystream):
            host_rnrm2sqr.copy_(rnrm2sqr, non_blocking=True)
            host_done.copy_(ex.counters[CHANNEL_B:CHANNEL_B + 1],
                            non_blocking=True)
            received.record(copystream)
        acg_kernels.daxpy_alpha(rnrm2sqr_prev, pdott, p, x, grid)
        acg_kernels.daypx_beta(rnrm2sqr, rnrm2sqr_prev, p, r, grid)
        stream.wait_event(received)

    replay = iteration
    if graph and maxiter > 0:
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with nvtx("capture"):
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                iteration()
        replay = g.replay
    stream = torch.cuda.current_stream()
    base_use = int(ex.counters[CHANNEL_B].item())

    k = 0
    while k < maxiter:
        with nvtx("replay"):
            replay()
        with nvtx("wait for r.r"):
            # Wake as soon as copystream delivers r.r, while daxpy_alpha and
            # daypx_beta still run on `stream`, overlapping host check and the
            # next graph replay with those trailing vector updates.
            nt.wait_host_flag(host_done, base_use + k + 1)
        k += 1
        history.append(host_rnrm2sqr.item())
        if math.sqrt(history[-1]) < threshold:
            break
    stream.synchronize()
    return x, k, torch.tensor(history, dtype=torch.float64)


def warmup(spmv, b, tol, maxiter):
    """Compile the kernels and connect NCCL kernel by kernel, then capture
    and replay once, outside the timed solve."""
    solve(spmv, b, tol, maxiter, graph=False)
    solve(spmv, b, tol, 2)


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, warmup=warmup, solver="triton-acg-gin",
                          cleanup=close_exchanges))
