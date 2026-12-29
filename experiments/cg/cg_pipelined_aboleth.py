"""Multi-GPU pipelined CG in Triton with its communication compiled by
Aboleth (Tier 2), each pass replayed as a CUDA graph.

    torchrun --standalone --nproc-per-node 4 \\
        experiments/cg/cg_pipelined_aboleth.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

cg_pipelined_graph.py's solver (aCG's `--solver acg-pipelined`: the same
kernels, streams, order, graphs and convergence test on the GPU) with the
halo and the allreduce written as Aboleth operations inside the Triton
kernels instead of calls into NCCL's device API:

  halo      the send kernel packs w's border values for each neighbour into
            its send area, then `aboleth.put`s them into the neighbour's
            ghost slot and `aboleth.signal`s the slot's epoch (read from
            device counters, as the graph needs) into the neighbour's flag;
            the wait kernel `aboleth.wait_signal`s each neighbour's flag.
  allreduce (gamma, delta) as one pair of doubles carried inside the command
            (`aboleth.put_inline`, no staging buffer), followed by a
            signal: a butterfly on one node, and on several nodes a gather
            to each node's local rank 0, a butterfly between those leaders
            and a broadcast back, as cg_pipelined's hierarchical NCCL
            allreduce. The sums are taken in the same order, so the
            results match cg_pipelined_graph.py bit for bit.

Aboleth compiles each kernel for one transport (P2P within a node, RDMA
between nodes; World.transport_geography), so communication that spans both
is split into one launch per transport: the halo send runs once for the
same-node neighbours and once for the others, and the multi-node allreduce
is three kernels (gather and broadcast over P2P, the leaders' butterfly over
RDMA). Each kernel is compiled and launched inside
`world.compilation(peers=...)` for its peers.

The halo send's transport parts and the reduction run on their own
high-priority streams, forked from and joined back into the caller's
stream, so that a kernel queued behind another launch is not left waiting
for SMs until a long kernel on another stream ends (RESULTS.md section 18).
ABOLETH_CG_STREAMS=0 launches everything on the caller's stream instead.

The halo send can declare reuse (ABOLETH_CG_REUSE=4; default 1, off: it
made no measurable difference across nodes, RESULTS.md section 19): each
halo slot then has REUSE packed send buffers, used in turn by epoch, and
the send waits with
`aboleth.wait(s, iteration=epoch, reuse=REUSE)`, so Aboleth's completion
planning may complete only every few epochs; close() drains the endpoints.
Each halo slot then gets its own endpoint per peer (and the reductions a
third): with one endpoint shared by the two halo slots' kernels (each
polling on its own epochs) and the reductions, the RDMA solve hung, most
likely because one kernel's poll consumed a completion another awaited.
ABOLETH_CG_REUSE=1 keeps one buffer, one endpoint and the plain
`aboleth.wait(s)`.

Set ABOLETH_CG_TRANSPORT=rdma (or proxy) to connect every peer, same-node
ones included, with that transport instead (`World.connect_all`); with
ABOLETH_RDMA_SUBMIT=staged where the GPU may not ring NIC doorbells.
"""

from __future__ import annotations

import math
import os
import pathlib
import sys

import aboleth as _aboleth  # noqa: F401  (configures the plugin before Triton)
import torch
import torch.distributed as dist
import triton
import triton.language as tl

import aboleth.language as aboleth
from aboleth.bootstrap import TorchDistributedBootstrap
from aboleth.world import World

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "gin"))

import acg_kernels  # noqa: E402
import cg  # noqa: E402
import cg_dist  # noqa: E402
import cg_pipelined  # noqa: E402
import nccl_triton as nt  # noqa: E402  (only for wait_host_flag)
from cg_dist import Spmv, nvtx  # noqa: E402
from cg_gin import CHANNEL_A, CHANNEL_B, SEND_BLOCK, tick_kernel  # noqa: E402
from cg_pipelined_graph import PASSES, check_kernel  # noqa: E402

VALUES = cg_pipelined.VALUES  # 2: gamma and delta
# Packed send buffers per halo slot, used in turn by epoch (declared reuse).
REUSE = int(os.environ.get("ABOLETH_CG_REUSE", "1"))
if REUSE < 1:
    raise ValueError(f"ABOLETH_CG_REUSE must be >= 1, got {REUSE}")
# Endpoints per peer: the reductions', then one per halo slot (z/w, or
# CG's slots 0 and 1) when the halo declares reuse.
ENDPOINTS = 3 if REUSE > 1 else 1


# ABOLETH_CG_REDUCE=rdma: in a mixed world, run the hierarchical reduction as
# one kernel over a second World that reaches every peer, same-node ones too,
# over RDMA (RdmaReduction); default "split", one launch per transport.
REDUCE = os.environ.get("ABOLETH_CG_REDUCE", "split")
if REDUCE not in ("split", "rdma"):
    raise ValueError(
        f"ABOLETH_CG_REDUCE must be 'split' or 'rdma', got {REDUCE!r}")
# Testing only: treat groups of this many consecutive ranks as nodes, so the
# hierarchical reduction runs on one machine.
FAKE_LSA = int(os.environ.get("ABOLETH_CG_FAKE_LSA", "0"))
if FAKE_LSA < 0:
    raise ValueError(f"ABOLETH_CG_FAKE_LSA must be >= 0, got {FAKE_LSA}")


def device_index(device) -> int:
    """Explicit CUDA ordinal for `device`, falling back to the current GPU."""
    return (device.index if device.index is not None
            else torch.cuda.current_device())


class RdmaReduction:
    """A second World whose every peer is connected over RDMA, with its own
    arena for the reduction slots and flags:
      [channel A slots][channel B slots]   (slot_elements each, float64)
      [flags (uint64): A, B — size each]
    Its kernels compile for one backend, so the whole reduction is one
    launch."""

    def __init__(self, rank, size, device, slot_elements, tag, runtime=None):
        self.slots = {CHANNEL_A: 0, CHANNEL_B: slot_elements}
        flags = 2 * slot_elements
        self.flags = {CHANNEL_A: flags, CHANNEL_B: flags + size}
        self.arena = torch.zeros(flags + 2 * size, dtype=torch.float64,
                                 device=device)
        local = device_index(device)
        self.world = World(
            rank, size, device=local,
            bootstrap=TorchDistributedBootstrap(dist.group.WORLD),
            runtime=runtime)
        self.world.connect_all(transport="rdma")
        registration = self.world.register(self.arena)
        self.table = self.world.exchange_regions(
            {"reduce": self.world.region("reduce", registration,
                                         self.arena)},
            tag=tag)
        self.key = self.table.local("reduce").lkey
        self.endpoints = self.table.endpoint_handles
        self.arena_table = self.table.regions("reduce")

    def compiled(self, peers):
        return self.world.compilation(peers=peers)

    def close(self):
        if dist.is_initialized():
            dist.barrier()
        try:
            self.table.close()
        finally:
            self.world.close()


def hierarchy_peers(rank, hier):
    """(leader, local peers, node-leader peers) of the hierarchical
    reduction for `rank`."""
    node, lsa_rank, lsa, node_rounds = hier
    leader = node * lsa
    local_peers = [p for p in range(leader, leader + lsa) if p != rank]
    node_peers = [(node ^ (1 << j)) * lsa for j in range(node_rounds)]
    return leader, local_peers, node_peers


def endpoint_lanes(handles, size):
    """The [size x ENDPOINTS] endpoint table as ENDPOINTS tables indexed by
    peer: (the reductions', halo slot 0's, halo slot 1's)."""
    view = handles.reshape(size, ENDPOINTS)
    lanes = [view[:, i].contiguous() for i in range(ENDPOINTS)]
    return lanes[0], tuple(lanes[1:]) if ENDPOINTS > 1 else (lanes[0],) * 2
COLUMNS = 4  # halo table: peer, send start, count, byte offset in its arena


@triton.jit
def halo_send_kernel(endpoints, arena_table, arena, key, counters, w,
                     send_index, table, SLOT: tl.constexpr,
                     SEND: tl.constexpr, STRIDE: tl.constexpr,
                     REUSE: tl.constexpr, FLAGS: tl.constexpr,
                     RANK: tl.constexpr, BLOCK: tl.constexpr):
    """Program i sends neighbour table[i] its border values of w: pack them
    into this slot's send area (buffer epoch % REUSE of REUSE, STRIDE
    elements apart), put them into the neighbour's ghost slot, signal the
    slot's epoch (counters[SLOT]) into its flag for this rank. With REUSE >
    1 the send declares that its buffer is rewritten only REUSE epochs
    later, and Aboleth plans how often to complete."""
    row = table + tl.program_id(0) * 4
    peer = tl.load(row)
    start = tl.load(row + 1)
    count = tl.load(row + 2)
    offset = tl.load(row + 3)
    epoch = tl.load(counters + SLOT)
    out = arena + SEND + (epoch % REUSE) * STRIDE + start
    for j in range(0, count, BLOCK):
        k = j + tl.arange(0, BLOCK)
        live = k < count
        rows = tl.load(send_index + start + k, mask=live, other=0)
        tl.store(out + k, tl.load(w + rows, mask=live), mask=live)
    ep = aboleth.endpoint(endpoints, peer)
    src = aboleth.region(out.to(tl.pointer_type(tl.uint8), bitcast=True),
                         key)
    ghosts = aboleth.remote(arena_table, peer)
    flags = aboleth.remote(arena_table, peer, tl.uint64)
    t = aboleth.put(ep, ghosts.at(offset), src, (count * 8).to(tl.int32))
    s = aboleth.signal(ep, flags.at(FLAGS + RANK), epoch, after=t)
    if REUSE > 1:
        aboleth.wait(s, iteration=epoch, reuse=REUSE)
    else:
        aboleth.wait(s)


@triton.jit
def drain_kernel(endpoints, peers):
    """Program i completes everything outstanding on the endpoint of
    peers[i] (the halo sends' deferred completions)."""
    aboleth.drain(aboleth.endpoint(endpoints, tl.load(peers + tl.program_id(0))))


@triton.jit
def halo_wait_kernel(arena, counters, peers, SLOT: tl.constexpr,
                     FLAGS: tl.constexpr):
    """Program i waits until neighbour peers[i] has signalled this slot's
    epoch (its values are then in the ghost slot)."""
    flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
    aboleth.wait_signal(flags + tl.load(peers + tl.program_id(0)),
                        tl.load(counters + SLOT))


@triton.jit
def allreduce2_butterfly_kernel(endpoints, arena_table, arena, key, counters,
                                value, RANK: tl.constexpr, SIZE: tl.constexpr,
                                CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                                FLAGS: tl.constexpr, ROUNDS: tl.constexpr,
                                INLINE: tl.constexpr):
    """value[0:2] = the sums over ranks (a power of two of them): in round
    j, exchange the running pair with rank ^ 2**j and add, into slot j and
    flag j of the channel. Sender completions overlap the rounds."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    a = tl.load(value)
    b = tl.load(value + 1)
    slots = arena + SLOTS
    flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
    tokens = ()
    for j in tl.static_range(ROUNDS):
        peer = RANK ^ (1 << j)
        ep = aboleth.endpoint(endpoints, peer)
        rvals = aboleth.remote(arena_table, peer, tl.int64)
        rflags = aboleth.remote(arena_table, peer, tl.uint64)
        if INLINE:
            t = aboleth.put_inline(ep, rvals.at(SLOTS + 2 * j),
                                   a.to(tl.int64, bitcast=True),
                                   b.to(tl.int64, bitcast=True))
        else:
            src_ptr = arena + SLOTS + 2 * (SIZE + j)
            tl.store(src_ptr, a)
            tl.store(src_ptr + 1, b)
            src = aboleth.region(
                src_ptr.to(tl.pointer_type(tl.uint8), bitcast=True), key)
            t = aboleth.put(ep, rvals.at(SLOTS + 2 * j), src, 16)
        s = aboleth.signal(ep, rflags.at(FLAGS + j), use, after=t)
        tokens = tokens + (s,)
        aboleth.wait_signal(flags + j, use)
        a = a + tl.load(slots + 2 * j, volatile=True)
        b = b + tl.load(slots + 2 * j + 1, volatile=True)
    tl.store(value, a)
    tl.store(value + 1, b)
    for j in tl.static_range(ROUNDS):
        aboleth.wait(tokens[j])


@triton.jit
def allreduce2_all_kernel(endpoints, arena_table, arena, key, counters, value,
                          RANK: tl.constexpr, SIZE: tl.constexpr,
                          CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                          FLAGS: tl.constexpr, INLINE: tl.constexpr):
    """value[0:2] = the sums over ranks (any number of them): every rank
    posts its pair into slot RANK of every other rank in parallel, waits for
    all incoming slots, sums in rank order, then retires its sends."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    a = tl.load(value)
    b = tl.load(value + 1)
    slots = arena + SLOTS
    flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
    tl.store(slots + 2 * RANK, a)
    tl.store(slots + 2 * RANK + 1, b)
    stage_ptr = arena + SLOTS + 2 * (SIZE + RANK)
    if not INLINE:
        tl.store(stage_ptr, a)
        tl.store(stage_ptr + 1, b)
    tokens = ()
    for q in tl.static_range(SIZE):
        if q != RANK:
            ep = aboleth.endpoint(endpoints, q)
            rvals = aboleth.remote(arena_table, q, tl.int64)
            rflags = aboleth.remote(arena_table, q, tl.uint64)
            if INLINE:
                t = aboleth.put_inline(ep, rvals.at(SLOTS + 2 * RANK),
                                       a.to(tl.int64, bitcast=True),
                                       b.to(tl.int64, bitcast=True))
            else:
                src = aboleth.region(
                    stage_ptr.to(tl.pointer_type(tl.uint8), bitcast=True), key)
                t = aboleth.put(ep, rvals.at(SLOTS + 2 * RANK), src, 16)
            s = aboleth.signal(ep, rflags.at(FLAGS + RANK), use, after=t)
            tokens = tokens + (s,)
    for q in tl.static_range(SIZE):
        if q != RANK:
            aboleth.wait_signal(flags + q, use)
    ta = tl.load(slots, volatile=True)
    tb = tl.load(slots + 1, volatile=True)
    for q in tl.static_range(1, SIZE):
        ta += tl.load(slots + 2 * q, volatile=True)
        tb += tl.load(slots + 2 * q + 1, volatile=True)
    tl.store(value, ta)
    tl.store(value + 1, tb)
    for i in tl.static_range(SIZE - 1):
        aboleth.wait(tokens[i])


@triton.jit
def allreduce2_gather_kernel(endpoints, arena_table, arena, key, counters,
                             value, LEADER: tl.constexpr,
                             LSA_RANK: tl.constexpr, SIZE: tl.constexpr,
                             CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                             FLAGS: tl.constexpr, LSA_SIZE: tl.constexpr,
                             INLINE: tl.constexpr):
    """Hierarchical allreduce, step 1 (P2P): local ranks put their pair
    into slot LSA_RANK of the node leader (local rank 0, rank LEADER),
    which sums its own and theirs in local-rank order into value."""
    use = tl.load(counters + CHANNEL) + 1
    a = tl.load(value)
    b = tl.load(value + 1)
    if LSA_RANK != 0:
        ep = aboleth.endpoint(endpoints, LEADER)
        rvals = aboleth.remote(arena_table, LEADER, tl.int64)
        rflags = aboleth.remote(arena_table, LEADER, tl.uint64)
        if INLINE:
            t = aboleth.put_inline(ep, rvals.at(SLOTS + 2 * LSA_RANK),
                                   a.to(tl.int64, bitcast=True),
                                   b.to(tl.int64, bitcast=True))
        else:
            src_ptr = arena + SLOTS + 2 * (SIZE + LSA_RANK)
            tl.store(src_ptr, a)
            tl.store(src_ptr + 1, b)
            src = aboleth.region(
                src_ptr.to(tl.pointer_type(tl.uint8), bitcast=True), key)
            t = aboleth.put(ep, rvals.at(SLOTS + 2 * LSA_RANK), src, 16)
        s = aboleth.signal(ep, rflags.at(FLAGS + LSA_RANK), use, after=t)
        aboleth.wait(s)
    else:
        slots = arena + SLOTS
        flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
        for local in tl.static_range(1, LSA_SIZE):
            aboleth.wait_signal(flags + local, use)
            a = a + tl.load(slots + 2 * local, volatile=True)
            b = b + tl.load(slots + 2 * local + 1, volatile=True)
        tl.store(value, a)
        tl.store(value + 1, b)


@triton.jit
def allreduce2_leaders_kernel(endpoints, arena_table, arena, key, counters,
                              value, NODE: tl.constexpr, SIZE: tl.constexpr,
                              CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                              FLAGS: tl.constexpr, LSA_SIZE: tl.constexpr,
                              NODE_ROUNDS: tl.constexpr,
                              INLINE: tl.constexpr):
    """Step 2 (RDMA, leaders only): butterfly between node leaders, round j
    into slot and flag LSA_SIZE + j. Sender completions overlap rounds."""
    use = tl.load(counters + CHANNEL) + 1
    a = tl.load(value)
    b = tl.load(value + 1)
    slots = arena + SLOTS
    flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
    tokens = ()
    for j in tl.static_range(NODE_ROUNDS):
        partner = (NODE ^ (1 << j)) * LSA_SIZE
        ep = aboleth.endpoint(endpoints, partner)
        rvals = aboleth.remote(arena_table, partner, tl.int64)
        rflags = aboleth.remote(arena_table, partner, tl.uint64)
        if INLINE:
            t = aboleth.put_inline(ep, rvals.at(SLOTS + 2 * (LSA_SIZE + j)),
                                   a.to(tl.int64, bitcast=True),
                                   b.to(tl.int64, bitcast=True))
        else:
            src_ptr = arena + SLOTS + 2 * (SIZE + LSA_SIZE + j)
            tl.store(src_ptr, a)
            tl.store(src_ptr + 1, b)
            src = aboleth.region(
                src_ptr.to(tl.pointer_type(tl.uint8), bitcast=True), key)
            t = aboleth.put(ep, rvals.at(SLOTS + 2 * (LSA_SIZE + j)), src, 16)
        s = aboleth.signal(ep, rflags.at(FLAGS + LSA_SIZE + j), use, after=t)
        tokens = tokens + (s,)
        aboleth.wait_signal(flags + LSA_SIZE + j, use)
        a = a + tl.load(slots + 2 * (LSA_SIZE + j), volatile=True)
        b = b + tl.load(slots + 2 * (LSA_SIZE + j) + 1, volatile=True)
    tl.store(value, a)
    tl.store(value + 1, b)
    for j in tl.static_range(NODE_ROUNDS):
        aboleth.wait(tokens[j])


@triton.jit
def allreduce2_hier_kernel(endpoints, arena_table, arena, key, counters, value,
                           LEADER: tl.constexpr, LSA_RANK: tl.constexpr,
                           NODE: tl.constexpr, SIZE: tl.constexpr,
                           CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                           FLAGS: tl.constexpr, LSA_SIZE: tl.constexpr,
                           NODE_ROUNDS: tl.constexpr, INLINE: tl.constexpr):
    """The hierarchical allreduce's three steps (gather, node leaders,
    broadcast) in one kernel, in the same order, so the sums are the same
    bits; for one backend (RdmaReduction)."""
    allreduce2_gather_kernel(endpoints, arena_table, arena, key, counters, value,
                             LEADER, LSA_RANK, SIZE, CHANNEL, SLOTS, FLAGS,
                             LSA_SIZE, INLINE)
    tl.debug_barrier()
    if LSA_RANK == 0:
        allreduce2_leaders_kernel(endpoints, arena_table, arena, key, counters,
                                  value, NODE, SIZE, CHANNEL, SLOTS, FLAGS,
                                  LSA_SIZE, NODE_ROUNDS, INLINE)
        tl.debug_barrier()
    allreduce2_broadcast_kernel(endpoints, arena_table, arena, key, counters,
                                value, LEADER, LSA_RANK, SIZE, CHANNEL, SLOTS,
                                FLAGS, LSA_SIZE, INLINE)


@triton.jit
def allreduce2_broadcast_kernel(endpoints, arena_table, arena, key, counters,
                                value, LEADER: tl.constexpr,
                                LSA_RANK: tl.constexpr, SIZE: tl.constexpr,
                                CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                                FLAGS: tl.constexpr, LSA_SIZE: tl.constexpr,
                                INLINE: tl.constexpr):
    """Step 3 (P2P): the leader posts the sums into slot 0 of every local
    rank in parallel and waits for all completions; local ranks wait for
    their slot; then every rank counts the use."""
    use = tl.load(counters + CHANNEL) + 1
    if LSA_RANK == 0:
        a = tl.load(value)
        b = tl.load(value + 1)
        stage_ptr = arena + SLOTS + 2 * SIZE
        if not INLINE:
            tl.store(stage_ptr, a)
            tl.store(stage_ptr + 1, b)
        tokens = ()
        for local in tl.static_range(1, LSA_SIZE):
            peer = LEADER + local
            ep = aboleth.endpoint(endpoints, peer)
            rvals = aboleth.remote(arena_table, peer, tl.int64)
            rflags = aboleth.remote(arena_table, peer, tl.uint64)
            if INLINE:
                t = aboleth.put_inline(ep, rvals.at(SLOTS),
                                       a.to(tl.int64, bitcast=True),
                                       b.to(tl.int64, bitcast=True))
            else:
                src = aboleth.region(
                    stage_ptr.to(tl.pointer_type(tl.uint8), bitcast=True), key)
                t = aboleth.put(ep, rvals.at(SLOTS), src, 16)
            s = aboleth.signal(ep, rflags.at(FLAGS), use, after=t)
            tokens = tokens + (s,)
        for i in tl.static_range(LSA_SIZE - 1):
            aboleth.wait(tokens[i])
    else:
        flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
        aboleth.wait_signal(flags, use)
        tl.store(value, tl.load(arena + SLOTS, volatile=True))
        tl.store(value + 1, tl.load(arena + SLOTS + 1, volatile=True))
    tl.store(counters + CHANNEL, use)


class Exchange:
    """One registered arena per rank, the Aboleth World connecting the
    ranks, and the halo tables, for pipelined CG.

    Arena (float64 elements, every region sized to the max across ranks;
    the same layout as cg_pipelined.Exchange's window):
      [w: owned][ghost_0: ghosts][ghost_1: ghosts]   (total w_size)
      [send_0: REUSE * send_size][send_1: REUSE * send_size]
      [channel A slots: 4 * size][channel B slots: 4 * size] (received, staged)
      [flags (uint64): halo_0, halo_1, A, B, size each]
    Flags keep counting across solves, with the epochs in halo_epoch and
    the channel uses in counters.
    """

    def __init__(self, part, device):
        rank, size = dist.get_rank(), dist.get_world_size()
        self.rank, self.size = rank, size
        h = part.halo
        sizes = torch.tensor([part.owned + 2 * part.ghosts,
                              max(1, int(h.send_counts.sum()))],
                             device=device)
        dist.all_reduce(sizes, op=dist.ReduceOp.MAX)
        w_size, send_size = (int(v) for v in sizes.tolist())
        self.send_stride = send_size
        self.send_offsets = (w_size, w_size + REUSE * send_size)
        slots_a = w_size + 2 * REUSE * send_size
        slots_b = slots_a + VALUES * 2 * size
        flags = slots_b + VALUES * 2 * size
        self.slots = {CHANNEL_A: slots_a, CHANNEL_B: slots_b}
        self.halo_flags = (flags, flags + size)
        self.flags = {CHANNEL_A: flags + 2 * size, CHANNEL_B: flags + 3 * size}
        self.arena = torch.zeros(flags + 4 * size, dtype=torch.float64,
                                 device=device)
        self.wg = self.arena[:part.owned + 2 * part.ghosts]
        self.w = self.arena[:part.owned]
        self.outer_views = (
            self.arena[part.interior:part.owned + part.ghosts],
            self.arena[part.interior + part.ghosts:
                       part.owned + 2 * part.ghosts],
        )

        transport_of = connect_exchange(self, device, "cg-pipelined")

        # Halo tables, one per transport: where this rank's block goes in
        # each neighbour's ghost_0 / ghost_1.
        offsets = {int(q): part.owned + int(h.recv_offsets[i])
                   for i, q in enumerate(h.neighbours)}
        everyone = [None] * size
        dist.all_gather_object(everyone, (offsets, part.ghosts))
        rows = {}
        for i, q in enumerate(h.neighbours):
            qi = int(q)
            peer_offsets, peer_ghosts = everyone[qi]
            base = peer_offsets[rank]
            start, count = int(h.send_offsets[i]), int(h.send_counts[i])
            rows.setdefault(transport_of[qi], []).append(
                (qi, start, count, 8 * base, 8 * (base + peer_ghosts)))
        self.neighbours = len(h.neighbours)
        # (peers, table slot 0, table slot 1), cross-node (non-P2P) parts
        # first: they take longest, so they start first.
        self.halo_parts = []
        for transport, entries in sorted(rows.items(),
                                         key=lambda item: item[0] == "p2p"):
            peers = [e[0] for e in entries]
            self.halo_parts.append((peers, *(
                torch.tensor([(e[0], e[1], e[2], e[3 + s]) for e in entries],
                             dtype=torch.int64, device=device)
                for s in (0, 1))))
        self.neighbour_list = torch.tensor(
            [int(q) for q in h.neighbours] or [0], dtype=torch.int32,
            device=device)
        self.send_index = torch.from_numpy(h.send_index).to(device)

        setup_reduction(self, transport_of, device, VALUES * size, "cg-reduce")
        self.counters = torch.zeros(3, dtype=torch.int64, device=device)
        # Separate streams for the halo and the reduction, so neither
        # queues behind the other.
        self.halo_side = SideStreams(device, max(1, len(self.halo_parts)))
        self.reduce_side = SideStreams(device, 1)
        self.channel = CHANNEL_A
        self.hslot = 0
        self.halo_epoch = [0, 0]

    def _hierarchical_layout(self, transport_of):
        """(node, local rank, local size, node rounds) if the P2P peers form
        contiguous nodes of equal size, a power of two (> 1) of them, and
        every other peer is reached by one transport; else None."""
        rank, size = self.rank, self.size
        if size == 1:
            return None
        local = sorted([rank] + [p for p, t in transport_of.items()
                                 if t == "p2p" and p != rank])
        if FAKE_LSA:
            base = (rank // FAKE_LSA) * FAKE_LSA
            local = list(range(base, min(size, base + FAKE_LSA)))
        lsa = len(local)
        base = (rank // lsa) * lsa
        ok = (lsa > 1 and size > lsa and size % lsa == 0
              and local == list(range(base, base + lsa))
              and (FAKE_LSA > 0 or len({t for p, t in transport_of.items()
                                         if p not in local}) == 1))
        nodes = size // lsa if lsa else 0
        ok = ok and nodes & (nodes - 1) == 0
        everyone = [None] * size
        dist.all_gather_object(everyone, (ok, lsa))
        if not all(e[0] and e[1] == lsa for e in everyone):
            return None
        return rank // lsa, rank % lsa, lsa, nodes.bit_length() - 1

    def drain(self):
        """Complete the halo sends' deferred completions on every endpoint
        (declared reuse leaves some outstanding after the last send)."""
        drain(self)

    def close(self):
        close_exchange(self)

    def _compiled(self, peers):
        return self.world.compilation(peers=peers)

    def _inline_for(self, peers) -> bool:
        return self.transport_of[peers[0]] != "proxy"

    def halo_send(self, slot: int, counters):
        """Send w's border into ghost slot `slot` of every neighbour, with
        the epoch in counters[slot]."""
        def part(peers, table0, table1):
            with self._compiled(peers):
                halo_send_kernel[(len(peers),)](
                    self.halo_endpoints[slot], self.arena_table, self.arena,
                    self.key, counters, self.w, self.send_index,
                    table1 if slot else table0, SLOT=slot,
                    SEND=self.send_offsets[slot], STRIDE=self.send_stride,
                    REUSE=REUSE, FLAGS=self.halo_flags[slot],
                    RANK=self.rank, BLOCK=SEND_BLOCK, num_warps=4)
        self.halo_side.run([lambda p=p: part(*p)
                       for p in self.halo_parts])

    def halo_wait(self, slot: int, counters):
        """Wait until every neighbour's border is in ghost slot `slot`."""
        if self.neighbours:
            with self._compiled(self.any_peers):
                halo_wait_kernel[(self.neighbours,)](
                    self.arena, counters, self.neighbour_list, SLOT=slot,
                    FLAGS=self.halo_flags[slot], num_warps=1)

    def allreduce2(self, value):
        """value[0:2] = the sums over ranks; channels alternate per call.
        Nothing to do on one rank."""
        if self.size == 1:
            self.channel = CHANNEL_B if self.channel == CHANNEL_A else CHANNEL_A
            return value
        self.reduce_side.run([lambda: self._allreduce2(value)])
        return value

    def _allreduce2(self, value):
        channel = self.channel
        self.channel = CHANNEL_B if channel == CHANNEL_A else CHANNEL_A
        common = dict(SIZE=self.size, CHANNEL=channel,
                      SLOTS=self.slots[channel], FLAGS=self.flags[channel],
                      num_warps=1)
        args = (self.endpoints, self.arena_table, self.arena, self.key,
                self.counters, value)
        if self.hier is None:
            inline = self._inline_for(self.any_peers)
            with self._compiled(self.any_peers):
                if self.rounds is not None:
                    allreduce2_butterfly_kernel[(1,)](
                        *args, RANK=self.rank, ROUNDS=self.rounds,
                        INLINE=inline, **common)
                else:
                    allreduce2_all_kernel[(1,)](
                        *args, RANK=self.rank, INLINE=inline, **common)
            return value
        node, lsa_rank, lsa, node_rounds = self.hier
        leader, local_peers, node_peers = hierarchy_peers(self.rank,
                                                          self.hier)
        r = self.rdma_reduce
        if r is not None:
            with r.compiled(local_peers + node_peers):
                allreduce2_hier_kernel[(1,)](
                    r.endpoints, r.arena_table, r.arena, r.key, self.counters,
                    value, LEADER=leader, LSA_RANK=lsa_rank, NODE=node,
                    SIZE=self.size, LSA_SIZE=lsa, NODE_ROUNDS=node_rounds,
                    CHANNEL=channel, SLOTS=r.slots[channel],
                    FLAGS=r.flags[channel], INLINE=True, num_warps=1)
            return value
        local_inline = self._inline_for(local_peers)
        with self._compiled(local_peers):
            allreduce2_gather_kernel[(1,)](
                *args, LEADER=leader, LSA_RANK=lsa_rank, LSA_SIZE=lsa,
                INLINE=local_inline, **common)
        if lsa_rank == 0:
            node_inline = self._inline_for(node_peers)
            with self._compiled(node_peers):
                allreduce2_leaders_kernel[(1,)](
                    *args, NODE=node, LSA_SIZE=lsa, NODE_ROUNDS=node_rounds,
                    INLINE=node_inline, **common)
        with self._compiled(local_peers):
            allreduce2_broadcast_kernel[(1,)](
                *args, LEADER=leader, LSA_RANK=lsa_rank, LSA_SIZE=lsa,
                INLINE=local_inline, **common)
        return value


def connect_exchange(ex, device, tag: str) -> dict[int, str]:
    """Connect an Aboleth World for `ex` (with rank, size, arena), exchange
    its arena region, populate transport partitions and print the peer
    summary on rank 0."""
    rank, size = ex.rank, ex.size
    ex.world = ex.table = None
    transport_of: dict[int, str] = {}
    if size > 1:
        local = device_index(device)
        ex.world = World(
            rank, size, device=local,
            bootstrap=TorchDistributedBootstrap(dist.group.WORLD))
        ex.world.connect_all(
            transport=os.environ.get("ABOLETH_CG_TRANSPORT", "auto"),
            endpoints_per_peer=ENDPOINTS)
        registration = ex.world.register(ex.arena)
        ex.table = ex.world.exchange_regions(
            {"arena": ex.world.region("arena", registration, ex.arena)},
            tag=tag)
        ex.key = ex.table.local("arena").lkey
        ex.endpoints, ex.halo_endpoints = endpoint_lanes(
            ex.table.endpoint_handles, size)
        ex.arena_table = ex.table.regions("arena")
        transport_of = dict(ex.world.transport_geography)
    ex.transport_of = transport_of
    ex.partitions = {}  # transport -> peers
    for peer, transport in sorted(transport_of.items()):
        if peer != rank:
            ex.partitions.setdefault(transport, []).append(peer)
    summary = [None] * size
    dist.all_gather_object(summary, {t: len(p) for t, p in
                                     ex.partitions.items()})
    if rank == 0 and size > 1:
        print("aboleth peers per transport, by rank: " + "; ".join(
            f"{q}: " + ", ".join(f"{n} {t}" for t, n in sorted(m.items()))
            for q, m in enumerate(summary)), file=sys.stderr, flush=True)
    # Kernels with no endpoint (the halo wait) compile in any partition; pick
    # deterministically by transport name so every rank uses the same backend.
    ex.any_peers = (ex.partitions[sorted(ex.partitions)[0]]
                    if ex.partitions else None)
    return transport_of


def setup_reduction(ex, transport_of, device, rdma_slot_elements: int,
                    rdma_tag: str) -> None:
    """Choose hierarchical, butterfly or all-to-all reduction for `ex`, and
    optionally build the all-RDMA RdmaReduction world sharing its runtime."""
    ex.hier = ex._hierarchical_layout(transport_of)
    ex.rounds = None
    if ex.hier is None and ex.size > 1 and len(ex.partitions) > 1:
        raise NotImplementedError(
            "a mixed-transport world needs uniform P2P nodes, a power "
            "of two of them, for the hierarchical reduction")
    if ex.hier is None and ex.size & (ex.size - 1) == 0:
        ex.rounds = ex.size.bit_length() - 1
    ex.rdma_reduce = None
    if REDUCE == "rdma" and ex.hier is not None:
        ex.rdma_reduce = RdmaReduction(
            ex.rank, ex.size, device, rdma_slot_elements, rdma_tag,
            runtime=ex.world.runtime if ex.world is not None else None)


def drain(ex):
    """Drain every endpoint of exchange ex (each lane), one launch per
    transport and lane, and wait for it."""
    tables = {id(t): t for t in (ex.endpoints, *ex.halo_endpoints)}
    for peers in ex.partitions.values():
        index = torch.tensor(peers, dtype=torch.int32, device=ex.arena.device)
        for table in tables.values():
            with ex.world.compilation(peers=peers):
                drain_kernel[(len(peers),)](table, index, num_warps=1)
    torch.cuda.synchronize()


def close_exchange(ex) -> None:
    """Collectively drain (when REUSE > 1) and close `ex`'s Aboleth worlds."""
    if ex.rdma_reduce is not None:
        ex.rdma_reduce.close()
    if ex.world is not None:
        try:
            if REUSE > 1:
                drain(ex)
            if dist.is_initialized():
                dist.barrier()
        finally:
            try:
                ex.table.close()
            finally:
                ex.world.close()


class SideStreams:
    """Run groups of launches each on its own highest-priority stream,
    forked from the current stream and joined back into it, so the caller
    sees the same order as launching them in place. With
    ABOLETH_CG_STREAMS=0 the groups run in place, one after another."""

    def __init__(self, device, count: int):
        self.enabled = os.environ.get("ABOLETH_CG_STREAMS", "1") != "0"
        _, highest = torch.cuda.Stream.priority_range()
        n = count if self.enabled else 0
        self.streams = [torch.cuda.Stream(device, priority=highest)
                        for _ in range(n)]
        self.start = torch.cuda.Event() if n else None
        self.done = [torch.cuda.Event() for _ in range(n)]

    def run(self, groups):
        if not groups:
            return
        if not self.enabled:
            for group in groups:
                group()
            return
        if len(groups) > len(self.streams):
            raise ValueError(
                f"SideStreams has {len(self.streams)} stream(s), "
                f"got {len(groups)} group(s)")
        current = torch.cuda.current_stream()
        self.start.record(current)
        for group, stream, done in zip(groups, self.streams, self.done):
            stream.wait_event(self.start)
            with torch.cuda.stream(stream):
                group()
                done.record(stream)
        for done in self.done[:len(groups)]:
            current.wait_event(done)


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


def solve(spmv: Spmv, b, tol, maxiter, graph=True):
    """Pipelined CG from x0 = 0; returns (x[:owned], iterations, history of
    gamma = r.r) as cg_pipelined_graph.solve does, which this follows line
    for line with the Aboleth exchange. Each pass is a CUDA graph replay,
    or with graph=False, issued kernel by kernel."""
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
            ex.halo_send(slot, counters)
            halo_sent.record(sidestream)

    def spmv_window(out, slot: int):
        """out = A w using ghost slot `slot` (halo started by start_halo)."""
        cg.spmv(part.inner, spmv.inner, w, out)
        if part.border:
            ex.halo_wait(slot, counters)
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

    w.copy_(r)  # w = A r, through the arena's vector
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
    """Compile the kernels and connect the World kernel by kernel, then
    capture and replay, outside the timed solve."""
    solve(spmv, b, tol, maxiter, graph=False)
    solve(spmv, b, tol, 2)


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, warmup=warmup,
                          solver="triton-acg-pipelined-aboleth",
                          cleanup=close_exchanges))
