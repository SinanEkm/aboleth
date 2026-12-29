"""Multi-GPU pipelined BiCGStab in Triton with its communication compiled
by Aboleth (Tier 2).

    torchrun --standalone --nproc-per-node 4 \\
        experiments/cg/bicgstab_pipelined_aboleth.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

bicgstab_pipelined.py's solver (aCG's `acg-pipelined-bicgstab-rr`: the same
kernels, streams, order and residual replacement) with an Exchange whose
halo and reductions are Aboleth operations inside the Triton kernels instead
of calls into NCCL's device API; bicgstab_pipelined_aboleth_graph.py is the
CUDA-graph version.

  halo      cg_pipelined_aboleth's send and wait kernels, for z's and w's
            ghosts: pack each neighbour's border values into the send area,
            `aboleth.put` them into the neighbour's ghosts and
            `aboleth.signal` the epoch (device counters) into its flag.
  reduction up to 8 values (BiCGStab reduces 1, 2 or 5), staged in the
            arena and sent with `aboleth.put` and `aboleth.signal`: all to
            all, a butterfly, or on several nodes a gather to each node's
            local rank 0, a butterfly between those leaders and a broadcast,
            as bicgstab_pipelined's NCCL kernels. The sums are taken in the
            same order, so the results match bicgstab_pipelined.py bit for
            bit (given the same SpMV configurations).

As in cg_pipelined_aboleth.py, each kernel is compiled for one transport, so
communication that spans P2P and RDMA is one launch per transport, inside
`world.compilation(peers=...)`, and those launches run on their own
high-priority streams (cg_pipelined_aboleth.SideStreams; ABOLETH_CG_STREAMS=0
launches them in place). ABOLETH_CG_TRANSPORT=rdma (or proxy) connects every
peer with that transport instead.
"""

from __future__ import annotations

import os
import pathlib
import sys

import aboleth as _aboleth  # noqa: F401  (configures the plugin before Triton)
import torch
import torch.distributed as dist
import triton
import triton.language as tl

import aboleth.language as aboleth

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "gin"))

import bicgstab_pipelined as bp  # noqa: E402
import cg_dist  # noqa: E402
from bicgstab_pipelined import (CHANNEL_A, CHANNEL_B, HALO_W, HALO_Z,  # noqa: E402
                                LANES)
from cg_gin import SEND_BLOCK  # noqa: E402
import cg_pipelined_aboleth  # noqa: E402
from cg_pipelined_aboleth import (  # noqa: E402
    REUSE, close_exchange, connect_exchange, halo_send_kernel,
    halo_wait_kernel, hierarchy_peers, setup_reduction)


@triton.jit
def reduce_all_kernel(endpoints, arena_table, arena, key, counters, value,
                      RANK: tl.constexpr, SIZE: tl.constexpr,
                      CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                      FLAGS: tl.constexpr, VALUES: tl.constexpr,
                      INLINE: tl.constexpr):
    """value[:VALUES] = the sums over ranks (any number of them): every rank
    posts its values into slot RANK of every other in parallel, waits for all
    incoming slots, sums in rank order, then retires its sends."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    lanes = tl.arange(0, 8)
    m = lanes < VALUES
    vals = tl.load(value + lanes, mask=m, other=0.0)
    slots = arena + SLOTS
    flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
    tl.store(slots + 8 * RANK + lanes, vals, mask=m)
    stage_ptr = arena + SLOTS + 8 * (SIZE + RANK)
    if not INLINE:
        tl.store(stage_ptr + lanes, vals, mask=m)
    bits = vals.to(tl.int64, bitcast=True)
    v0 = tl.sum(tl.where(lanes == 0, bits, 0), axis=0)
    v1 = tl.sum(tl.where(lanes == 1, bits, 0), axis=0)
    tokens = ()
    for q in tl.static_range(SIZE):
        if q != RANK:
            ep = aboleth.endpoint(endpoints, q)
            dst = aboleth.remote(arena_table, q, tl.int64)
            rflags = aboleth.remote(arena_table, q, tl.uint64)
            if INLINE:
                if VALUES == 1:
                    t = aboleth.put_inline(ep, dst.at(SLOTS + 8 * RANK), v0)
                else:
                    t = aboleth.put_inline(ep, dst.at(SLOTS + 8 * RANK),
                                           v0, v1)
            else:
                src = aboleth.region(
                    stage_ptr.to(tl.pointer_type(tl.uint8), bitcast=True), key)
                t = aboleth.put(ep, dst.at(SLOTS + 8 * RANK), src, VALUES * 8)
            s = aboleth.signal(ep, rflags.at(FLAGS + RANK), use, after=t)
            tokens = tokens + (s,)
    for q in tl.static_range(SIZE):
        if q != RANK:
            aboleth.wait_signal(flags + q, use)
    total = tl.load(slots + lanes, mask=m, other=0.0, volatile=True)
    for q in tl.static_range(1, SIZE):
        total += tl.load(slots + 8 * q + lanes, mask=m, other=0.0,
                         volatile=True)
    tl.store(value + lanes, total, mask=m)
    for i in tl.static_range(SIZE - 1):
        aboleth.wait(tokens[i])


@triton.jit
def reduce_butterfly_kernel(endpoints, arena_table, arena, key, counters,
                            value, RANK: tl.constexpr, SIZE: tl.constexpr,
                            CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                            FLAGS: tl.constexpr, ROUNDS: tl.constexpr,
                            VALUES: tl.constexpr, INLINE: tl.constexpr):
    """Recursive doubling (a power of two of ranks): in round j, exchange
    the running values with rank ^ 2**j (into slot and flag j) and add.
    Sender completions overlap the rounds."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    lanes = tl.arange(0, 8)
    m = lanes < VALUES
    vals = tl.load(value + lanes, mask=m, other=0.0)
    slots = arena + SLOTS
    flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
    tokens = ()
    for j in tl.static_range(ROUNDS):
        peer = RANK ^ (1 << j)
        ep = aboleth.endpoint(endpoints, peer)
        dst = aboleth.remote(arena_table, peer, tl.int64)
        rflags = aboleth.remote(arena_table, peer, tl.uint64)
        if INLINE:
            bits = vals.to(tl.int64, bitcast=True)
            v0 = tl.sum(tl.where(lanes == 0, bits, 0), axis=0)
            if VALUES == 1:
                t = aboleth.put_inline(ep, dst.at(SLOTS + 8 * j), v0)
            else:
                v1 = tl.sum(tl.where(lanes == 1, bits, 0), axis=0)
                t = aboleth.put_inline(ep, dst.at(SLOTS + 8 * j), v0, v1)
        else:
            source = arena + SLOTS + 8 * (SIZE + j)
            tl.store(source + lanes, vals, mask=m)
            src = aboleth.region(
                source.to(tl.pointer_type(tl.uint8), bitcast=True), key)
            t = aboleth.put(ep, dst.at(SLOTS + 8 * j), src, VALUES * 8)
        s = aboleth.signal(ep, rflags.at(FLAGS + j), use, after=t)
        tokens = tokens + (s,)
        aboleth.wait_signal(flags + j, use)
        vals = vals + tl.load(slots + 8 * j + lanes, mask=m, other=0.0,
                              volatile=True)
    tl.store(value + lanes, vals, mask=m)
    for j in tl.static_range(ROUNDS):
        aboleth.wait(tokens[j])


@triton.jit
def reduce_gather_kernel(endpoints, arena_table, arena, key, counters, value,
                         LEADER: tl.constexpr, LSA_RANK: tl.constexpr,
                         SIZE: tl.constexpr, CHANNEL: tl.constexpr,
                         SLOTS: tl.constexpr, FLAGS: tl.constexpr,
                         LSA_SIZE: tl.constexpr, VALUES: tl.constexpr,
                         INLINE: tl.constexpr):
    """Hierarchical reduction, step 1 (P2P): local ranks put their values
    into slot LSA_RANK of the node leader (local rank 0), which adds them in
    local-rank order to its own."""
    use = tl.load(counters + CHANNEL) + 1
    lanes = tl.arange(0, 8)
    m = lanes < VALUES
    vals = tl.load(value + lanes, mask=m, other=0.0)
    if LSA_RANK != 0:
        ep = aboleth.endpoint(endpoints, LEADER)
        dst = aboleth.remote(arena_table, LEADER, tl.int64)
        rflags = aboleth.remote(arena_table, LEADER, tl.uint64)
        if INLINE:
            bits = vals.to(tl.int64, bitcast=True)
            v0 = tl.sum(tl.where(lanes == 0, bits, 0), axis=0)
            if VALUES == 1:
                t = aboleth.put_inline(ep, dst.at(SLOTS + 8 * LSA_RANK), v0)
            else:
                v1 = tl.sum(tl.where(lanes == 1, bits, 0), axis=0)
                t = aboleth.put_inline(ep, dst.at(SLOTS + 8 * LSA_RANK),
                                       v0, v1)
        else:
            source = arena + SLOTS + 8 * (SIZE + LSA_RANK)
            tl.store(source + lanes, vals, mask=m)
            src = aboleth.region(
                source.to(tl.pointer_type(tl.uint8), bitcast=True), key)
            t = aboleth.put(ep, dst.at(SLOTS + 8 * LSA_RANK), src, VALUES * 8)
        s = aboleth.signal(ep, rflags.at(FLAGS + LSA_RANK), use, after=t)
        aboleth.wait(s)
    else:
        slots = arena + SLOTS
        flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
        for local in tl.static_range(1, LSA_SIZE):
            aboleth.wait_signal(flags + local, use)
            vals = vals + tl.load(slots + 8 * local + lanes, mask=m,
                                  other=0.0, volatile=True)
        tl.store(value + lanes, vals, mask=m)


@triton.jit
def reduce_leaders_kernel(endpoints, arena_table, arena, key, counters,
                          value, NODE: tl.constexpr, SIZE: tl.constexpr,
                          CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                          FLAGS: tl.constexpr, LSA_SIZE: tl.constexpr,
                          NODE_ROUNDS: tl.constexpr, VALUES: tl.constexpr,
                          INLINE: tl.constexpr):
    """Step 2 (RDMA, leaders only): butterfly between the node leaders,
    round j into slot and flag LSA_SIZE + j. Sender completions overlap
    rounds."""
    use = tl.load(counters + CHANNEL) + 1
    lanes = tl.arange(0, 8)
    m = lanes < VALUES
    vals = tl.load(value + lanes, mask=m, other=0.0)
    slots = arena + SLOTS
    flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
    tokens = ()
    for j in tl.static_range(NODE_ROUNDS):
        partner = (NODE ^ (1 << j)) * LSA_SIZE
        ep = aboleth.endpoint(endpoints, partner)
        dst = aboleth.remote(arena_table, partner, tl.int64)
        rflags = aboleth.remote(arena_table, partner, tl.uint64)
        if INLINE:
            bits = vals.to(tl.int64, bitcast=True)
            v0 = tl.sum(tl.where(lanes == 0, bits, 0), axis=0)
            if VALUES == 1:
                t = aboleth.put_inline(
                    ep, dst.at(SLOTS + 8 * (LSA_SIZE + j)), v0)
            else:
                v1 = tl.sum(tl.where(lanes == 1, bits, 0), axis=0)
                t = aboleth.put_inline(
                    ep, dst.at(SLOTS + 8 * (LSA_SIZE + j)), v0, v1)
        else:
            source = arena + SLOTS + 8 * (SIZE + LSA_SIZE + j)
            tl.store(source + lanes, vals, mask=m)
            src = aboleth.region(
                source.to(tl.pointer_type(tl.uint8), bitcast=True), key)
            t = aboleth.put(
                ep, dst.at(SLOTS + 8 * (LSA_SIZE + j)), src, VALUES * 8)
        s = aboleth.signal(ep, rflags.at(FLAGS + LSA_SIZE + j), use, after=t)
        tokens = tokens + (s,)
        aboleth.wait_signal(flags + LSA_SIZE + j, use)
        vals = vals + tl.load(slots + 8 * (LSA_SIZE + j) + lanes, mask=m,
                              other=0.0, volatile=True)
    tl.store(value + lanes, vals, mask=m)
    for j in tl.static_range(NODE_ROUNDS):
        aboleth.wait(tokens[j])


@triton.jit
def reduce_broadcast_kernel(endpoints, arena_table, arena, key, counters,
                            value, LEADER: tl.constexpr,
                            LSA_RANK: tl.constexpr, SIZE: tl.constexpr,
                            CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                            FLAGS: tl.constexpr, LSA_SIZE: tl.constexpr,
                            VALUES: tl.constexpr, INLINE: tl.constexpr):
    """Step 3 (P2P): the leader posts the sums into slot 0 of every local
    rank in parallel and waits for all completions; local ranks wait for
    their slot; then every rank counts the use."""
    use = tl.load(counters + CHANNEL) + 1
    lanes = tl.arange(0, 8)
    m = lanes < VALUES
    if LSA_RANK == 0:
        vals = tl.load(value + lanes, mask=m, other=0.0)
        stage_ptr = arena + SLOTS + 8 * SIZE
        if not INLINE:
            tl.store(stage_ptr + lanes, vals, mask=m)
        bits = vals.to(tl.int64, bitcast=True)
        v0 = tl.sum(tl.where(lanes == 0, bits, 0), axis=0)
        v1 = tl.sum(tl.where(lanes == 1, bits, 0), axis=0)
        tokens = ()
        for local in tl.static_range(1, LSA_SIZE):
            peer = LEADER + local
            ep = aboleth.endpoint(endpoints, peer)
            dst = aboleth.remote(arena_table, peer, tl.int64)
            rflags = aboleth.remote(arena_table, peer, tl.uint64)
            if INLINE:
                if VALUES == 1:
                    t = aboleth.put_inline(ep, dst.at(SLOTS), v0)
                else:
                    t = aboleth.put_inline(ep, dst.at(SLOTS), v0, v1)
            else:
                src = aboleth.region(
                    stage_ptr.to(tl.pointer_type(tl.uint8), bitcast=True), key)
                t = aboleth.put(ep, dst.at(SLOTS), src, VALUES * 8)
            s = aboleth.signal(ep, rflags.at(FLAGS), use, after=t)
            tokens = tokens + (s,)
        for i in tl.static_range(LSA_SIZE - 1):
            aboleth.wait(tokens[i])
    else:
        flags = arena.to(tl.pointer_type(tl.uint64), bitcast=True) + FLAGS
        aboleth.wait_signal(flags, use)
        tl.store(value + lanes, tl.load(arena + SLOTS + lanes, mask=m,
                                        other=0.0, volatile=True), mask=m)
    tl.store(counters + CHANNEL, use)


@triton.jit
def reduce_hier_kernel(endpoints, arena_table, arena, key, counters, value,
                       LEADER: tl.constexpr, LSA_RANK: tl.constexpr,
                       NODE: tl.constexpr, SIZE: tl.constexpr,
                       CHANNEL: tl.constexpr, SLOTS: tl.constexpr,
                       FLAGS: tl.constexpr, LSA_SIZE: tl.constexpr,
                       NODE_ROUNDS: tl.constexpr, VALUES: tl.constexpr,
                       INLINE: tl.constexpr):
    """The hierarchical reduction's three steps (gather, node leaders,
    broadcast) in one kernel, in the same order, so the sums are the same
    bits; for one backend (cg_pipelined_aboleth.RdmaReduction)."""
    reduce_gather_kernel(endpoints, arena_table, arena, key, counters, value,
                         LEADER, LSA_RANK, SIZE, CHANNEL, SLOTS, FLAGS,
                         LSA_SIZE, VALUES, INLINE)
    tl.debug_barrier()
    if LSA_RANK == 0:
        reduce_leaders_kernel(endpoints, arena_table, arena, key, counters,
                              value, NODE, SIZE, CHANNEL, SLOTS, FLAGS,
                              LSA_SIZE, NODE_ROUNDS, VALUES, INLINE)
        tl.debug_barrier()
    reduce_broadcast_kernel(endpoints, arena_table, arena, key, counters,
                            value, LEADER, LSA_RANK, SIZE, CHANNEL, SLOTS,
                            FLAGS, LSA_SIZE, VALUES, INLINE)


class Exchange:
    """One registered arena per rank, the Aboleth World connecting the
    ranks, and the halo tables, for pipelined BiCGStab; the interface of
    bicgstab_pipelined.Exchange.

    Arena (float64 elements, every region sized to the max across ranks;
    the layout of bicgstab_pipelined.Exchange's window):
      [z: owned, ghosts][w: owned, ghosts]       (V each)
      [send areas of z][send areas of w]  (REUSE * S each)
      [channel A slots][channel B slots]         (2 * size slots of 8 each:
                                                  received, then staged)
      [flags (uint64): halo z, halo w, A, B — size each]
    Flags keep counting across solves, with the epochs and channel uses in
    counters (bicgstab_pipelined's indices).
    """

    def __init__(self, part, device):
        rank, size = dist.get_rank(), dist.get_world_size()
        self.rank, self.size = rank, size
        h = part.halo
        sizes = torch.tensor([part.owned + part.ghosts,
                              max(1, int(h.send_counts.sum()))],
                             device=device)
        dist.all_reduce(sizes, op=dist.ReduceOp.MAX)
        vsize, send_size = (int(v) for v in sizes.tolist())
        self.region = (0, vsize)  # z, w
        # REUSE packed send buffers per vector (declared reuse, as in
        # cg_pipelined_aboleth).
        self.send_stride = send_size
        self.send_offsets = (2 * vsize, 2 * vsize + REUSE * send_size)
        slots_a = 2 * vsize + 2 * REUSE * send_size
        slots_b = slots_a + LANES * 2 * size
        flags = slots_b + LANES * 2 * size
        self.slots = {CHANNEL_A: slots_a, CHANNEL_B: slots_b}
        self.halo_flags = (flags, flags + size)
        self.flags = {CHANNEL_A: flags + 2 * size, CHANNEL_B: flags + 3 * size}
        self.arena = torch.zeros(flags + 4 * size, dtype=torch.float64,
                                 device=device)
        arena = self.arena
        self.vectors = tuple(arena[o:o + part.owned] for o in self.region)
        self.full = tuple(arena[o:o + part.owned + part.ghosts]
                          for o in self.region)
        self.outer_views = tuple(
            arena[o + part.interior:o + part.owned + part.ghosts]
            for o in self.region)

        transport_of = connect_exchange(self, device, "bicgstab-pipelined")

        # Halo tables, one per transport and vector: where this rank's block
        # goes in each neighbour's z and w ghosts.
        offsets = {int(q): part.owned + int(h.recv_offsets[i])
                   for i, q in enumerate(h.neighbours)}
        everyone = [None] * size
        dist.all_gather_object(everyone, offsets)
        rows = {}
        for i, q in enumerate(h.neighbours):
            qi = int(q)
            base = everyone[qi][rank]
            start, count = int(h.send_offsets[i]), int(h.send_counts[i])
            rows.setdefault(transport_of[qi], []).append(
                (qi, start, count, base))
        self.neighbours = len(h.neighbours)
        # (peers, table of z, table of w), cross-node (non-P2P) parts first:
        # they take longest, so they start first.
        self.halo_parts = []
        for transport, entries in sorted(rows.items(),
                                         key=lambda item: item[0] == "p2p"):
            self.halo_parts.append(([e[0] for e in entries], *(
                torch.tensor([(e[0], e[1], e[2], 8 * (region + e[3]))
                              for e in entries], dtype=torch.int64,
                             device=device)
                for region in self.region)))
        self.neighbour_list = torch.tensor(
            [int(q) for q in h.neighbours] or [0], dtype=torch.int32,
            device=device)
        self.send_index = torch.from_numpy(h.send_index).to(device)

        setup_reduction(self, transport_of, device, LANES * 2 * size,
                        "bicgstab-reduce")
        self.counters = torch.zeros(5, dtype=torch.int64, device=device)
        # Separate streams for the halo and the reduction, so neither
        # queues behind the other.
        self.halo_side = cg_pipelined_aboleth.SideStreams(
            device, max(1, len(self.halo_parts)))
        self.reduce_side = cg_pipelined_aboleth.SideStreams(device, 1)

    # The same node layout test as the CG exchange (it reads rank, size).
    _hierarchical_layout = cg_pipelined_aboleth.Exchange._hierarchical_layout

    def close(self):
        close_exchange(self)

    def _compiled(self, peers):
        return self.world.compilation(peers=peers)

    def _inline_for(self, peers, values: int) -> bool:
        return values <= 2 and self.transport_of[peers[0]] != "proxy"

    def halo_send(self, which: int):
        """Send the border of z (which = 0) or w (1) into the neighbours'
        ghosts, with the epoch in counters."""
        def part(peers, *tables):
            with self._compiled(peers):
                halo_send_kernel[(len(peers),)](
                    self.halo_endpoints[which], self.arena_table, self.arena,
                    self.key, self.counters, self.vectors[which],
                    self.send_index,
                    tables[which], SLOT=(HALO_Z, HALO_W)[which],
                    SEND=self.send_offsets[which], STRIDE=self.send_stride,
                    REUSE=REUSE, FLAGS=self.halo_flags[which], RANK=self.rank,
                    BLOCK=SEND_BLOCK, num_warps=4)
        self.halo_side.run([lambda p=p: part(*p) for p in self.halo_parts])

    def halo_wait(self, which: int):
        """Wait until every neighbour's border of z (0) or w (1) is in."""
        if self.neighbours:
            with self._compiled(self.any_peers):
                halo_wait_kernel[(self.neighbours,)](
                    self.arena, self.counters, self.neighbour_list,
                    SLOT=(HALO_Z, HALO_W)[which],
                    FLAGS=self.halo_flags[which], num_warps=1)

    def allreduce(self, value, channel: int, values: int):
        """value[:values] = the sums over ranks. Nothing to do on one rank
        (as aCG, which skips its allreduce)."""
        if self.size == 1:
            return value
        self.reduce_side.run([lambda: self._allreduce(value, channel, values)])
        return value

    def _allreduce(self, value, channel: int, values: int):
        common = dict(SIZE=self.size, CHANNEL=channel,
                      SLOTS=self.slots[channel], FLAGS=self.flags[channel],
                      VALUES=values, num_warps=1)
        args = (self.endpoints, self.arena_table, self.arena, self.key,
                self.counters, value)
        if self.hier is None:
            inline = self._inline_for(self.any_peers, values)
            with self._compiled(self.any_peers):
                if self.rounds is not None:
                    reduce_butterfly_kernel[(1,)](
                        *args, RANK=self.rank, ROUNDS=self.rounds,
                        INLINE=inline, **common)
                else:
                    reduce_all_kernel[(1,)](
                        *args, RANK=self.rank, INLINE=inline, **common)
            return value
        node, lsa_rank, lsa, node_rounds = self.hier
        leader, local_peers, node_peers = hierarchy_peers(self.rank,
                                                          self.hier)
        r = self.rdma_reduce
        if r is not None:
            with r.compiled(local_peers + node_peers):
                reduce_hier_kernel[(1,)](
                    r.endpoints, r.arena_table, r.arena, r.key,
                    self.counters, value, LEADER=leader, LSA_RANK=lsa_rank,
                    NODE=node, LSA_SIZE=lsa, NODE_ROUNDS=node_rounds,
                    SIZE=self.size, CHANNEL=channel, SLOTS=r.slots[channel],
                    FLAGS=r.flags[channel], VALUES=values,
                    INLINE=values <= 2, num_warps=1)
            return value
        local_inline = self._inline_for(local_peers, values)
        with self._compiled(local_peers):
            reduce_gather_kernel[(1,)](
                *args, LEADER=leader, LSA_RANK=lsa_rank, LSA_SIZE=lsa,
                INLINE=local_inline, **common)
        if lsa_rank == 0:
            node_inline = self._inline_for(node_peers, values)
            with self._compiled(node_peers):
                reduce_leaders_kernel[(1,)](
                    *args, NODE=node, LSA_SIZE=lsa, NODE_ROUNDS=node_rounds,
                    INLINE=node_inline, **common)
        with self._compiled(local_peers):
            reduce_broadcast_kernel[(1,)](
                *args, LEADER=leader, LSA_RANK=lsa_rank, LSA_SIZE=lsa,
                INLINE=local_inline, **common)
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


def solve(spmv, b, tol, maxiter, graph=False, **replacement):
    """bicgstab_pipelined.solve with the Aboleth exchange (and its graph,
    rr_period and rr_maxit)."""
    return bp.solve(spmv, b, tol, maxiter, graph=graph,
                    make_exchange=exchange_for, **replacement)


def warmup(spmv, b, tol, maxiter):
    """Compile the kernels and connect the World kernel by kernel, with a
    replacement after iteration 1."""
    bp.warmup(spmv, b, tol, maxiter, make_exchange=exchange_for)


def solver_name(graph=False) -> str:
    return bp.solver_name(graph).replace("bicgstab", "bicgstab-aboleth", 1)


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, warmup=warmup,
                          solver=solver_name(), cleanup=close_exchanges))
