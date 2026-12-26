"""Multi-GPU pipelined BiCGStab in Triton with GPU-initiated communication
through NCCL's device API (LSA within a node, GIN between nodes), issued
kernel by kernel, or with graph=True replayed as CUDA graphs
(bicgstab_pipelined_graph.py).

    torchrun --standalone --nproc-per-node 4 \\
        experiments/cg/bicgstab_pipelined.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

Follows the SC'26 aCG's pipelined BiCGStab with residual replacement
(Cools & Vanroose, 2017; `acg-cuda --solver acg-pipelined-bicgstab-rr`,
acgsolvercuda_solve_pipelined_bicgstab_rr in acg/cgcuda.c and the
acgsolvercuda_pipelined_bicgstab_* kernels in acg/cg-kernels-cuda.cu, aCG
commit 5ff8adb). With ACG_BICGSTAB_RR_PERIOD=0 in the environment it is
aCG's plain `acg-pipelined-bicgstab`. Setup, from x0 = 0:

  bb = b.b (allreduced, as aCG does; not used)
  r = b,  r^ = r,  w = A r,  t = A w
  (r.r, r.w) allreduced;  alpha = r.r / r.w,  rho = r.r,  beta = omega = 0
  p = s = z = v = 0

and then, for k = 0, 1, ..., maxiter - 1 (aCG's steps):

  p = r + beta (p - omega s)                          1-3
  s = w + beta (s - omega z)
  z = t + beta (z - omega v)
  halo of z on sidestream
  q = r - alpha s,  y = w - alpha z                   4-5
  R1 = (q.y, y.y) allreduced on reducestream, overlapping
  v = A z         (inner SpMV, wait for z's halo, outer SpMV)
  omega = q.y / y.y                                   8-11
  x += alpha p + omega q,  r = q - omega y,  w = y - omega (t - alpha v)
  halo of w on sidestream
  R2 = (r^.r, r^.w, r^.s, r^.z, r.r) allreduced on reducestream, then
       (r.r, omega, rho) copied to the host, overlapping
  t = A w         (inner SpMV, wait for w's halo, outer SpMV)
  beta = (alpha / omega) (r^.r / rho)                 14-15
  alpha = r^.r / (r^.w + beta r^.s - beta omega r^.z),  rho = r^.r
  stop if sqrt(r.r) < tol sqrt(r_0.r_0); with tol > 0 also on aCG's
  breakdown test (r.r not finite, omega or the old rho zero or not finite)
  residual replacement (-rr, from PETSc's KSPPIPEBCGS), after iteration k
  when k > 0, k % 100 == 0 and k < 1001 (aCG's compile-time defaults,
  ACG_BICGSTAB_RR_PERIOD and ACG_BICGSTAB_RR_MAXIT, which the environment
  variables of those names override here): the vectors the recurrences
  carry, recomputed from x and p with six SpMVs,
      r = b - A x, w = A r, t = A w, s = A p, z = A s, v = A z
  (alpha, beta, rho and omega are kept)

The test is made after the update, so the iteration count is the number of
updates, and history holds r_0.r_0 and then r.r after each iteration.

What differs from aCG is the kernels, not the arithmetic:

  - aCG's steps 1-3 and 4-5 and the two dot products of R1 are one kernel
    (bicgstab_pszqy_kernel), and its steps 8-11 and the five dot products
    of R2 another (bicgstab_xrw_kernel), so each reads its vectors once.
  - aCG's one-thread kernel for steps 14-15 is folded into the next
    iteration's bicgstab_pszqy_kernel: every program computes beta and the
    new alpha from R2, and program 0 stores alpha and rho. Triton cannot
    sync a grid, so (alpha, rho) alternate between two pairs of slots, read
    one, write the other, as gamma_prev and alpha_prev do in
    cg_pipelined.py. Two CUDA graphs are captured, one per parity. In the
    first iteration R2 = (r.r, r.w, 0, 0) and omega = 0, and beta is taken
    to be 0 when omega = 0, which gives aCG's initial values.
  - aCG's z and w live in the NCCL window, each followed by its ghosts, so
    the outer SpMV reads the ghosts in place.
  - The halo epochs and a pass counter are device counters that the update
    kernels advance, so the same kernels run eagerly and in a CUDA graph.
    The host waits for the pass counter (copied to pinned memory after
    R2), then reads (r.r, omega, rho).

Neither z's nor w's ghosts need double-buffering: a rank sends its next z
only after R2, which needs every rank's R2 contribution, which each rank
makes after its v = A z; and its next w only after the next R1, which
each rank makes after its t = A w. The two reductions use channels A and B
in turn for the same reason.

The replacement's SpMVs send the halos of x, r, p and s through z's window
region (z and w are recomputed anyway), each followed by a one-value
allreduce: with no reduction in between, a rank could otherwise put the
next halo into ghosts its neighbour is still reading. It is a third CUDA
graph in the graph version.

A zero right-hand side stops before the first iteration (aCG would divide
by zero and stop on its breakdown test).
"""

from __future__ import annotations

import math
import os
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
import cg_pipelined  # noqa: E402
import kernels  # noqa: E402
import nccl_triton as nt  # noqa: E402
from cg_dist import Spmv, nvtx  # noqa: E402
from cg_gin import COLUMNS, SEND_BLOCK, tick_kernel  # noqa: E402

# Device counters: halo epochs of z and w, uses of reduction channels A and
# B, and iterations made in this solve.
HALO_Z, CHANNEL_A, CHANNEL_B, HALO_W, PASSES = range(5)
LANES = 8  # reduction slots are 8 doubles (64 bytes); up to 8 values
# Residual replacement, as aCG's acg-pipelined-bicgstab-rr with its
# compile-time defaults (and the SC'26 artifact's build): after iteration
# k (0-based) with k > 0, k % RR_PERIOD == 0 and k < RR_MAXIT. A period of
# 0 is aCG's plain acg-pipelined-bicgstab; RR_MAXIT <= 0 removes the cap.
RR_PERIOD = int(os.environ.get("ACG_BICGSTAB_RR_PERIOD", 100))
RR_MAXIT = int(os.environ.get("ACG_BICGSTAB_RR_MAXIT", 1001))
R2_VALUES = 5  # r^.r, r^.w, r^.s, r^.z, r.r
# The same counter indices for use inside kernels.
K_HALO_Z, K_HALO_W, K_PASSES = (tl.constexpr(c) for c in (HALO_Z, HALO_W,
                                                          PASSES))


@triton.jit
def bicgstab_pszqy_kernel(n, r2, prev_in, prev_out, counters, r, w, t, v,
                          p, s, z, q, y, partials, BLOCK: tl.constexpr):
    """aCG's steps 14-15 of the previous iteration, then 1-5: from
    r2 = (r^.r, r^.w, r^.s, r^.z, r.r, omega) and prev_in = (alpha, rho),
    beta and the new alpha; then p, s, z, q, y and each program's share of
    q.y and y.y (partials[pid], partials[G + pid]). Program 0 stores
    (alpha, r^.r) to prev_out and advances z's halo epoch."""
    d1 = tl.load(r2)
    d2 = tl.load(r2 + 1)
    d3 = tl.load(r2 + 2)
    d4 = tl.load(r2 + 3)
    om = tl.load(r2 + 5)
    a_old = tl.load(prev_in)
    rho_old = tl.load(prev_in + 1)
    b = tl.where(om != 0.0, (a_old / om) * (d1 / rho_old), 0.0)
    a = d1 / (d2 + b * d3 - b * om * d4)
    pid = tl.program_id(0)
    acc_qy = tl.zeros([BLOCK], dtype=tl.float64)
    acc_yy = tl.zeros([BLOCK], dtype=tl.float64)
    for start in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        live = i < n
        ri = tl.load(r + i, mask=live, other=0.0)
        wi = tl.load(w + i, mask=live, other=0.0)
        pi = tl.load(p + i, mask=live, other=0.0)
        si = tl.load(s + i, mask=live, other=0.0)
        zi = tl.load(z + i, mask=live, other=0.0)
        vi = tl.load(v + i, mask=live, other=0.0)
        pi = ri + b * (pi - om * si)
        si_new = wi + b * (si - om * zi)
        zi = tl.load(t + i, mask=live, other=0.0) + b * (zi - om * vi)
        qi = ri - a * si_new
        yi = wi - a * zi
        tl.store(p + i, pi, mask=live)
        tl.store(s + i, si_new, mask=live)
        tl.store(z + i, zi, mask=live)
        tl.store(q + i, qi, mask=live)
        tl.store(y + i, yi, mask=live)
        acc_qy += qi * yi
        acc_yy += yi * yi
    tl.store(partials + pid, tl.sum(acc_qy, axis=0))
    tl.store(partials + tl.num_programs(0) + pid, tl.sum(acc_yy, axis=0))
    if pid == 0:
        tl.store(prev_out, a)
        tl.store(prev_out + 1, d1)
        tl.store(counters + K_HALO_Z, tl.load(counters + K_HALO_Z) + 1)


@triton.jit
def bicgstab_xrw_kernel(n, r1, prev, r2, counters, p, q, y, t, v, rhat, s,
                        z, x, r, w, partials, BLOCK: tl.constexpr):
    """aCG's steps 8-11 (acgsolvercuda_pipelined_bicgstab_xrw_update_kernel)
    with omega = r1[0] / r1[1] and alpha = prev[0], and each program's
    share of R2 in partials[j G + pid]. Program 0 stores omega and
    rho = prev[1] to r2[5:7] (for the next iteration and the host) and
    advances w's halo epoch and the pass counter."""
    om = tl.load(r1) / tl.load(r1 + 1)
    a = tl.load(prev)
    pid = tl.program_id(0)
    acc1 = tl.zeros([BLOCK], dtype=tl.float64)
    acc2 = tl.zeros([BLOCK], dtype=tl.float64)
    acc3 = tl.zeros([BLOCK], dtype=tl.float64)
    acc4 = tl.zeros([BLOCK], dtype=tl.float64)
    acc5 = tl.zeros([BLOCK], dtype=tl.float64)
    for start in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        live = i < n
        qi = tl.load(q + i, mask=live, other=0.0)
        yi = tl.load(y + i, mask=live, other=0.0)
        ti = tl.load(t + i, mask=live, other=0.0)
        vi = tl.load(v + i, mask=live, other=0.0)
        pi = tl.load(p + i, mask=live, other=0.0)
        xi = tl.load(x + i, mask=live, other=0.0)
        tl.store(x + i, xi + (a * pi + om * qi), mask=live)
        ri = qi - om * yi
        wi = yi - om * (ti - a * vi)
        tl.store(r + i, ri, mask=live)
        tl.store(w + i, wi, mask=live)
        hi = tl.load(rhat + i, mask=live, other=0.0)
        acc1 += hi * ri
        acc2 += hi * wi
        acc3 += hi * tl.load(s + i, mask=live, other=0.0)
        acc4 += hi * tl.load(z + i, mask=live, other=0.0)
        acc5 += ri * ri
    g = tl.num_programs(0)
    tl.store(partials + pid, tl.sum(acc1, axis=0))
    tl.store(partials + g + pid, tl.sum(acc2, axis=0))
    tl.store(partials + 2 * g + pid, tl.sum(acc3, axis=0))
    tl.store(partials + 3 * g + pid, tl.sum(acc4, axis=0))
    tl.store(partials + 4 * g + pid, tl.sum(acc5, axis=0))
    if pid == 0:
        tl.store(r2 + 5, om)
        tl.store(r2 + 6, tl.load(prev + 1))
        tl.store(counters + K_HALO_W, tl.load(counters + K_HALO_W) + 1)
        tl.store(counters + K_PASSES, tl.load(counters + K_PASSES) + 1)


@triton.jit
def reduce_partials_kernel(partials, n, out, VALUES: tl.constexpr,
                           BLOCK: tl.constexpr):
    """out[j] = sum(partials[j n : (j + 1) n]) for j < VALUES."""
    for j in tl.static_range(VALUES):
        acc = tl.zeros([BLOCK], dtype=tl.float64)
        for start in range(0, n, BLOCK):
            i = start + tl.arange(0, BLOCK)
            acc += tl.load(partials + j * n + i, mask=i < n, other=0.0)
        tl.store(out + j, tl.sum(acc, axis=0))


def reduce_partials(partials, n, out, values):
    block = min(kernels.REDUCE_BLOCK, max(256, triton.next_power_of_2(n)))
    warps = 4 if block <= 512 else 8 if block <= 2048 else kernels.REDUCE_WARPS
    reduce_partials_kernel[(1,)](partials, n, out, VALUES=values,
                                 BLOCK=block, num_warps=warps)


@triton.jit
def halo_send_kernel(comm, win, rank, counters, vec, send_index, table,
                     send_area, EPOCH: tl.constexpr,
                     SEND_OFFSET: tl.constexpr, FLAGS: tl.constexpr,
                     SIGNAL: tl.constexpr, BLOCK: tl.constexpr):
    """cg_pipelined's halo send with the epoch read from counters[EPOCH]."""
    cg_pipelined.halo_send(comm, win, rank, tl.load(counters + EPOCH), vec,
                           send_index, table, send_area, SEND_OFFSET, FLAGS,
                           SIGNAL, BLOCK)


@triton.jit
def halo_wait_kernel(comm, win, counters, table, neighbours, remote,
                     EPOCH: tl.constexpr, FLAGS: tl.constexpr,
                     SIGNAL: tl.constexpr):
    """cg_pipelined's halo wait with the epoch read from counters[EPOCH]."""
    epoch = tl.load(counters + EPOCH)
    cg_pipelined.halo_wait(comm, win, epoch, epoch * remote, table,
                           neighbours, remote, FLAGS, SIGNAL)


# Reductions of up to LANES values: cg_pipelined's pair reductions with each
# slot 64 bytes and each cross-node round one GIN put of 8 * VALUES bytes.


@triton.jit
def allreduce_all_kernel(comm, win, rank, size, counters, lsa_of, value,
                         remote, CHANNEL: tl.constexpr, SIGNAL: tl.constexpr,
                         SLOTS: tl.constexpr, FLAGS: tl.constexpr,
                         VALUES: tl.constexpr):
    """Every rank sends its values to every other (any number of ranks);
    each sums in rank order, so all end with the same bits."""
    epoch = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, epoch)
    lanes = tl.arange(0, 8)
    m = lanes < VALUES
    vals = tl.load(value + lanes, mask=m, other=0.0)
    slots = nt.local_pointer(win, SLOTS).to(tl.pointer_type(tl.float64))
    tl.store(slots + 8 * rank + lanes, vals, mask=m)
    for q in range(size):
        if q != rank:
            lsa = tl.load(lsa_of + q)
            if lsa >= 0:
                dst = nt.lsa_pointer(win, SLOTS + rank * 64, lsa).to(
                    tl.pointer_type(tl.float64))
                tl.store(dst + lanes, vals, mask=m)
                nt.lsa_signal(nt.lsa_pointer(win, FLAGS + rank * 8, lsa),
                              epoch)
            else:
                nt.gin_put_signal(comm, q, win, SLOTS + rank * 64, win,
                                  SLOTS + rank * 64, VALUES * 8, SIGNAL)
    for q in range(size):
        if q != rank:
            if tl.load(lsa_of + q) >= 0:
                nt.lsa_wait(nt.local_pointer(win, FLAGS + q * 8), epoch)
    if remote > 0:
        nt.gin_wait(comm, SIGNAL, epoch * remote)
    total = tl.load(slots + lanes, mask=m, other=0.0, volatile=True)
    for q in range(1, size):
        total += tl.load(slots + 8 * q + lanes, mask=m, other=0.0,
                         volatile=True)
    tl.store(value + lanes, total, mask=m)


@triton.jit
def allreduce_butterfly_kernel(comm, win, rank, counters, lsa_of, value,
                               CHANNEL: tl.constexpr, SIGNALS: tl.constexpr,
                               SLOTS: tl.constexpr, FLAGS: tl.constexpr,
                               ROUNDS: tl.constexpr, VALUES: tl.constexpr):
    """Recursive doubling (a power of two of ranks; every rank ends with the
    same bits)."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    lanes = tl.arange(0, 8)
    m = lanes < VALUES
    vals = tl.load(value + lanes, mask=m, other=0.0)
    slots = nt.local_pointer(win, SLOTS).to(tl.pointer_type(tl.float64))
    for j in tl.static_range(ROUNDS):
        partner = rank ^ (1 << j)
        tag = (use - 1) * ROUNDS + j + 1
        lsa = tl.load(lsa_of + partner)
        if lsa >= 0:
            dst = nt.lsa_pointer(win, SLOTS + j * 64, lsa).to(
                tl.pointer_type(tl.float64))
            tl.store(dst + lanes, vals, mask=m)
            nt.lsa_signal(nt.lsa_pointer(win, FLAGS + j * 8, lsa), tag)
            nt.lsa_wait(nt.local_pointer(win, FLAGS + j * 8), tag)
        else:
            src_slot = ROUNDS + j
            tl.store(slots + 8 * src_slot + lanes, vals, mask=m)
            nt.gin_put_signal(comm, partner, win, SLOTS + j * 64, win,
                              SLOTS + src_slot * 64, VALUES * 8, SIGNALS + j)
            nt.gin_wait(comm, SIGNALS + j, use)
        vals = vals + tl.load(slots + 8 * j + lanes, mask=m, other=0.0,
                              volatile=True)
    tl.store(value + lanes, vals, mask=m)


@triton.jit
def allreduce_hierarchical_kernel(comm, win, node_id, lsa_rank, counters,
                                  value, CHANNEL: tl.constexpr,
                                  SIGNALS: tl.constexpr, SLOTS: tl.constexpr,
                                  FLAGS: tl.constexpr,
                                  LSA_SIZE: tl.constexpr,
                                  NODE_ROUNDS: tl.constexpr,
                                  VALUES: tl.constexpr):
    """LSA gather to local rank 0, a GIN butterfly among the node leaders,
    and an LSA broadcast."""
    use = tl.load(counters + CHANNEL) + 1
    tl.store(counters + CHANNEL, use)
    lanes = tl.arange(0, 8)
    m = lanes < VALUES
    vals = tl.load(value + lanes, mask=m, other=0.0)
    slots = nt.local_pointer(win, SLOTS).to(tl.pointer_type(tl.float64))
    if lsa_rank != 0:
        dst = nt.lsa_pointer(win, SLOTS + lsa_rank * 64, 0).to(
            tl.pointer_type(tl.float64))
        tl.store(dst + lanes, vals, mask=m)
        nt.lsa_signal(nt.lsa_pointer(win, FLAGS + lsa_rank * 8, 0), use)
        nt.lsa_wait(nt.local_pointer(win, FLAGS), use)
        vals = tl.load(slots + lanes, mask=m, other=0.0, volatile=True)
    else:
        for local in tl.static_range(1, LSA_SIZE):
            nt.lsa_wait(nt.local_pointer(win, FLAGS + local * 8), use)
            vals = vals + tl.load(slots + 8 * local + lanes, mask=m,
                                  other=0.0, volatile=True)
        for j in tl.static_range(NODE_ROUNDS):
            partner = (node_id ^ (1 << j)) * LSA_SIZE
            dst_slot = LSA_SIZE + j
            src_slot = LSA_SIZE + NODE_ROUNDS + j
            tl.store(slots + 8 * src_slot + lanes, vals, mask=m)
            nt.gin_put_signal(comm, partner, win, SLOTS + dst_slot * 64, win,
                              SLOTS + src_slot * 64, VALUES * 8, SIGNALS + j)
            nt.gin_wait(comm, SIGNALS + j, use)
            vals = vals + tl.load(slots + 8 * dst_slot + lanes, mask=m,
                                  other=0.0, volatile=True)
        for local in tl.static_range(1, LSA_SIZE):
            dst = nt.lsa_pointer(win, SLOTS, local).to(
                tl.pointer_type(tl.float64))
            tl.store(dst + lanes, vals, mask=m)
            nt.lsa_signal(nt.lsa_pointer(win, FLAGS, local), use)
    tl.store(value + lanes, vals, mask=m)


class Exchange:
    """Symmetric window, device communicator and tables for pipelined
    BiCGStab.

    Window (float64 elements; every region sized to the max across ranks):
      [z: owned, ghosts][w: owned, ghosts]      (V each)
      [send area of z][send area of w]          (S each)
      [channel A slots][channel B slots]        (2 size slots of 8 each)
      [flags: halo z, halo w, A, B — size uint64s each]

    part.outer only indexes columns in [border, border + ghosts), so
    window[interior : owned + ghosts] (and the same V further on) is z's
    (w's) outer SpMV operand.
    """

    def __init__(self, part, device):
        self.comm = comm = nt.Comm(device)
        rank, size = comm.rank, comm.size
        h = part.halo
        sizes = torch.tensor([part.owned + part.ghosts,
                              max(1, int(h.send_counts.sum()))],
                             device=device)
        dist.all_reduce(sizes, op=dist.ReduceOp.MAX)
        vsize, send_size = (int(v) for v in sizes.tolist())
        self.region = (0, vsize)  # z, w
        self.send_offsets = (2 * vsize, 2 * vsize + send_size)
        slots_a = 2 * vsize + 2 * send_size
        slots_b = slots_a + LANES * 2 * size
        flags = slots_b + LANES * 2 * size
        self.slots = {CHANNEL_A: slots_a * 8, CHANNEL_B: slots_b * 8}
        self.halo_flags = (flags * 8, (flags + size) * 8)
        self.flags = {CHANNEL_A: (flags + 2 * size) * 8,
                      CHANNEL_B: (flags + 3 * size) * 8}
        self.window = comm.window(flags + 4 * size)
        tensor = self.window.tensor
        self.vectors = tuple(tensor[o:o + part.owned] for o in self.region)
        self.full = tuple(tensor[o:o + part.owned + part.ghosts]
                          for o in self.region)
        self.outer_views = tuple(
            tensor[o + part.interior:o + part.owned + part.ghosts]
            for o in self.region)
        self.send_areas = tuple(tensor[o:o + send_size]
                                for o in self.send_offsets)

        # Where this rank's block goes in each neighbour's z and w ghosts.
        offsets = {int(q): part.owned + int(h.recv_offsets[i])
                   for i, q in enumerate(h.neighbours)}
        everyone = [None] * size
        dist.all_gather_object(everyone, offsets)
        tables = ([], [])
        for i, q in enumerate(h.neighbours):
            qi = int(q)
            base = everyone[qi][rank]
            lsa = int(comm.lsa_of[qi])
            start = int(h.send_offsets[i])
            count = int(h.send_counts[i])
            for table, region in zip(tables, self.region):
                table.append((qi, lsa, start, count, 8 * (region + base)))
        self.neighbours = len(tables[0])
        self.tables = tuple(
            torch.tensor(t or [[0] * COLUMNS], dtype=torch.int64,
                         device=device) for t in tables)
        self.remote_neighbours = sum(1 for t in tables[0] if t[1] < 0)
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
        # GIN signals: 0, 1 for the halos of z and w; then per_channel per
        # reduction channel.
        self.halo_signals = (0, 1)
        self.signals = {CHANNEL_A: 2, CHANNEL_B: 2 + per_channel}
        self.send_index = torch.from_numpy(h.send_index).to(device)
        self.lsa_of = torch.tensor(comm.lsa_of, device=device)
        self.counters = torch.zeros(5, dtype=torch.int64, device=device)
        comm.create_dev_comm(
            gin_signals=2 + 2 * per_channel if self.remote_ranks else 0)
        self.libs = nt.extern_libs(device)

    def close(self):
        self.comm.close()

    def halo_send(self, which: int):
        """Send the border of z (which = 0) or w (1) to the neighbours'
        ghosts, with the epoch in counters."""
        halo_send_kernel[(self.neighbours,)](
            self.comm.dev_comm, self.window.handle, self.comm.rank,
            self.counters, self.vectors[which], self.send_index,
            self.tables[which], self.send_areas[which],
            EPOCH=(HALO_Z, HALO_W)[which],
            SEND_OFFSET=self.send_offsets[which] * 8,
            FLAGS=self.halo_flags[which], SIGNAL=self.halo_signals[which],
            BLOCK=SEND_BLOCK, num_warps=4, extern_libs=self.libs)

    def halo_wait(self, which: int):
        halo_wait_kernel[(1,)](
            self.comm.dev_comm, self.window.handle, self.counters,
            self.tables[which], self.neighbours, self.remote_neighbours,
            EPOCH=(HALO_Z, HALO_W)[which], FLAGS=self.halo_flags[which],
            SIGNAL=self.halo_signals[which], num_warps=1,
            extern_libs=self.libs)

    def allreduce(self, value, channel: int, values: int):
        """value[:values] = the sums over ranks. Nothing to do on one rank
        (as aCG, which skips its allreduce)."""
        if self.comm.size == 1:
            return value
        common = dict(CHANNEL=channel, SLOTS=self.slots[channel],
                      FLAGS=self.flags[channel], VALUES=values, num_warps=1,
                      extern_libs=self.libs)
        if self.hier is not None:
            node_id, lsa_size, node_rounds = self.hier
            allreduce_hierarchical_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, node_id,
                self.comm.lsa_rank, self.counters, value,
                SIGNALS=self.signals[channel], LSA_SIZE=lsa_size,
                NODE_ROUNDS=node_rounds, **common)
        elif self.rounds is not None:
            allreduce_butterfly_kernel[(1,)](
                self.comm.dev_comm, self.window.handle, self.comm.rank,
                self.counters, self.lsa_of, value,
                SIGNALS=self.signals[channel], ROUNDS=self.rounds, **common)
        else:
            allreduce_all_kernel[(1,)](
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


def replaces(k: int, period: int, maxit: int) -> bool:
    """Whether aCG's -rr replaces the residual after iteration k (0-based)."""
    return period > 0 and k > 0 and k % period == 0 and (maxit <= 0
                                                          or k < maxit)


def solve(spmv: Spmv, b, tol, maxiter, graph=False, rr_period=None,
          rr_maxit=None, make_exchange=None):
    """Pipelined BiCGStab from x0 = 0; returns (x[:owned], iterations,
    history) as cg_dist.solve does, history being r_0.r_0 and then r.r
    after each iteration. With graph=True each iteration is a CUDA graph
    replay (the graphs are captured here, inside the timed solve).
    rr_period and rr_maxit default to RR_PERIOD and RR_MAXIT.
    make_exchange(part, device) gives the Exchange (default exchange_for:
    NCCL's device API); bicgstab_pipelined_aboleth.py passes one with the
    same interface whose communication Aboleth compiles."""
    rr_period = RR_PERIOD if rr_period is None else rr_period
    rr_maxit = RR_MAXIT if rr_maxit is None else rr_maxit
    part = spmv.part
    owned = part.owned
    device = b.device
    ex = (make_exchange or exchange_for)(part, device)
    grid = acg_kernels.vector_grid(device, owned)
    programs = grid[0]
    stream = torch.cuda.current_stream(device)
    sidestream = torch.cuda.Stream(device)
    reducestream = torch.cuda.Stream(device)
    z_ready, z_sent = torch.cuda.Event(), torch.cuda.Event()
    w_ready, w_sent = torch.cuda.Event(), torch.cuda.Event()
    r1_dots, r1_done = torch.cuda.Event(), torch.cuda.Event()
    r2_dots, received = torch.cuda.Event(), torch.cuda.Event()
    counters = ex.counters
    zv, wv = ex.vectors

    for full in ex.full:
        full.zero_()
    x = torch.zeros(owned, dtype=torch.float64, device=device)
    r, rhat, p, s, t, v, q, y = (torch.zeros_like(x) for _ in range(8))
    partials = torch.empty(R2_VALUES * programs, dtype=torch.float64,
                           device=device)
    # [R1: q.y, y.y | bb | (alpha, rho) x 2 | R2: r^.r, r^.w, r^.s, r^.z,
    #  r.r, omega, rho, -]
    scalars = torch.zeros(16, dtype=torch.float64, device=device)
    r1, bnrm2sqr = scalars[0:2], scalars[2:3]
    prev = (scalars[4:6], scalars[6:8])
    r2 = scalars[8:16]
    host_values = torch.empty(3, dtype=torch.float64, pin_memory=True)
    host_passes = torch.zeros(1, dtype=torch.int64, pin_memory=True)
    barrier = torch.zeros(1, dtype=torch.float64, device=device)

    def send(which: int, ready, sent):
        ready.record(torch.cuda.current_stream())
        sidestream.wait_event(ready)
        with torch.cuda.stream(sidestream):
            ex.halo_send(which)
            sent.record(sidestream)

    def apply(which: int, out):
        """out = A z (which = 0) or A w (1), the halo already started."""
        with nvtx("spmv inner"):
            cg.spmv(part.inner, spmv.inner, ex.vectors[which], out)
        if part.border:
            with nvtx("halo wait"):
                ex.halo_wait(which)
            with nvtx("spmv outer"):
                cg.spmv(part.outer, spmv.outer, ex.outer_views[which],
                        out[part.interior:], accumulate=True)

    # Setup, as aCG (bb is computed and reduced but not used).
    counters[PASSES] = 0
    acg_kernels.dot(b, b, bnrm2sqr, partials, grid)
    ex.allreduce(bnrm2sqr, CHANNEL_A, 1)
    r.copy_(b)
    rhat.copy_(r)
    zv.copy_(r)  # w = A r, through z's window region
    if ex.neighbours:
        tick_kernel[(1,)](counters, CHANNEL=HALO_Z)
        send(0, z_ready, z_sent)
    apply(0, wv)
    if ex.neighbours:
        stream.wait_event(z_sent)
        tick_kernel[(1,)](counters, CHANNEL=HALO_W)
        send(1, w_ready, w_sent)
    apply(1, t)
    if ex.neighbours:
        stream.wait_event(w_sent)
    cg_pipelined.dot2(r, wv, r2[0:2], partials[:programs],
                      partials[programs:2 * programs], grid)
    ex.allreduce(r2, CHANNEL_B, 2)
    rr0 = r2[0].item()
    history = [rr0]
    if maxiter <= 0 or rr0 == 0.0:
        stream.synchronize()
        return x, 0, torch.tensor(history, dtype=torch.float64)
    # R2 = (r.r, r.w, 0, 0) and omega = 0 make the first iteration's
    # beta 0 and alpha r.r / r.w; prev[0] is read but does not matter.
    r2[2:].zero_()
    prev[0].fill_(1.0)
    zv.zero_()

    def one_iteration(parity: int):
        stream = torch.cuda.current_stream()
        with nvtx("pszqy"):
            bicgstab_pszqy_kernel[grid](
                owned, r2, prev[parity], prev[1 - parity], counters, r, wv,
                t, v, p, s, zv, q, y, partials, BLOCK=acg_kernels.BLOCK,
                num_warps=acg_kernels.NUM_WARPS)
        if ex.neighbours:
            send(0, z_ready, z_sent)
        reduce_partials(partials, programs, r1, 2)
        r1_dots.record(stream)
        reducestream.wait_event(r1_dots)
        with torch.cuda.stream(reducestream):
            ex.allreduce(r1, CHANNEL_A, 2)
            r1_done.record(reducestream)
        apply(0, v)
        stream.wait_event(r1_done)
        with nvtx("xrw"):
            bicgstab_xrw_kernel[grid](
                owned, r1, prev[1 - parity], r2, counters, p, q, y, t, v,
                rhat, s, zv, x, r, wv, partials, BLOCK=acg_kernels.BLOCK,
                num_warps=acg_kernels.NUM_WARPS)
        if ex.neighbours:
            send(1, w_ready, w_sent)
        reduce_partials(partials, programs, r2, R2_VALUES)
        r2_dots.record(stream)
        # R2 and the copies to the host on reducestream, while t = A w.
        reducestream.wait_event(r2_dots)
        with torch.cuda.stream(reducestream):
            ex.allreduce(r2, CHANNEL_B, R2_VALUES)
            host_values.copy_(r2[4:7], non_blocking=True)
            host_passes.copy_(counters[PASSES:PASSES + 1],
                              non_blocking=True)
            received.record(reducestream)
        apply(1, t)
        # Join the side streams (before the next pszqy reads R2 and writes
        # z, and the next xrw writes w; and so that a graph ends joined).
        stream.wait_event(received)
        if ex.neighbours:
            stream.wait_event(z_sent)
            stream.wait_event(w_sent)

    def through_z(src, out):
        """out = A src, src's halo sent through z's window region. Then a
        one-value allreduce, so that no rank sends the next halo into z's
        ghosts before every neighbour has read these (a put has no
        matching receive); the allreduces alternate between channels A
        and B, as R1 and R2 do."""
        zv.copy_(src)
        if ex.neighbours:
            tick_kernel[(1,)](counters, CHANNEL=HALO_Z)
            send(0, z_ready, z_sent)
        apply(0, out)
        if ex.neighbours:
            torch.cuda.current_stream().wait_event(z_sent)
        ex.allreduce(barrier, channels.pop(0), 1)  # on every rank

    def replace():
        """aCG's -rr residual replacement (from PETSc's KSPPIPEBCGS):
        r = b - A x, w = A r, t = A w, s = A p, z = A s, v = A z, from the
        primary x and p. z's and w's window regions hold the SpMV operands,
        since both vectors are recomputed here; q, which the next iteration
        overwrites, takes z = A s, which then goes into z's region as the
        operand of v = A z and stays there. Six allreduces in all,
        alternating A, B, ..., B after R2's B, so that R1 and R2 keep their
        channels."""
        nonlocal channels
        stream = torch.cuda.current_stream()
        channels = [CHANNEL_A, CHANNEL_B] * 3
        with nvtx("replace"):
            through_z(x, r)
            torch.sub(b, r, out=r)
            through_z(r, wv)
            if ex.neighbours:
                tick_kernel[(1,)](counters, CHANNEL=HALO_W)
                send(1, w_ready, w_sent)
            apply(1, t)
            if ex.neighbours:
                stream.wait_event(w_sent)
            ex.allreduce(barrier, channels.pop(0), 1)
            through_z(p, s)
            through_z(s, q)  # q = z = A s
            through_z(q, v)  # z's region = z, v = A z

    channels = []
    replays = [lambda: one_iteration(0), lambda: one_iteration(1), replace]
    if graph:
        torch.cuda.synchronize(device)
        steps = [0, 1][:min(2, maxiter)]
        if any(replaces(k, rr_period, rr_maxit) for k in range(maxiter)):
            steps.append(2)
        for step in steps:
            g = torch.cuda.CUDAGraph()
            with nvtx("capture"):
                with torch.cuda.graph(g, capture_error_mode="thread_local"):
                    replays[step]()
            replays[step] = g.replay

    threshold = tol * math.sqrt(rr0)
    k = 0
    while k < maxiter:
        with nvtx("iteration"):
            replays[k % 2]()
        with nvtx("wait for r.r"):
            # Wakes when reducestream delivers R2, while t = A w still runs.
            nt.wait_host_flag(host_passes, k + 1)
        rr, omega, rho = host_values.tolist()
        history.append(rr)
        k += 1
        if tol > 0.0:
            norm = math.sqrt(rr) if rr >= 0.0 else math.nan
            if norm < threshold:
                break
            if not (math.isfinite(norm) and math.isfinite(omega)
                    and math.isfinite(rho) and omega != 0.0 and rho != 0.0):
                break  # aCG's breakdown test
        if replaces(k - 1, rr_period, rr_maxit):  # as aCG, also after the last
            replays[2]()

    torch.cuda.synchronize(device)
    return x, k, torch.tensor(history, dtype=torch.float64)


def warmup(spmv, b, tol, maxiter, make_exchange=None):
    """Compile the kernels and connect NCCL kernel by kernel, with a
    replacement after iteration 1 (aCG warms its -rr SpMVs up too)."""
    solve(spmv, b, tol, maxiter, rr_period=1, rr_maxit=2,
          make_exchange=make_exchange)


def solver_name(graph=False) -> str:
    name = "triton-acg-pipelined-bicgstab" + ("-rr" if RR_PERIOD > 0 else "")
    return name + ("-graph" if graph else "")


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, warmup=warmup,
                          solver=solver_name(), cleanup=close_exchanges))
