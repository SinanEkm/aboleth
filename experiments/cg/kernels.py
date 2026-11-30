"""Triton kernels for one CG iteration, with device-side scalars.

Iteration k, with rr_k = r.r:

  spmv_dot   q = A p                       partials = per-program p.q
  reduce     pq = sum(partials)
  update_xr  alpha = rr_k / pq
             x += alpha p, r -= alpha q    partials = per-program r.r
  reduce     rr_k+1 = sum(partials)
  update_p   beta = rr_k+1 / rr_k
             p = r + beta p                history[k+1] = rr_k+1

Each kernel boundary is a grid-wide barrier: update_xr needs the whole p.q and
update_p the whole r.r. No scalar crosses to the host inside the loop.

The dot products are summed in two levels: each program reduces its block as a
tree and stores the result, then one program adds the partials, also as a
tree. An earlier version added the partials with atomics, one after another
into a single double. On Serena (diagonal from 1 to 5e13) that rounding cost
CG 1.4% more iterations than aCG's cuBLAS dots, and made the count vary from
run to run; the two-level sum matches cuBLAS and is bitwise reproducible.

The scalars live in `scalars`, float64[3]: rr in a ring of two (slots 0..1,
iteration k reads slot k%2 and writes slot (k+1)%2) and p.q in slot 2.

The distributed solver keeps these kernels: rows index owned entries, columns
may reach ghost entries past them, and the two reductions are followed by an
allreduce.
"""

from typing import NamedTuple

import triton
import triton.language as tl

RR = tl.constexpr(0)
PQ = tl.constexpr(2)
REDUCE_BLOCK = 8192
REDUCE_WARPS = 16


@triton.jit
def spmv_dot_kernel(row_ptr, col, val, p, q, partials, rows,
                    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                    ACCUMULATE: tl.constexpr = False):
    """q = A p over BLOCK_M rows, BLOCK_K nonzeros of each row per step.

    With `partials`, also stores this program's share of p.q there. With
    ACCUMULATE, q += A p instead (cuSPARSE's beta = 1), for the border rows of
    a distributed SpMV.
    """
    pid = tl.program_id(0)
    row = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    in_range = row < rows
    start = tl.load(row_ptr + row, mask=in_range, other=0)
    end = tl.load(row_ptr + row + 1, mask=in_range, other=0)
    longest = tl.max(end - start, axis=0)
    # p[row] for the fused p.q is loaded before the gather loop: issued after
    # it, the same load made the kernel up to 1.9x slower on Serena (A100).
    if partials is not None:
        own = tl.load(p + row, mask=in_range, other=0.0)
    else:
        own = tl.zeros([BLOCK_M], dtype=tl.float64)
    acc = tl.zeros([BLOCK_M], dtype=tl.float64)
    for step in range(0, longest, BLOCK_K):
        offset = start[:, None] + step + tl.arange(0, BLOCK_K)[None, :]
        live = offset < end[:, None]
        c = tl.load(col + offset, mask=live, other=0)
        a = tl.load(val + offset, mask=live, other=0.0)
        acc += tl.sum(a * tl.load(p + c, mask=live, other=0.0), axis=1)
    if ACCUMULATE:
        acc = tl.load(q + row, mask=in_range, other=0.0) + acc
    tl.store(q + row, acc, mask=in_range)
    if partials is not None:
        tl.store(partials + pid, tl.sum(own * acc, axis=0))


@triton.jit(do_not_specialize=["k"])
def reduce_kernel(partials, n, scalars, k, BASE: tl.constexpr,
                  RING: tl.constexpr, BLOCK: tl.constexpr):
    """scalars[BASE + k % RING] = sum(partials[:n]), in one program."""
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    for start in range(0, n, BLOCK):
        i = start + tl.arange(0, BLOCK)
        acc += tl.load(partials + i, mask=i < n, other=0.0)
    tl.store(scalars + BASE + k % RING, tl.sum(acc, axis=0))


@triton.jit(do_not_specialize=["k"])
def update_xr_kernel(x, r, p, q, scalars, partials, k, rows,
                     BLOCK: tl.constexpr):
    rr = tl.load(scalars + RR + k % 2)
    pq = tl.load(scalars + PQ)
    alpha = tl.where(pq != 0.0, rr / pq, 0.0)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = i < rows
    pi = tl.load(p + i, mask=in_range, other=0.0)
    qi = tl.load(q + i, mask=in_range, other=0.0)
    xi = tl.load(x + i, mask=in_range, other=0.0)
    ri = tl.load(r + i, mask=in_range, other=0.0)
    xi += alpha * pi
    ri -= alpha * qi
    tl.store(x + i, xi, mask=in_range)
    tl.store(r + i, ri, mask=in_range)
    tl.store(partials + tl.program_id(0), tl.sum(ri * ri, axis=0))


@triton.jit(do_not_specialize=["k"])
def update_p_kernel(r, p, scalars, history, k, rows, BLOCK: tl.constexpr):
    rr = tl.load(scalars + RR + k % 2)
    rr_next = tl.load(scalars + RR + (k + 1) % 2)
    beta = tl.where(rr != 0.0, rr_next / rr, 0.0)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = i < rows
    ri = tl.load(r + i, mask=in_range, other=0.0)
    pi = tl.load(p + i, mask=in_range, other=0.0)
    tl.store(p + i, ri + beta * pi, mask=in_range)
    if tl.program_id(0) == 0:
        tl.store(history + k + 1, rr_next)


def reduce(partials, n, scalars, k, base, ring):
    reduce_kernel[(1,)](partials, n, scalars, k, BASE=base, RING=ring,
                        BLOCK=REDUCE_BLOCK, num_warps=REDUCE_WARPS)


class SpmvConfig(NamedTuple):
    block_m: int  # rows per program
    block_k: int  # nonzeros of each row per step
    num_warps: int

    def __str__(self):
        return f"{self.block_m}x{self.block_k}/w{self.num_warps}"


def spmv_candidates(matrix) -> list[SpmvConfig]:
    """The SpMV configurations worth timing on `matrix`.

    BLOCK_K ranges from a quarter of the mean row length (rounded up to a
    power of two) to the mean itself, so a row takes one to four steps; the
    tile is 512 to 2048 elements. The best choice depends on how row lengths
    are spread, not only on their mean, so cg.tune_spmv times these on the
    matrix rather than picking one.
    """
    mean = triton.next_power_of_2(max(1, -(-matrix.nnz // max(1, matrix.rows))))
    block_ks = sorted({min(64, max(4, mean >> shift)) for shift in (0, 1, 2)})
    return [SpmvConfig(tile // block_k, block_k, warps)
            for block_k in block_ks
            for tile in (512, 1024, 2048)
            for warps in (4, 8)]
