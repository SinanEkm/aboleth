"""Triton kernels that follow aCG's CUDA CG (`acg-cuda --solver acg`) one for one.

aCG's iteration (acg/cgcuda.c, acgsolvercuda_solvempi) issues, in order:

  cusparseSpMV                      t = A p
  cublasDdot                        pt = p.t
  cudaMemcpyAsync (device)          rr_prev = rr
  daxpy_minus_alpha                 r += -(rr / pt) t
  cublasDdot                        rr = r.r
  cudaMemcpyAsync (to host, on a second stream)   rr
  daxpy_alpha                       x += (rr_prev / pt) p
  daypx_beta                        p = (rr / rr_prev) p + r

and then waits for the copy and tests sqrt(rr) < rtol ||r0|| on the host.
Here the SpMV is the tuned Triton CSR kernel (kernels.spmv_dot_kernel without
the fused dot) and each Ddot is `dot_kernel` plus kernels.reduce_kernel, the
same two stages cuBLAS uses (per-block partials, then one block adds them).

The three vector kernels are aCG's (acg/cg-kernels-cuda.cu): each reads its
scalars from device memory, computes the coefficient the same way, and walks
the vector in a grid-stride loop over a fixed grid. aCG sizes that grid with
cudaOccupancyMaxPotentialBlockSize, which on an A100 gives 216 blocks of 1024
threads, 2 per SM; `vector_grid` gives the same, a program per block and one
element per thread per step.
"""

import torch
import triton
import triton.language as tl

import kernels

PROGRAMS_PER_SM = 2
BLOCK = 1024  # elements per program per step, one per thread
NUM_WARPS = 32  # 1024 threads, as aCG's blocks


def vector_grid(device=None):
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return (PROGRAMS_PER_SM * sms,)


@triton.jit
def dot_kernel(x, y, partials, n, BLOCK: tl.constexpr):
    """partials[pid] = this program's share of x.y, grid-stride."""
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    for start in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        live = i < n
        acc += (tl.load(x + i, mask=live, other=0.0)
                * tl.load(y + i, mask=live, other=0.0))
    tl.store(partials + pid, tl.sum(acc, axis=0))


@triton.jit
def daxpy_alpha_kernel(n, rnrm2sqr, pdott, x, y, BLOCK: tl.constexpr):
    """y = a x + y, a = rnrm2sqr / pdott."""
    a = tl.load(rnrm2sqr) / tl.load(pdott)
    for start in range(tl.program_id(0) * BLOCK, n,
                       tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        live = i < n
        yi = a * tl.load(x + i, mask=live) + tl.load(y + i, mask=live)
        tl.store(y + i, yi, mask=live)


@triton.jit
def daxpy_minus_alpha_kernel(n, rnrm2sqr, pdott, x, y, BLOCK: tl.constexpr):
    """y = a x + y, a = -rnrm2sqr / pdott."""
    a = -tl.load(rnrm2sqr) / tl.load(pdott)
    for start in range(tl.program_id(0) * BLOCK, n,
                       tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        live = i < n
        yi = a * tl.load(x + i, mask=live) + tl.load(y + i, mask=live)
        tl.store(y + i, yi, mask=live)


@triton.jit
def daypx_beta_kernel(n, rnrm2sqr, rnrm2sqr_prev, y, x, BLOCK: tl.constexpr):
    """y = a y + x, a = rnrm2sqr / rnrm2sqr_prev."""
    a = tl.load(rnrm2sqr) / tl.load(rnrm2sqr_prev)
    for start in range(tl.program_id(0) * BLOCK, n,
                       tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        live = i < n
        yi = a * tl.load(y + i, mask=live) + tl.load(x + i, mask=live)
        tl.store(y + i, yi, mask=live)


def dot(x, y, out, partials, grid):
    """out[0] = x.y, as cublasDdot with the result in device memory."""
    dot_kernel[grid](x, y, partials, x.numel(), BLOCK=BLOCK,
                     num_warps=NUM_WARPS)
    kernels.reduce(partials, grid[0], out, 0, 0, 1)


def daxpy_alpha(rnrm2sqr, pdott, x, y, grid):
    daxpy_alpha_kernel[grid](y.numel(), rnrm2sqr, pdott, x, y, BLOCK=BLOCK,
                             num_warps=NUM_WARPS)


def daxpy_minus_alpha(rnrm2sqr, pdott, x, y, grid):
    daxpy_minus_alpha_kernel[grid](y.numel(), rnrm2sqr, pdott, x, y,
                                   BLOCK=BLOCK, num_warps=NUM_WARPS)


def daypx_beta(rnrm2sqr, rnrm2sqr_prev, y, x, grid):
    daypx_beta_kernel[grid](y.numel(), rnrm2sqr, rnrm2sqr_prev, y, x,
                            BLOCK=BLOCK, num_warps=NUM_WARPS)
