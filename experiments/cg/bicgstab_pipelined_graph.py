"""Multi-GPU pipelined BiCGStab in Triton with GPU-initiated communication
through NCCL's device API, each iteration replayed as a CUDA graph.

    torchrun --standalone --nproc-per-node 4 \\
        experiments/cg/bicgstab_pipelined_graph.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

bicgstab_pipelined.py's solver with graph=True: the same kernels, streams
and order, captured once per parity of the iteration (the (alpha, rho)
slots alternate) inside the timed solve and replayed on the main stream,
so the host issues one graph launch per iteration instead of about fifteen
kernel launches. The host already decides from (r.r, omega, rho) copied
to pinned memory after the second reduction, so nothing else changes.
"""

from __future__ import annotations

import sys

import bicgstab_pipelined
import cg_dist
from bicgstab_pipelined import close_exchanges


def solve(spmv, b, tol, maxiter, **replacement):
    """bicgstab_pipelined.solve with graph=True (and its rr_period and
    rr_maxit)."""
    return bicgstab_pipelined.solve(spmv, b, tol, maxiter, graph=True,
                                    **replacement)


def warmup(spmv, b, tol, maxiter):
    """Compile the kernels and connect NCCL kernel by kernel, then capture
    and replay (with a replacement), outside the timed solve."""
    bicgstab_pipelined.warmup(spmv, b, tol, maxiter)
    bicgstab_pipelined.solve(spmv, b, tol, 3, graph=True, rr_period=1,
                             rr_maxit=2)


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, warmup=warmup,
                          solver=bicgstab_pipelined.solver_name(graph=True),
                          cleanup=close_exchanges))
