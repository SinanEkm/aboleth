"""Multi-GPU pipelined BiCGStab in Triton with its communication compiled
by Aboleth (Tier 2), each iteration replayed as a CUDA graph.

    torchrun --standalone --nproc-per-node 4 \\
        experiments/cg/bicgstab_pipelined_aboleth_graph.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

bicgstab_pipelined_aboleth.py with graph=True, as bicgstab_pipelined_graph.py
is bicgstab_pipelined.py with graph=True.
"""

from __future__ import annotations

import sys

import bicgstab_pipelined_aboleth as bpa
import cg_dist
from bicgstab_pipelined_aboleth import close_exchanges


def solve(spmv, b, tol, maxiter, **replacement):
    """bicgstab_pipelined_aboleth.solve with graph=True."""
    return bpa.solve(spmv, b, tol, maxiter, graph=True, **replacement)


def warmup(spmv, b, tol, maxiter):
    """Compile the kernels and connect the World kernel by kernel, then
    capture and replay (with a replacement), outside the timed solve."""
    bpa.warmup(spmv, b, tol, maxiter)
    bpa.solve(spmv, b, tol, 3, graph=True, rr_period=1, rr_maxit=2)


if __name__ == "__main__":
    sys.exit(cg_dist.main(solve=solve, warmup=warmup,
                          solver=bpa.solver_name(graph=True),
                          cleanup=close_exchanges))
