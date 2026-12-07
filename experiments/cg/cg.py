"""Single-GPU conjugate gradient in Triton, checked against a cuSPARSE reference.

    python experiments/cg/cg.py poisson3d:128
    python experiments/cg/cg.py path/to/matrix.mtx --tol 1e-10 --maxiter 5000

By default the right-hand side is A times a vector of ones, so the solve also
reports its error against the known solution; --rhs ones solves with b = 1
instead (aCG's default), and the error is then not reported. The Triton loop keeps every scalar on the
device and syncs only to test convergence, every --check-every iterations; it
may therefore run up to --check-every - 1 iterations past convergence, which
so it reports both the first iteration that met the tolerance (from the
per-iteration residual history) and the iterations it executed.

There are two Triton solvers (--arms). `triton` fuses the iteration into five
launches (kernels.py). `triton-acg` issues aCG's `--solver acg` kernel
sequence one for one, syncing and testing convergence on the host every
iteration as aCG does, and ignores --check-every (acg_kernels.py).

Before solving, the SpMV configuration is tuned on the matrix for each arm:
every candidate from kernels.spmv_candidates is timed as that arm runs it
(with the fused p.q for `triton`, alone for `triton-acg`) and the fastest is
kept (--spmv BMxBK/wW skips this).

The reference arm (--reference) runs the same algorithm with torch's CSR SpMV
(cuSPARSE) and torch vector operations; it syncs every iteration.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass

import acg_kernels
import kernels
import matrices
import torch
import triton

VECTOR_BLOCK = 1024
ARMS = ("triton", "triton-acg")


@dataclass
class Result:
    arm: str
    matrix: str
    rows: int
    nnz: int
    iterations: int  # first iteration meeting the tolerance, else executed
    executed_iterations: int
    converged: bool
    relative_residual: float  # recurrence: sqrt(r.r) / ||b||
    true_relative_residual: float  # ||b - A x|| / ||b||, recomputed
    error_inf: float  # max |x - 1|, NaN when the solution is not known
    seconds: float
    seconds_per_iteration: float
    spmv_config: str  # Triton arm only


def spmv_programs(matrix, config):
    return triton.cdiv(matrix.rows, config.block_m)


def spmv(matrix, config, p, q, partials=None, accumulate=False):
    """q = A p (q += A p with `accumulate`); with `partials`, also each
    program's share of p.q."""
    kernels.spmv_dot_kernel[(spmv_programs(matrix, config),)](
        matrix.row_ptr,
        matrix.col,
        matrix.val,
        p,
        q,
        partials,
        matrix.rows,
        BLOCK_M=config.block_m,
        BLOCK_K=config.block_k,
        num_warps=config.num_warps,
        ACCUMULATE=accumulate,
    )


def tune_spmv(matrix, reps=20, fused=True, accumulate=False):
    """The fastest SpMV configuration on `matrix`, and each candidate's time.

    Timed as the solver runs it on a random vector: with `fused`, with the
    fused p.q and the reduction of its partials (the triton arm), otherwise
    the SpMV alone (the triton-acg arm); `accumulate` times the beta=1
    outer-SpMV path. The best of two rounds counts, so one slow round does
    not decide.
    """
    p = torch.rand(matrix.columns, dtype=torch.float64, device="cuda")
    q = torch.zeros(matrix.rows, dtype=torch.float64, device="cuda")
    scalars = torch.zeros(3, dtype=torch.float64, device="cuda")
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    times = {}

    def run(config, partials):
        spmv(matrix, config, p, q, partials, accumulate=accumulate)
        if partials is not None:
            kernels.reduce(partials, partials.numel(), scalars, 0, kernels.PQ.value, 1)

    for config in kernels.spmv_candidates(matrix) * 2:
        partials = None
        if fused:
            partials = torch.empty(
                spmv_programs(matrix, config), dtype=torch.float64, device="cuda"
            )
        run(config, partials)  # compile
        start.record()
        for _ in range(reps):
            run(config, partials)
        end.record()
        end.synchronize()
        seconds = start.elapsed_time(end) / 1e3 / reps
        times[config] = min(times.get(config, math.inf), seconds)
    return min(times, key=times.get), times


def parse_spmv_config(text):
    """`BMxBK/wW`, e.g. 128x16/w4."""
    try:
        tile, warps = text.split("/w")
        block_m, block_k = tile.split("x")
        return kernels.SpmvConfig(int(block_m), int(block_k), int(warps))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected BMxBK/wW such as 128x16/w4: {text!r}"
        ) from None


def solve_triton(matrix, config, b, tol, maxiter, check_every):
    """CG from x0 = 0; returns (x, executed iterations, r.r history)."""
    rows = matrix.rows
    x = torch.zeros(rows, dtype=torch.float64, device=b.device)
    r = b.clone()
    p = b.clone()
    q = torch.empty_like(b)
    scalars = torch.zeros(3, dtype=torch.float64, device=b.device)
    history = torch.zeros(maxiter + 1, dtype=torch.float64, device=b.device)
    scalars[kernels.RR.value] = torch.dot(r, r)
    history[0] = scalars[kernels.RR.value]
    if history[0].item() == 0.0:
        return x, 0, history[:1]
    threshold = (tol * torch.linalg.vector_norm(b).item()) ** 2

    vector_programs = triton.cdiv(rows, VECTOR_BLOCK)
    pq_partials = torch.empty(
        spmv_programs(matrix, config), dtype=torch.float64, device=b.device
    )
    rr_partials = torch.empty(vector_programs, dtype=torch.float64, device=b.device)
    vector_grid = (vector_programs,)
    k = 0
    while k < maxiter:
        for _ in range(min(check_every, maxiter - k)):
            spmv(matrix, config, p, q, pq_partials)
            kernels.reduce(
                pq_partials, pq_partials.numel(), scalars, k, kernels.PQ.value, 1
            )
            kernels.update_xr_kernel[vector_grid](
                x, r, p, q, scalars, rr_partials, k, rows, BLOCK=VECTOR_BLOCK
            )
            kernels.reduce(
                rr_partials, vector_programs, scalars, k + 1, kernels.RR.value, 2
            )
            kernels.update_p_kernel[vector_grid](
                r, p, scalars, history, k, rows, BLOCK=VECTOR_BLOCK
            )
            k += 1
        if history[k].item() <= threshold:
            break
    return x, k, history[: k + 1]


def solve_triton_acg(matrix, config, b, tol, maxiter):
    """CG from x0 = 0 as aCG's `--solver acg` runs it; see acg_kernels.

    Returns (x, executed iterations, r.r history). Like aCG, it stops when
    sqrt(r.r) < tol ||r0||, tested on the host every iteration from a copy
    made on a second stream.
    """
    device = b.device
    grid = acg_kernels.vector_grid(device, matrix.rows)
    x = torch.zeros(matrix.rows, dtype=torch.float64, device=device)
    r = torch.empty_like(x)
    p = torch.empty_like(x)
    t = torch.empty_like(x)
    partials = torch.empty(grid[0], dtype=torch.float64, device=device)
    bnrm2sqr, rnrm2sqr, rnrm2sqr_prev, pdott = torch.zeros(
        4, 1, dtype=torch.float64, device=device
    )
    host_rnrm2sqr = torch.empty(1, dtype=torch.float64, pin_memory=True)
    stream = torch.cuda.current_stream(device)

    copystream = torch.cuda.Stream(device)

    ready = torch.cuda.Event()

    acg_kernels.dot(b, b, bnrm2sqr, partials, grid)
    bnrm2sqr.item()  # aCG copies ||b||^2 to the host; it is not used here
    r.copy_(b)
    spmv(matrix, config, x, t)  # r = b - A x0; aCG does this in one SpMV
    r.sub_(t)
    p.copy_(r)
    acg_kernels.dot(r, r, rnrm2sqr, partials, grid)
    history = [rnrm2sqr.item()]
    threshold = tol * math.sqrt(history[0])
    if history[0] == 0.0 or math.sqrt(history[0]) < threshold:
        return x, 0, torch.tensor(history, dtype=torch.float64, device=device)

    k = 0
    while k < maxiter:
        spmv(matrix, config, p, t)
        acg_kernels.dot(p, t, pdott, partials, grid)
        rnrm2sqr_prev.copy_(rnrm2sqr)
        acg_kernels.daxpy_minus_alpha(rnrm2sqr, pdott, t, r, grid)
        acg_kernels.dot(r, r, rnrm2sqr, partials, grid)
        ready.record(stream)
        copystream.wait_event(ready)
        with torch.cuda.stream(copystream):
            host_rnrm2sqr.copy_(rnrm2sqr, non_blocking=True)
        acg_kernels.daxpy_alpha(rnrm2sqr_prev, pdott, p, x, grid)
        acg_kernels.daypx_beta(rnrm2sqr, rnrm2sqr_prev, p, r, grid)
        copystream.synchronize()
        k += 1
        history.append(host_rnrm2sqr.item())
        if math.sqrt(history[-1]) < threshold:
            break
    return x, k, torch.tensor(history, dtype=torch.float64, device=device)


def solve_reference(matrix, b, tol, maxiter):
    a = matrix.to_torch()
    x = torch.zeros_like(b)
    r = b.clone()
    p = b.clone()
    rr = torch.dot(r, r)
    history = [rr]
    threshold = (tol * torch.linalg.vector_norm(b).item()) ** 2
    k = 0
    while k < maxiter and rr.item() > threshold:
        q = a @ p
        alpha = rr / torch.dot(p, q)
        x += alpha * p
        r -= alpha * q
        rr_next = torch.dot(r, r)
        p = r + (rr_next / rr) * p
        rr = rr_next
        history.append(rr)
        k += 1
    return x, k, torch.stack(history)


def run(arm, matrix, b, args, config=None) -> tuple[Result, torch.Tensor]:
    """Solve once to warm up, then time a solve; returns its result and x."""

    def solve(tol, maxiter):
        if arm == "triton":
            return solve_triton(matrix, config, b, tol, maxiter, args.check_every)
        if arm == "triton-acg":
            return solve_triton_acg(matrix, config, b, tol, maxiter)
        return solve_reference(matrix, b, tol, maxiter)

    solve(0.0, min(args.maxiter, args.check_every))  # compile and warm up
    torch.cuda.synchronize()
    start = time.perf_counter()
    x, executed, history = solve(args.tol, args.maxiter)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    norm_b = torch.linalg.vector_norm(b).item()
    true = torch.linalg.vector_norm(b - matrix.to_torch() @ x).item()
    r0 = math.sqrt(max(history[0].item(), 0.0))
    rn = math.sqrt(max(history[-1].item(), 0.0))
    relative = rn / norm_b if norm_b > 0.0 else 0.0
    if arm == "triton-acg":
        met = torch.nonzero(history.clamp_min(0.0).sqrt() < args.tol * r0)
        converged = r0 == 0.0 or (args.tol > 0 and rn < args.tol * r0)
    else:
        met = torch.nonzero(history <= (args.tol * norm_b) ** 2)
        converged = norm_b == 0.0 or (args.tol > 0 and relative <= args.tol)
    iterations = met[0].item() if met.numel() else executed
    return Result(
        arm=arm,
        matrix=matrix.name,
        rows=matrix.rows,
        nnz=matrix.nnz,
        iterations=iterations,
        executed_iterations=executed,
        converged=converged,
        relative_residual=relative,
        true_relative_residual=true / norm_b if norm_b > 0.0 else 0.0,
        error_inf=((x - 1.0).abs().max().item() if args.rhs == "a-ones" else math.nan),
        seconds=seconds,
        seconds_per_iteration=seconds / max(1, executed),
        spmv_config=str(config) if config else "",
    ), x


def tuned_config(matrix, arm, given=None):
    """`given`, else the SpMV configuration tuned for `arm` on `matrix`."""
    if given is not None:
        return given
    start = time.perf_counter()
    config, times = tune_spmv(matrix, fused=arm == "triton")
    ranked = sorted(times.items(), key=lambda item: item[1])
    print(
        f"{arm}: spmv tuning, {len(times)} candidates in "
        f"{time.perf_counter() - start:.1f}s; fastest "
        + ", ".join(f"{c} {1e6 * t:.1f}us" for c, t in ranked[:3])
        + f"; slowest {ranked[-1][0]} {1e6 * ranked[-1][1]:.1f}us"
    )
    return config


def check_spmv(matrix, config):
    """The Triton SpMV against cuSPARSE on a random vector."""
    p = torch.rand(matrix.columns, dtype=torch.float64, device="cuda")
    q = torch.empty(matrix.rows, dtype=torch.float64, device="cuda")
    spmv(matrix, config, p, q)
    expected = matrix.to_torch() @ p
    scale = expected.abs().max().item() or 1.0
    return (q - expected).abs().max().item() / scale


def parse_arms(text):
    arms = text.split(",")
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown arm(s) {', '.join(unknown)}; choose from {', '.join(ARMS)}"
        )
    return arms


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "matrix", help="poisson2d:N, poisson3d:N, poisson:AxB[xC] or a .mtx file"
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-8,
        help="relative residual target (default 1e-8)",
    )
    parser.add_argument("--maxiter", type=int, default=10000)
    parser.add_argument(
        "--check-every",
        type=int,
        default=50,
        help="iterations between convergence checks",
    )
    parser.add_argument(
        "--rhs",
        choices=("a-ones", "ones"),
        default="a-ones",
        help="b = A 1, with known solution 1 (default), or b = 1",
    )
    parser.add_argument(
        "--spmv",
        type=parse_spmv_config,
        metavar="BMxBK/wW",
        help="SpMV configuration, e.g. 128x16/w4; skips tuning",
    )
    parser.add_argument(
        "--arms",
        type=parse_arms,
        default=ARMS,
        help="Triton solvers to run, comma-separated: triton "
        "(fused kernels), triton-acg (aCG's kernel "
        "sequence); default both",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="also run the torch/cuSPARSE reference CG",
    )
    parser.add_argument("--json-out", help="write the results here")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.check_every < 1:
        raise SystemExit("--check-every must be at least 1")
    matrix = matrices.load(args.matrix)
    if matrix.rows != matrix.columns:
        raise SystemExit(f"{matrix.name} is {matrix.rows}x{matrix.columns}, not square")
    print(
        f"matrix={matrix.name} rows={matrix.rows} nnz={matrix.nnz} "
        f"max_row={matrix.max_row_length()}"
    )

    b = torch.ones(matrix.rows, dtype=torch.float64, device="cuda")
    if args.rhs == "a-ones":
        b = matrix.to_torch() @ b
    results = []
    for arm in args.arms:
        config = tuned_config(matrix, arm, args.spmv)
        spmv_error = check_spmv(matrix, config)
        print(f"{arm}: spmv max relative difference to cuSPARSE {spmv_error:.3e}")
        if spmv_error > 1e-12:
            print(f"{arm}: spmv FAIL", file=sys.stderr)
            return 1
        results.append(run(arm, matrix, b, args, config)[0])
    if args.reference:
        results.append(run("reference", matrix, b, args)[0])
    for result in results:
        print(
            f"{result.arm:>10}: iterations={result.iterations} "
            f"(executed {result.executed_iterations}) "
            f"converged={result.converged} "
            f"residual={result.relative_residual:.3e} "
            f"true_residual={result.true_relative_residual:.3e} "
            f"error_inf={result.error_inf:.3e} "
            f"time={result.seconds:.3f}s "
            f"per_iteration={1e6 * result.seconds_per_iteration:.1f}us"
        )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump([asdict(result) for result in results], f, indent=2)
    return 0 if all(result.converged for result in results) else 2


if __name__ == "__main__":
    sys.exit(main())
