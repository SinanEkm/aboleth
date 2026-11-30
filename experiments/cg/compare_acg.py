"""Solve one system with aCG and with the Triton CGs; compare what they return.

    python experiments/cg/compare_acg.py --acg ~/repos/aCG/build/acg-cuda \\
        path/to/matrix.mtx --tol 1e-9 --maxiter 100000

aCG and each Triton solver (--arms; see cg.py) get the same b and x0 = 0,
and stop on the same test, ||r_k|| < tol ||b|| on the recurrence residual,
checked every iteration. By
default b = A 1, written to a file aCG reads, so the exact solution is 1;
--rhs ones uses aCG's default b = 1 instead, with no known solution.

For each solver this reports the iteration count, the recurrence residual the
solver stopped on, the true residual ||b - A x|| / ||b|| recomputed here with
one SpMV (cuSPARSE, float64) for both, the error against the exact solution
and the solve time. It also reports how far the two solutions are apart.
A stock aCG writes no x when it does not converge; then only its iteration
count, residual and time are reported. With --tol 0 both run exactly
--maxiter iterations, and aCG then writes x.

aCG runs as a subprocess (`--solver acg --comm none`, so one GPU and no MPI
launcher); its environment is this one, so set LD_LIBRARY_PATH and
CUDA_VISIBLE_DEVICES here.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

import cg
import matrices


@dataclass
class Solution:
    solver: str
    iterations: int
    converged: bool
    relative_residual: float  # the recurrence residual the solver stopped on
    true_relative_residual: float  # ||b - A x|| / ||b||, recomputed here
    error_inf: float  # max |x - x*| / max |x*|, NaN without a known x*
    error_2: float  # ||x - x*|| / ||x*||, NaN without a known x*
    seconds: float
    seconds_per_iteration: float


def write_vector(path, x):
    with open(path, "w") as f:
        f.write("%%MatrixMarket vector array real general\n")
        f.write(f"{x.size}\n")
        np.savetxt(f, x, fmt="%.17g")


def read_vector(path):
    """A dense MatrixMarket vector, as aCG writes x."""
    with open(path) as f:
        line = f.readline()
        if not line.startswith("%%MatrixMarket") or "array" not in line:
            raise ValueError(f"{path}: not a MatrixMarket array: {line!r}")
        line = f.readline()
        while line.startswith("%"):
            line = f.readline()
        size = int(line.split()[0])
        x = np.loadtxt(f, ndmin=1, max_rows=size)
    if x.size != size:
        raise ValueError(f"{path}: expected {size} values, read {x.size}")
    return x


def field(log, pattern, path):
    match = re.search(pattern, log, re.MULTILINE)
    if not match:
        raise RuntimeError(f"aCG log {path} has no line matching {pattern!r}")
    return match.group(1)


def run_acg(args, b_path, out_dir):
    """Run aCG; returns its x (None unless it converged), iterations,
    stopping residual, time and whether it converged."""
    x_path = out_dir / "x_acg.mtx"
    log_path = out_dir / "acg.log"
    command = [args.acg, "--solver", "acg", "--comm", "none",
               "--max-iterations", str(args.maxiter),
               "--residual-rtol", repr(args.tol),
               "--numfmt", "%.17g", "-v", str(args.matrix)]
    if b_path is not None:
        command.append(str(b_path))
    with open(x_path, "w") as out, open(log_path, "w") as log:
        status = subprocess.run(command, stdout=out, stderr=log).returncode
    log = log_path.read_text()
    # aCG exits nonzero when it does not converge; anything else is an error.
    if status != 0 and "not converged" not in log:
        raise RuntimeError(f"aCG exited with {status}; see {log_path}")
    bnorm = float(field(log, r"^\s+right-hand side 2-norm: (\S+)", log_path))
    rnorm = float(field(log, r"^\s+residual 2-norm: (\S+)", log_path))
    iterations = int(field(log, r"^\s+iterations: (\d+)", log_path))
    seconds = float(field(log, r"total solver time: (\S+)", log_path))
    # With every tolerance 0 aCG runs --max-iterations, counts that as
    # success and writes x; converged here means it met --tol.
    converged = "not converged" not in log and rnorm / bnorm < args.tol
    x = read_vector(x_path) if x_path.stat().st_size else None
    return x, iterations, rnorm / bnorm, seconds, converged


def solution(name, matrix, b, x, exact, iterations, converged, residual,
             seconds):
    if x is None:
        return Solution(name, iterations, converged, residual, math.nan,
                        math.nan, math.nan, seconds,
                        seconds / max(1, iterations))
    a = matrix.to_torch()
    norm_b = torch.linalg.vector_norm(b).item()
    true = torch.linalg.vector_norm(b - a @ x).item() / norm_b
    if exact is None:
        error_inf = error_2 = math.nan
    else:
        error_inf = ((x - exact).abs().max() / exact.abs().max()).item()
        error_2 = (torch.linalg.vector_norm(x - exact)
                   / torch.linalg.vector_norm(exact)).item()
    return Solution(name, iterations, converged, residual, true, error_inf,
                    error_2, seconds, seconds / max(1, iterations))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("matrix", type=pathlib.Path, help="a .mtx file")
    parser.add_argument("--acg", required=True, help="the acg-cuda binary")
    parser.add_argument("--tol", type=float, default=1e-9,
                        help="relative residual target (default 1e-9, as "
                             "aCG's)")
    parser.add_argument("--maxiter", type=int, default=100000)
    parser.add_argument("--rhs", choices=("a-ones", "ones"), default="a-ones",
                        help="b = A 1, with exact solution 1 (default), or "
                             "b = 1")
    parser.add_argument("--arms", type=cg.parse_arms, default=cg.ARMS,
                        help="Triton solvers to run (default "
                             "triton,triton-acg)")
    parser.add_argument("--spmv", type=cg.parse_spmv_config,
                        metavar="BMxBK/wW", help="skip SpMV tuning")
    parser.add_argument("--out-dir", type=pathlib.Path,
                        help="where b, both x and the aCG log go (default "
                             "<matrix stem>-compare next to the matrix)")
    parser.add_argument("--json-out", help="write the comparison here")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir or args.matrix.with_name(
        f"{args.matrix.stem}-compare-{args.rhs}")
    out_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    matrix = matrices.load(str(args.matrix))
    print(f"matrix={matrix.name} rows={matrix.rows} nnz={matrix.nnz} "
          f"(read in {time.perf_counter() - start:.1f}s)", flush=True)
    b = torch.ones(matrix.rows, dtype=torch.float64, device="cuda")
    exact = None
    b_path = None
    if args.rhs == "a-ones":
        exact = b
        b = matrix.to_torch() @ exact
        b_path = out_dir / "b.mtx"
        write_vector(b_path, b.cpu().numpy())
        # Both solvers must see the same b: %.17g round-trips a double.
        assert np.array_equal(read_vector(b_path), b.cpu().numpy())

    x_acg, iterations, residual, seconds, converged = run_acg(
        args, b_path, out_dir)
    if x_acg is not None:
        x_acg = torch.from_numpy(x_acg).to("cuda")
    acg = solution("aCG", matrix, b, x_acg, exact, iterations, converged,
                   residual, seconds)
    print(f"aCG done: {iterations} iterations in {seconds:.2f}s", flush=True)

    solve_args = argparse.Namespace(tol=args.tol, maxiter=args.maxiter,
                                    check_every=1, rhs=args.rhs)
    solutions = [acg]
    configs = {}
    differences = {}
    for arm in args.arms:
        config = configs[arm] = cg.tuned_config(matrix, arm, args.spmv)
        result, x_triton = cg.run(arm, matrix, b, solve_args, config)
        np.save(out_dir / f"x_{arm}.npy", x_triton.cpu().numpy())
        solutions.append(solution(arm, matrix, b, x_triton, exact,
                                  result.iterations, result.converged,
                                  result.relative_residual, result.seconds))
        print(f"{arm} done: {result.iterations} iterations in "
              f"{result.seconds:.2f}s", flush=True)
        difference_2 = difference_inf = math.nan
        if x_acg is not None:
            difference_2 = (torch.linalg.vector_norm(x_triton - x_acg)
                            / torch.linalg.vector_norm(x_acg)).item()
            difference_inf = ((x_triton - x_acg).abs().max()
                              / x_acg.abs().max()).item()
        differences[arm] = (difference_2, difference_inf)

    print(f"\nb = {'A 1' if exact is not None else '1'}, x0 = 0, tol = "
          f"{args.tol:g}, SpMV "
          + ", ".join(f"{arm} {config}" for arm, config in configs.items())
          + f", outputs in {out_dir}")
    print(f"{'':28s}" + "".join(f" {s.solver:>14s}" for s in solutions))
    rows = [("iterations", "iterations", "d"),
            ("converged", "converged", ""),
            ("recurrence residual", "relative_residual", ".3e"),
            ("true residual ||b-Ax||/||b||", "true_relative_residual", ".3e"),
            ("error max|x-x*|/max|x*|", "error_inf", ".3e"),
            ("error ||x-x*||/||x*||", "error_2", ".3e"),
            ("solve time (s)", "seconds", ".3f"),
            ("time per iteration (us)", "seconds_per_iteration", "")]
    for label, key, fmt in rows:
        values = [getattr(s, key) for s in solutions]
        if key == "seconds_per_iteration":
            values = [f"{1e6 * v:.1f}" for v in values]
        else:
            values = [format(v, fmt) if fmt else str(v) for v in values]
        print(f"{label:28s}" + "".join(f" {v:>14s}" for v in values))
    for arm, (difference_2, difference_inf) in differences.items():
        print(f"x_{arm} vs x_aCG: ||dx||/||x_aCG|| = {difference_2:.3e}, "
              f"max|dx|/max|x_aCG| = {difference_inf:.3e}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"matrix": matrix.name, "rows": matrix.rows,
                       "nnz": matrix.nnz, "rhs": args.rhs, "tol": args.tol,
                       "spmv_configs": {arm: str(config)
                                        for arm, config in configs.items()},
                       "solutions": [asdict(s) for s in solutions],
                       "x_differences": {
                           arm: {"2": d2, "inf": dinf}
                           for arm, (d2, dinf) in differences.items()}},
                      f, indent=2)
    return 0 if all(s.converged for s in solutions) else 2


if __name__ == "__main__":
    sys.exit(main())
