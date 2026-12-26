"""bicgstab_pipelined.py and bicgstab_pipelined_graph.py, the pipelined
BiCGStab with GPU-initiated communication, against a plain PyTorch
transcription of the SC'26 aCG's pipelined BiCGStab on the whole matrix
(one GPU, cuSPARSE SpMV and torch dot products); and the graph version bit
for bit against the eager one.

    cd experiments/cg && ../../.venv/bin/python -m unittest -v \\
        test_bicgstab_pipelined

Besides Poisson grids (symmetric positive definite, as the matrices aCG
reads), an upwinded convection-diffusion matrix: nonsymmetric values on a
symmetric pattern, which partition.split requires. Needs gin/build.sh to
have been run.
"""

import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist

import bicgstab_pipelined
import bicgstab_pipelined_graph
import cg_dist
import matrices
import partition
from test_cg_dist import CONFIG, HERE, free_port, write_partition

TMP = tempfile.TemporaryDirectory()
# assert_agrees on several ranks, whose dot products split differently.
MULTI_RANK = dict(exact=12, rtol=1e-10)
# The replacement period on several ranks: short, so that these 50-125
# iteration solves replace their residuals several times.
RANKS_RR_PERIOD = 10


def convection_diffusion(n: int, wind=(20.0, 10.0)) -> str:
    """-laplace(u) + wind . grad(u) on an n x n grid, 5 points, upwinded;
    written to a Matrix Market file (general) whose path is returned."""
    path = pathlib.Path(TMP.name) / f"convdiff{n}.mtx"
    if not path.exists():
        h = 1.0 / (n + 1)
        cx, cy = wind[0] * h, wind[1] * h
        rows, cols, vals = [], [], []
        index = np.arange(n * n).reshape(n, n)
        for i in range(n):
            for j in range(n):
                k = index[i, j]
                rows.append(k), cols.append(k), vals.append(4.0 + cx + cy)
                for di, dj, val in ((-1, 0, -1.0 - cx), (1, 0, -1.0),
                                    (0, -1, -1.0 - cy), (0, 1, -1.0)):
                    if 0 <= i + di < n and 0 <= j + dj < n:
                        rows.append(k)
                        cols.append(index[i + di, j + dj])
                        vals.append(val)
        with open(path, "w") as f:
            f.write("%%MatrixMarket matrix coordinate real general\n")
            f.write(f"{n * n} {n * n} {len(vals)}\n")
            for a, c, val in zip(rows, cols, vals):
                f.write(f"{a + 1} {c + 1} {val!r}\n")
    return str(path)


def reference(spec, tol, maxiter, rr_period=bicgstab_pipelined.RR_PERIOD,
              rr_maxit=bicgstab_pipelined.RR_MAXIT):
    """aCG's acgsolvercuda_solve_pipelined_bicgstab_rr (with rr_period = 0,
    acgsolvercuda_solve_pipelined_bicgstab), in PyTorch, from x0 = 0 with
    b = A 1."""
    matrix = matrices.load(spec)
    a = matrix.to_torch()
    b = a @ torch.ones(matrix.rows, dtype=torch.float64, device="cuda")
    dot = lambda u, v: np.float64(torch.dot(u, v).item())  # noqa: E731
    np_errors = np.seterr(all="ignore")  # IEEE division, as in C
    x = torch.zeros_like(b)
    r = b.clone()
    rhat = r.clone()
    w = a @ r
    t = a @ w
    rr0, rw0 = dot(r, r), dot(r, w)
    history = [rr0]
    alpha, rho = rr0 / rw0, rr0
    beta = omega = np.float64(0.0)
    p, s, z, v = (torch.zeros_like(b) for _ in range(4))
    threshold = tol * math.sqrt(rr0)
    k = 0
    while k < maxiter:
        p = r + beta * (p - omega * s)
        s = w + beta * (s - omega * z)
        z = t + beta * (z - omega * v)
        q = r - alpha * s
        y = w - alpha * z
        qy, yy = dot(q, y), dot(y, y)
        v = a @ z
        omega = qy / yy
        alpha, omega = float(alpha), float(omega)
        x = x + (alpha * p + omega * q)
        r = q - omega * y
        w = y - omega * (t - alpha * v)
        d1, d2, d3, d4 = dot(rhat, r), dot(rhat, w), dot(rhat, s), dot(rhat, z)
        rr = dot(r, r)
        t = a @ w
        rho_old = rho
        beta = (alpha / omega) * (d1 / rho)
        alpha = d1 / (d2 + beta * d3 - beta * omega * d4)
        rho = d1
        history.append(rr)
        k += 1
        if tol > 0.0:
            if np.sqrt(rr) < threshold:
                break
            if not (math.isfinite(rr) and math.isfinite(omega)
                    and math.isfinite(rho_old) and omega != 0.0
                    and rho_old != 0.0):
                break
        if bicgstab_pipelined.replaces(k - 1, rr_period, rr_maxit):
            r = b - a @ x
            w = a @ r
            t = a @ w
            s = a @ p
            z = a @ s
            v = a @ z
    np.seterr(**np_errors)
    return x.cpu().numpy(), k, np.array(history, dtype=np.float64)


def assert_agrees(case, k, history, x, k0, history0, x0, exact=16,
                  rtol=1e-12, xtol=1e-8):
    """The first `exact` entries of the history (||r||) to rtol; iterations
    within 25% + 2; x to xtol.

    BiCGStab amplifies rounding: the reference against itself with only
    its dot products summed in another order agrees to 1e-15 for 15 or so
    iterations, then parts by about ten times per iteration, to factors of
    up to 7 in ||r|| by the time tol = 1e-10 is met; and since ||r|| is not
    monotone, it meets tol after 59 or 52 iterations on poisson3d:24 (48 or
    44 for tol = 1e-8), though x agrees to 3e-11. (On 2 ranks the Triton
    solver takes 47, with x within 1e-10 of the reference's.) The early history shows
    that the arithmetic is the same; the iteration count and x that the
    method converges as it should.

    A residual replacement after iteration p (0-based) makes r = b - A x
    carry the SpMV's rounding instead of the recurrence's, and from history
    entry p + 3 on the two part as they do later without it: on
    poisson3d:20 with p = 5, the reference against itself with a dense
    instead of a sparse SpMV goes from 6e-16 at entry 7 to 3e-14 at 8 and
    2e-9 at 16 (and the Triton solver, whose SpMV rounds differently again,
    from 8e-16 to 8e-13 and 9e-10). Use `exact_through` for those runs."""
    n = min(exact, history.size, history0.size)
    np.testing.assert_allclose(np.sqrt(history[:n]), np.sqrt(history0[:n]),
                               rtol=rtol)
    case.assertLessEqual(abs(k - k0), 2 + 0.25 * k0)
    case.assertLess(np.linalg.norm(x - x0) / np.linalg.norm(x0), xtol)


def exact_through(period, maxit):
    """How many history entries agree to rounding with replacements every
    `period` iterations (see assert_agrees): those up to the first
    iteration after the first replacement."""
    if bicgstab_pipelined.replaces(period, period, maxit):
        return period + 3
    return 1 << 30


def same_bits(case, first, second):
    (x0, k0, h0), (x, k, h) = first, second
    case.assertEqual(k, k0)
    case.assertTrue(torch.equal(h, h0))
    case.assertTrue(torch.equal(x, x0))


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class OneRankTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        os.environ.update(MASTER_ADDR="127.0.0.1",
                          MASTER_PORT=str(free_port()))
        dist.init_process_group("nccl", rank=0, world_size=1,
                                device_id=torch.device("cuda", 0))

    @classmethod
    def tearDownClass(cls):
        bicgstab_pipelined.close_exchanges()
        dist.destroy_process_group()

    def tearDown(self):
        bicgstab_pipelined.close_exchanges()

    def setup(self, spec):
        matrix = matrices.load(spec, device="cpu")
        part = partition.split(
            matrix, np.zeros(matrix.rows, np.int32))[0].to("cuda")
        b = matrix.to_torch().cuda() @ torch.ones(
            matrix.rows, dtype=torch.float64, device="cuda")
        spmv = cg_dist.Spmv(part, CONFIG, None)
        bicgstab_pipelined_graph.warmup(spmv, b, 0.0, 3)  # compile
        return spmv, b

    def test_matches_reference(self):
        # Runs to tol = 1e-10, and fixed runs short enough to stay in the
        # range where the history agrees to rounding throughout; with
        # aCG's replacement period (100, which only poisson2d:64 and the
        # convection-diffusion matrix reach), every 5 iterations, every 7
        # up to iteration 30, and none (aCG's plain solver).
        cases = []
        for period, maxit in ((100, 1001), (5, 1001), (7, 30), (0, 1001)):
            cases += [("poisson3d:20", 1e-10, 300, period, maxit),
                      ("poisson2d:64", 1e-10, 500, period, maxit),
                      ("poisson2d:64", 0.0, 24, period, maxit),
                      (convection_diffusion(48), 1e-10, 300, period, maxit),
                      (convection_diffusion(48), 0.0, 16, period, maxit)]
        for spec, tol, maxiter, period, maxit in cases:
            for solve in (bicgstab_pipelined.solve,
                          bicgstab_pipelined_graph.solve):
                with self.subTest(spec=spec, tol=tol, period=period,
                                  maxit=maxit, solve=solve.__module__):
                    spmv, b = self.setup(spec)
                    x, k, history = solve(spmv, b, tol, maxiter,
                                          rr_period=period, rr_maxit=maxit)
                    x0, k0, history0 = reference(spec, tol, maxiter, period,
                                                 maxit)
                    if tol == 0.0:
                        self.assertEqual(k, maxiter)
                        exact = maxiter + 1
                    else:
                        exact = 16
                        self.assertLess(math.sqrt(history[-1]),
                                        tol * math.sqrt(history[0]))
                    exact = min(exact, exact_through(period, maxit))
                    self.assertEqual(history.numel(), k + 1)
                    assert_agrees(self, k, history.numpy(), x.cpu().numpy(),
                                  k0, history0, x0, exact=exact)

    def test_graph_same_bits_as_eager(self):
        # Eager, graph and eager again on one Exchange (the counters carry
        # on), with an odd and an even number of iterations, and with a
        # replacement every 10 iterations (with 41 iterations, also one
        # after the last, iteration 40, as aCG does).
        for spec, tol, maxiter, period in (
                (convection_diffusion(32), 1e-10, 300, 10),
                (convection_diffusion(32), 1e-10, 300, 0),
                ("poisson2d:32", 0.0, 41, 10),
                ("poisson2d:32", 0.0, 40, 10)):
            with self.subTest(spec=spec, maxiter=maxiter, period=period):
                spmv, b = self.setup(spec)
                rr = dict(rr_period=period, rr_maxit=1001)
                eager = bicgstab_pipelined.solve(spmv, b, tol, maxiter, **rr)
                for _ in range(2):
                    same_bits(self, eager, bicgstab_pipelined_graph.solve(
                        spmv, b, tol, maxiter, **rr))
                    same_bits(self, eager, bicgstab_pipelined.solve(
                        spmv, b, tol, maxiter, **rr))

    def test_zero_rhs_and_lucky_breakdown(self):
        spmv, b = self.setup("poisson2d:2")
        for solve in (bicgstab_pipelined.solve,
                      bicgstab_pipelined_graph.solve):
            with self.subTest(solve=solve.__module__):
                x, k, history = solve(spmv, torch.zeros_like(b), 1e-10, 20)
                self.assertEqual(k, 0)
                self.assertEqual(history.tolist(), [0.0])
                self.assertTrue(torch.all(x == 0.0))
                # b = A 1 is an eigenvector of this A, so the first
                # iteration finds the solution, q = y = 0 and
                # omega = 0 / 0. As in aCG (and the reference), x takes
                # the NaN and the breakdown test stops the solve.
                x, k, history = solve(spmv, b, 1e-10, 20)
                x0, k0, history0 = reference("poisson2d:2", 1e-10, 20)
                self.assertEqual((k, k0), (1, 1))
                self.assertTrue(math.isnan(history[1]))
                self.assertTrue(math.isnan(history0[1]))


@unittest.skipUnless(torch.cuda.device_count() >= 2, "needs 2 GPUs")
class SeveralRanksTest(unittest.TestCase):
    # (script, solver name): the eager solver, then its graph version.
    scripts = (("bicgstab_pipelined.py", "triton-acg-pipelined-bicgstab-rr"),
               ("bicgstab_pipelined_graph.py",
                "triton-acg-pipelined-bicgstab-rr-graph"))

    def run_dist(self, script, ranks, spec, part_of, tol, maxiter, out):
        parts = out / "parts.mtx"
        write_partition(parts, part_of)
        command = [sys.executable, "-m", "torch.distributed.run",
                   "--standalone", f"--nproc-per-node={ranks}",
                   str(HERE / script), spec, "--partition",
                   str(parts), "--tol", repr(tol), "--maxiter", str(maxiter),
                   "--warmup", "5", "--spmv-inner", str(CONFIG),
                   "--spmv-outer", str(CONFIG), "--out", str(out)]
        env = dict(os.environ, ACG_BICGSTAB_RR_PERIOD=str(RANKS_RR_PERIOD))
        done = subprocess.run(command, cwd=HERE, capture_output=True,
                              text=True, timeout=600, env=env)
        self.assertIn(done.returncode, (0, 2), done.stderr[-3000:])
        with open(out / "result.json") as f:
            result = json.load(f)
        return (result, np.load(out / "x.npy"),
                np.load(out / "history.npy"))

    def check(self, ranks, spec, part_of, tol=1e-10, maxiter=500):
        x0, k0, history0 = reference(spec, tol, maxiter, RANKS_RR_PERIOD)
        outs = []
        for script, solver in self.scripts:
            with tempfile.TemporaryDirectory() as out:
                result, x, history = self.run_dist(
                    script, ranks, spec, part_of, tol, maxiter,
                    pathlib.Path(out))
            self.assertTrue(result["converged"])
            self.assertEqual(result["solver"], solver)
            assert_agrees(self, result["iterations"], history, x, k0,
                          history0, x0, **dict(
                              MULTI_RANK, exact=min(MULTI_RANK["exact"],
                                                    exact_through(
                                                        RANKS_RR_PERIOD,
                                                        1001))))
            self.assertLess(result["true_relative_residual"], 10 * tol)
            outs.append((result, x, history))
        # The graph version gives the eager one's bits.
        (r0, x0, h0), (r1, x1, h1) = outs
        self.assertEqual(r0["iterations"], r1["iterations"])
        np.testing.assert_array_equal(h0, h1)
        np.testing.assert_array_equal(x0, x1)

    def test_slabs(self):
        for ranks in (2, 4):
            if torch.cuda.device_count() < ranks:
                continue
            with self.subTest(ranks=ranks):
                rows = 24 ** 3
                self.check(ranks, "poisson3d:24",
                           (np.arange(rows) * ranks // rows).astype(np.int32))

    def test_scattered_rows_nonsymmetric(self):
        # Every rank neighbours every other and most rows are border rows.
        ranks = min(4, torch.cuda.device_count())
        rows = 40 ** 2
        part_of = np.random.default_rng(1).integers(0, ranks, rows)
        self.check(ranks, convection_diffusion(40), part_of.astype(np.int32))

    def test_non_power_of_two(self):
        # Exercises allreduce_all_kernel (3 ranks, not a power of two).
        if torch.cuda.device_count() < 3:
            self.skipTest("needs 3 GPUs")
        rows = 24 ** 3
        self.check(3, "poisson3d:24",
                   (np.arange(rows) * 3 // rows).astype(np.int32))


if __name__ == "__main__":
    unittest.main()
