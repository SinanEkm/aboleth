"""cg_pipelined.py, the pipelined CG with GPU-initiated communication,
against a plain PyTorch transcription of aCG's pipelined CG on the whole
matrix (one GPU, cuSPARSE SpMV and torch dot products).

    cd experiments/cg && ../../.venv/bin/python -m unittest -v test_cg_pipelined

The two differ only in the order of additions (Triton SpMV and dot
products, and on several ranks the split and the reductions), so they agree
to rounding: iterations within one, gamma history to 1e-6, x to 1e-9 on
these well-conditioned grids. Needs gin/build.sh to have been run.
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

import cg_dist
import cg_pipelined
import matrices
import partition
from test_cg_dist import CONFIG, HERE, free_port, write_partition


def reference(spec, tol, maxiter):
    """aCG's acgsolvercuda_solve_pipelined, in PyTorch, from x0 = 0."""
    matrix = matrices.load(spec)
    a = matrix.to_torch()
    b = a @ torch.ones(matrix.rows, dtype=torch.float64, device="cuda")
    x = torch.zeros_like(b)
    r = b.clone()
    w = a @ r
    z, t, p, q = (torch.zeros_like(b) for _ in range(4))
    gamma_prev = alpha_prev = math.inf
    history = []
    k = 0
    while k < maxiter:
        gamma, delta = torch.dot(r, r).item(), torch.dot(w, r).item()
        q = a @ w
        history.append(gamma)
        if k == 0:
            threshold = tol * math.sqrt(gamma)
        if math.sqrt(gamma) < threshold:
            break
        beta = gamma / gamma_prev
        alpha = gamma / (delta - beta * gamma / alpha_prev)
        z = q + beta * z
        t = w + beta * t
        p = r + beta * p
        x = x + alpha * p
        r = r - alpha * t
        w = w - alpha * z
        gamma_prev, alpha_prev = gamma, alpha
        k += 1
    return x.cpu().numpy(), k, np.array(history)


def assert_agrees(case, k, history, x, k0, history0, x0):
    """Iterations within one; ||r_k|| to 1e-6 relative, or to 1e-13 of
    ||r_0|| once it is that small (pipelined CG's recurrence residual
    carries rounding of order eps ||r_0||, which near ||r|| ~ 1e-10 ||r_0||
    shows as relative differences of 1e-5); x to 1e-9."""
    case.assertLessEqual(abs(k - k0), 1)
    n = min(history.size, history0.size)
    norms, norms0 = np.sqrt(history[:n]), np.sqrt(history0[:n])
    np.testing.assert_allclose(norms, norms0, rtol=1e-6,
                               atol=1e-13 * norms0[0])
    case.assertLess(np.linalg.norm(x - x0) / np.linalg.norm(x0), 1e-9)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class OneRankTest(unittest.TestCase):
    module = cg_pipelined

    @classmethod
    def setUpClass(cls):
        os.environ.update(MASTER_ADDR="127.0.0.1",
                          MASTER_PORT=str(free_port()))
        dist.init_process_group("nccl", rank=0, world_size=1,
                                device_id=torch.device("cuda", 0))

    @classmethod
    def tearDownClass(cls):
        cg_pipelined.close_exchanges()
        dist.destroy_process_group()

    def tearDown(self):
        cg_pipelined.close_exchanges()

    def setup(self, spec):
        matrix = matrices.load(spec, device="cpu")
        part = partition.split(
            matrix, np.zeros(matrix.rows, np.int32))[0].to("cuda")
        b = matrix.to_torch().cuda() @ torch.ones(
            matrix.rows, dtype=torch.float64, device="cuda")
        return cg_dist.Spmv(part, CONFIG, None), b

    def test_matches_reference(self):
        # The fixed run stops before the residual reaches its rounding
        # floor, where runs that round differently part ways.
        for spec, tol, maxiter in (("poisson3d:20", 1e-10, 300),
                                   ("poisson2d:64", 0.0, 100)):
            with self.subTest(spec=spec):
                spmv, b = self.setup(spec)
                x, k, history = self.module.solve(spmv, b, tol, maxiter)
                x0, k0, history0 = reference(spec, tol, maxiter)
                if tol == 0.0:
                    self.assertEqual(k, maxiter)
                    self.assertEqual(history.numel(), maxiter)
                assert_agrees(self, k, history.numpy(), x.cpu().numpy(),
                              k0, history0, x0)

    def test_deterministic_and_repeatable(self):
        # A second solve on the same Exchange (counters and channels carry
        # on) gives the same bits.
        spmv, b = self.setup("poisson3d:16")
        x0, k0, h0 = self.module.solve(spmv, b, 1e-10, 300)
        x, k, h = self.module.solve(spmv, b, 1e-10, 300)
        self.assertEqual(k, k0)
        self.assertTrue(torch.equal(h, h0))
        self.assertTrue(torch.equal(x, x0))

    def test_zero_rhs_and_exact_convergence(self):
        spmv, b = self.setup("poisson2d:2")
        x, k, history = self.module.solve(spmv, torch.zeros_like(b), 1e-10,
                                           20)
        self.assertEqual(k, 0)
        self.assertEqual(history.dtype, torch.float64)
        self.assertTrue(torch.all(x == 0.0))
        x, k, history = self.module.solve(spmv, b, 0.0, 20)
        self.assertEqual(k, 20)
        self.assertTrue(torch.isfinite(x).all())
        self.assertLess((x - 1.0).abs().max().item(), 1e-12)


@unittest.skipUnless(torch.cuda.device_count() >= 2, "needs 2 GPUs")
class SeveralRanksTest(unittest.TestCase):
    script, solver = "cg_pipelined.py", "triton-acg-pipelined"

    def run_dist(self, ranks, spec, part_of, tol, maxiter, out):
        parts = out / "parts.mtx"
        write_partition(parts, part_of)
        command = [sys.executable, "-m", "torch.distributed.run",
                   "--standalone", f"--nproc-per-node={ranks}",
                   str(HERE / self.script), spec, "--partition",
                   str(parts), "--tol", repr(tol), "--maxiter", str(maxiter),
                   "--warmup", "5", "--spmv-inner", str(CONFIG),
                   "--spmv-outer", str(CONFIG), "--out", str(out)]
        done = subprocess.run(command, cwd=HERE, capture_output=True,
                              text=True, timeout=600)
        self.assertIn(done.returncode, (0, 2), done.stderr[-3000:])
        with open(out / "result.json") as f:
            result = json.load(f)
        return (result, np.load(out / "x.npy"),
                np.load(out / "history.npy"))

    def check(self, ranks, spec, part_of, tol=1e-10, maxiter=500):
        x0, k0, history0 = reference(spec, tol, maxiter)
        with tempfile.TemporaryDirectory() as out:
            result, x, history = self.run_dist(ranks, spec, part_of, tol,
                                               maxiter, pathlib.Path(out))
        self.assertTrue(result["converged"])
        self.assertEqual(result["solver"], self.solver)
        assert_agrees(self, result["iterations"], history, x, k0, history0,
                      x0)
        self.assertLess(result["true_relative_residual"], 2 * tol)

    def test_slabs(self):
        for ranks in (2, 4):
            if torch.cuda.device_count() < ranks:
                continue
            with self.subTest(ranks=ranks):
                rows = 24 ** 3
                self.check(ranks, "poisson3d:24",
                           (np.arange(rows) * ranks // rows).astype(np.int32))

    def test_scattered_rows(self):
        # Every rank neighbours every other and most rows are border rows.
        ranks = min(4, torch.cuda.device_count())
        rows = 40 ** 2
        part_of = np.random.default_rng(1).integers(0, ranks, rows)
        self.check(ranks, "poisson2d:40", part_of.astype(np.int32))

    def test_non_power_of_two(self):
        # Exercises allreduce2_all_kernel (3 ranks, not a power of two).
        if torch.cuda.device_count() < 3:
            self.skipTest("needs 3 GPUs")
        rows = 24 ** 3
        self.check(3, "poisson3d:24",
                   (np.arange(rows) * 3 // rows).astype(np.int32))


if __name__ == "__main__":
    unittest.main()
