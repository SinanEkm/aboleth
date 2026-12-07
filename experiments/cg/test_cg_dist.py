"""cg_dist.py against the single-GPU triton-acg solver, on small grids.

    cd experiments/cg && ../../.venv/bin/python -m unittest -v test_cg_dist

One rank must reproduce cg.solve_triton_acg bit for bit. Several ranks
(torchrun subprocesses, one GPU each) are checked against it to rounding.
"""

import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist

import cg
import cg_dist
import kernels
import matrices
import partition

HERE = pathlib.Path(__file__).resolve().parent
CONFIG = kernels.SpmvConfig(128, 8, 4)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_partition(path, part_of):
    with open(path, "w") as f:
        f.write("%%MatrixMarket vector array integer general\n")
        f.write(f"{part_of.size}\n")
        np.savetxt(f, part_of + 1, fmt="%d")


def reference(spec, tol, maxiter):
    """cg.solve_triton_acg on the whole matrix, with b = A 1."""
    matrix = matrices.load(spec)
    b = matrix.to_torch() @ torch.ones(matrix.rows, dtype=torch.float64,
                                       device="cuda")
    x, k, history = cg.solve_triton_acg(matrix, CONFIG, b, tol, maxiter)
    return x.cpu().numpy(), k, history.cpu().numpy()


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
        dist.destroy_process_group()

    def test_matches_triton_acg_bitwise(self):
        for spec, tol in (("poisson3d:20", 1e-10), ("poisson2d:64", 0.0)):
            with self.subTest(spec=spec):
                matrix = matrices.load(spec, device="cpu")
                part = partition.split(
                    matrix, np.zeros(matrix.rows, np.int32))[0].to("cuda")
                b = matrix.to_torch().cuda() @ torch.ones(
                    matrix.rows, dtype=torch.float64, device="cuda")
                x, k, history = cg_dist.solve(
                    cg_dist.Spmv(part, CONFIG, None), b, tol, 300)
                x0, k0, history0 = reference(spec, tol, 300)
                self.assertEqual(k, k0)
                self.assertTrue(np.array_equal(history.numpy(), history0))
                self.assertTrue(np.array_equal(x.cpu().numpy(), x0))

    def test_zero_rhs_and_exact_convergence(self):
        matrix = matrices.load("poisson2d:2", device="cpu")
        part = partition.split(
            matrix, np.zeros(matrix.rows, np.int32))[0].to("cuda")
        spmv = cg_dist.Spmv(part, CONFIG, None)
        # Zero right-hand side: returns immediately with float64 history and no NaNs.
        b0 = torch.zeros(matrix.rows, dtype=torch.float64, device="cuda")
        x, k, history = cg_dist.solve(spmv, b0, 1e-10, 20)
        self.assertEqual(k, 0)
        self.assertEqual(history.dtype, torch.float64)
        self.assertTrue(torch.all(x == 0.0))
        # Exact convergence on a 4-row system under tol=0 with maxiter > n:
        # must stay finite (no 0/0 NaN after residual hits zero).
        b1 = matrix.to_torch().cuda() @ torch.ones(
            matrix.rows, dtype=torch.float64, device="cuda")
        x, k, history = cg_dist.solve(spmv, b1, 0.0, 20)
        self.assertEqual(k, 20)
        self.assertTrue(torch.isfinite(x).all())
        self.assertLess((x - 1.0).abs().max().item(), 1e-12)
        # Empty outer matrix max_row_length must not crash.
        self.assertEqual(part.outer.max_row_length(), 0)


@unittest.skipUnless(torch.cuda.device_count() >= 2, "needs 2 GPUs")
class SeveralRanksTest(unittest.TestCase):
    program = "cg_dist.py"  # subclasses check other solvers the same way

    def run_dist(self, ranks, spec, part_of, tol, maxiter, out):
        parts = out / "parts.mtx"
        write_partition(parts, part_of)
        command = [sys.executable, "-m", "torch.distributed.run",
                   "--standalone", f"--nproc-per-node={ranks}",
                   str(HERE / self.program), spec, "--partition", str(parts),
                   "--tol", repr(tol), "--maxiter", str(maxiter),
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
        self.assertLessEqual(abs(result["iterations"] - k0), 1)
        n = min(history.size, history0.size)
        np.testing.assert_allclose(history[:n], history0[:n], rtol=1e-6)
        self.assertLess(np.linalg.norm(x - x0) / np.linalg.norm(x0), 1e-9)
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


if __name__ == "__main__":
    unittest.main()
