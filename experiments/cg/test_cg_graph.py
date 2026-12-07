"""cg_graph.py against cg_dist.py: the CUDA-graph solver must be bit for bit
the eager one.

    cd experiments/cg && ../../.venv/bin/python -m unittest -v test_cg_graph

One rank in process; several ranks as torchrun subprocesses running both
programs on the same partition and SpMV configuration.
"""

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
import cg_graph
import matrices
import partition
from test_cg_dist import CONFIG, HERE, free_port, write_partition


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

    def test_matches_eager_bitwise(self):
        for spec, tol in (("poisson3d:20", 1e-10), ("poisson2d:64", 0.0)):
            with self.subTest(spec=spec):
                matrix = matrices.load(spec, device="cpu")
                part = partition.split(
                    matrix, np.zeros(matrix.rows, np.int32))[0].to("cuda")
                b = matrix.to_torch().cuda() @ torch.ones(
                    matrix.rows, dtype=torch.float64, device="cuda")
                spmv = cg_dist.Spmv(part, CONFIG, None)
                x0, k0, history0 = cg_dist.solve(spmv, b, tol, 300)
                x, k, history = cg_graph.solve(spmv, b, tol, 300)
                self.assertEqual(k, k0)
                self.assertTrue(torch.equal(history, history0))
                self.assertTrue(torch.equal(x, x0))

    def test_zero_rhs_and_exact_convergence(self):
        matrix = matrices.load("poisson2d:2", device="cpu")
        part = partition.split(
            matrix, np.zeros(matrix.rows, np.int32))[0].to("cuda")
        spmv = cg_dist.Spmv(part, CONFIG, None)
        b0 = torch.zeros(matrix.rows, dtype=torch.float64, device="cuda")
        x, k, history = cg_graph.solve(spmv, b0, 1e-10, 20)
        self.assertEqual(k, 0)
        self.assertEqual(history.dtype, torch.float64)
        self.assertTrue(torch.all(x == 0.0))
        b1 = matrix.to_torch().cuda() @ torch.ones(
            matrix.rows, dtype=torch.float64, device="cuda")
        x0, k0, h0 = cg_dist.solve(spmv, b1, 0.0, 20)
        x, k, h = cg_graph.solve(spmv, b1, 0.0, 20)
        self.assertEqual(k, k0)
        self.assertTrue(torch.isfinite(x).all())
        self.assertTrue(torch.equal(h, h0))
        self.assertTrue(torch.equal(x, x0))


@unittest.skipUnless(torch.cuda.device_count() >= 2, "needs 2 GPUs")
class SeveralRanksTest(unittest.TestCase):
    def run_program(self, program, ranks, spec, parts, tol, maxiter, out):
        command = [sys.executable, "-m", "torch.distributed.run",
                   "--standalone", f"--nproc-per-node={ranks}",
                   str(HERE / program), spec, "--partition", str(parts),
                   "--tol", repr(tol), "--maxiter", str(maxiter),
                   "--warmup", "5", "--spmv-inner", str(CONFIG),
                   "--spmv-outer", str(CONFIG), "--out", str(out)]
        done = subprocess.run(command, cwd=HERE, capture_output=True,
                              text=True, timeout=600)
        self.assertIn(done.returncode, (0, 2), done.stderr[-3000:])
        return np.load(out / "x.npy"), np.load(out / "history.npy")

    def check(self, ranks, spec, part_of, tol=1e-10, maxiter=500):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            write_partition(d / "parts.mtx", part_of)
            x0, history0 = self.run_program(
                "cg_dist.py", ranks, spec, d / "parts.mtx", tol, maxiter,
                d / "eager")
            x, history = self.run_program(
                "cg_graph.py", ranks, spec, d / "parts.mtx", tol, maxiter,
                d / "graph")
        self.assertTrue(np.array_equal(history, history0))
        self.assertTrue(np.array_equal(x, x0))

    def test_slabs(self):
        for ranks in (2, 4):
            if torch.cuda.device_count() < ranks:
                continue
            with self.subTest(ranks=ranks):
                rows = 24 ** 3
                self.check(ranks, "poisson3d:24",
                           (np.arange(rows) * ranks // rows).astype(np.int32))

    def test_scattered_rows(self):
        ranks = min(4, torch.cuda.device_count())
        rows = 40 ** 2
        part_of = np.random.default_rng(1).integers(0, ranks, rows)
        self.check(ranks, "poisson2d:40", part_of.astype(np.int32))


if __name__ == "__main__":
    unittest.main()
