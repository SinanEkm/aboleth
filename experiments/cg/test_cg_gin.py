"""cg_gin.py, the solver with GPU-initiated communication: on one rank bit
for bit cg_dist.py's; on several, the single-GPU triton-acg solver's to
rounding, as test_cg_dist checks cg_dist.py.

    cd experiments/cg && ../../.venv/bin/python -m unittest -v test_cg_gin

Needs gin/build.sh to have been run (bitcode and host library).
"""

import os
import unittest

import numpy as np
import torch
import torch.distributed as dist

import cg_dist
import cg_gin
import matrices
import partition
import test_cg_dist
from test_cg_dist import CONFIG, free_port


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
        cg_gin.close_exchanges()
        dist.destroy_process_group()

    def tearDown(self):
        cg_gin.close_exchanges()

    def test_matches_cg_dist_bitwise(self):
        for spec, tol in (("poisson3d:20", 1e-10), ("poisson2d:64", 0.0)):
            for graph in (False, True):
                with self.subTest(spec=spec, graph=graph):
                    matrix = matrices.load(spec, device="cpu")
                    part = partition.split(
                        matrix, np.zeros(matrix.rows, np.int32))[0].to("cuda")
                    b = matrix.to_torch().cuda() @ torch.ones(
                        matrix.rows, dtype=torch.float64, device="cuda")
                    spmv = cg_dist.Spmv(part, CONFIG, None)
                    x0, k0, history0 = cg_dist.solve(spmv, b, tol, 300)
                    x, k, history = cg_gin.solve(spmv, b, tol, 300, graph)
                    self.assertEqual(k, k0)
                    self.assertTrue(torch.equal(history, history0))
                    self.assertTrue(torch.equal(x, x0))

    def test_zero_rhs_and_exact_convergence(self):
        matrix = matrices.load("poisson2d:2", device="cpu")
        part = partition.split(
            matrix, np.zeros(matrix.rows, np.int32))[0].to("cuda")
        spmv = cg_dist.Spmv(part, CONFIG, None)
        b0 = torch.zeros(matrix.rows, dtype=torch.float64, device="cuda")
        x, k, history = cg_gin.solve(spmv, b0, 1e-10, 20, graph=True)
        self.assertEqual(k, 0)
        self.assertEqual(history.dtype, torch.float64)
        self.assertTrue(torch.all(x == 0.0))
        b1 = matrix.to_torch().cuda() @ torch.ones(
            matrix.rows, dtype=torch.float64, device="cuda")
        # Compile eagerly first (as warmup does), then verify graph replay.
        x0, k0, h0 = cg_gin.solve(spmv, b1, 0.0, 20, graph=False)
        x, k, h = cg_gin.solve(spmv, b1, 0.0, 20, graph=True)
        self.assertEqual(k, 20)
        self.assertTrue(torch.isfinite(x).all())
        self.assertLess((x - 1.0).abs().max().item(), 1e-12)
        self.assertTrue(torch.equal(h, h0))
        self.assertTrue(torch.equal(x, x0))


@unittest.skipUnless(torch.cuda.device_count() >= 2, "needs 2 GPUs")
class SeveralRanksTest(test_cg_dist.SeveralRanksTest):
    """test_cg_dist's checks (iterations within one, r.r history to 1e-6,
    x to 1e-9 against the single-GPU solver) with cg_gin.py."""
    program = "cg_gin.py"

    def test_non_power_of_two(self):
        # Exercises allreduce_all_kernel (3 ranks, not a power of two).
        if torch.cuda.device_count() < 3:
            self.skipTest("needs 3 GPUs")
        rows = 24 ** 3
        self.check(3, "poisson3d:24",
                   (np.arange(rows) * 3 // rows).astype(np.int32))


if __name__ == "__main__":
    unittest.main()
