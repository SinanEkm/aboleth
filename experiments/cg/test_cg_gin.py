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
        dist.destroy_process_group()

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


@unittest.skipUnless(torch.cuda.device_count() >= 2, "needs 2 GPUs")
class SeveralRanksTest(test_cg_dist.SeveralRanksTest):
    """test_cg_dist's checks (iterations within one, r.r history to 1e-6,
    x to 1e-9 against the single-GPU solver) with cg_gin.py."""
    program = "cg_gin.py"


if __name__ == "__main__":
    unittest.main()
