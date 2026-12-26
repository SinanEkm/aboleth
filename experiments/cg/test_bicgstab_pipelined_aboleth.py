"""bicgstab_pipelined_aboleth.py and its graph version, the pipelined
BiCGStab with Aboleth (Tier 2) communication: the multi-rank tests of
test_bicgstab_pipelined.py (against a PyTorch transcription of aCG's
pipelined BiCGStab, and graph against eager), and bit-for-bit agreement
with bicgstab_pipelined.py, which runs the same kernels in the same order
with NCCL's device API.

    cd experiments/cg && ../../.venv/bin/python -m unittest -v \\
        test_bicgstab_pipelined_aboleth

Needs gin/build.sh to have been run (for the NCCL GIN comparison).
"""

import pathlib
import tempfile
import unittest

import numpy as np
import torch

import test_bicgstab_pipelined
from test_bicgstab_pipelined import convection_diffusion


class SeveralRanksTest(test_bicgstab_pipelined.SeveralRanksTest):
    scripts = (("bicgstab_pipelined_aboleth.py",
                "triton-acg-pipelined-bicgstab-aboleth-rr"),
               ("bicgstab_pipelined_aboleth_graph.py",
                "triton-acg-pipelined-bicgstab-aboleth-rr-graph"))

    def same_bits(self, ranks, spec, part_of, tol=1e-10, maxiter=500):
        outs = []
        for script in ("bicgstab_pipelined.py",
                       "bicgstab_pipelined_aboleth.py"):
            with tempfile.TemporaryDirectory() as out:
                outs.append(self.run_dist(script, ranks, spec, part_of, tol,
                                          maxiter, pathlib.Path(out)))
        (r0, x0, h0), (r1, x1, h1) = outs
        self.assertEqual(r0["iterations"], r1["iterations"])
        np.testing.assert_array_equal(h0, h1)
        np.testing.assert_array_equal(x0, x1)

    def test_same_bits_as_nccl(self):
        # Scattered rows: every rank neighbours every other.
        ranks = min(4, torch.cuda.device_count())
        rows = 40 ** 2
        part_of = np.random.default_rng(1).integers(0, ranks, rows)
        self.same_bits(ranks, convection_diffusion(40),
                       part_of.astype(np.int32))

    def test_same_bits_as_nccl_three_ranks(self):
        # The all-to-all reduction (not a power of two).
        if torch.cuda.device_count() < 3:
            self.skipTest("needs 3 GPUs")
        rows = 24 ** 3
        self.same_bits(3, "poisson3d:24",
                       (np.arange(rows) * 3 // rows).astype(np.int32))


if __name__ == "__main__":
    unittest.main()
