"""cg_pipelined_aboleth.py, the pipelined CG with Aboleth (Tier 2)
communication: the multi-rank tests of test_cg_pipelined.py (against a
PyTorch transcription of aCG's pipelined CG), and bit-for-bit agreement
with cg_pipelined_graph.py, which runs the same kernels in the same order
with NCCL's device API.

    cd experiments/cg && ../../.venv/bin/python -m unittest -v \\
        test_cg_pipelined_aboleth

Needs gin/build.sh to have been run (for the NCCL GIN comparison).
"""

import os
import pathlib
import tempfile
import unittest

import numpy as np
import torch

import test_cg_pipelined


class SeveralRanksTest(test_cg_pipelined.SeveralRanksTest):
    script = "cg_pipelined_aboleth.py"
    solver = "triton-acg-pipelined-aboleth"

    def same_bits(self, ranks, spec, part_of, tol=1e-10, maxiter=500):
        outs = []
        for script in ("cg_pipelined_graph.py", "cg_pipelined_aboleth.py"):
            self.script = script
            with tempfile.TemporaryDirectory() as out:
                outs.append(self.run_dist(ranks, spec, part_of, tol, maxiter,
                                          pathlib.Path(out)))
        self.script = "cg_pipelined_aboleth.py"
        (r0, x0, h0), (r1, x1, h1) = outs
        self.assertEqual(r0["iterations"], r1["iterations"])
        np.testing.assert_array_equal(h0, h1)
        np.testing.assert_array_equal(x0, x1)

    def test_same_bits_as_nccl(self):
        # Scattered rows: every rank neighbours every other.
        ranks = min(4, torch.cuda.device_count())
        rows = 40 ** 2
        part_of = np.random.default_rng(2).integers(0, ranks, rows)
        self.same_bits(ranks, "poisson2d:40", part_of.astype(np.int32))

    def test_same_bits_as_nccl_three_ranks(self):
        if torch.cuda.device_count() < 3:
            self.skipTest("needs 3 GPUs")
        rows = 24 ** 3
        self.same_bits(3, "poisson3d:24",
                       (np.arange(rows) * 3 // rows).astype(np.int32))


if __name__ == "__main__":
    unittest.main()
