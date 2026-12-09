"""cg_pipelined_graph.py, the pipelined CG replayed as CUDA graphs: the
tests of test_cg_pipelined.py (against a PyTorch transcription of aCG's
pipelined CG), and bit-for-bit agreement with cg_pipelined.py, which runs
the same kernels in the same order kernel by kernel.

    cd experiments/cg && ../../.venv/bin/python -m unittest -v \\
        test_cg_pipelined_graph

Needs gin/build.sh to have been run.
"""

import pathlib
import tempfile
import unittest

import numpy as np
import torch

import cg_pipelined
import cg_pipelined_graph
import test_cg_pipelined


class OneRankTest(test_cg_pipelined.OneRankTest):
    module = cg_pipelined_graph

    def setup(self, spec):
        spmv, b = super().setup(spec)
        cg_pipelined_graph.warmup(spmv, b, 0.0, 3)  # compile before capture
        return spmv, b

    def test_same_bits_as_eager(self):
        # Graph, eager cg_pipelined and graph again on one Exchange: the
        # handover of channels, ghost slots and epochs between them, and an
        # odd and an even number of passes.
        for spec, tol, maxiter in (("poisson3d:16", 1e-10, 300),
                                   ("poisson2d:32", 0.0, 41),
                                   ("poisson2d:32", 0.0, 40)):
            with self.subTest(spec=spec, maxiter=maxiter):
                spmv, b = self.setup(spec)
                x0, k0, h0 = cg_pipelined.solve(spmv, b, tol, maxiter)
                for _ in range(2):
                    x, k, h = cg_pipelined_graph.solve(spmv, b, tol, maxiter)
                    self.assertEqual(k, k0)
                    self.assertTrue(torch.equal(h, h0))
                    self.assertTrue(torch.equal(x, x0))
                    x0, k0, h0 = cg_pipelined.solve(spmv, b, tol, maxiter)
                    self.assertTrue(torch.equal(x, x0))

    def test_eager_mode(self):
        spmv, b = self.setup("poisson3d:16")
        x0, k0, h0 = cg_pipelined.solve(spmv, b, 1e-10, 300)
        x, k, h = cg_pipelined_graph.solve(spmv, b, 1e-10, 300, graph=False)
        self.assertEqual(k, k0)
        self.assertTrue(torch.equal(h, h0))
        self.assertTrue(torch.equal(x, x0))


class SeveralRanksTest(test_cg_pipelined.SeveralRanksTest):
    script = "cg_pipelined_graph.py"
    solver = "triton-acg-pipelined-graph"

    def test_same_bits_as_eager(self):
        # Scattered rows: every rank neighbours every other.
        ranks = min(4, torch.cuda.device_count())
        rows = 40 ** 2
        part_of = np.random.default_rng(2).integers(0, ranks, rows)
        part_of = part_of.astype(np.int32)
        outs = []
        for script in ("cg_pipelined.py", "cg_pipelined_graph.py"):
            self.script = script
            with tempfile.TemporaryDirectory() as out:
                outs.append(self.run_dist(ranks, "poisson2d:40", part_of,
                                          1e-10, 500, pathlib.Path(out)))
        (r0, x0, h0), (r1, x1, h1) = outs
        self.assertEqual(r0["iterations"], r1["iterations"])
        np.testing.assert_array_equal(h0, h1)
        np.testing.assert_array_equal(x0, x1)


if __name__ == "__main__":
    unittest.main()
