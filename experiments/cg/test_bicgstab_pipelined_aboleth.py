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

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

import test_bicgstab_pipelined
from test_bicgstab_pipelined import (CONFIG, HERE, RANKS_RR_PERIOD,
                                     convection_diffusion, write_partition)


class SeveralRanksTest(test_bicgstab_pipelined.SeveralRanksTest):
    scripts = (("bicgstab_pipelined_aboleth.py",
                "triton-acg-pipelined-bicgstab-aboleth-rr"),
               ("bicgstab_pipelined_aboleth_graph.py",
                "triton-acg-pipelined-bicgstab-aboleth-rr-graph"))

    def run_dist_env(self, script, ranks, spec, part_of, tol, maxiter, out,
                     extra_env=None):
        parts = out / "parts.mtx"
        write_partition(parts, part_of)
        command = [sys.executable, "-m", "torch.distributed.run",
                   "--standalone", f"--nproc-per-node={ranks}",
                   str(HERE / script), spec, "--partition",
                   str(parts), "--tol", repr(tol), "--maxiter", str(maxiter),
                   "--warmup", "5", "--spmv-inner", str(CONFIG),
                   "--spmv-outer", str(CONFIG), "--out", str(out)]
        env = dict(os.environ, ACG_BICGSTAB_RR_PERIOD=str(RANKS_RR_PERIOD),
                   **(extra_env or {}))
        done = subprocess.run(command, cwd=HERE, capture_output=True,
                              text=True, timeout=600, env=env)
        self.assertIn(done.returncode, (0, 2), done.stderr[-3000:])
        with open(out / "result.json") as f:
            result = json.load(f)
        return (result, np.load(out / "x.npy"),
                np.load(out / "history.npy"))

    def same_bits(self, ranks, spec, part_of, tol=1e-10, maxiter=500,
                  extra_env=None):
        outs = []
        for script in ("bicgstab_pipelined.py",
                       "bicgstab_pipelined_aboleth.py"):
            with tempfile.TemporaryDirectory() as out:
                if script == "bicgstab_pipelined_aboleth.py" and extra_env:
                    outs.append(self.run_dist_env(
                        script, ranks, spec, part_of, tol, maxiter,
                        pathlib.Path(out), extra_env=extra_env))
                else:
                    outs.append(self.run_dist(script, ranks, spec, part_of,
                                              tol, maxiter, pathlib.Path(out)))
        (r0, x0, h0), (r1, x1, h1) = outs
        self.assertEqual(r0["iterations"], r1["iterations"])
        np.testing.assert_array_equal(h0, h1)
        np.testing.assert_array_equal(x0, x1)

    def test_one_rank(self):
        rows = 24 ** 2
        self.same_bits(1, "poisson2d:24", np.zeros(rows, dtype=np.int32))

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

    def test_same_bits_proxy(self):
        rows = 24 ** 2
        part_of = (np.arange(rows) * 2 // rows).astype(np.int32)
        self.same_bits(2, "poisson2d:24", part_of,
                       extra_env={"ABOLETH_CG_TRANSPORT": "proxy"})

    def test_same_bits_fake_hier_onekernel_reuse(self):
        if torch.cuda.device_count() < 4:
            self.skipTest("needs 4 GPUs")
        rows = 24 ** 2
        part_of = (np.arange(rows) * 4 // rows).astype(np.int32)
        with tempfile.TemporaryDirectory() as out0, \
             tempfile.TemporaryDirectory() as out1:
            r0, x0, h0 = self.run_dist_env(
                "bicgstab_pipelined_aboleth_graph.py", 4, "poisson2d:24",
                part_of, 1e-10, 500, pathlib.Path(out0),
                extra_env={"ABOLETH_CG_FAKE_LSA": "2",
                           "ABOLETH_CG_REDUCE": "split"})
            r1, x1, h1 = self.run_dist_env(
                "bicgstab_pipelined_aboleth_graph.py", 4, "poisson2d:24",
                part_of, 1e-10, 500, pathlib.Path(out1),
                extra_env={"ABOLETH_CG_FAKE_LSA": "2",
                           "ABOLETH_CG_REDUCE": "rdma",
                           "ABOLETH_CG_REUSE": "4",
                           "ABOLETH_RDMA_SUBMIT": "staged"})
        self.assertEqual(r0["iterations"], r1["iterations"])
        np.testing.assert_array_equal(h0, h1)
        np.testing.assert_array_equal(x0, x1)


if __name__ == "__main__":
    unittest.main()
