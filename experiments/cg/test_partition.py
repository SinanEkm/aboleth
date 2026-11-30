"""partition.py on small grids, on the host.

    python -m unittest discover -s experiments/cg -p 'test_*.py'
"""

import tempfile
import unittest

import numpy as np

import matrices
import partition


def grid(spec):
    return matrices.load(spec, device="cpu")


def slabs(n, parts):
    return (np.arange(n) * parts // n).astype(np.int32)


class PartitionTest(unittest.TestCase):
    def test_slabs(self):
        for spec, parts in (("poisson2d:24", 2), ("poisson2d:24", 4),
                            ("poisson3d:10", 4), ("poisson3d:10", 1)):
            with self.subTest(spec=spec, parts=parts):
                matrix = grid(spec)
                pieces = partition.split(matrix, slabs(matrix.rows, parts))
                partition.check(matrix, pieces)

    def test_random_parts(self):
        # Scattered rows: most rows are border rows, every rank neighbours
        # every other, and some ranks have no interior.
        matrix = grid("poisson2d:16")
        for parts in (2, 3, 5):
            with self.subTest(parts=parts):
                part_of = np.random.default_rng(parts).integers(
                    0, parts, matrix.rows).astype(np.int32)
                pieces = partition.split(matrix, part_of)
                partition.check(matrix, pieces)
                self.assertTrue(all(p.halo.neighbours.size == parts - 1
                                    for p in pieces))

    def test_numbering_follows_acg(self):
        matrix = grid("poisson2d:8")
        pieces = partition.split(matrix, slabs(matrix.rows, 4))
        for p in pieces:
            interior = p.global_index[:p.interior]
            border = p.global_index[p.interior:p.owned]
            self.assertTrue(np.all(np.diff(interior) > 0))
            self.assertTrue(np.all(np.diff(border) > 0))
            self.assertTrue(np.all(np.diff(p.halo.neighbours) > 0))
            offsets = p.owned + p.halo.recv_offsets
            for i, q in enumerate(p.halo.neighbours):
                group = p.global_index[offsets[i]:offsets[i + 1]]
                self.assertTrue(np.all(np.diff(group) > 0))
                self.assertTrue(np.all(group // 16 == q))
        # A slab of the 8x8 grid borders each neighbour along one grid row.
        middle = pieces[1]
        self.assertEqual((middle.border, middle.ghosts), (16, 16))
        self.assertEqual(middle.halo.neighbours.tolist(), [0, 2])

    def test_save_load(self):
        matrix = grid("poisson2d:12")
        pieces = partition.split(matrix, slabs(matrix.rows, 3))
        with tempfile.TemporaryDirectory() as out:
            partition.save(pieces, partition.pathlib.Path(out),
                           {"matrix": matrix.name})
            for p in pieces:
                q = partition.load(out, p.rank, device="cpu")
                self.assertEqual((q.interior, q.border, q.ghosts),
                                 (p.interior, p.border, p.ghosts))
                self.assertTrue(np.array_equal(q.global_index,
                                               p.global_index))
                self.assertTrue(np.array_equal(q.halo.send_index,
                                               p.halo.send_index))
                for a, b in ((q.inner, p.inner), (q.outer, p.outer)):
                    self.assertEqual((a.rows, a.columns), (b.rows, b.columns))
                    for x, y in ((a.row_ptr, b.row_ptr), (a.col, b.col),
                                 (a.val, b.val)):
                        self.assertTrue(np.array_equal(x.numpy(), y.numpy()))


if __name__ == "__main__":
    unittest.main()
