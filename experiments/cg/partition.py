"""Split a matrix into per-rank pieces, numbered and stored as aCG stores them.

    python experiments/cg/partition.py path/to/matrix.mtx parts.mtx

`parts.mtx` is a row partition vector as aCG's mtxpartition writes it (one
part per row, numbered from 1); aCG reads the same file with --partition, so
both solvers distribute the matrix identically.

Each rank's rows and columns are numbered as aCG numbers them
(acggraph_partition): its interior rows (owned, with no neighbour owned by
another rank), then its border rows (owned, with one), each in increasing
global order, then its ghosts (other ranks' rows its border rows touch),
grouped by owning rank in increasing rank order and in increasing global
order within a group. A vector is stored the same way, owned entries first.

The local matrix is kept as aCG keeps it (acgsymcsrmatrix_dsymv_init): `inner`
is the owned rows by owned columns, and `outer` is the border rows by the
ghost columns, with columns numbered from the first border row so that it
multiplies v[interior:] (aCG's `O`, without its empty ghost rows). Then

    (A v)[:owned] = inner @ v[:owned],   plus outer @ v[interior:] on the border.

The halo follows acggraph_halo: rank p sends neighbour q, in increasing rank
order, the values of its border rows adjacent to q, in increasing global
order; that is the order of q's ghost group for p, so each received block lands
contiguously in v[owned:].

The pieces are checked (the halo plans pair up, and a distributed SpMV equals
the global one) and cached as one .npz per rank in --out (default: the
partition file's path without .mtx), which `load` reads.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch

import matrices


@dataclass(frozen=True)
class Halo:
    neighbours: np.ndarray  # int32, ranks in increasing order
    send_counts: np.ndarray  # int64, per neighbour
    send_index: np.ndarray  # int64, local rows to send, by neighbour
    recv_counts: np.ndarray  # int64, per neighbour; ghosts in that order

    @property
    def send_offsets(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.send_counts)])

    @property
    def recv_offsets(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.recv_counts)])


@dataclass(frozen=True)
class Part:
    rank: int
    parts: int
    rows: int  # of the global matrix
    interior: int
    border: int
    ghosts: int
    global_index: np.ndarray  # int64, local row -> global row
    inner: matrices.CsrMatrix  # owned x owned
    outer: matrices.CsrMatrix  # border x (border + ghosts), from v[interior:]
    halo: Halo

    @property
    def owned(self) -> int:
        return self.interior + self.border

    def to(self, device) -> Part:
        def move(m):
            return matrices.CsrMatrix(m.rows, m.columns, m.row_ptr.to(device),
                                      m.col.to(device), m.val.to(device),
                                      m.name)
        return Part(self.rank, self.parts, self.rows, self.interior,
                    self.border, self.ghosts, self.global_index,
                    move(self.inner), move(self.outer), self.halo)


def read_partition(path, rows=None) -> np.ndarray:
    """A row partition vector (MatrixMarket integer array, parts from 1),
    as part numbers from 0."""
    with open(path) as f:
        line = f.readline()
        if (not line.startswith("%%MatrixMarket") or "array" not in line
                or "integer" not in line):
            raise ValueError(f"{path}: not a MatrixMarket integer array")
        line = f.readline()
        while line.startswith("%"):
            line = f.readline()
        size = int(line.split()[0])
        # NumPy's C text parser (np.loadtxt takes minutes on 10^8 rows).
        part_of = np.fromfile(f, dtype=np.int64, count=size, sep=" ")
    if part_of.size != size:
        raise ValueError(f"{path}: expected {size} entries, read "
                         f"{part_of.size}")
    if rows is not None and size != rows:
        raise ValueError(f"{path}: {size} entries for {rows} rows")
    if part_of.min() < 1:
        raise ValueError(f"{path}: parts are numbered from 1")
    return (part_of - 1).astype(np.int32)


def csr(rows, columns, r, c, v, name) -> matrices.CsrMatrix:
    """CSR from triplets already sorted by row."""
    row_ptr = np.zeros(rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(r, minlength=rows), out=row_ptr[1:])
    return matrices.CsrMatrix(rows, columns, torch.from_numpy(row_ptr),
                              torch.from_numpy(c.astype(np.int32)),
                              torch.from_numpy(np.ascontiguousarray(v)), name)


def split(matrix: matrices.CsrMatrix, part_of: np.ndarray,
          parts: int | None = None) -> list[Part]:
    """Every rank's piece of `matrix` (on the host), for rows assigned to
    parts by `part_of`. Assumes a symmetric sparsity pattern (verified by
    `check`)."""
    n = matrix.rows
    if matrix.columns != n or part_of.size != n:
        raise ValueError("need a square matrix and a part for every row")
    parts = int(part_of.max()) + 1 if parts is None else parts
    row_ptr = matrix.row_ptr.cpu().numpy()
    col = matrix.col.cpu().numpy()
    val = matrix.val.cpu().numpy()
    row = np.repeat(np.arange(n, dtype=np.int32), np.diff(row_ptr))
    cross = part_of[row] != part_of[col]
    cross_row = row[cross]
    cross_col = col[cross]
    del row, cross
    is_border = np.zeros(n, dtype=bool)
    is_border[cross_row] = True
    cross_rp = part_of[cross_row]
    cross_cp = part_of[cross_col]
    cross_order = np.argsort(cross_rp, kind="stable")
    cross_row = cross_row[cross_order]
    cross_col = cross_col[cross_order]
    cross_cp = cross_cp[cross_order]
    cross_offsets = np.concatenate(
        [[0], np.cumsum(np.bincount(cross_rp, minlength=parts))])
    del cross_rp, cross_order

    pieces = []
    local = np.empty(n, dtype=np.int64)
    for p in range(parts):
        mine = part_of == p
        interior = np.flatnonzero(mine & ~is_border)
        border = np.flatnonzero(mine & is_border)
        clo, chi = cross_offsets[p], cross_offsets[p + 1]
        cp_row = cross_row[clo:chi]
        cp_col = cross_col[clo:chi]
        cp_col_part = cross_cp[clo:chi]
        ghosts = np.unique(cp_col)
        ghosts = ghosts[np.argsort(part_of[ghosts], kind="stable")]
        owned_global = np.concatenate([interior, border])
        global_index = np.concatenate([owned_global, ghosts]).astype(np.int64)
        local[:] = -1
        local[global_index] = np.arange(global_index.size)
        owned = owned_global.size

        lengths = row_ptr[owned_global + 1] - row_ptr[owned_global]
        total_p = int(lengths.sum())
        if total_p:
            starts = row_ptr[owned_global]
            r = np.repeat(np.arange(owned, dtype=np.int64), lengths)
            cum = np.cumsum(lengths)
            idx = (np.arange(total_p, dtype=np.int64)
                   - np.repeat(cum - lengths, lengths)
                   + np.repeat(starts, lengths))
            c = local[col[idx]]
            v = val[idx]
        else:
            r = np.zeros(0, dtype=np.int64)
            c = np.zeros(0, dtype=np.int64)
            v = np.zeros(0, dtype=val.dtype)
        inside = c < owned
        name = f"{matrix.name}.{p}of{parts}"
        inner = csr(owned, owned, r[inside], c[inside], v[inside],
                    name + ".inner")
        outer = csr(border.size, border.size + ghosts.size,
                    r[~inside] - interior.size, c[~inside] - interior.size,
                    v[~inside], name + ".outer")

        neighbours, recv_counts = np.unique(part_of[ghosts],
                                            return_counts=True)
        sends = []
        for q in neighbours:
            to_q = np.unique(cp_row[cp_col_part == q])
            sends.append(local[to_q])
        send_counts = np.array([s.size for s in sends], dtype=np.int64)
        send_index = (np.concatenate(sends) if sends
                      else np.zeros(0, dtype=np.int64))
        halo = Halo(neighbours.astype(np.int32), send_counts, send_index,
                    recv_counts.astype(np.int64))
        pieces.append(Part(p, parts, n, interior.size, border.size,
                           ghosts.size, global_index, inner, outer, halo))
    return pieces


def spmv_host(m: matrices.CsrMatrix, v: np.ndarray) -> np.ndarray:
    row_ptr = m.row_ptr.cpu().numpy()
    rows = np.repeat(np.arange(m.rows), np.diff(row_ptr))
    return np.bincount(rows, weights=m.val.cpu().numpy() * v[m.col.cpu().numpy()],
                       minlength=m.rows)


def exchange_host(pieces: list[Part], owned_values: list[np.ndarray]):
    """Each rank's vector, owned values then ghosts, with the ghosts filled
    as the halo exchange fills them: from each neighbour's send buffer."""
    vectors = []
    for piece in pieces:
        halo = piece.halo
        received = []
        for q in halo.neighbours:
            sender = pieces[q].halo
            i = int(np.flatnonzero(sender.neighbours == piece.rank)[0])
            lo, hi = sender.send_offsets[i:i + 2]
            received.append(owned_values[q][sender.send_index[lo:hi]])
        vectors.append(np.concatenate([owned_values[piece.rank], *received]))
    return vectors


def check(matrix: matrices.CsrMatrix, pieces: list[Part], seed=0) -> float:
    """Raise unless the pieces describe `matrix`; returns the largest relative
    difference between the distributed and global SpMV."""
    n = matrix.rows
    owners = np.concatenate([p.global_index[:p.owned] for p in pieces])
    if owners.size != n or np.unique(owners).size != n:
        raise AssertionError("owned rows do not cover every row once")
    if sum(p.inner.nnz + p.outer.nnz for p in pieces) != matrix.nnz:
        raise AssertionError("pieces do not hold every nonzero once")
    for p in pieces:
        halo = p.halo
        if halo.recv_counts.sum() != p.ghosts:
            raise AssertionError(f"rank {p.rank}: receives != ghosts")
        if halo.send_index.size and (halo.send_index.min() < p.interior
                                     or halo.send_index.max() >= p.owned):
            raise AssertionError(f"rank {p.rank}: sends a non-border row")
        for i, q in enumerate(halo.neighbours):
            peer = pieces[q].halo
            j = np.flatnonzero(peer.neighbours == p.rank)
            if j.size != 1:
                raise AssertionError(f"ranks {p.rank} and {q} disagree on "
                                     "being neighbours")
            lo, hi = halo.recv_offsets[i:i + 2]
            expected = p.global_index[p.owned + lo:p.owned + hi]
            plo, phi = peer.send_offsets[j[0]:j[0] + 2]
            sent = pieces[q].global_index[peer.send_index[plo:phi]]
            if not np.array_equal(expected, sent):
                raise AssertionError(f"rank {q} sends rank {p.rank} other "
                                     "rows than it expects")
    x = np.random.default_rng(seed).standard_normal(n)
    y = spmv_host(matrix, x)
    vectors = exchange_host(pieces, [x[p.global_index[:p.owned]]
                                     for p in pieces])
    worst = 0.0
    scale = max(np.abs(y).max(), np.finfo(float).tiny)
    for p, v in zip(pieces, vectors):
        local = spmv_host(p.inner, v[:p.owned])
        local[p.interior:] += spmv_host(p.outer, v[p.interior:])
        worst = max(worst, np.abs(local - y[p.global_index[:p.owned]]).max()
                    / scale)
    if worst > 1e-12:
        raise AssertionError(f"distributed SpMV differs by {worst:.3e}")
    return worst


def save(pieces: list[Part], out: pathlib.Path, source: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for p in pieces:
        h = p.halo
        np.savez(out / f"rank{p.rank}.npz",
                 sizes=np.array([p.rank, p.parts, p.rows, p.interior,
                                 p.border, p.ghosts]),
                 global_index=p.global_index,
                 inner_row_ptr=p.inner.row_ptr.numpy(),
                 inner_col=p.inner.col.numpy(), inner_val=p.inner.val.numpy(),
                 outer_row_ptr=p.outer.row_ptr.numpy(),
                 outer_col=p.outer.col.numpy(), outer_val=p.outer.val.numpy(),
                 neighbours=h.neighbours, send_counts=h.send_counts,
                 send_index=h.send_index, recv_counts=h.recv_counts)
    with open(out / "meta.json", "w") as f:
        json.dump({**source, "parts": len(pieces),
                   "ranks": [summary(p) for p in pieces]}, f, indent=2)


def load(out, rank: int, device="cuda") -> Part:
    """Rank `rank`'s piece from a `save`d directory, its matrices on
    `device`."""
    out = pathlib.Path(out)
    with open(out / "meta.json") as f:
        name = json.load(f)["matrix"]
    z = np.load(out / f"rank{rank}.npz")
    rank_, parts, rows, interior, border, ghosts = map(int, z["sizes"])
    if rank_ != rank:
        raise ValueError(f"{out}/rank{rank}.npz holds rank {rank_}")
    owned = interior + border

    def matrix(prefix, rows_, columns):
        return matrices.CsrMatrix(
            rows_, columns, torch.from_numpy(z[prefix + "_row_ptr"]),
            torch.from_numpy(z[prefix + "_col"]),
            torch.from_numpy(z[prefix + "_val"]),
            f"{name}.{rank}of{parts}.{prefix}")
    halo = Halo(z["neighbours"], z["send_counts"], z["send_index"],
                z["recv_counts"])
    return Part(rank, parts, rows, interior, border, ghosts,
                z["global_index"], matrix("inner", owned, owned),
                matrix("outer", border, border + ghosts), halo).to(device)


def summary(p: Part) -> dict:
    return {"rank": p.rank, "interior": p.interior, "border": p.border,
            "ghosts": p.ghosts, "inner_nnz": p.inner.nnz,
            "outer_nnz": p.outer.nnz,
            "neighbours": p.halo.neighbours.tolist(),
            "send": int(p.halo.send_counts.sum()),
            "recv": int(p.halo.recv_counts.sum())}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("matrix", help="a .mtx file, or a matrices.load spec")
    parser.add_argument("partition", type=pathlib.Path,
                        help="row partition vector, as mtxpartition writes")
    parser.add_argument("--out", type=pathlib.Path,
                        help="where the per-rank pieces go (default: the "
                             "partition file without .mtx)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    start = time.perf_counter()
    matrix = matrices.load(args.matrix, device="cpu")
    print(f"matrix={matrix.name} rows={matrix.rows} nnz={matrix.nnz} "
          f"(read in {time.perf_counter() - start:.1f}s)", flush=True)
    part_of = read_partition(args.partition, matrix.rows)
    start = time.perf_counter()
    pieces = split(matrix, part_of)
    print(f"split into {len(pieces)} parts in "
          f"{time.perf_counter() - start:.1f}s", flush=True)
    start = time.perf_counter()
    worst = check(matrix, pieces)
    print(f"checked in {time.perf_counter() - start:.1f}s: distributed SpMV "
          f"matches to {worst:.1e}", flush=True)
    out = args.out or args.partition.with_suffix("")
    save(pieces, out, {"matrix": matrix.name, "rows": matrix.rows,
                       "nnz": matrix.nnz,
                       "partition": str(args.partition.resolve())})
    print(f"{'rank':>4s} {'interior':>9s} {'border':>8s} {'ghosts':>8s} "
          f"{'inner nnz':>11s} {'outer nnz':>9s} {'send':>7s} {'recv':>7s} "
          "neighbours")
    for p in pieces:
        s = summary(p)
        print(f"{p.rank:4d} {p.interior:9d} {p.border:8d} {p.ghosts:8d} "
              f"{s['inner_nnz']:11d} {s['outer_nnz']:9d} {s['send']:7d} "
              f"{s['recv']:7d} {s['neighbours']}")
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
