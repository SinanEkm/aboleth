"""Sparse matrices for the CG experiments: CSR on the GPU, from a generator or a file.

`CsrMatrix` keeps 64-bit row pointers (nonzero counts past 2^31 stay
addressable) and 32-bit column indices. A distributed matrix will use the same
layout per rank, with owned columns numbered first and ghost columns after
them, so the SpMV kernel does not change when the halo arrives.
"""

from __future__ import annotations

import pathlib
import warnings
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class CsrMatrix:
    rows: int
    columns: int
    row_ptr: torch.Tensor  # int64, rows + 1
    col: torch.Tensor  # int32, nnz
    val: torch.Tensor  # float64, nnz
    name: str

    @property
    def nnz(self) -> int:
        return self.col.numel()

    def max_row_length(self) -> int:
        if self.rows == 0:
            return 0
        return int((self.row_ptr[1:] - self.row_ptr[:-1]).max().item())

    def to_torch(self) -> torch.Tensor:
        """The same matrix as a torch CSR tensor, for the cuSPARSE reference."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Sparse CSR tensor support")
            return torch.sparse_csr_tensor(
                self.row_ptr, self.col.to(torch.int64), self.val,
                size=(self.rows, self.columns), check_invariants=False,
            )


def from_coo(rows: int, columns: int, r: np.ndarray, c: np.ndarray,
             v: np.ndarray, name: str, device="cuda") -> CsrMatrix:
    """Build CSR from COO triplets. Duplicate entries are summed."""
    order = np.lexsort((c, r))
    r, c, v = r[order], c[order], v[order]
    if r.size:
        first = np.ones(r.size, dtype=bool)
        first[1:] = (r[1:] != r[:-1]) | (c[1:] != c[:-1])
        if not first.all():
            starts = np.flatnonzero(first)
            v = np.add.reduceat(v, starts)
            r, c = r[starts], c[starts]
    if columns > np.iinfo(np.int32).max:
        raise ValueError(f"{columns} columns do not fit 32-bit column indices")
    row_ptr = np.zeros(rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(r, minlength=rows), out=row_ptr[1:])
    return CsrMatrix(
        rows=rows,
        columns=columns,
        row_ptr=torch.from_numpy(row_ptr).to(device),
        col=torch.from_numpy(c.astype(np.int32)).to(device),
        val=torch.from_numpy(v.astype(np.float64)).to(device),
        name=name,
    )


def poisson(shape: tuple[int, ...], device="cuda") -> CsrMatrix:
    """The finite-difference Laplacian on a 2D or 3D grid, Dirichlet boundary.

    5-point in 2D, 7-point in 3D; symmetric positive definite.
    """
    if len(shape) not in (2, 3) or min(shape) < 1:
        raise ValueError(f"grid must be 2D or 3D with positive extents: {shape}")
    n = int(np.prod(shape))
    index = np.arange(n, dtype=np.int64).reshape(shape)
    rs = [index.ravel()]
    cs = [index.ravel()]
    vs = [np.full(n, 2.0 * len(shape))]
    for axis in range(len(shape)):
        lo = [slice(None)] * len(shape)
        hi = [slice(None)] * len(shape)
        lo[axis] = slice(0, -1)
        hi[axis] = slice(1, None)
        a, b = index[tuple(lo)].ravel(), index[tuple(hi)].ravel()
        rs += [a, b]
        cs += [b, a]
        vs += [np.full(a.size, -1.0)] * 2
    name = "poisson" + "x".join(map(str, shape))
    return from_coo(n, n, np.concatenate(rs), np.concatenate(cs),
                    np.concatenate(vs), name, device)


def read_matrix_market(path: str | pathlib.Path, device="cuda") -> CsrMatrix:
    """Read a real, integer or pattern coordinate MatrixMarket file.

    Symmetric storage is expanded to both triangles.
    """
    path = pathlib.Path(path)
    with path.open() as f:
        header = f.readline().split()
        if (len(header) != 5 or header[0] != "%%MatrixMarket"
                or header[1].lower() != "matrix"
                or header[2].lower() != "coordinate"):
            raise ValueError(f"{path}: not a coordinate MatrixMarket matrix")
        field, symmetry = header[3].lower(), header[4].lower()
        if field not in ("real", "integer", "pattern"):
            raise ValueError(f"{path}: unsupported field {field!r}")
        if symmetry not in ("general", "symmetric"):
            raise ValueError(f"{path}: unsupported symmetry {symmetry!r}")
        line = f.readline()
        while line.startswith("%"):
            line = f.readline()
        rows, columns, entries = map(int, line.split())
        width = 2 if field == "pattern" else 3
        data = np.loadtxt(f, ndmin=2, usecols=range(width),
                          max_rows=entries)
    if data.shape[0] != entries:
        raise ValueError(f"{path}: expected {entries} entries, read {data.shape[0]}")
    r = data[:, 0].astype(np.int64) - 1
    c = data[:, 1].astype(np.int64) - 1
    v = np.ones(entries) if field == "pattern" else data[:, 2]
    if symmetry == "symmetric":
        off = r != c
        r, c, v = (np.concatenate([r, c[off]]), np.concatenate([c, r[off]]),
                   np.concatenate([v, v[off]]))
    return from_coo(rows, columns, r, c, v, path.stem, device)


def read_mtxbin32(path: str | pathlib.Path, device="cuda") -> CsrMatrix:
    """Read aCG's binary MatrixMarket format (`mtx2bin`, aCG --binary): the
    text header and size lines, then every row index (int32, from 1), every
    column index (int32) and every value (float64).

    Built straight into CSR, without a general sort, when the entries are
    sorted by row and then column (as mtx2bin writes them; checked) and,
    for symmetric storage, hold one triangle: each row's entries from the
    other triangle come first (their columns are on the other side of the
    diagonal) in the order a stable sort by row leaves them. The result
    equals read_matrix_market's for the same matrix.
    """
    path = pathlib.Path(path)
    with path.open("rb") as f:
        header = f.readline().decode().split()
        line = f.readline().decode()
        while line.startswith("%"):
            line = f.readline().decode()
        offset = f.tell()
    if (len(header) != 5 or header[0] != "%%MatrixMarket"
            or header[1].lower() != "matrix"
            or header[2].lower() != "coordinate"
            or header[3].lower() != "real"
            or header[4].lower() not in ("general", "symmetric")):
        raise ValueError(f"{path}: not a real coordinate MatrixMarket matrix")
    rows, columns, entries = map(int, line.split())
    if path.stat().st_size != offset + 16 * entries:
        raise ValueError(f"{path}: size does not match {entries} entries")
    r = np.fromfile(path, np.int32, entries, offset=offset)
    c = np.fromfile(path, np.int32, entries, offset=offset + 4 * entries)
    v = np.fromfile(path, np.float64, entries, offset=offset + 8 * entries)
    r -= 1
    c -= 1
    if columns > np.iinfo(np.int32).max:
        raise ValueError(f"{columns} columns do not fit 32-bit column indices")
    key_sorted = bool(np.all((r[1:] > r[:-1])
                             | ((r[1:] == r[:-1]) & (c[1:] > c[:-1]))))
    symmetric = header[4].lower() == "symmetric"
    if not key_sorted or (symmetric and not (np.all(r <= c)
                                             or np.all(r >= c))):
        # Not as mtx2bin writes it: the general path.
        r64, c64 = r.astype(np.int64), c.astype(np.int64)
        del r, c
        if symmetric:
            off = r64 != c64
            r64, c64, v = (np.concatenate([r64, c64[off]]),
                           np.concatenate([c64, r64[off]]),
                           np.concatenate([v, v[off]]))
        return from_coo(rows, columns, r64, c64, v, path.stem, device)
    stored = np.bincount(r, minlength=rows).astype(np.int64)
    if not symmetric:
        row_ptr = np.zeros(rows + 1, dtype=np.int64)
        np.cumsum(stored, out=row_ptr[1:])
        return CsrMatrix(rows, columns, torch.from_numpy(row_ptr).to(device),
                         torch.from_numpy(c).to(device),
                         torch.from_numpy(v).to(device), path.stem)
    upper = bool(np.all(r <= c))
    off = np.flatnonzero(r != c)
    # The other triangle: entry (c, r) for each off-diagonal (r, c), in
    # stored order within each of its rows (a stable sort by its row).
    order = off[np.argsort(c[off], kind="stable")]
    del off
    t_row = c[order]
    t_col = r[order]
    t_val = v[order]
    del order
    mirrored = np.bincount(t_row, minlength=rows).astype(np.int64)
    row_ptr = np.zeros(rows + 1, dtype=np.int64)
    np.cumsum(stored + mirrored, out=row_ptr[1:])
    # Upper storage: a row's mirrored entries (columns below the diagonal)
    # precede its stored ones; lower storage: they follow.
    starts_stored = row_ptr[:-1] + (mirrored if upper else 0)
    starts_mirror = row_ptr[:-1] + (0 if upper else stored)
    col = np.empty(row_ptr[-1], dtype=np.int32)
    val = np.empty(row_ptr[-1], dtype=np.float64)

    def place(row, src_col, src_val, starts, counts):
        # Entry k of a run of `row`s goes to starts[row] + its rank in the
        # run; entries are grouped by row in both sources.
        run_start = np.cumsum(counts) - counts
        at = (np.arange(row.size, dtype=np.int64)
              - np.repeat(run_start, counts) + np.repeat(starts, counts))
        col[at] = src_col
        val[at] = src_val

    place(r, c, v, starts_stored, stored)
    del r, c, v
    place(t_row, t_col, t_val, starts_mirror, mirrored)
    del t_row, t_col, t_val
    return CsrMatrix(rows, columns, torch.from_numpy(row_ptr).to(device),
                     torch.from_numpy(col).to(device),
                     torch.from_numpy(val).to(device), path.stem)


def load(spec: str, device="cuda") -> CsrMatrix:
    """`poisson2d:N`, `poisson3d:N`, `poisson:NXxNY[xNZ]`, a .mtx path or
    a .mtxbin32 path (aCG's binary format)."""
    kind, _, size = spec.partition(":")
    if kind == "poisson2d":
        return poisson((int(size),) * 2, device)
    if kind == "poisson3d":
        return poisson((int(size),) * 3, device)
    if kind == "poisson":
        return poisson(tuple(int(s) for s in size.split("x")), device)
    if spec.endswith(".mtxbin32"):
        return read_mtxbin32(spec, device)
    return read_matrix_market(spec, device)
