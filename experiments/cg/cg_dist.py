"""Multi-GPU CG in Triton, run as aCG runs `acg-cuda --solver acg --comm nccl`.

    torchrun --standalone --nproc-per-node 4 experiments/cg/cg_dist.py \\
        ~/matrices/Serena/parts/Serena-parts4 \\
        --b ~/matrices/Serena/Serena-fixed-10000/b.mtx --tol 1e-9 --out DIR

One process per GPU. The first argument is either a partition cache that
partition.py wrote (one piece per rank, numbered as aCG numbers it), or a
matrix (a .mtx file or a matrices.load spec) that every rank reads and splits
with --partition (a partition file, or `slabs`, contiguous blocks of rows).

Each rank holds its owned rows of x, r and t, and p with the ghosts after the
owned entries. An iteration is cg.solve_triton_acg's, with aCG's additions
for several ranks (acgsolvercuda_solvempi):

  commstream: wait for p, pack its border values, send them to each
              neighbour and receive the ghosts into p[owned:] (grouped NCCL
              send/receive)
  main:       t = inner p[:owned]           (overlaps the halo)
              wait for the halo; t[interior:] += outer p[interior:]
              pt = p.t over owned entries; allreduce
              rr_prev = rr; r -= (rr/pt) t; rr = r.r; allreduce
              copy rr to the host on a copy stream
              x += (rr_prev/pt) p; p = (rr/rr_prev) p + r; record "p ready"
  host:       stop when sqrt(rr) < tol ||r0||

The dot products and allreduces run on the device, so like aCG the host waits
once per iteration, for the copy of rr. On one rank there is no halo and no
outer block, and the arithmetic is cg.solve_triton_acg's exactly.

b comes from --b, the file aCG reads (cached next to it as .npy), and each rank
takes its owned rows; without --b, b = A 1 from one global cuSPARSE SpMV,
which needs the matrix, not a cache. Rank 0 prints the result and, with --out,
writes result.json, the r.r history (history.npy) and x in global row order
(x.npy). --acg-x compares x with aCG's.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pathlib
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl

import acg_kernels
import cg
import compare_acg
import matrices
import partition

PACK_BLOCK = 1024
NVTX = False  # --nvtx: name each step of an iteration for nsys


def nvtx(name):
    """An NVTX range named `name` when NVTX is on, else nothing."""
    if NVTX:
        return torch.cuda.nvtx.range(name)
    return contextlib.nullcontext()


@triton.jit
def pack_kernel(v, index, out, n, BLOCK: tl.constexpr):
    """out = v[index]."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < n
    j = tl.load(index + i, mask=live, other=0)
    tl.store(out + i, tl.load(v + j, mask=live), mask=live)


class Halo:
    """Fills v[owned:] with the neighbours' border values, as aCG's halo.

    `start` runs on a stream of its own once `ready` (an event on the main
    stream) has passed: it packs v[send_index] into a send buffer, then
    sends each neighbour its block and receives each neighbour's block
    straight into its ghost range, all in one NCCL group. `finish` makes the
    current stream wait for it.
    """

    def __init__(self, part: partition.Part, v: torch.Tensor):
        h = part.halo
        self.v = v
        self.index = torch.from_numpy(h.send_index).to(v.device)
        self.send = torch.empty(self.index.numel(), dtype=v.dtype,
                                device=v.device)
        self.stream = torch.cuda.Stream(v.device)
        self.done = torch.cuda.Event()
        self.ops = []
        send, recv = h.send_offsets, part.owned + h.recv_offsets
        for i, q in enumerate(h.neighbours.tolist()):
            self.ops.append(dist.P2POp(dist.irecv, v[recv[i]:recv[i + 1]], q))
            self.ops.append(dist.P2POp(dist.isend,
                                       self.send[send[i]:send[i + 1]], q))

    def start(self, ready: torch.cuda.Event):
        if not self.ops:
            return
        self.stream.wait_event(ready)
        with torch.cuda.stream(self.stream):
            n = self.index.numel()
            with nvtx("halo pack"):
                pack_kernel[(triton.cdiv(n, PACK_BLOCK),)](
                    self.v, self.index, self.send, n, BLOCK=PACK_BLOCK)
            with nvtx("halo send/recv"):
                for work in dist.batch_isend_irecv(self.ops):
                    work.wait()
            self.done.record(self.stream)

    def finish(self):
        if self.ops:
            torch.cuda.current_stream().wait_event(self.done)


@dataclass
class Spmv:
    """The local SpMV: inner over owned rows, then outer on the border."""
    part: partition.Part
    inner: object  # kernels.SpmvConfig
    outer: object  # kernels.SpmvConfig, None without border rows

    def __call__(self, v, t, halo: Halo):
        """t = (A v)[:owned]; v has owned + ghost entries and `halo` fills
        its ghosts, started by the caller."""
        p = self.part
        with nvtx("spmv inner"):
            cg.spmv(p.inner, self.inner, v, t)
        with nvtx("halo wait"):
            halo.finish()
        if p.border:
            with nvtx("spmv outer"):
                cg.spmv(p.outer, self.outer, v[p.interior:], t[p.interior:],
                        accumulate=True)


def allreduce(x):
    dist.all_reduce(x)
    return x


def solve(spmv: Spmv, b, tol, maxiter):
    """CG from x0 = 0; returns (x[:owned], executed iterations, r.r history).

    Every rank returns the same iteration count and history.
    """
    part = spmv.part
    owned = part.owned
    device = b.device
    grid = acg_kernels.vector_grid(device, owned)
    x = torch.zeros(owned, dtype=torch.float64, device=device)
    r = torch.empty_like(x)
    pg = torch.zeros(owned + part.ghosts, dtype=torch.float64, device=device)
    p = pg[:owned]
    t = torch.empty_like(x)
    partials = torch.empty(grid[0], dtype=torch.float64, device=device)
    bnrm2sqr, rnrm2sqr, rnrm2sqr_prev, pdott = torch.zeros(
        4, 1, dtype=torch.float64, device=device)
    host_rnrm2sqr = torch.empty(1, dtype=torch.float64, pin_memory=True)
    stream = torch.cuda.current_stream(device)
    copystream = torch.cuda.Stream(device)
    copied = torch.cuda.Event()
    p_ready = torch.cuda.Event()
    halo = Halo(part, pg)

    acg_kernels.dot(b, b, bnrm2sqr, partials, grid)
    allreduce(bnrm2sqr).item()  # as in aCG; not used
    # r = b - A x0 with x0 = 0: aCG's SpMV of x0 gives 0, and b - 0 is b.
    r.copy_(b)
    p.copy_(r)
    acg_kernels.dot(r, r, rnrm2sqr, partials, grid)
    history = [allreduce(rnrm2sqr).item()]
    threshold = tol * math.sqrt(history[0])
    if history[0] == 0.0 or math.sqrt(history[0]) < threshold:
        return x, 0, torch.tensor(history, dtype=torch.float64)
    p_ready.record(stream)

    k = 0
    while k < maxiter:
        with nvtx("iteration"):
            halo.start(p_ready)
            spmv(pg, t, halo)
            with nvtx("dot p.t"):
                acg_kernels.dot(p, t, pdott, partials, grid)
            with nvtx("allreduce p.t"):
                allreduce(pdott)
            with nvtx("copy rr_prev"):
                rnrm2sqr_prev.copy_(rnrm2sqr)
            with nvtx("r -= alpha t"):
                acg_kernels.daxpy_minus_alpha(rnrm2sqr, pdott, t, r, grid)
            with nvtx("dot r.r"):
                acg_kernels.dot(r, r, rnrm2sqr, partials, grid)
            with nvtx("allreduce r.r"):
                allreduce(rnrm2sqr)
            with nvtx("copy r.r to host"):
                copied.record(stream)
                copystream.wait_event(copied)
                with torch.cuda.stream(copystream):
                    host_rnrm2sqr.copy_(rnrm2sqr, non_blocking=True)
            with nvtx("x += alpha p"):
                acg_kernels.daxpy_alpha(rnrm2sqr_prev, pdott, p, x, grid)
            with nvtx("p = beta p + r"):
                acg_kernels.daypx_beta(rnrm2sqr, rnrm2sqr_prev, p, r, grid)
                p_ready.record(stream)
            with nvtx("wait for r.r"):
                copystream.synchronize()
                k += 1
                history.append(host_rnrm2sqr.item())
            if math.sqrt(history[-1]) < threshold:
                break
    return x, k, torch.tensor(history, dtype=torch.float64)


@dataclass
class Result:
    solver: str
    matrix: str
    ranks: int
    rows: int
    nnz: int
    iterations: int
    converged: bool
    relative_residual: float  # recurrence: sqrt(r.r) / ||b||
    true_relative_residual: float  # ||b - A x|| / ||b||, distributed SpMV
    error_inf: float  # max |x - 1|, NaN unless --exact-ones
    error_2: float  # ||x - 1|| / ||1||, NaN unless --exact-ones
    seconds: float  # slowest rank
    seconds_per_iteration: float
    spmv_configs: list  # per rank, "inner outer"
    halo_bytes: list  # per rank, (sent, received) per iteration
    acg_x_difference: float  # ||x - x_aCG|| / ||x_aCG||, NaN without --acg-x


def norms(spmv: Spmv, b, x):
    """(||b - A x||, ||b||, ||x - 1||_2, max |x - 1|), over every rank."""
    part = spmv.part
    xg = torch.zeros(part.owned + part.ghosts, dtype=x.dtype, device=x.device)
    xg[:part.owned] = x
    halo = Halo(part, xg)
    ready = torch.cuda.Event()
    ready.record()
    halo.start(ready)
    ax = torch.empty_like(x)
    spmv(xg, ax, halo)
    sums = allreduce(torch.stack([
        torch.sum((b - ax) ** 2), torch.sum(b ** 2),
        torch.sum((x - 1.0) ** 2)]))
    worst = allreduce_max((x - 1.0).abs().max() if x.numel()
                          else torch.zeros((), device=x.device,
                                           dtype=x.dtype))
    return (*sums.sqrt().tolist(), worst)


def allreduce_max(x):
    x = x.clone().reshape(1)
    dist.all_reduce(x, op=dist.ReduceOp.MAX)
    return x.item()


def gather(part: partition.Part, x):
    """x in global row order on rank 0 (None elsewhere)."""
    world = dist.get_world_size()
    counts = [torch.zeros(1, dtype=torch.int64, device=x.device)
              for _ in range(world)]
    dist.all_gather(counts, torch.tensor([part.owned], device=x.device))
    longest = max(int(c.item()) for c in counts)
    padded = torch.zeros(longest, dtype=x.dtype, device=x.device)
    padded[:part.owned] = x
    index = torch.full((longest,), -1, dtype=torch.int64, device=x.device)
    index[:part.owned] = torch.from_numpy(
        part.global_index[:part.owned]).to(x.device)
    values = [torch.empty_like(padded) for _ in range(world)]
    indices = [torch.empty_like(index) for _ in range(world)]
    dist.all_gather(values, padded)
    dist.all_gather(indices, index)
    if dist.get_rank():
        return None
    out = torch.empty(part.rows, dtype=x.dtype, device=x.device)
    for v, i, c in zip(values, indices, counts):
        out[i[:c]] = v[:c]
    return out.cpu().numpy()


def cached_vector(path) -> np.ndarray:
    """A MatrixMarket vector, read once and then kept as .npy beside it."""
    path = pathlib.Path(path)
    npy = path.with_suffix(".npy")
    if npy.exists() and npy.stat().st_mtime >= path.stat().st_mtime:
        return np.load(npy, mmap_mode="r")
    v = compare_acg.read_vector(path)
    try:
        tmp = npy.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, v)
        tmp.replace(npy)
    except OSError:
        pass
    return v


def load_part(args, rank, world, device):
    """This rank's piece and the global matrix (None from a cache)."""
    source = pathlib.Path(args.source).expanduser()
    if (source / "meta.json").exists():
        with open(source / "meta.json") as f:
            parts = json.load(f)["parts"]
        if parts != world:
            raise SystemExit(f"{source} has {parts} parts for {world} ranks")
        return partition.load(source, rank, device), None
    matrix = matrices.load(args.source, device="cpu")
    if args.partition in (None, "slabs"):
        part_of = (np.arange(matrix.rows) * world // matrix.rows).astype(
            np.int32)
    else:
        part_of = partition.read_partition(args.partition, matrix.rows)
    if part_of.max() + 1 != world:
        raise SystemExit(f"partition has {part_of.max() + 1} parts for "
                         f"{world} ranks")
    pieces = partition.split(matrix, part_of, world)
    return pieces[rank].to(device), matrix


def right_hand_side(args, part, matrix, device):
    owned = part.global_index[:part.owned]
    if args.b == "ones":  # aCG's right-hand side when given none
        return torch.ones(part.owned, dtype=torch.float64, device=device)
    if args.b:
        b = cached_vector(pathlib.Path(args.b).expanduser())
        if b.size != part.rows:
            raise SystemExit(f"{args.b} has {b.size} entries for "
                             f"{part.rows} rows")
        return torch.from_numpy(np.ascontiguousarray(b[owned])).to(device)
    if matrix is None:
        raise SystemExit("a partition cache needs --b")
    a = matrix.to_torch().to(device)
    b = a @ torch.ones(matrix.rows, dtype=torch.float64, device=device)
    return b[torch.from_numpy(owned).to(device)]


def configure(args, part):
    """This rank's (inner, outer) SpMV configurations, tuned unless given."""
    inner = args.spmv_inner or cg.tune_spmv(part.inner, fused=False)[0]
    outer = None
    if part.border:
        outer = args.spmv_outer or cg.tune_spmv(
            part.outer, fused=False, accumulate=True)[0]
    return inner, outer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", help="a partition.py cache directory, or "
                        "a .mtx file or matrices.load spec")
    parser.add_argument("--partition", help="with a matrix: a partition "
                        "file, or `slabs` (default)")
    parser.add_argument("--b", help="right-hand side, a MatrixMarket vector, "
                        "or `ones` (aCG's default; no error is reported) "
                        "(default: A 1, with a matrix only)")
    parser.add_argument("--exact-ones", action=argparse.BooleanOptionalAction,
                        default=True, help="report the error against x = 1 "
                        "(right for b = A 1; default on)")
    parser.add_argument("--tol", type=float, default=1e-8,
                        help="stop when ||r|| < tol ||r0||; 0 runs "
                        "--maxiter iterations")
    parser.add_argument("--maxiter", type=int, default=10000)
    parser.add_argument("--warmup", type=int, default=50,
                        help="iterations of an untimed solve first")
    parser.add_argument("--spmv-inner", type=cg.parse_spmv_config,
                        metavar="BMxBK/wW", help="skip tuning the inner SpMV")
    parser.add_argument("--spmv-outer", type=cg.parse_spmv_config,
                        metavar="BMxBK/wW", help="skip tuning the outer SpMV")
    parser.add_argument("--spmv-configs", metavar="FILE", help="every "
                        "rank's SpMV configurations: read from FILE if it "
                        "exists, else tuned and written to it (so two runs "
                        "sum in the same order)")
    parser.add_argument("--acg-x", help="aCG's x (MatrixMarket) to compare "
                        "with")
    parser.add_argument("--nvtx", action="store_true",
                        help="mark each step of an iteration with an NVTX "
                        "range, for nsys")
    parser.add_argument("--out", type=pathlib.Path,
                        help="write result.json, history.npy and x.npy here")
    return parser.parse_args(argv)


def main(argv=None, solve=solve, warmup=None,
         solver="triton-acg-dist", cleanup=None) -> int:
    """Run `solve` (timed) after `warmup(spmv, b, iterations)` (default:
    `solve` itself), and report as `solver`."""
    global NVTX
    args = parse_args(argv)
    NVTX = args.nvtx
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    failed = None
    try:
        return _run_main(args, rank, world, device, solve, warmup, solver)
    except BaseException as exc:
        failed = exc
        raise
    finally:
        if cleanup is not None:
            try:
                cleanup()
            except Exception as cleanup_error:
                if failed is None:
                    raise
                failed.add_note(f"cleanup also failed: {cleanup_error}")
        try:
            dist.destroy_process_group()
        except Exception as cleanup_error:
            if failed is None:
                raise
            failed.add_note(
                f"destroy_process_group also failed: {cleanup_error}")


def _run_main(args, rank, world, device, solve, warmup, solver) -> int:
    def say(*text):
        if rank == 0:
            print(*text, flush=True)

    start = time.perf_counter()
    part, matrix = load_part(args, rank, world, device)
    b = right_hand_side(args, part, matrix, device)
    dist.barrier()
    say(f"loaded {world} piece(s) of {part.inner.name.rsplit('.', 2)[0]} "
        f"in {time.perf_counter() - start:.1f}s")

    shared = None
    if args.spmv_configs:
        box = [None]
        if rank == 0 and os.path.exists(args.spmv_configs):
            with open(args.spmv_configs) as f:
                box[0] = json.load(f)
        dist.broadcast_object_list(box, src=0)
        shared = box[0]
        if shared is not None:
            if len(shared) != world:
                raise SystemExit(f"{args.spmv_configs} holds {len(shared)} "
                                 f"ranks' configurations, not {world}")
            args.spmv_inner = cg.parse_spmv_config(shared[rank][0])
            if shared[rank][1] != "None":
                args.spmv_outer = cg.parse_spmv_config(shared[rank][1])
    inner, outer = configure(args, part)
    spmv = Spmv(part, inner, outer)
    configs = [None] * world
    dist.all_gather_object(configs, f"{inner} {outer}")
    if args.spmv_configs and shared is None and rank == 0:
        cfg_path = pathlib.Path(args.spmv_configs)
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cfg_path.with_name(f".{cfg_path.name}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump([c.split() for c in configs], f)
        os.replace(tmp, cfg_path)
    for r, c in enumerate(configs):
        say(f"rank {r}: spmv inner/outer {c}")

    (warmup or solve)(spmv, b, 0.0, args.warmup)  # compile, set up NCCL
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    with nvtx("solve"):
        x, executed, history = solve(spmv, b, args.tol, args.maxiter)
        torch.cuda.synchronize()
    seconds = allreduce_max(torch.tensor(time.perf_counter() - start,
                                         dtype=torch.float64, device=device))

    residual, norm_b, error_2, error_inf = norms(spmv, b, x)
    r0 = math.sqrt(max(history[0].item(), 0.0))
    rn = math.sqrt(max(history[-1].item(), 0.0))
    relative = rn / norm_b if norm_b > 0.0 else 0.0
    h = part.halo
    halo_bytes = [None] * world
    dist.all_gather_object(halo_bytes, (8 * int(h.send_counts.sum()),
                                        8 * int(h.recv_counts.sum())))
    nnz = int(allreduce(torch.tensor([part.inner.nnz + part.outer.nnz],
                                     device=device)).item())
    global_x = gather(part, x)
    status = 0
    if rank == 0:
        acg_difference = math.nan
        if args.acg_x:
            xa = cached_vector(pathlib.Path(args.acg_x).expanduser())
            acg_difference = float(np.linalg.norm(global_x - xa)
                                   / np.linalg.norm(xa))
        exact = args.exact_ones and args.b != "ones"
        converged = args.tol == 0 or r0 == 0.0 or rn < args.tol * r0
        result = Result(
            solver=solver,
            matrix=part.inner.name.rsplit(".", 2)[0], ranks=world,
            rows=part.rows,
            nnz=nnz,
            iterations=executed,
            converged=converged,
            relative_residual=relative,
            true_relative_residual=residual / norm_b if norm_b > 0.0 else 0.0,
            error_inf=error_inf if exact else math.nan,
            error_2=error_2 / math.sqrt(part.rows) if exact else math.nan,
            seconds=seconds, seconds_per_iteration=seconds / max(1, executed),
            spmv_configs=configs, halo_bytes=halo_bytes,
            acg_x_difference=acg_difference)
        say(f"ranks={world} iterations={executed} converged={result.converged} "
            f"residual={relative:.3e} "
            f"true_residual={result.true_relative_residual:.3e} "
            f"error_2={result.error_2:.4e} error_inf={result.error_inf:.3e} "
            f"time={seconds:.3f}s "
            f"per_iteration={1e6 * result.seconds_per_iteration:.1f}us "
            f"x_vs_acg={acg_difference:.2e}")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            with open(args.out / "result.json", "w") as f:
                json.dump(asdict(result), f, indent=2)
            np.save(args.out / "history.npy", history.numpy())
            np.save(args.out / "x.npy", global_x)
        status = 0 if result.converged else 2
    dist.barrier()
    return status


if __name__ == "__main__":
    sys.exit(main())
