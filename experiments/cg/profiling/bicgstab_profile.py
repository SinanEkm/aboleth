"""Per-iteration breakdown of the pipelined BiCGStab Nsight Systems traces
that mn5/bicgstab_compare.sbatch takes with STEPS=profile (SQLite exports,
one per rank).

    python profiling/bicgstab_profile.py <np dir>/bicgstab/profile
    python profiling/bicgstab_profile.py <dir> --timeline acgbicg-rr-2s 0

Every solver found in the directory is reported: aCG eager
(acgbicg-rr-{2s,3s}), aCG with CUDA graphs (acgbicg-rr-graph-{2s,3s}),
Triton eager (triton-eager-rr) and Triton with CUDA graphs
(triton-nodes-rr), and the same with Aboleth communication
(aboleth-eager-rr, aboleth-nodes-rr; aboleth-inplace-* with
ABOLETH_CG_STREAMS=0). The graphs are traced node by node
(--cuda-graph-trace=node), so their kernels show up one by one.

Iterations start at the first update of the iteration (aCG's p, s, z
update, Triton's fused p, s, z, q, y kernel). The trace holds the warm-up
solves too, so only the last PROFILE_ITERATIONS (500) iterations, those
of the timed solve, are kept, without SKIP at each end. Per iteration, as
the mean over ranks (largest rank in brackets):

  wall           mean time from one iteration's start to the next; the
                 residual replacements every 100 iterations are included
  wall, median   the same, median over iterations: without replacements
  GPU idle       time no kernel or copy runs on the GPU
  kernels        summed kernel time per category (kernels on different
                 streams overlap, so these can add up to more than wall)
  host blocked   time the host spends in cudaStreamSynchronize,
                 cudaEventSynchronize and cudaDeviceSynchronize (Triton's
                 host polls a pinned counter instead, so 0 for Triton)
  launch calls   kernel and graph launches by the host
  API calls      CUDA runtime calls

--timeline prints every kernel and copy of one iteration of one rank.
"""

from __future__ import annotations

import argparse
import collections
import glob
import os
import re
import statistics

from pipelined_profile import SYNC, load, union_length

START = ("acgsolvercuda_pipelined_bicgstab_psz_update_kernel",
         "bicgstab_pszqy_kernel")
CATEGORIES = [  # (category, name pattern), first match wins
    ("spmv", r"csrmv|spmv|csr_partition|vector_scalar_multiply"),
    ("halo", r"SendRecv|halo"),
    ("allreduce", r"AllReduce|allreduce|reduce_(all|butterfly|gather|leaders|broadcast|hier)_kernel"),
    ("dots", r"dot_kernel|reduce_1Block|reduce_partials"),
    ("update", r"bicgstab_(psz|qy|xrw|pszqy)"),
    ("scalars", r"bicgstab_scalars"),
    ("copy", r"dcopy"),
]
PROFILE_ITERATIONS = 500
SKIP = 50


def category(name: str) -> str:
    for cat, pattern in CATEGORIES:
        if re.search(pattern, name):
            return cat
    return "other"


def boundaries(kernels):
    """The timed solve's iteration starts (the first update's ends),
    without SKIP at each end."""
    ends = [e for s, e, st, n in kernels if n in START]
    timed = ends[-PROFILE_ITERATIONS:]
    return timed[SKIP:len(timed) - SKIP]


def analyse(path: str):
    kernels, copies, api, _ = load(path)
    ends = boundaries(kernels)
    n = len(ends) - 1
    lo, hi = ends[0], ends[-1]
    walls = [b - a for a, b in zip(ends, ends[1:])]
    r = {"iterations": n, "wall": (hi - lo) / n / 1e3,
         "wall, median": statistics.median(walls) / 1e3}
    host = [a for a in api if a[1] > lo and a[0] < hi]
    r["host blocked"] = sum(min(e, hi) - max(s, lo) for s, e, nm in host
                            if nm.startswith(SYNC)) / n / 1e3
    r["API calls"] = len(host) / n
    r["launch calls"] = sum(1 for s, e, nm in host
                            if "Launch" in nm or nm.startswith("cuLaunch")) / n
    inside = [k for k in kernels if k[1] > lo and k[0] < hi]
    cats = collections.defaultdict(float)
    for s, e, st, nm in inside:
        cats[category(nm)] += min(e, hi) - max(s, lo)
    for c in [c for c, _ in CATEGORIES] + ["other"]:
        r["kernels: " + c] = cats.get(c, 0.0) / n / 1e3
    busy = union_length([(s, e) for s, e, *_ in inside + copies], lo, hi)
    r["GPU idle"] = ((hi - lo) - busy) / n / 1e3
    return r


def timeline(path: str, index: int):
    kernels, copies, api, _ = load(path)
    ends = boundaries(kernels)
    lo, hi = ends[index], ends[index + 1]
    print(f"{path}: iteration {index} of the kept ones, "
          f"{(hi - lo) / 1e3:.1f} us (times in us from its start)")
    rows = [k for k in kernels + copies if k[1] > lo and k[0] < hi]
    for s, e, st, nm in sorted(rows):
        print(f"  {(s - lo) / 1e3:8.1f} {(e - lo) / 1e3:8.1f} "
              f"{(e - s) / 1e3:7.1f}  stream {st:<4d} {nm[:60]}")
    for s, e, nm in api:
        if e > lo and s < hi and (e - s) > 2000:
            print(f"  host {(s - lo) / 1e3:8.1f} {(e - lo) / 1e3:8.1f} "
                  f"{(e - s) / 1e3:7.1f}  {nm}")


ORDER = ["iterations", "wall", "wall, median", "GPU idle",
         *("kernels: " + c for c, _ in CATEGORIES), "kernels: other",
         "host blocked", "launch calls", "API calls"]
SOLVERS = ("acgbicg-rr-2s", "acgbicg-rr-3s", "acgbicg-rr-graph-2s",
           "acgbicg-rr-graph-3s", "triton-eager-rr", "triton-nodes-rr",
           "aboleth-eager-rr", "aboleth-nodes-rr",
           "aboleth-inplace-eager-rr", "aboleth-inplace-nodes-rr",
           "aboleth-onekernel-eager-rr", "aboleth-onekernel-nodes-rr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--timeline", nargs=2, metavar=("SOLVER", "RANK"))
    ap.add_argument("--iteration", type=int, default=100)
    args = ap.parse_args()
    if args.timeline:
        solver, rank = args.timeline
        timeline(os.path.join(args.dir, f"{solver}.{rank}.sqlite"),
                 args.iteration)
        return
    results = {}
    for solver in SOLVERS:
        paths = sorted(glob.glob(os.path.join(args.dir, f"{solver}.*.sqlite")))
        if paths:
            results[solver] = [analyse(p) for p in paths]
    width = 21
    print(f"{args.dir}: us per iteration, mean over ranks (largest rank)")
    print(f"{'':16s}" + "".join(f"{s:>{width}s}" for s in results))
    print(f"{'ranks':16s}" + "".join(f"{len(v):>{width}d}" for v in results.values()))
    for key in ORDER:
        cells = []
        for runs in results.values():
            vals = [r[key] for r in runs]
            if key == "iterations":
                cells.append(f"{min(vals):>{width}d}")
            else:
                cells.append(f"{statistics.fmean(vals):>12.1f} ({max(vals):6.1f})")
        print(f"{key:16s}" + "".join(cells))


if __name__ == "__main__":
    main()
