"""Per-iteration breakdown of the pipelined-CG Nsight Systems traces that
mn5/pipelined_compare.sbatch takes (SQLite exports, one per rank).

    python profiling/pipelined_profile.py <np dir>/profile-pipelined
    python profiling/pipelined_profile.py <dir> --timeline acg-2s 0

For each solver (acg-2s, acgpcg-2s, acgpcg-3s, triton-nodes; and from
mn5/aboleth_compare.sbatch nccl-nodes, aboleth-nodes, aboleth-inplace-nodes)
it splits the
trace into iterations at the end of the fused update kernel, keeps the
middle iterations of the timed solve, and reports per iteration, as the
mean over ranks (largest rank in brackets):

  wall          time from one update's end to the next
  front         from the update's end to the start of the next SpMV: the
                work that runs before q = A w can start
  spmv          from the first SpMV kernel's start to the last one's end
  tail          from the last SpMV's end to the update's end
  GPU idle      time no kernel or copy runs on the GPU
  kernels       summed kernel time per category (kernels on different
                streams overlap, so these can add up to more than wall)
  host blocked  time the host spends in cudaStreamSynchronize,
                cudaEventSynchronize and cudaDeviceSynchronize
  API calls     CUDA runtime calls per iteration

triton-graphs (whole graphs traced, so the timing is not disturbed by
per-node tracing) reports only the wall time and host numbers.
--timeline prints every kernel and copy of one iteration of one rank.
"""

from __future__ import annotations

import argparse
import collections
import glob
import os
import re
import sqlite3
import statistics

UPDATE = ("acgsolvercuda_pipelined_daxpy_fused_kernel",
          "acgsolvercuda_preconditioned_pipelined_daxpy_fused_kernel",
          "pipelined_update_kernel")
CATEGORIES = [  # (category, name pattern), first match wins
    ("spmv", r"csrmv|spmv_dot_kernel|csr_partition|vector_scalar_multiply"),
    ("halo", r"SendRecv|halo"),
    ("allreduce", r"AllReduce|allreduce|reduce_(all|butterfly|gather|leaders|broadcast|hier)_kernel"),
    ("dots", r"^dot|reduce_1Block|reduce2_kernel|dot2"),
    ("update", r"daxpy_fused|pipelined_update"),
    ("check/tick", r"check_kernel|tick_kernel"),
]
SPMV = re.compile(CATEGORIES[0][1])
SYNC = ("cudaStreamSynchronize", "cudaEventSynchronize",
        "cudaDeviceSynchronize")
SOLVERS = ("acg-2s", "acgpcg-2s", "acgpcg-3s", "triton-nodes",
           "triton-graphs", "nccl-nodes", "aboleth-nodes",
           "aboleth-inplace-nodes", "aboleth-onekernel-nodes")
SKIP = 50  # iterations dropped at each end of the timed solve


def category(name: str) -> str:
    for cat, pattern in CATEGORIES:
        if re.search(pattern, name):
            return cat
    return "other"


def load(path: str):
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    kernels = [(s, e, st, names[n]) for s, e, st, n in db.execute(
        "select start, end, streamId, shortName from "
        "CUPTI_ACTIVITY_KIND_KERNEL order by start")]
    copies = [(s, e, st, "memcpy") for s, e, st in db.execute(
        "select start, end, streamId from CUPTI_ACTIVITY_KIND_MEMCPY "
        "order by start")]
    api = [(s, e, names[n]) for s, e, n in db.execute(
        "select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME "
        "order by start")]
    try:
        graphs = [(s, e) for s, e in db.execute(
            "select start, end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE "
            "order by start")]
    except sqlite3.OperationalError:
        graphs = []
    return kernels, copies, api, graphs


def boundaries(kernels, graphs):
    """Iteration ends: the update kernels' ends (or the graphs' ends), of
    the last timed solve's middle iterations."""
    ends = [e for s, e, st, n in kernels if n in UPDATE]
    if len(graphs) > len(ends):  # whole graphs traced (the eager warm-up's
        ends = [e for s, e in graphs]  # updates are the only kernels)
    # The timed solve is the last 500 (PROFILE_ITERATIONS) of them; keep
    # its middle.
    timed = ends[-500:] if len(ends) >= 500 else ends
    return timed[SKIP:len(timed) - SKIP]


def union_length(intervals, lo, hi):
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted((max(s, lo), min(e, hi)) for s, e in intervals
                       if e > lo and s < hi):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def analyse(path: str):
    kernels, copies, api, graphs = load(path)
    ends = boundaries(kernels, graphs)
    n = len(ends) - 1
    lo, hi = ends[0], ends[-1]
    r = {"wall": (hi - lo) / n / 1e3, "iterations": n}
    host = [a for a in api if a[1] > lo and a[0] < hi]
    r["host blocked"] = sum(min(e, hi) - max(s, lo) for s, e, nm in host
                            if nm.startswith(SYNC)) / n / 1e3
    r["API calls"] = len(host) / n
    launches = [nm for s, e, nm in host
                if "Launch" in nm or nm.startswith("cuLaunch")]
    r["launch calls"] = len(launches) / n
    if len(graphs) > len([k for k in kernels if k[3] in UPDATE]):
        return r
    inside = [k for k in kernels if k[1] > lo and k[0] < hi]
    cats = collections.defaultdict(float)
    for s, e, st, nm in inside:
        cats[category(nm)] += (min(e, hi) - max(s, lo))
    for c in [c for c, _ in CATEGORIES] + ["other"]:
        r["kernels: " + c] = cats.get(c, 0.0) / n / 1e3
    busy = union_length([(s, e) for s, e, *_ in inside + copies], lo, hi)
    r["GPU idle"] = ((hi - lo) - busy) / n / 1e3
    fronts, spmvs, tails = [], [], []
    j = 0
    for a, b in zip(ends, ends[1:]):
        spmv = []
        while j < len(inside) and inside[j][0] < b:
            if inside[j][0] >= a and SPMV.search(inside[j][3]):
                spmv.append(inside[j])
            j += 1
        if spmv:
            first = min(s for s, *_ in spmv)
            last = max(e for _, e, *_ in spmv)
            fronts.append(first - a)
            spmvs.append(last - first)
            tails.append(b - last)
    for key, v in (("front", fronts), ("spmv", spmvs), ("tail", tails)):
        r[key] = statistics.fmean(v) / 1e3 if v else float("nan")
    return r


def timeline(path: str, index: int):
    kernels, copies, api, graphs = load(path)
    ends = boundaries(kernels, graphs)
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


ORDER = ["iterations", "wall", "front", "spmv", "tail", "GPU idle",
         "kernels: spmv", "kernels: halo", "kernels: allreduce",
         "kernels: dots", "kernels: update", "kernels: check/tick",
         "kernels: other", "host blocked", "launch calls", "API calls"]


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
    print(f"{args.dir}: us per iteration, mean over ranks (largest rank)")
    print(f"{'':22s}" + "".join(f"{s:>22s}" for s in results))
    print(f"{'ranks':22s}" + "".join(f"{len(v):>22d}" for v in results.values()))
    for key in ORDER:
        cells = []
        for runs in results.values():
            vals = [r[key] for r in runs if key in r]
            if not vals:
                cells.append(f"{'—':>22s}")
            elif key == "iterations":
                cells.append(f"{min(vals):>22d}")
            else:
                cells.append(f"{statistics.fmean(vals):>13.1f} ({max(vals):6.1f})")
        print(f"{key:22s}" + "".join(cells))


if __name__ == "__main__":
    main()
