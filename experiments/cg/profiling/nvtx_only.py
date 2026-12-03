"""Mean host time of each NVTX range of cg_dist.py --nvtx, per iteration.

For a trace taken with --trace=nvtx only: without CUDA tracing the host
times are close to an unprofiled run's. Pass one file, or one per rank.

    nsys export -t sqlite -o triton.sqlite triton-np4-nvtxonly.nsys-rep
    python nvtx_only.py triton.sqlite
"""
import collections, sqlite3, statistics, sys


def means(paths):
    """{range name: mean duration in us} over the timed solve of every rank."""
    acc = collections.defaultdict(list)
    for path in paths:
        db = sqlite3.connect(path)
        rows = db.execute("select text, start, end, globalTid from NVTX_EVENTS "
                          "where end is not null and text is not null").fetchall()
        solve = {tid: (s, e) for t, s, e, tid in rows if t == "solve"}
        for t, s, e, tid in rows:
            if (tid in solve and solve[tid][0] <= s and e <= solve[tid][1]
                    and t != "solve"):
                acc[t].append((e - s) / 1e3)
    return {k: statistics.fmean(v) for k, v in acc.items()}


if __name__ == "__main__":
    for k, v in sorted(means(sys.argv[1:]).items(), key=lambda kv: -kv[1]):
        print(f"{k:18s} {v:8.1f}")
