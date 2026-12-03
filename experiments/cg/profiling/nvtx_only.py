"""Mean host time of each NVTX range of cg_dist.py --nvtx, per iteration.

For a trace taken with --trace=nvtx only: without CUDA tracing the host
times are close to an unprofiled run's.

    nsys export -t sqlite -o triton.sqlite triton-np4-nvtxonly.nsys-rep
    python nvtx_only.py triton.sqlite
"""
import collections, sqlite3, statistics, sys
db = sqlite3.connect(sys.argv[1])
rows = db.execute("select text, start, end, globalTid from NVTX_EVENTS "
                  "where end is not null and text is not null").fetchall()
solve = {tid: (s, e) for t, s, e, tid in rows if t == "solve"}
acc = collections.defaultdict(list)
for t, s, e, tid in rows:
    if tid in solve and solve[tid][0] <= s and e <= solve[tid][1] and t != "solve":
        acc[t].append((e - s) / 1e3)
for k, v in sorted(acc.items(), key=lambda kv: -statistics.fmean(kv[1])):
    print(f"{k:18s} {statistics.fmean(v):8.1f}  (n={len(v)})")
