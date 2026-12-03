"""Mean GPU time per iteration of each kernel in cg_gin.py traces (one
SQLite export per rank, taken with --cuda-graph-trace=node), over the timed
solve, as the mean over ranks and the largest rank's.

    python gin/kernel_times.py gin.*.sqlite
"""
import collections
import sqlite3
import statistics
import sys

per_rank = []
for path in sys.argv[1:]:
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    solve = db.execute("select start, end from NVTX_EVENTS "
                       "where text = 'solve'").fetchone()
    replays = db.execute("select count(*) from NVTX_EVENTS where text = "
                         "'replay' and start >= ? and end <= ?",
                         solve).fetchone()[0]
    times = collections.defaultdict(float)
    for start, end, name in db.execute(
            "select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL "
            "where start >= ? and end <= ?", solve):
        times[names[name]] += (end - start) / 1e3
    wall = (solve[1] - solve[0]) / 1e3
    per_rank.append(({k: v / replays for k, v in times.items()},
                     wall / replays))

kernels = sorted({k for t, _ in per_rank for k in t},
                 key=lambda k: -statistics.fmean(t.get(k, 0) for t, _ in per_rank))
print(f"{len(per_rank)} ranks; us per iteration (mean over ranks / largest)")
print(f"{'iteration (wall)':28s} {statistics.fmean(w for _, w in per_rank):8.1f}")
for k in kernels:
    v = [t.get(k, 0.0) for t, _ in per_rank]
    print(f"{k[:28]:28s} {statistics.fmean(v):8.1f} {max(v):8.1f}")
