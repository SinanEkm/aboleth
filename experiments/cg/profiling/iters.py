"""Split a trace into iterations per rank and pair host calls with GPU work.

Iterations are the main thread's host calls between consecutive
cudaStreamSynchronize calls (the per-iteration wait for r.r, in both
solvers). Returns, per rank, a list of iterations; each iteration is a
list of (api_name, api_start, api_end, gpu) where gpu is None or
(kind, name, start, end, stream).
"""
import collections, sqlite3

def load(path, iterations=500):
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    gpu = {}
    for start, end, pid, corr, nid, stream, dev in db.execute(
            "select start, end, globalPid, correlationId, demangledName, streamId, deviceId "
            "from CUPTI_ACTIVITY_KIND_KERNEL"):
        gpu[(pid >> 24, corr)] = ("kernel", names[nid], start, end, stream, dev)
    for start, end, pid, corr, kind, stream, dev in db.execute(
            "select start, end, globalPid, correlationId, copyKind, streamId, deviceId "
            "from CUPTI_ACTIVITY_KIND_MEMCPY"):
        gpu[(pid >> 24, corr)] = ("memcpy", f"memcpy kind {kind}", start, end, stream, dev)
    api = collections.defaultdict(list)
    for start, end, tid, corr, nid in db.execute(
            "select start, end, globalTid, correlationId, nameId "
            "from CUPTI_ACTIVITY_KIND_RUNTIME order by start"):
        api[tid].append((names[nid], start, end, corr))
    nvtx = collections.defaultdict(list)
    for start, end, tid, text in db.execute(
            "select start, end, globalTid, text from NVTX_EVENTS where end is not null"):
        nvtx[tid].append((text, start, end))
    ranks = {}
    for tid, calls in api.items():
        syncs = [i for i, c in enumerate(calls) if c[0].startswith("cudaStreamSynchronize")]
        if len(syncs) < iterations + 1:
            continue
        pid = tid >> 24
        # the last `iterations` iterations of the timed solve: skip trailing
        # syncs after the loop by requiring the regular pattern
        its = [calls[syncs[i] + 1:syncs[i + 1] + 1] for i in range(len(syncs) - 1)]
        lens = collections.Counter(len(it) for it in its)
        common = lens.most_common(1)[0][0]
        last = max(i for i, it in enumerate(its) if len(it) == common)
        its = its[max(0, last - iterations + 1):last + 1]
        out = []
        for it in its:
            out.append([(n.split("_v")[0], s, e, gpu.get((pid, c))) for n, s, e, c in it])
        devs = {g[5] for it in out for _, _, _, g in it if g}
        if not devs:
            continue
        key = min(devs)
        if key in ranks:
            key = (key, pid)
        ranks[key] = dict(iters=out, nvtx=nvtx.get(tid, []), tid=tid)
    return ranks
