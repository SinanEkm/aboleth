"""Side-by-side cost of each CG step in two traces (aCG and Triton).

    nsys export -t sqlite -o acg.sqlite acg-np4.nsys-rep   # and the same for Triton
    python compare.py --acg acg.sqlite --triton triton.sqlite

With one report per rank (several nodes), pass every rank's file:
--acg acg.*.sqlite --triton triton.*.sqlite.

Both traces need --trace=cuda (the Triton one also NVTX, from cg_dist.py
--nvtx). Each iteration's GPU operations are matched to the host call that
launched them (by correlation id) and labelled with the steps in STEPS, in
order.

GPU: mean duration of the step's kernels/copies. Host: the main thread's
time from the end of the previous step's launch to the end of this step's
launch (calls in between, such as event records and Python, count toward
the step that follows them); the last step is the wait for r.r.
"""
import argparse, collections, statistics
import iters

STEPS = [
    ("halo pack",          ["pack"]),
    ("halo send/recv",     ["SendRecv"]),
    ("spmv inner",         ["spmv", "csrmv"]),
    ("halo unpack",        ["unpack"]),
    ("spmv outer",         ["spmv", "csrmv"]),
    ("dot p.t",            ["dot_kernel"]),
    ("allreduce p.t",      ["AllReduce"]),
    ("copy rr_prev",       ["memcpy kind 8"]),
    ("r -= alpha t",       ["daxpy_minus_alpha"]),
    ("dot r.r",            ["dot_kernel"]),
    ("allreduce r.r",      ["AllReduce"]),
    ("copy r.r to host",   ["memcpy kind 2"]),
    ("x += alpha p",       ["daxpy_alpha"]),
    ("p = beta p + r",     ["daypx_beta"]),
]
# kernels that ride along with the step before them
HELPERS = ["reduce", "vector_scalar_multiply"]

def label(it):
    """Assign each GPU op of one iteration to a step, in host order."""
    ops = [(i, g) for i, (_, _, _, g) in enumerate(it) if g]
    out, s = [], 0
    for i, g in ops:
        if any(h in g[1] for h in HELPERS):
            out.append((i, g, None))  # helper: joins the next/previous step
            continue
        match = next((j for j in range(s, len(STEPS))
                      if any(k in g[1] for k in STEPS[j][1])), None)
        if match is None:  # not a CG step (on one GPU, NCCL's own work)
            out.append((i, g, "other: " + g[1].split("(")[0][:24]))
            continue
        out.append((i, g, STEPS[match][0]))
        s = match + 1
    # helpers: reduce joins the step before it, vector_scalar_multiply the
    # SpMV after it
    fixed = []
    for n, (i, g, st) in enumerate(out):
        if st is None:
            if "reduce" in g[1]:
                st = out[n - 1][2] if n > 0 else "other: reduce"
            else:
                st = next((x[2] for x in out[n + 1:] if x[2]), "other: helper")
        fixed.append((i, g, st))
    return fixed

def costs(paths):
    """Per-step GPU and host means over every rank in `paths`, the wall and
    GPU-busy time per iteration, and the ranks."""
    ranks = {(i, d): R for i, path in enumerate(paths)
             for d, R in iters.load(path).items()}
    gpu = collections.defaultdict(list)
    host = collections.defaultdict(list)
    wall, busy = [], []
    for d, R in ranks.items():
        # keep iterations with the usual GPU sequence (drops setup or
        # teardown that falls in the window)
        sig = lambda it: tuple(g[1][:24] for _, _, _, g in it if g)
        usual = collections.Counter(map(sig, R["iters"])).most_common(1)[0][0]
        its = [it for it in R["iters"] if sig(it) == usual]
        R["kept"] = len(its)
        for k, it in enumerate(its):
            g = collections.defaultdict(float)
            h = collections.defaultdict(float)
            lab = label(it)
            prev_end = it[0][1] if k == 0 else its[k - 1][-1][2]
            for i, op, st in lab:
                g[st] += (op[3] - op[2]) / 1e3
            last = {}
            for i, op, st in lab:
                last[st] = i
            for st, i in sorted(last.items(), key=lambda kv: kv[1]):
                h[st] += (it[i][2] - prev_end) / 1e3
                prev_end = it[i][2]
            h["wait for r.r"] += (it[-1][2] - prev_end) / 1e3
            for st in set(g) | set(h):
                gpu[st].append(g.get(st, 0.0)); host[st].append(h.get(st, 0.0))
            if k > 0:
                wall.append((it[-1][2] - its[k - 1][-1][2]) / 1e3)
            # GPU busy: union of all ops of this iteration
            iv = sorted((op[2], op[3]) for _, op, _ in lab)
            b, cs, ce = 0, *iv[0]
            for s, e in iv[1:]:
                if s > ce: b += ce - cs; cs, ce = s, e
                else: ce = max(ce, e)
            busy.append((b + ce - cs) / 1e3)
    mean = lambda v: statistics.fmean(v) if v else 0.0
    return ({k: mean(v) for k, v in gpu.items()}, {k: mean(v) for k, v in host.items()},
            mean(wall), mean(busy), ranks)

def nvtx_means(ranks):
    acc = collections.defaultdict(list)
    for R in ranks.values():
        t0 = R["iters"][0][0][1]
        for text, s, e in R["nvtx"]:
            if s >= t0 and text:
                acc[text].append((e - s) / 1e3)
    return {k: statistics.fmean(v) for k, v in acc.items()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--acg", nargs="+", required=True)
    parser.add_argument("--triton", nargs="+", required=True)
    args = parser.parse_args()
    a = costs(args.acg); t = costs(args.triton)
    rows = [s for s, _ in STEPS] + ["halo wait", "wait for r.r"]
    nv = nvtx_means(t[4])
    print(f"{'step':18s} | {'GPU aCG':>8s} {'GPU Tri':>8s} | {'host aCG':>8s} {'host Tri':>8s} {'Tri NVTX':>8s}")
    for s in rows:
        f = lambda d: f"{d[s]:8.1f}" if s in d else f"{'-':>8s}"
        print(f"{s:18s} | {f(a[0])} {f(t[0])} | {f(a[1])} {f(t[1])} {f(nv)}")
    print(f"{'total':18s} | {sum(a[0].values()):8.1f} {sum(t[0].values()):8.1f} | "
          f"{sum(a[1].values()):8.1f} {sum(t[1].values()):8.1f}")
    print("iterations kept per rank: aCG", [R["kept"] for R in a[4].values()],
          "Triton", [R["kept"] for R in t[4].values()])
    print(f"wall per iteration: aCG {a[2]:.1f}  Triton {t[2]:.1f}")
    print(f"GPU busy (any stream) per iteration: aCG {a[3]:.1f}  Triton {t[3]:.1f}")
    print(f"Triton NVTX: iteration {nv['iteration']:.1f}, sum of steps "
          f"{sum(v for k, v in nv.items() if k not in ('iteration', 'solve')):.1f}")
