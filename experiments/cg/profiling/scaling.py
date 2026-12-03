"""Scaling tables from the MareNostrum 5 runs (mn5/scaling.sbatch).

    python profiling/scaling.py $WORK/results

Reads RESULTS/<matrix>/np<GPUs>/: aCG's log (acg.log) and the Triton
result (triton/result.json) of the timed runs, and the profiles exported to
SQLite (profile/acg.*.sqlite, triton.*.sqlite, triton-nvtx.*.sqlite).
Prints, per matrix, the time per iteration of both solvers with speedups
and the x difference, then the per-iteration breakdown from the profiles
(means over all ranks).
"""
import argparse, json, pathlib, re

import compare
import nvtx_only

SPMV = ["spmv inner", "spmv outer"]
NCCL = ["halo send/recv", "allreduce p.t", "allreduce r.r"]


def acg_time(log):
    text = log.read_text()
    seconds = float(re.search(r"total solver time: ([0-9.]+)", text).group(1))
    iterations = int(re.search(r"total iterations: ([0-9]+)", text).group(1))
    return seconds / iterations * 1e6


def profile(directory):
    """GPU time split into SpMV, other kernels and NCCL, and host time to
    issue an iteration and to wait for r.r, for aCG and Triton (us)."""
    out = {}
    for solver in ["acg", "triton"]:
        files = sorted(map(str, directory.glob(f"{solver}.*.sqlite")))
        if not files:
            continue
        gpu, host, wall, busy, _ = compare.costs(files)
        out[solver] = {
            "wall": wall,
            "spmv": sum(gpu.get(s, 0) for s in SPMV),
            "nccl": sum(gpu.get(s, 0) for s in NCCL),
            "other": sum(v for s, v in gpu.items() if s not in SPMV + NCCL),
            "issue": wall - host.get("wait for r.r", 0),
            "wait": host.get("wait for r.r", 0),
        }
    files = sorted(map(str, directory.glob("triton-nvtx.*.sqlite")))
    if files and "triton" in out:
        nv = nvtx_only.means(files)
        # host times without CUDA tracing, which inflates Triton's
        out["triton"].update(wall=nv["iteration"],
                             issue=nv["iteration"] - nv["wait for r.r"],
                             wait=nv["wait for r.r"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=pathlib.Path)
    parser.add_argument("--json", type=pathlib.Path, help="also write the numbers here")
    args = parser.parse_args()
    everything = {}
    for mdir in sorted(p for p in args.results.iterdir() if p.is_dir()):
        runs = {}
        for d in mdir.glob("np*"):
            g = int(d.name[2:])
            r = {}
            if (d / "acg.log").exists():
                r["acg_us"] = acg_time(d / "acg.log")
            if (d / "triton" / "result.json").exists():
                t = json.loads((d / "triton" / "result.json").read_text())
                r.update(triton_us=t["seconds_per_iteration"] * 1e6,
                         x_difference=t["acg_x_difference"],
                         error_2=t["error_2"])
            r["profile"] = profile(d / "profile")
            runs[g] = r
        everything[mdir.name] = runs

        print(f"\n## {mdir.name}\n")
        print("| GPUs | aCG µs/iter | Triton µs/iter | Triton / aCG | aCG speedup "
              "| Triton speedup | x diff vs aCG |")
        print("|---|---|---|---|---|---|---|")
        base = runs.get(1, {})
        for g in sorted(runs):
            r = runs[g]
            a, t = r.get("acg_us"), r.get("triton_us")
            f = lambda v, fmt: format(v, fmt) if v is not None else "—"
            sa = base.get("acg_us") / a if a and base.get("acg_us") else None
            st = base.get("triton_us") / t if t and base.get("triton_us") else None
            print(f"| {g} | {f(a, '.1f')} | {f(t, '.1f')} | "
                  f"{f(t / a if a and t else None, '.2f')} | {f(sa, '.2f')} | "
                  f"{f(st, '.2f')} | {f(r.get('x_difference'), '.1e')} |")

        print("\nProfiles, µs per iteration (500 iterations, mean over ranks):\n")
        print("| GPUs | Solver | SpMV (GPU) | other kernels (GPU) | NCCL (GPU) "
              "| host: issue | host: wait | iteration |")
        print("|---|---|---|---|---|---|---|---|")
        for g in sorted(runs):
            for solver, p in sorted(runs[g]["profile"].items()):
                print(f"| {g} | {'aCG' if solver == 'acg' else 'Triton'} | "
                      f"{p['spmv']:.0f} | {p['other']:.0f} | {p['nccl']:.0f} | "
                      f"{p['issue']:.0f} | {p['wait']:.0f} | {p['wall']:.0f} |")
    if args.json:
        args.json.write_text(json.dumps(everything, indent=2))


if __name__ == "__main__":
    main()
