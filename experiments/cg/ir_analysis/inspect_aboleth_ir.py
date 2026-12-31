#!/usr/bin/env python3
"""Inspect Aboleth-compiled CG/BiCGStab kernels without reading raw PTX by hand.

Given a dump directory produced by `ir_analysis/dump_local_ir.sh` or
`ir_analysis/profile_dump_aboleth.sbatch` (any directory tree containing `*.ttir`,
`*.ptx`, `*.sass`, and optionally `stdout.log` from
`ABOLETH_DUMP_SCHEDULED_TTIR=1`), this tool provides four views:

  1. Default (scorecard):
       python ir_analysis/inspect_aboleth_ir.py <dump_dir>
     Prints a compact table per communication kernel: target arch, block size,
     detected transport/signal mode, global atomics, bar.sync barriers,
     scf.while spin loops, clock64 reads, system-scope stores/loads, volatile
     loads, scalar WQE stores, and SASS register spills (LDL/STL).

  2. Level 1 — Scheduled TTIR (~35 lines, before RDMA/P2P lowering):
       python ir_analysis/inspect_aboleth_ir.py <dump_dir> --scheduled allreduce2_leaders_kernel

  3. Level 2 — Lowered TTIR (structured MLIR with Python variable names):
       python ir_analysis/inspect_aboleth_ir.py <dump_dir> --lowered allreduce2_broadcast_kernel
       python ir_analysis/inspect_aboleth_ir.py <dump_dir> --lowered halo_send_kernel --full

  4. Level 3 — Raw PTX / SASS (with paths for editor inspection):
       python ir_analysis/inspect_aboleth_ir.py <dump_dir> --ptx allreduce2_leaders_kernel
       python ir_analysis/inspect_aboleth_ir.py <dump_dir> --all   # include non-comm kernels
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

COMM_KERNELS = frozenset({
    "allreduce2_gather_kernel",
    "allreduce2_leaders_kernel",
    "allreduce2_broadcast_kernel",
    "allreduce2_hier_kernel",
    "allreduce2_all_kernel",
    "allreduce2_butterfly_kernel",
    "halo_send_kernel",
    "halo_wait_kernel",
    "reduce_gather_kernel",
    "reduce_leaders_kernel",
    "reduce_broadcast_kernel",
    "reduce_hier_kernel",
    "reduce_all_kernel",
    "reduce_butterfly_kernel",
})

INTERESTING_TTIR = (
    "aboleth.",
    "atomic",
    "barrier",
    "bar.sync",
    "scf.while",
    "scf.for",
    "scf.if",
    "inline_asm",
    "tt.store",
    "release",
    "acquire",
    "sys",
    "clock64",
)


def find_ptx_files(root: str) -> list[str]:
    paths: list[str] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            if fn.endswith(".ptx"):
                paths.append(os.path.join(dirpath, fn))
    return sorted(paths)


def detect_transport(ptx: str, ttir: str, st_sys: int, ld_sys: int) -> str:
    if "285212672" in ptx:  # 0x11000000 = MLX5_OPCODE_ATOMIC_CS (be32)
        return "RDMA(CAS)"
    if "ld.global.nc.b64" in ptx and "st.relaxed.sys.global" in ptx:
        return "RDMA(WR)"
    if "atomic_rmw exch, release, sys" in ttir or "atom.global.sys" in ptx:
        return "P2P(EXCH)"
    if st_sys > 0 or ld_sys > 0:
        return "P2P"
    return "local"


def summarize(root: str, ptx_path: str) -> dict:
    name = os.path.basename(ptx_path)[:-4]
    d = os.path.dirname(ptx_path)
    ptx = open(ptx_path).read()
    ttir_path = os.path.join(d, f"{name}.ttir")
    sass_path = os.path.join(d, f"{name}.sass")
    ttir = open(ttir_path).read() if os.path.exists(ttir_path) else ""
    sass = open(sass_path).read() if os.path.exists(sass_path) else ""

    lines = [l.strip() for l in ptx.splitlines()
             if l.strip() and not l.strip().startswith("//")]
    target = next((l.split()[-1] for l in lines if l.startswith(".target")), "?")
    ntid = next((l.split()[-1] for l in lines if l.startswith(".reqntid")), "?")
    atoms = sum(1 for l in lines if "atom." in l)
    bars = sum(1 for l in lines if l.startswith("bar.sync"))
    clocks = sum(1 for l in lines if "%clock64" in l)
    st_sys = sum(1 for l in lines if re.search(r"st\..*\.sys", l))
    ld_sys = sum(1 for l in lines if re.search(r"ld\..*\.sys", l))
    ld_vol = sum(1 for l in lines if "ld.volatile" in l)
    wqe_st = sum(1 for l in lines if re.search(r"@%p\d+ st\.global\.b(32|64)", l))
    whiles = ttir.count("scf.while")
    spills = len(re.findall(r"\b(LDL|STL)\b", sass))
    transport = detect_transport(ptx, ttir, st_sys, ld_sys)

    rel_parent = os.path.relpath(os.path.dirname(d), root)
    if rel_parent == ".":
        rel_parent = os.path.basename(os.path.abspath(root))
    return {
        "group": rel_parent,
        "hash": os.path.basename(d)[:8],
        "name": name,
        "arch": target,
        "ntid": ntid,
        "transport": transport,
        "ptx_lines": len(lines),
        "atoms": atoms,
        "bars": bars,
        "whiles": whiles,
        "clocks": clocks,
        "st_sys": st_sys,
        "ld_sys": ld_sys,
        "ld_vol": ld_vol,
        "wqe_st": wqe_st,
        "spills": spills,
        "dir": d,
        "ptx_path": ptx_path,
        "ttir_path": ttir_path,
        "sass_path": sass_path,
    }


def print_scorecard(rows: list[dict], show_paths: bool) -> None:
    if not rows:
        print("No matching dumped kernels found.", file=sys.stderr)
        return
    hdr = (f"{'group':24s} {'kernel':28s} {'arch':6s} {'ntid':4s} "
           f"{'transport':10s} {'ptx':4s} {'atm':3s} {'bar':3s} {'whl':3s} "
           f"{'clk':3s} {'stS':3s} {'ldS':3s} {'ldV':3s} {'stW':3s} {'spl':3s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        grp = r["group"][-24:]
        print(f"{grp:24s} {r['name']:28s} {r['arch']:6s} {r['ntid']:4s} "
              f"{r['transport']:10s} {r['ptx_lines']:4d} {r['atoms']:3d} "
              f"{r['bars']:3d} {r['whiles']:3d} {r['clocks']:3d} "
              f"{r['st_sys']:3d} {r['ld_sys']:3d} {r['ld_vol']:3d} "
              f"{r['wqe_st']:3d} {r['spills']:3d}")
        if show_paths:
            print(f"    dir: {r['dir']}")
    print(
        "\nColumns: atm=atom.*, bar=bar.sync, whl=scf.while spin loops, "
        "clk=%clock64, stS/ldS=sys-scope st/ld, ldV=ld.volatile, "
        "stW=predicated scalar WQE stores, spl=SASS LDL/STL spills."
    )


def print_scheduled(root: str, kernel: str, limit: int) -> None:
    logs = sorted(glob.glob(os.path.join(root, "**", "stdout.log"), recursive=True))
    if not logs:
        print(f"No stdout.log found under {root} (set ABOLETH_DUMP_SCHEDULED_TTIR=1).",
              file=sys.stderr)
        return
    shown = 0
    seen_bodies: set[str] = set()
    for log in logs:
        text = open(log).read()
        for mod in text.split("module {")[1:]:
            if f"@{kernel}(" not in mod:
                continue
            end = mod.find("\n}\n")
            body = "module {" + (mod[:end + 3] if end != -1 else mod)
            if body in seen_bodies:
                continue
            seen_bodies.add(body)
            rel = os.path.relpath(log, root)
            print(f"=== SCHEDULED TTIR: @{kernel} ({rel}) ===")
            print(body)
            shown += 1
            if shown >= limit:
                return
    if shown == 0:
        print(f"Kernel @{kernel} not found in any stdout.log under {root}.",
              file=sys.stderr)


def print_lowered(rows: list[dict], kernel: str, full: bool, limit: int) -> None:
    matches = [r for r in rows if r["name"] == kernel]
    if not matches:
        print(f"Kernel {kernel} not found.", file=sys.stderr)
        return
    for r in matches[:limit]:
        print(f"=== LOWERED TTIR: {r['name']} [{r['transport']}] ({r['ttir_path']}) ===")
        if not os.path.exists(r["ttir_path"]):
            print("  (missing .ttir file)")
            continue
        with open(r["ttir_path"]) as f:
            for i, line in enumerate(f, 1):
                if full:
                    print(f"{i:4d}: {line}", end="")
                else:
                    s = line.strip()
                    if s.startswith("#loc"):
                        continue
                    if any(tok in s for tok in INTERESTING_TTIR):
                        print(f"  L{i:4d}: {s}")


def print_ptx(rows: list[dict], kernel: str, full: bool, limit: int) -> None:
    matches = [r for r in rows if r["name"] == kernel]
    if not matches:
        print(f"Kernel {kernel} not found.", file=sys.stderr)
        return
    for r in matches[:limit]:
        print(f"=== PTX: {r['name']} [{r['transport']}] ({r['ptx_path']}) ===")
        with open(r["ptx_path"]) as f:
            for i, line in enumerate(f, 1):
                if line.startswith("\t.section\t.debug"):
                    break
                if full:
                    print(f"{i:4d}: {line}", end="")
                else:
                    s = line.strip()
                    if any(k in s for k in (
                        "$L__BB", "atom.", "bar.sync", "st.global", "st.relaxed.sys",
                        "st.release.", "ld.acquire.sys", "ld.volatile", "clock64",
                        "285212672", "bra ",
                    )):
                        print(f"  L{i:4d}: {s}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump_dir", help="Directory containing Triton/Aboleth kernel dumps")
    ap.add_argument("--all", action="store_true",
                    help="Include non-communication kernels (SpMV, updates, dots)")
    ap.add_argument("--paths", action="store_true",
                    help="Print full dump directory path under each scorecard row")
    ap.add_argument("--no-dedup", action="store_true",
                    help="Do not deduplicate identical kernel variants within a group")
    ap.add_argument("--scheduled", metavar="KERNEL",
                    help="Print Scheduled TTIR (Level 1) for KERNEL from stdout.log")
    ap.add_argument("--lowered", metavar="KERNEL",
                    help="Print Lowered TTIR (Level 2) for KERNEL")
    ap.add_argument("--ptx", metavar="KERNEL",
                    help="Print key PTX instructions (Level 3) for KERNEL")
    ap.add_argument("--full", action="store_true",
                    help="Print the complete Lowered TTIR or PTX (not just comm/sync lines)")
    ap.add_argument("--limit", type=int, default=2,
                    help="Max variants to print for --scheduled/--lowered/--ptx (default 2)")
    args = ap.parse_args()

    if args.scheduled:
        print_scheduled(args.dump_dir, args.scheduled, args.limit)
        return

    rows: list[dict] = []
    seen: set[tuple] = set()
    for ptx_path in find_ptx_files(args.dump_dir):
        name = os.path.basename(ptx_path)[:-4]
        if not args.all and not args.lowered and not args.ptx and name not in COMM_KERNELS:
            continue
        r = summarize(args.dump_dir, ptx_path)
        sig = (r["group"], r["name"], r["transport"], r["ptx_lines"],
               r["atoms"], r["whiles"], r["st_sys"], r["ld_sys"])
        if not args.no_dedup and sig in seen:
            continue
        seen.add(sig)
        rows.append(r)

    if args.lowered:
        print_lowered(rows, args.lowered, args.full, args.limit)
    elif args.ptx:
        print_ptx(rows, args.ptx, args.full, args.limit)
    else:
        print_scorecard(rows, args.paths)


if __name__ == "__main__":
    main()
