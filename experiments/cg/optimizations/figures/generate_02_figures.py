#!/usr/bin/env python3
"""Generate publication-quality SVG figures for Optimization #02:
P2P Halo Staging Elision.

Run from repository root:
    python3 experiments/cg/optimizations/figures/generate_02_figures.py

Outputs (vector SVG, suitable for LaTeX, Keynote, PowerPoint, and Markdown):
    - 02_p2p_staging_before_after.svg
    - 02_p2p_staging_h100_results.svg
"""

from __future__ import annotations

import pathlib

OUT_DIR = pathlib.Path(__file__).resolve().parent


def write_architecture_svg() -> None:
    """Data-flow & IR diagram comparing double-copy staging vs zero-copy direct NVLink stores."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 560" width="1080" height="560">
  <defs>
    <style>
      .title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 19px; font-weight: 700; fill: #111827; }
      .subtitle { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 13px; fill: #4b5563; }
      .sec-before { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 15px; font-weight: 700; fill: #991b1b; }
      .sec-after { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 15px; font-weight: 700; fill: #065f46; }
      .label { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 12px; font-weight: 700; fill: #1f2937; }
      .small { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; fill: #374151; }
      .code { font-family: 'DejaVu Sans Mono', monospace; font-size: 10.5px; fill: #111827; }
      .pill { font-family: 'DejaVu Sans Mono', monospace; font-size: 10px; font-weight: 700; fill: #ffffff; }
      .badge { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #ffffff; }
    </style>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
    <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
  </defs>

  <rect width="1080" height="560" fill="#ffffff" rx="10"/>

  <!-- Header -->
  <text x="32" y="36" class="title">Optimization #02: P2P Staging Elision (Zero-Copy Direct NVLink Halo Packing)</text>
  <text x="32" y="56" class="subtitle">Same portable Triton kernel: RDMA keeps local HBM staging for NIC DMA; P2P automatically rewrites packing stores straight to remote NVLink memory</text>

  <!-- ==================== BEFORE PANEL ==================== -->
  <rect x="24" y="74" width="1032" height="222" rx="10" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.5"/>
  <text x="42" y="100" class="sec-before">BEFORE (-p2p-elide-staging) — Double copy through local HBM + 2 barriers + 3 copy/tail loops + 2 SASS spills</text>

  <!-- Box 1: Sparse w -->
  <rect x="42" y="118" width="136" height="106" rx="8" fill="#ffffff" stroke="#ef4444" stroke-width="1.4"/>
  <text x="110" y="142" text-anchor="middle" class="label">Local Vector w</text>
  <text x="110" y="160" text-anchor="middle" class="small">Sparse border rows</text>
  <text x="110" y="179" text-anchor="middle" class="code">w[send_index[k]]</text>
  <text x="110" y="206" text-anchor="middle" class="small" fill="#6b7280">GPU 0 HBM</text>

  <line x1="178" y1="171" x2="206" y2="171" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>

  <!-- Box 2: Local HBM staging buffer -->
  <rect x="210" y="118" width="180" height="106" rx="8" fill="#fff7ed" stroke="#f97316" stroke-width="1.6"/>
  <text x="300" y="140" text-anchor="middle" class="label" fill="#9a3412">Local Staging Buffer</text>
  <text x="300" y="157" text-anchor="middle" class="code">out = arena + SEND</text>
  <rect x="226" y="168" width="148" height="22" rx="4" fill="#ea580c"/>
  <text x="300" y="183" text-anchor="middle" class="pill">1) WRITE to local HBM</text>
  <text x="300" y="209" text-anchor="middle" class="small" fill="#9a3412">Redundant HBM traffic!</text>

  <line x1="390" y1="171" x2="416" y2="171" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>

  <!-- Box 3: Barrier 1 -->
  <rect x="420" y="138" width="96" height="66" rx="7" fill="#7f1d1d"/>
  <text x="468" y="165" text-anchor="middle" class="pill">ttg.barrier</text>
  <text x="468" y="182" text-anchor="middle" class="pill">all</text>
  <text x="468" y="196" text-anchor="middle" class="small" fill="#fecaca">(bar.sync #1)</text>

  <line x1="516" y1="171" x2="542" y2="171" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>

  <!-- Box 4: LowerP2P Copy Loops -->
  <rect x="546" y="118" width="218" height="106" rx="8" fill="#ffffff" stroke="#dc2626" stroke-width="1.6"/>
  <text x="655" y="138" text-anchor="middle" class="label" fill="#991b1b">LowerP2P Copy Loops</text>
  <rect x="560" y="146" width="190" height="20" rx="4" fill="#dc2626"/>
  <text x="655" y="160" text-anchor="middle" class="pill">2) READ local HBM → NVLink</text>
  <text x="655" y="181" text-anchor="middle" class="code">2048×i64 + 8B + 1B loops</text>
  <text x="655" y="198" text-anchor="middle" class="small" fill="#991b1b">+ bar.sync #2 (coop fence)</text>
  <text x="655" y="214" text-anchor="middle" class="small" fill="#991b1b">+ 2 SASS register spills!</text>

  <line x1="764" y1="171" x2="792" y2="171" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>

  <!-- Box 5: Remote Peer Ghost + Signal -->
  <rect x="796" y="118" width="240" height="106" rx="8" fill="#ffffff" stroke="#ef4444" stroke-width="1.4"/>
  <text x="916" y="140" text-anchor="middle" class="label">Peer Ghost Slot + Flag</text>
  <text x="916" y="158" text-anchor="middle" class="code">remote_arena + offset</text>
  <rect x="812" y="168" width="208" height="22" rx="4" fill="#b91c1c"/>
  <text x="916" y="183" text-anchor="middle" class="pill">@first st.release.sys (epoch)</text>
  <text x="916" y="209" text-anchor="middle" class="small" fill="#6b7280">Peer GPU HBM (over NVLink)</text>

  <!-- Summary bar BEFORE -->
  <rect x="42" y="242" width="994" height="40" rx="6" fill="#fee2e2" stroke="#fca5a5"/>
  <text x="58" y="267" class="code" fill="#7f1d1d">H100 sm_90a halo_send_kernel:  PTX = 756 lines  |  bar.sync = 2  |  stores = 25  |  SASS spills = 2</text>
  <rect x="790" y="250" width="234" height="24" rx="12" fill="#dc2626"/>
  <text x="907" y="266" text-anchor="middle" class="badge">Bump 16-GPU P2P: 41.78 µs</text>

  <!-- ==================== AFTER PANEL ==================== -->
  <rect x="24" y="314" width="1032" height="222" rx="10" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5"/>
  <text x="42" y="340" class="sec-after">AFTER (+p2p-elide-staging) — Hoisted remote ptr + direct NVLink packing stores + 1 barrier + 0 SASS spills</text>

  <!-- Box 1: Sparse w -->
  <rect x="42" y="358" width="144" height="106" rx="8" fill="#ffffff" stroke="#10b981" stroke-width="1.4"/>
  <text x="114" y="382" text-anchor="middle" class="label">Local Vector w</text>
  <text x="114" y="400" text-anchor="middle" class="small">Sparse border rows</text>
  <text x="114" y="419" text-anchor="middle" class="code">w[send_index[k]]</text>
  <text x="114" y="446" text-anchor="middle" class="small" fill="#6b7280">GPU 0 HBM</text>

  <line x1="186" y1="411" x2="216" y2="411" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-green)"/>

  <!-- Box 2: Hoisted ptr + alignment select + direct loop -->
  <rect x="220" y="358" width="332" height="106" rx="8" fill="#ffffff" stroke="#059669" stroke-width="1.8"/>
  <text x="386" y="378" text-anchor="middle" class="label" fill="#065f46">Rewritten User Packing Loop (Zero-Copy)</text>
  <text x="386" y="395" text-anchor="middle" class="code">1) Hoist remote_dst = arena_table[peer] + off</text>
  <text x="386" y="410" text-anchor="middle" class="code">2) target = select(aligned8, remote_dst, out)</text>
  <rect x="242" y="419" width="288" height="22" rx="4" fill="#0284c7"/>
  <text x="386" y="434" text-anchor="middle" class="pill">tt.store (target + k), w[rows]  (DIRECT NVLink)</text>
  <text x="386" y="456" text-anchor="middle" class="small" fill="#065f46">Zero local HBM writes/reads on aligned path!</text>

  <line x1="552" y1="411" x2="582" y2="411" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-green)"/>

  <!-- Box 3: Single Barrier -->
  <rect x="586" y="378" width="128" height="66" rx="7" fill="#065f46"/>
  <text x="650" y="405" text-anchor="middle" class="pill">ttg.barrier all</text>
  <text x="650" y="422" text-anchor="middle" class="small" fill="#a7f3d0">ONLY 1 bar.sync 0</text>
  <text x="650" y="436" text-anchor="middle" class="small" fill="#a7f3d0">(theoretical min)</text>

  <line x1="714" y1="411" x2="744" y2="411" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-green)"/>

  <!-- Box 4: Peer Ghost + Signal -->
  <rect x="748" y="358" width="288" height="106" rx="8" fill="#ffffff" stroke="#10b981" stroke-width="1.4"/>
  <text x="892" y="380" text-anchor="middle" class="label" fill="#065f46">Peer Ghost Slot + Signal</text>
  <text x="892" y="397" text-anchor="middle" class="small" fill="#6b7280">Unaligned i8 fallback skipped (not taken)</text>
  <rect x="768" y="407" width="248" height="22" rx="4" fill="#059669"/>
  <text x="892" y="422" text-anchor="middle" class="pill">@first st.release.sys.global.b64</text>
  <text x="892" y="450" text-anchor="middle" class="small" fill="#065f46">Exact PTX release–acquire visibility</text>

  <!-- Summary bar AFTER -->
  <rect x="42" y="482" width="994" height="40" rx="6" fill="#d1fae5" stroke="#6ee7b7"/>
  <text x="58" y="507" class="code" fill="#064e3b">H100 sm_90a halo_send_kernel:  PTX = 506 (-33%)  |  bar.sync = 1  |  stores = 8 (-68%)  |  SASS spills = 0!</text>
  <rect x="772" y="490" width="252" height="24" rx="12" fill="#059669"/>
  <text x="898" y="506" text-anchor="middle" class="badge">Bump 16-GPU P2P: 15.34 µs (2.72×)</text>
</svg>
"""
    (OUT_DIR / "02_p2p_staging_before_after.svg").write_text(svg)


def write_results_svg() -> None:
    """Two-panel chart: (A) P2P halo_send_kernel speedup on 16 & 32 H100s;
    (B) Closing the halo gap against NCCL GIN on 16-GPU Bump_2911."""
    # Panel A: (label, before_us, after_us)
    p2p_kernels = [
        ("Bump BiCG\n(16 H100s)", 49.07, 20.49),
        ("Bump CG\n(16 H100s)", 41.78, 15.34),
        ("Bump BiCG\n(32 H100s)", 19.53, 9.89),
        ("Bump CG\n(32 H100s)", 14.66, 6.69),
        ("Serena BiCG\n(16 H100s)", 13.35, 7.29),
        ("Serena CG\n(16 H100s)", 11.63, 7.12),
    ]

    # Panel B: Total kernels: halo (mean over 16 ranks) on 16-GPU Bump_2911
    # Comparing Aboleth Before vs Aboleth After vs NCCL GIN baseline!
    # Values in us/iter:
    # CG Bump (16 H100s):       Aboleth Before 71.1, Aboleth After 44.4, NCCL GIN 44.1
    # BiCGStab Bump (16 H100s): Aboleth Before 171.9, Aboleth After 101.5, NCCL GIN 100.5
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 470" width="1080" height="470">',
        "  <defs>",
        "    <style>",
        "      .title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 18px; font-weight: 700; fill: #111827; }",
        "      .subtitle { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 12.5px; fill: #4b5563; }",
        "      .panel-title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 14px; font-weight: 700; fill: #1f2937; }",
        "      .axis { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; fill: #4b5563; }",
        "      .lbl { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5px; fill: #1f2937; }",
        "      .val { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10px; font-weight: 700; fill: #111827; }",
        "      .pct { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5px; font-weight: 700; fill: #065f46; }",
        "    </style>",
        "  </defs>",
        '  <rect width="1080" height="470" fill="#ffffff" rx="10"/>',
        '  <text x="28" y="34" class="title">MareNostrum 5 H100 (16 &amp; 32 GPUs): P2P Staging Elision Speedup &amp; Parity with NCCL GIN</text>',
        '  <text x="28" y="53" class="subtitle">Same-node A/B comparison (jobs 50903113 &amp; 50903772, Nsight Systems node-level traces); all runs 100% bitwise identical</text>',
    ]

    # ---- Panel A: Horizontal bar chart of P2P halo_send_kernel ----
    parts.append('  <rect x="24" y="70" width="526" height="378" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    parts.append('  <text x="40" y="96" class="panel-title">(A) P2P halo_send_kernel Latency Before vs. After (µs)</text>')
    parts.append('  <rect x="334" y="84" width="12" height="12" rx="2" fill="#ef4444"/>')
    parts.append('  <text x="350" y="94" class="axis">Before</text>')
    parts.append('  <rect x="404" y="84" width="12" height="12" rx="2" fill="#10b981"/>')
    parts.append('  <text x="420" y="94" class="axis">After (Opt #02)</text>')

    x0 = 132
    w_max = 310
    v_max = 55.0
    for tick in (0, 10, 20, 30, 40, 50):
        gx = x0 + (tick / v_max) * w_max
        parts.append(f'  <line x1="{gx:.1f}" y1="112" x2="{gx:.1f}" y2="404" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{gx:.1f}" y="422" text-anchor="middle" class="axis">{tick}</text>')
    parts.append(f'  <text x="{x0 + w_max/2:.1f}" y="439" text-anchor="middle" class="axis">Mean P2P halo_send_kernel duration (µs, rank 0)</text>')

    for idx, (label, before, after) in enumerate(p2p_kernels):
        cy = 132 + idx * 46
        l1, l2 = label.split("\n")
        parts.append(f'  <text x="{x0 - 8}" y="{cy + 2}" text-anchor="end" class="lbl" font-weight="600">{l1}</text>')
        parts.append(f'  <text x="{x0 - 8}" y="{cy + 15}" text-anchor="end" class="axis">{l2}</text>')

        bw = (before / v_max) * w_max
        aw = (after / v_max) * w_max
        speedup = before / after

        parts.append(f'  <rect x="{x0}" y="{cy - 9}" width="{bw:.1f}" height="13" rx="3" fill="#ef4444"/>')
        parts.append(f'  <text x="{x0 + bw + 5:.1f}" y="{cy + 1}" class="val">{before:.1f}</text>')
        parts.append(f'  <rect x="{x0}" y="{cy + 6}" width="{aw:.1f}" height="13" rx="3" fill="#10b981"/>')
        parts.append(f'  <text x="{x0 + aw + 5:.1f}" y="{cy + 16}" class="val">{after:.1f}</text>')
        parts.append(f'  <text x="536" y="{cy + 10}" text-anchor="end" class="pct">{speedup:.2f}×</text>')

    # ---- Panel B: Closing the Halo Gap vs NCCL GIN (Bump_2911, 16 H100s) ----
    parts.append('  <rect x="566" y="70" width="490" height="378" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    parts.append('  <text x="582" y="96" class="panel-title">(B) Total Halo Kernel Time vs. NCCL GIN (Bump_2911, 16 H100s)</text>')
    # Legend
    parts.append('  <rect x="582" y="108" width="12" height="12" rx="2" fill="#ef4444"/>')
    parts.append('  <text x="598" y="118" class="axis">Aboleth Before</text>')
    parts.append('  <rect x="704" y="108" width="12" height="12" rx="2" fill="#10b981"/>')
    parts.append('  <text x="720" y="118" class="axis">Aboleth + Opt #02</text>')
    parts.append('  <rect x="848" y="108" width="12" height="12" rx="2" fill="#6366f1"/>')
    parts.append('  <text x="864" y="118" class="axis">NCCL GIN</text>')

    bx0 = 622
    by_base = 382
    h_max = 226
    y_max = 190.0
    for tick in (0, 40, 80, 120, 160):
        gy = by_base - (tick / y_max) * h_max
        parts.append(f'  <line x1="{bx0}" y1="{gy:.1f}" x2="1038" y2="{gy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{bx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{tick}</text>')
    parts.append(f'  <line x1="{bx0}" y1="{by_base}" x2="1038" y2="{by_base}" stroke="#9ca3af"/>')
    parts.append('  <text x="584" y="272" text-anchor="middle" class="axis" transform="rotate(-90 584 272)">Total kernels: halo (µs/iter, mean over 16 ranks)</text>')

    groups = [
        ("CG Bump_2911 (16 H100s)", 656, [(71.1, "#ef4444"), (44.4, "#10b981"), (44.1, "#6366f1")], "-37.6% (parity!)"),
        ("BiCGStab Bump_2911 (16 H100s)", 862, [(171.9, "#ef4444"), (101.5, "#10b981"), (100.5, "#6366f1")], "-41.0% (parity!)"),
    ]
    bar_w = 46
    gap = 10
    for gname, gx_start, bars, note in groups:
        for i, (val, color) in enumerate(bars):
            x = gx_start + i * (bar_w + gap)
            bh = (val / y_max) * h_max
            yt = by_base - bh
            parts.append(f'  <rect x="{x}" y="{yt:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{color}"/>')
            parts.append(f'  <text x="{x + bar_w/2:.1f}" y="{yt - 5:.1f}" text-anchor="middle" class="val">{val:.1f}</text>')
        cx = gx_start + (3 * bar_w + 2 * gap) / 2
        parts.append(f'  <text x="{cx:.1f}" y="{by_base + 18}" text-anchor="middle" class="lbl" font-weight="600">{gname}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{by_base + 34}" text-anchor="middle" class="pct">{note}</text>')

    parts.append('  <text x="830" y="439" text-anchor="middle" class="axis">32-GPU BiCGStab wall-time (same nodes): Serena -3.21% (-4.97 µs/it), Queen -1.10%, Bump -0.95%</text>')
    parts.append("</svg>")

    (OUT_DIR / "02_p2p_staging_h100_results.svg").write_text("\n".join(parts) + "\n")


def main() -> None:
    write_architecture_svg()
    write_results_svg()
    print(f"Wrote SVG figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
