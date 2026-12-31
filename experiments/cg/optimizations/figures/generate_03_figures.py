#!/usr/bin/env python3
"""Generate publication-quality SVG figures for Optimization #03:
P2P Shared-Fence Fan-Out.

Run from repository root:
    python3 experiments/cg/optimizations/figures/generate_03_figures.py

Outputs (vector SVG, suitable for LaTeX, Keynote, PowerPoint, and Markdown):
    - 03_p2p_shared_fence_before_after.svg
    - 03_p2p_shared_fence_results.svg
"""

from __future__ import annotations

import pathlib

OUT_DIR = pathlib.Path(__file__).resolve().parent


def write_protocol_svg() -> None:
    """Diagram comparing 3 sequential st.release.sys drains vs 1 shared fence.acq_rel.sys + 3 st.relaxed.sys."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 540" width="1080" height="540">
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

  <rect width="1080" height="540" fill="#ffffff" rx="10"/>

  <!-- Header -->
  <text x="32" y="36" class="title">Optimization #03: P2P Shared-Fence Fan-Out (3 System Drains → 1 Shared Fence)</text>
  <text x="32" y="56" class="subtitle">Fusing consecutive independent P2P submissions in a basic block into 3 phases: parallel payloads → 1 fence.acq_rel.sys → parallel st.relaxed.sys</text>

  <!-- ==================== BEFORE PANEL ==================== -->
  <rect x="24" y="74" width="1032" height="210" rx="10" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.5"/>
  <text x="42" y="100" class="sec-before">BEFORE (-p2p-shared-fence, after Opt #01) — 3 sequential system-scope release drains back-to-back</text>

  <!-- Peer 1 -->
  <rect x="42" y="114" width="298" height="102" rx="8" fill="#ffffff" stroke="#f87171" stroke-width="1.4"/>
  <text x="56" y="133" class="label" fill="#991b1b">Submission 1 (Peer 1)</text>
  <rect x="56" y="142" width="128" height="22" rx="4" fill="#0284c7"/>
  <text x="120" y="157" text-anchor="middle" class="pill">2× st.global.b64</text>
  <rect x="56" y="170" width="268" height="24" rx="4" fill="#dc2626"/>
  <text x="190" y="186" text-anchor="middle" class="pill">@first st.release.sys  [System Drain #1]</text>
  <text x="56" y="209" class="small" fill="#991b1b">Flushes L2/NVLink before Peer 2 starts</text>

  <line x1="340" y1="165" x2="366" y2="165" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>

  <!-- Peer 2 -->
  <rect x="370" y="114" width="298" height="102" rx="8" fill="#ffffff" stroke="#f87171" stroke-width="1.4"/>
  <text x="384" y="133" class="label" fill="#991b1b">Submission 2 (Peer 2)</text>
  <rect x="384" y="142" width="128" height="22" rx="4" fill="#0284c7"/>
  <text x="448" y="157" text-anchor="middle" class="pill">2× st.global.b64</text>
  <rect x="384" y="170" width="268" height="24" rx="4" fill="#dc2626"/>
  <text x="518" y="186" text-anchor="middle" class="pill">@first st.release.sys  [System Drain #2]</text>
  <text x="384" y="209" class="small" fill="#991b1b">2nd sequential system-scope drain</text>

  <line x1="668" y1="165" x2="694" y2="165" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>

  <!-- Peer 3 -->
  <rect x="698" y="114" width="338" height="102" rx="8" fill="#ffffff" stroke="#f87171" stroke-width="1.4"/>
  <text x="712" y="133" class="label" fill="#991b1b">Submission 3 (Peer 3)</text>
  <rect x="712" y="142" width="128" height="22" rx="4" fill="#0284c7"/>
  <text x="776" y="157" text-anchor="middle" class="pill">2× st.global.b64</text>
  <rect x="712" y="170" width="308" height="24" rx="4" fill="#dc2626"/>
  <text x="866" y="186" text-anchor="middle" class="pill">@first st.release.sys  [System Drain #3]</text>
  <text x="712" y="209" class="small" fill="#991b1b">Total latency = 3 × drain latency (sum-of-3)</text>

  <!-- Summary bar BEFORE -->
  <rect x="42" y="230" width="994" height="40" rx="6" fill="#fee2e2" stroke="#fca5a5"/>
  <text x="58" y="255" class="code" fill="#7f1d1d">H100 32-GPU broadcast (after Opt #01):  CG = 6.37 µs   |   BiCGStab = 8.72 µs   |   4×A100 graph = 9.76 µs</text>
  <rect x="854" y="238" width="170" height="24" rx="12" fill="#dc2626"/>
  <text x="939" y="254" text-anchor="middle" class="badge">3× system drains</text>

  <!-- ==================== AFTER PANEL ==================== -->
  <rect x="24" y="304" width="1032" height="212" rx="10" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5"/>
  <text x="42" y="330" class="sec-after">AFTER (+p2p-shared-fence) — All 6 payloads in flight → 1 shared fence.acq_rel.sys → 3 parallel st.relaxed.sys</text>

  <!-- Phase 1: All Payloads -->
  <rect x="42" y="344" width="330" height="104" rx="8" fill="#ffffff" stroke="#0284c7" stroke-width="1.6"/>
  <text x="56" y="363" class="label" fill="#0369a1">Phase 1: All Payload Stores (In Flight)</text>
  <rect x="56" y="372" width="94" height="22" rx="4" fill="#0284c7"/>
  <text x="103" y="387" text-anchor="middle" class="pill">Peer 1 (2×b64)</text>
  <rect x="156" y="372" width="94" height="22" rx="4" fill="#0284c7"/>
  <text x="203" y="387" text-anchor="middle" class="pill">Peer 2 (2×b64)</text>
  <rect x="256" y="372" width="102" height="22" rx="4" fill="#0284c7"/>
  <text x="307" y="387" text-anchor="middle" class="pill">Peer 3 (2×b64)</text>
  <text x="56" y="413" class="small" fill="#0369a1">All 3 NVLink links overlap simultaneously</text>
  <text x="56" y="432" class="small" fill="#6b7280">Zero stalls between peers' data stores</text>

  <line x1="372" y1="396" x2="402" y2="396" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-green)"/>

  <!-- Phase 2: Single Shared Fence -->
  <rect x="406" y="344" width="246" height="104" rx="8" fill="#065f46" stroke="#059669" stroke-width="1.6"/>
  <text x="529" y="366" text-anchor="middle" class="badge">Phase 2: ONE Shared Fence</text>
  <rect x="424" y="378" width="210" height="26" rx="5" fill="#10b981"/>
  <text x="529" y="395" text-anchor="middle" class="pill">@first fence.acq_rel.sys;</text>
  <text x="529" y="422" text-anchor="middle" class="small" fill="#d1fae5">Pays max-of-3 drain ONCE</text>
  <text x="529" y="437" text-anchor="middle" class="small" fill="#a7f3d0">(PTX §8.9 release pattern)</text>

  <line x1="652" y1="396" x2="682" y2="396" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-green)"/>

  <!-- Phase 3: Relaxed Signals -->
  <rect x="686" y="344" width="350" height="104" rx="8" fill="#ffffff" stroke="#10b981" stroke-width="1.6"/>
  <text x="700" y="363" class="label" fill="#065f46">Phase 3: Parallel Relaxed Flag Signals</text>
  <rect x="700" y="372" width="322" height="20" rx="4" fill="#059669"/>
  <text x="861" y="386" text-anchor="middle" class="pill">@first st.relaxed.sys.global.b64 [p1_flag], ep</text>
  <rect x="700" y="396" width="322" height="20" rx="4" fill="#059669"/>
  <text x="861" y="410" text-anchor="middle" class="pill">@first st.relaxed.sys.global.b64 [p2_flag], ep</text>
  <rect x="700" y="420" width="322" height="20" rx="4" fill="#059669"/>
  <text x="861" y="434" text-anchor="middle" class="pill">@first st.relaxed.sys.global.b64 [p3_flag], ep</text>

  <!-- Summary bar AFTER -->
  <rect x="42" y="462" width="994" height="40" rx="6" fill="#d1fae5" stroke="#6ee7b7"/>
  <text x="58" y="487" class="code" fill="#064e3b">H100 32-GPU broadcast (Opt #03):  CG = 3.66 µs (-43%)   |   BiCGStab = 4.37 µs (-50%)   |   4×A100 = 4.64 µs (-52%)</text>
  <rect x="854" y="470" width="170" height="24" rx="12" fill="#059669"/>
  <text x="939" y="486" text-anchor="middle" class="badge">1.74×–2.10× faster!</text>
</svg>
"""
    (OUT_DIR / "03_p2p_shared_fence_before_after.svg").write_text(svg)


def write_results_svg() -> None:
    """Two-panel chart: (A) Full broadcast kernel progression (Baseline -> Opt #01 -> Opt #03);
    (B) 32-GPU H100 end-to-end solver wall-time impact from Opt #03."""
    # Panel A: (label, baseline, opt01, opt03)
    prog = [
        ("4×A100 Graph\nCG bcast", 11.60, 9.76, 4.64),
        ("16×H100\nCG bcast", 8.63, 7.05, 3.87),
        ("16×H100\nBiCG bcast", 9.50, 8.22, 4.50),
        ("32×H100\nCG bcast", 8.22, 6.37, 3.66),
        ("32×H100\nBiCG bcast", 8.90, 8.72, 4.37),
    ]

    # Panel B: 32-GPU end-to-end wall-time savings from Opt #03 alone (us/it saved, pct)
    wall32 = [
        ("CG\nSerena", 2.21, "-2.99%", "73.68→71.47", "#059669"),
        ("CG\nBump_2911", 2.32, "-2.53%", "91.44→89.13", "#059669"),
        ("BiCGStab\nSerena", 4.15, "-2.72%", "152.8→148.6", "#0284c7"),
        ("BiCGStab\nBump_2911", 4.46, "-2.33%", "191.5→187.1", "#0284c7"),
    ]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 470" width="1080" height="470">',
        "  <defs>",
        "    <style>",
        "      .title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 18px; font-weight: 700; fill: #111827; }",
        "      .subtitle { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 12.5px; fill: #4b5563; }",
        "      .panel-title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 14px; font-weight: 700; fill: #1f2937; }",
        "      .axis { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; fill: #4b5563; }",
        "      .lbl { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5px; fill: #1f2937; }",
        "      .val { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.5px; font-weight: 700; fill: #111827; }",
        "      .pct { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5px; font-weight: 700; fill: #065f46; }",
        "    </style>",
        "  </defs>",
        '  <rect width="1080" height="470" fill="#ffffff" rx="10"/>',
        '  <text x="28" y="34" class="title">Optimization #03 (p2p-shared-fence): Broadcast Kernel Progression &amp; 32-GPU H100 Wall-Time Savings</text>',
        '  <text x="28" y="53" class="subtitle">Same-node A/B comparison on MareNostrum 5 H100s (jobs 50906134 &amp; 50906543) + 4×A100 CUDA graph; all runs 100% bitwise SAME</text>',
    ]

    # ---- Panel A: Grouped vertical bars showing full progression ----
    parts.append('  <rect x="24" y="70" width="560" height="378" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    parts.append('  <text x="40" y="96" class="panel-title">(A) 3-Peer P2P Broadcast Kernel Latency Progression (µs)</text>')
    # Legend
    parts.append('  <rect x="40" y="108" width="12" height="12" rx="2" fill="#ef4444"/>')
    parts.append('  <text x="56" y="118" class="axis">Baseline (atom.exch)</text>')
    parts.append('  <rect x="196" y="108" width="12" height="12" rx="2" fill="#f59e0b"/>')
    parts.append('  <text x="212" y="118" class="axis">+Opt #01 (3× st.release)</text>')
    parts.append('  <rect x="372" y="108" width="12" height="12" rx="2" fill="#10b981"/>')
    parts.append('  <text x="388" y="118" class="axis">+Opt #03 (shared fence)</text>')

    ax0 = 76
    ay_base = 378
    h_max = 224
    y_max = 13.0
    for tick in (0, 2, 4, 6, 8, 10, 12):
        gy = ay_base - (tick / y_max) * h_max
        parts.append(f'  <line x1="{ax0}" y1="{gy:.1f}" x2="566" y2="{gy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{ax0 - 8}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{tick}</text>')
    parts.append(f'  <line x1="{ax0}" y1="{ay_base}" x2="566" y2="{ay_base}" stroke="#9ca3af"/>')
    parts.append('  <text x="42" y="266" text-anchor="middle" class="axis" transform="rotate(-90 42 266)">Mean broadcast duration (µs)</text>')

    bar_w = 22
    gap = 4
    group_step = 96
    for gi, (label, b0, b1, b3) in enumerate(prog):
        gx = ax0 + 16 + gi * group_step
        for bi, (val, col) in enumerate(((b0, "#ef4444"), (b1, "#f59e0b"), (b3, "#10b981"))):
            x = gx + bi * (bar_w + gap)
            bh = (val / y_max) * h_max
            yt = ay_base - bh
            parts.append(f'  <rect x="{x}" y="{yt:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            parts.append(f'  <text x="{x + bar_w/2:.1f}" y="{yt - 4:.1f}" text-anchor="middle" class="val">{val:.1f}</text>')
        cx = gx + (3 * bar_w + 2 * gap) / 2
        l1, l2 = label.split("\n")
        parts.append(f'  <text x="{cx:.1f}" y="{ay_base + 16}" text-anchor="middle" class="lbl" font-weight="600">{l1}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ay_base + 30}" text-anchor="middle" class="axis">{l2}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ay_base + 45}" text-anchor="middle" class="pct">{b0/b3:.2f}× total</text>')

    # ---- Panel B: 32-GPU H100 end-to-end wall-time saved by Opt #03 ----
    parts.append('  <rect x="600" y="70" width="456" height="378" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    parts.append('  <text x="616" y="96" class="panel-title">(B) 32-GPU H100 Wall-Time Saved by Opt #03 Alone</text>')

    bx0 = 654
    by_base = 378
    bh_max = 224
    s_max = 5.5
    for tick in (0, 1, 2, 3, 4, 5):
        gy = by_base - (tick / s_max) * bh_max
        parts.append(f'  <line x1="{bx0}" y1="{gy:.1f}" x2="1038" y2="{gy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{bx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{tick}</text>')
    parts.append(f'  <line x1="{bx0}" y1="{by_base}" x2="1038" y2="{by_base}" stroke="#9ca3af"/>')
    parts.append('  <text x="618" y="266" text-anchor="middle" class="axis" transform="rotate(-90 618 266)">End-to-end wall-time saved (µs/iter)</text>')

    w_bar = 54
    w_xs = [682, 774, 866, 958]
    for x, (label, saved, pct_s, range_s, col) in zip(w_xs, wall32):
        bh = (saved / s_max) * bh_max
        yt = by_base - bh
        parts.append(f'  <rect x="{x}" y="{yt:.1f}" width="{w_bar}" height="{bh:.1f}" rx="4" fill="{col}"/>')
        parts.append(f'  <text x="{x + w_bar/2:.1f}" y="{yt - 18:.1f}" text-anchor="middle" class="val">-{saved:.2f} µs/it</text>')
        parts.append(f'  <text x="{x + w_bar/2:.1f}" y="{yt - 5:.1f}" text-anchor="middle" class="pct">{pct_s}</text>')
        l1, l2 = label.split("\n")
        parts.append(f'  <text x="{x + w_bar/2:.1f}" y="{by_base + 16}" text-anchor="middle" class="lbl" font-weight="600">{l1}</text>')
        parts.append(f'  <text x="{x + w_bar/2:.1f}" y="{by_base + 30}" text-anchor="middle" class="axis">{l2}</text>')
        parts.append(f'  <text x="{x + w_bar/2:.1f}" y="{by_base + 45}" text-anchor="middle" class="axis">{range_s}</text>')

    parts.append("</svg>")
    (OUT_DIR / "03_p2p_shared_fence_results.svg").write_text("\n".join(parts) + "\n")


def main() -> None:
    write_protocol_svg()
    write_results_svg()
    print(f"Wrote SVG figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
