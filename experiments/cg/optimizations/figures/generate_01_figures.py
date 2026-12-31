#!/usr/bin/env python3
"""Generate publication-quality SVG figures for Optimization #01:
P2P Release-Store Signal & Wide Inline Stores.

Run from repository root:
    python3 experiments/cg/optimizations/figures/generate_01_figures.py

Outputs (vector SVG, suitable for LaTeX, Keynote, PowerPoint, and Markdown):
    - 01_p2p_protocol_before_after.svg
    - 01_p2p_h100_results.svg
"""

from __future__ import annotations

import pathlib

OUT_DIR = pathlib.Path(__file__).resolve().parent


def write_protocol_svg() -> None:
    """Diagram comparing Before vs After P2P broadcast lowering across 3 NVLink peers."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 560" width="1080" height="560">
  <defs>
    <style>
      .title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 19px; font-weight: 700; fill: #111827; }
      .subtitle { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 13px; fill: #4b5563; }
      .sec-before { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 15px; font-weight: 700; fill: #991b1b; }
      .sec-after { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 15px; font-weight: 700; fill: #065f46; }
      .label { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 12px; font-weight: 600; fill: #1f2937; }
      .small { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; fill: #374151; }
      .code { font-family: 'DejaVu Sans Mono', monospace; font-size: 10.5px; fill: #111827; }
      .badge-red { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #ffffff; }
      .badge-green { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #ffffff; }
      .pill { font-family: 'DejaVu Sans Mono', monospace; font-size: 10px; font-weight: 700; fill: #ffffff; }
    </style>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
    <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
    <marker id="arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#6b7280"/>
    </marker>
  </defs>

  <rect width="1080" height="560" fill="#ffffff" rx="10"/>

  <!-- Header -->
  <text x="32" y="36" class="title">Optimization #01: P2P Broadcast Lowering (Leader GPU 0 → 3 NVLink Peers)</text>
  <text x="32" y="56" class="subtitle">Replacing NVLink atomic RMW exchanges + per-peer bar.sync and 32-bit inline payload splits with one-way st.release.sys + 64-bit stores</text>

  <!-- ==================== BEFORE PANEL ==================== -->
  <rect x="24" y="74" width="1032" height="222" rx="10" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.5"/>
  <text x="42" y="100" class="sec-before">BEFORE (-p2p-release-store,-p2p-wide-inline) — Serialized NVLink round-trips + 3× bar.sync + 12× i32 stores</text>

  <!-- Leader box BEFORE -->
  <rect x="42" y="114" width="130" height="114" rx="8" fill="#ffffff" stroke="#ef4444" stroke-width="1.5"/>
  <text x="107" y="138" text-anchor="middle" class="label">Node Leader</text>
  <text x="107" y="155" text-anchor="middle" class="small">GPU 0 (1 warp)</text>
  <text x="107" y="176" text-anchor="middle" class="code">put_inline(2×f64)</text>
  <text x="107" y="192" text-anchor="middle" class="code">signal(epoch)</text>
  <text x="107" y="213" text-anchor="middle" class="small" fill="#991b1b">for peer in (1,2,3)</text>

  <!-- Peer 1 sequence BEFORE -->
  <rect x="196" y="114" width="256" height="114" rx="7" fill="#ffffff" stroke="#f87171" stroke-width="1.2"/>
  <text x="208" y="132" class="label" fill="#991b1b">Peer 1 (GPU 1)</text>
  <rect x="208" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="234" y="155" text-anchor="middle" class="pill">st.b32</text>
  <rect x="264" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="290" y="155" text-anchor="middle" class="pill">st.b32</text>
  <rect x="320" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="346" y="155" text-anchor="middle" class="pill">st.b32</text>
  <rect x="376" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="402" y="155" text-anchor="middle" class="pill">st.b32</text>

  <rect x="208" y="168" width="144" height="24" rx="4" fill="#dc2626"/>
  <text x="280" y="184" text-anchor="middle" class="pill">atom.release.sys.exch</text>
  <rect x="358" y="168" width="84" height="24" rx="4" fill="#7f1d1d"/>
  <text x="400" y="184" text-anchor="middle" class="pill">bar.sync 0</text>
  <text x="208" y="208" class="small" fill="#991b1b">Stalls for NVLink reply + smem bcast</text>
  <text x="208" y="221" class="small" fill="#6b7280">Old flag value discarded!</text>

  <!-- Arrow 1->2 -->
  <line x1="452" y1="171" x2="474" y2="171" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>

  <!-- Peer 2 sequence BEFORE -->
  <rect x="478" y="114" width="256" height="114" rx="7" fill="#ffffff" stroke="#f87171" stroke-width="1.2"/>
  <text x="490" y="132" class="label" fill="#991b1b">Peer 2 (GPU 2)</text>
  <rect x="490" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="516" y="155" text-anchor="middle" class="pill">st.b32</text>
  <rect x="546" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="572" y="155" text-anchor="middle" class="pill">st.b32</text>
  <rect x="602" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="628" y="155" text-anchor="middle" class="pill">st.b32</text>
  <rect x="658" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="684" y="155" text-anchor="middle" class="pill">st.b32</text>

  <rect x="490" y="168" width="144" height="24" rx="4" fill="#dc2626"/>
  <text x="562" y="184" text-anchor="middle" class="pill">atom.release.sys.exch</text>
  <rect x="640" y="168" width="84" height="24" rx="4" fill="#7f1d1d"/>
  <text x="682" y="184" text-anchor="middle" class="pill">bar.sync 0</text>
  <text x="490" y="208" class="small" fill="#991b1b">Waits for Peer 1 reply before starting</text>
  <text x="490" y="221" class="small" fill="#6b7280">2nd NVLink round-trip + CTA barrier</text>

  <!-- Arrow 2->3 -->
  <line x1="734" y1="171" x2="756" y2="171" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>

  <!-- Peer 3 sequence BEFORE -->
  <rect x="760" y="114" width="276" height="114" rx="7" fill="#ffffff" stroke="#f87171" stroke-width="1.2"/>
  <text x="772" y="132" class="label" fill="#991b1b">Peer 3 (GPU 3)</text>
  <rect x="772" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="798" y="155" text-anchor="middle" class="pill">st.b32</text>
  <rect x="828" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="854" y="155" text-anchor="middle" class="pill">st.b32</text>
  <rect x="884" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="910" y="155" text-anchor="middle" class="pill">st.b32</text>
  <rect x="940" y="140" width="52" height="22" rx="4" fill="#f97316"/>
  <text x="966" y="155" text-anchor="middle" class="pill">st.b32</text>

  <rect x="772" y="168" width="144" height="24" rx="4" fill="#dc2626"/>
  <text x="844" y="184" text-anchor="middle" class="pill">atom.release.sys.exch</text>
  <rect x="922" y="168" width="84" height="24" rx="4" fill="#7f1d1d"/>
  <text x="964" y="184" text-anchor="middle" class="pill">bar.sync 0</text>
  <text x="772" y="208" class="small" fill="#991b1b">3rd NVLink round-trip + CTA barrier</text>
  <text x="772" y="221" class="small" fill="#6b7280">Total: 12× st.b32 + 3× atom + 3× bar</text>

  <!-- Summary bar BEFORE -->
  <rect x="42" y="242" width="994" height="40" rx="6" fill="#fee2e2" stroke="#fca5a5"/>
  <text x="58" y="267" class="code" fill="#7f1d1d">H100 sm_90a scorecard (allreduce2_broadcast_kernel):  atom.* = 3   |   bar.sync = 3   |   st.release.sys = 0   |   scalar stores = 13</text>
  <rect x="858" y="250" width="166" height="24" rx="12" fill="#dc2626"/>
  <text x="941" y="266" text-anchor="middle" class="badge-red">8.22 – 8.90 µs / call</text>

  <!-- ==================== AFTER PANEL ==================== -->
  <rect x="24" y="314" width="1032" height="222" rx="10" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5"/>
  <text x="42" y="340" class="sec-after">AFTER (+p2p-release-store,+p2p-wide-inline) — One-way posted st.release.sys + 0 barriers + 6× i64 stores</text>

  <!-- Leader box AFTER -->
  <rect x="42" y="354" width="130" height="114" rx="8" fill="#ffffff" stroke="#10b981" stroke-width="1.5"/>
  <text x="107" y="378" text-anchor="middle" class="label">Node Leader</text>
  <text x="107" y="395" text-anchor="middle" class="small">GPU 0 (lane 0)</text>
  <text x="107" y="416" text-anchor="middle" class="code">store64 (×2)</text>
  <text x="107" y="432" text-anchor="middle" class="code">releaseStore64</text>
  <text x="107" y="453" text-anchor="middle" class="small" fill="#065f46">same thread order</text>

  <!-- Peer 1 AFTER -->
  <rect x="196" y="354" width="246" height="114" rx="7" fill="#ffffff" stroke="#34d399" stroke-width="1.2"/>
  <text x="208" y="372" class="label" fill="#065f46">Peer 1 (GPU 1)</text>
  <rect x="208" y="382" width="104" height="22" rx="4" fill="#0284c7"/>
  <text x="260" y="397" text-anchor="middle" class="pill">st.global.b64</text>
  <rect x="318" y="382" width="104" height="22" rx="4" fill="#0284c7"/>
  <text x="370" y="397" text-anchor="middle" class="pill">st.global.b64</text>
  <rect x="208" y="410" width="214" height="24" rx="4" fill="#059669"/>
  <text x="315" y="426" text-anchor="middle" class="pill">@first st.release.sys.global.b64</text>
  <text x="208" y="450" class="small" fill="#065f46">Posted fire-and-forget (no reply)</text>
  <text x="208" y="462" class="small" fill="#6b7280">Zero bar.sync, zero smem traffic</text>

  <!-- Arrow 1->2 AFTER -->
  <line x1="442" y1="411" x2="464" y2="411" stroke="#059669" stroke-width="2" marker-end="url(#arr-green)"/>

  <!-- Peer 2 AFTER -->
  <rect x="468" y="354" width="246" height="114" rx="7" fill="#ffffff" stroke="#34d399" stroke-width="1.2"/>
  <text x="480" y="372" class="label" fill="#065f46">Peer 2 (GPU 2)</text>
  <rect x="480" y="382" width="104" height="22" rx="4" fill="#0284c7"/>
  <text x="532" y="397" text-anchor="middle" class="pill">st.global.b64</text>
  <rect x="590" y="382" width="104" height="22" rx="4" fill="#0284c7"/>
  <text x="642" y="397" text-anchor="middle" class="pill">st.global.b64</text>
  <rect x="480" y="410" width="214" height="24" rx="4" fill="#059669"/>
  <text x="587" y="426" text-anchor="middle" class="pill">@first st.release.sys.global.b64</text>
  <text x="480" y="450" class="small" fill="#065f46">Exact PTX release-acquire ordering</text>
  <text x="480" y="462" class="small" fill="#6b7280">Paired with peer ld.acquire.sys</text>

  <!-- Arrow 2->3 AFTER -->
  <line x1="714" y1="411" x2="736" y2="411" stroke="#059669" stroke-width="2" marker-end="url(#arr-green)"/>

  <!-- Peer 3 AFTER -->
  <rect x="740" y="354" width="296" height="114" rx="7" fill="#ffffff" stroke="#34d399" stroke-width="1.2"/>
  <text x="752" y="372" class="label" fill="#065f46">Peer 3 (GPU 3)</text>
  <rect x="752" y="382" width="104" height="22" rx="4" fill="#0284c7"/>
  <text x="804" y="397" text-anchor="middle" class="pill">st.global.b64</text>
  <rect x="862" y="382" width="104" height="22" rx="4" fill="#0284c7"/>
  <text x="914" y="397" text-anchor="middle" class="pill">st.global.b64</text>
  <rect x="752" y="410" width="214" height="24" rx="4" fill="#059669"/>
  <text x="859" y="426" text-anchor="middle" class="pill">@first st.release.sys.global.b64</text>
  <text x="752" y="450" class="small" fill="#065f46">2× fewer payload stores (6 vs 12)</text>
  <text x="752" y="462" class="small" fill="#6b7280">Safe fallback to i32 on unaligned ptrs</text>

  <!-- Summary bar AFTER -->
  <rect x="42" y="482" width="994" height="40" rx="6" fill="#d1fae5" stroke="#6ee7b7"/>
  <text x="58" y="507" class="code" fill="#064e3b">H100 sm_90a scorecard (allreduce2_broadcast_kernel):  atom.* = 0   |   bar.sync = 0   |   st.release.sys = 3   |   scalar stores = 7</text>
  <rect x="838" y="490" width="186" height="24" rx="12" fill="#059669"/>
  <text x="931" y="506" text-anchor="middle" class="badge-green">6.65 – 7.55 µs (-15% to -20%)</text>
</svg>
"""
    (OUT_DIR / "01_p2p_protocol_before_after.svg").write_text(svg)


def write_results_svg() -> None:
    """Two-panel chart: (A) 32-GPU H100 kernel latency before vs after; (B) 32-GPU Serena ablation."""
    # Panel A data: (label, before_us, after_us)
    kernels = [
        ("CG broadcast\n(rank 0, 3 peers)", 8.22, 6.65),
        ("BiCG broadcast\n(rank 0, 3 peers)", 8.90, 7.55),
        ("CG halo_send\n(P2P, iter 100)", 6.80, 5.30),
        ("CG gather\n(rank 1, 1 peer)", 3.85, 3.26),
        ("BiCG gather\n(rank 1, 1 peer)", 3.76, 3.24),
    ]
    # Panel B data: 32-GPU H100 Serena ablation (delta in us/iter relative to baseline)
    # Show speedup (us/iter saved, positive = faster)
    ablation = [
        ("CG Serena\n(+wide-inline)", 0.61, "#0284c7", "-0.81%"),
        ("CG Serena\n(+release-store)", 0.87, "#10b981", "-1.15%"),
        ("CG Serena\n(Both combined)", 1.46, "#065f46", "-1.93%"),
        ("BiCG Serena\n(+wide-inline)", 1.12, "#0284c7", "-0.71%"),
        ("BiCG Serena\n(+release-store)", 3.15, "#10b981", "-2.00%"),
        ("BiCG Serena\n(Both combined)", 2.83, "#065f46", "-1.80%"),
    ]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 460" width="1080" height="460">',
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
        '  <rect width="1080" height="460" fill="#ffffff" rx="10"/>',
        '  <text x="28" y="34" class="title">MareNostrum 5 H100 (32 GPUs, 8 Nodes, Serena): Kernel Latency &amp; End-to-End Ablation</text>',
        '  <text x="28" y="53" class="subtitle">Same-node A/B comparison (job 50890360), 10,000 CG / 1,000 BiCGStab-rr iterations; all runs 100% bitwise identical</text>',
    ]

    # ---- Panel A: Horizontal grouped bar chart (x: 28..525, y: 74..434) ----
    parts.append('  <rect x="24" y="70" width="510" height="368" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    parts.append('  <text x="40" y="96" class="panel-title">(A) P2P Kernel Latency Before vs. After (Nsight Systems, µs)</text>')
    # Legend
    parts.append('  <rect x="330" y="84" width="12" height="12" rx="2" fill="#ef4444"/>')
    parts.append('  <text x="346" y="94" class="axis">Before</text>')
    parts.append('  <rect x="405" y="84" width="12" height="12" rx="2" fill="#10b981"/>')
    parts.append('  <text x="421" y="94" class="axis">After (Opt #01)</text>')

    x0 = 156
    w_max = 280
    v_max = 10.0
    # Grid lines
    for tick in (0, 2, 4, 6, 8, 10):
        gx = x0 + (tick / v_max) * w_max
        parts.append(f'  <line x1="{gx:.1f}" y1="112" x2="{gx:.1f}" y2="394" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{gx:.1f}" y="412" text-anchor="middle" class="axis">{tick}</text>')
    parts.append(f'  <text x="{x0 + w_max/2:.1f}" y="429" text-anchor="middle" class="axis">Mean kernel duration (µs)</text>')

    for idx, (label, before, after) in enumerate(kernels):
        cy = 136 + idx * 54
        line1, line2 = label.split("\n")
        parts.append(f'  <text x="{x0 - 8}" y="{cy + 2}" text-anchor="end" class="lbl" font-weight="600">{line1}</text>')
        parts.append(f'  <text x="{x0 - 8}" y="{cy + 16}" text-anchor="end" class="axis">{line2}</text>')

        bw = (before / v_max) * w_max
        aw = (after / v_max) * w_max
        pct = (after - before) / before * 100.0

        parts.append(f'  <rect x="{x0}" y="{cy - 10}" width="{bw:.1f}" height="15" rx="3" fill="#ef4444"/>')
        parts.append(f'  <text x="{x0 + bw + 5:.1f}" y="{cy + 1}" class="val">{before:.2f}</text>')

        parts.append(f'  <rect x="{x0}" y="{cy + 8}" width="{aw:.1f}" height="15" rx="3" fill="#10b981"/>')
        parts.append(f'  <text x="{x0 + aw + 5:.1f}" y="{cy + 19}" class="val">{after:.2f}</text>')
        parts.append(f'  <text x="520" y="{cy + 12}" text-anchor="end" class="pct">{pct:+.1f}%</text>')

    # ---- Panel B: Vertical ablation chart (x: 550..1056, y: 70..438) ----
    parts.append('  <rect x="550" y="70" width="506" height="368" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    parts.append('  <text x="566" y="96" class="panel-title">(B) 32-GPU Serena Wall-Time Reduction Ablation (µs/iter saved)</text>')

    bx0 = 602
    by_base = 356
    h_max = 220
    s_max = 3.5
    # Horizontal grid
    for tick in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        gy = by_base - (tick / s_max) * h_max
        parts.append(f'  <line x1="{bx0}" y1="{gy:.1f}" x2="1036" y2="{gy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{bx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{tick:.1f}</text>')
    parts.append(f'  <line x1="{bx0}" y1="{by_base}" x2="1036" y2="{by_base}" stroke="#9ca3af"/>')
    parts.append('  <text x="568" y="246" text-anchor="middle" class="axis" transform="rotate(-90 568 246)">Wall-time saved (µs/iter)</text>')

    # Group separator between CG and BiCGStab
    parts.append('  <line x1="818" y1="120" x2="818" y2="394" stroke="#d1d5db" stroke-dasharray="4,4"/>')
    parts.append('  <text x="712" y="124" text-anchor="middle" class="lbl" font-weight="700">CG (75.68 → 74.22 µs/it)</text>')
    parts.append('  <text x="928" y="124" text-anchor="middle" class="lbl" font-weight="700">BiCGStab -rr (157.72 → 154.89 µs/it)</text>')

    xs = [632, 696, 760, 846, 910, 974]
    bar_w = 42
    for x, (label, saved, color, pct_str) in zip(xs, ablation):
        bh = (saved / s_max) * h_max
        y_top = by_base - bh
        parts.append(f'  <rect x="{x}" y="{y_top:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{color}"/>')
        parts.append(f'  <text x="{x + bar_w/2:.1f}" y="{y_top - 16:.1f}" text-anchor="middle" class="val">-{saved:.2f} µs</text>')
        parts.append(f'  <text x="{x + bar_w/2:.1f}" y="{y_top - 4:.1f}" text-anchor="middle" class="pct">{pct_str}</text>')
        _, l2 = label.split("\n")
        parts.append(f'  <text x="{x + bar_w/2:.1f}" y="{by_base + 16}" text-anchor="middle" class="axis">{l2.strip("()")}</text>')

    parts.append('  <text x="803" y="429" text-anchor="middle" class="axis">Pass configuration enabled relative to baseline (-p2p-release-store,-p2p-wide-inline)</text>')
    parts.append("</svg>")

    (OUT_DIR / "01_p2p_h100_results.svg").write_text("\n".join(parts) + "\n")


def main() -> None:
    write_protocol_svg()
    write_results_svg()
    print(f"Wrote SVG figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
