#!/usr/bin/env python3
"""Generate publication-quality SVG figures for Optimization #04:
RDMA Lazy Cumulative CQE Polling for Inline Sends (rdma-lazy-inline-cqe).

Run from repository root:
    python3 experiments/cg/optimizations/figures/generate_04_figures.py

Outputs (vector SVG, suitable for LaTeX, Keynote, PowerPoint, and Markdown):
    - 04_rdma_lazy_cqe_before_after.svg
    - 04_rdma_lazy_cqe_results.svg
"""

from __future__ import annotations

import pathlib

OUT_DIR = pathlib.Path(__file__).resolve().parent


def write_protocol_svg() -> None:
    """Diagram comparing eager per-round CQE polling vs lazy cumulative CQE polling + cq_producer ticket."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 620" width="1120" height="620">
  <defs>
    <style>
      .title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 19px; font-weight: 700; fill: #111827; }
      .subtitle { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 13px; fill: #4b5563; }
      .sec-before { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 15px; font-weight: 700; fill: #991b1b; }
      .sec-after { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 15px; font-weight: 700; fill: #065f46; }
      .sec-proto { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 14px; font-weight: 700; fill: #1e3a8a; }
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
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
    </marker>
  </defs>

  <rect width="1120" height="620" fill="#ffffff" rx="10"/>

  <!-- Header -->
  <text x="28" y="34" class="title">Optimization #04: RDMA Lazy Cumulative CQE Polling for Inline Sends</text>
  <text x="28" y="54" class="subtitle">Inline payloads live inside the WQE (no DMA source buffer): elide 63/64 CQE requests &amp; polls, serialize mixed endpoints via cq_producer (word 5)</text>

  <!-- ==================== BEFORE PANEL ==================== -->
  <rect x="24" y="70" width="1072" height="176" rx="10" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.5"/>
  <text x="40" y="94" class="sec-before">BEFORE (-rdma-lazy-inline-cqe) — 32-GPU 3-round butterfly requests &amp; polls 3 CQEs every single iteration</text>

  <!-- Rounds 0, 1, 2 -->
  <rect x="40" y="108" width="175" height="66" rx="7" fill="#ffffff" stroke="#0284c7" stroke-width="1.4"/>
  <text x="127" y="126" text-anchor="middle" class="label" fill="#0369a1">Round 0 (Partner 4)</text>
  <rect x="50" y="133" width="155" height="20" rx="4" fill="#0284c7"/>
  <text x="127" y="147" text-anchor="middle" class="pill">put_inline+sig (CQE=1)</text>
  <text x="127" y="167" text-anchor="middle" class="small">wait_signal + add</text>

  <line x1="215" y1="141" x2="233" y2="141" stroke="#dc2626" stroke-width="1.8" marker-end="url(#arr-red)"/>

  <rect x="237" y="108" width="175" height="66" rx="7" fill="#ffffff" stroke="#0284c7" stroke-width="1.4"/>
  <text x="324" y="126" text-anchor="middle" class="label" fill="#0369a1">Round 1 (Partner 8)</text>
  <rect x="247" y="133" width="155" height="20" rx="4" fill="#0284c7"/>
  <text x="324" y="147" text-anchor="middle" class="pill">put_inline+sig (CQE=1)</text>
  <text x="324" y="167" text-anchor="middle" class="small">wait_signal + add</text>

  <line x1="412" y1="141" x2="430" y2="141" stroke="#dc2626" stroke-width="1.8" marker-end="url(#arr-red)"/>

  <rect x="434" y="108" width="182" height="66" rx="7" fill="#ffffff" stroke="#0284c7" stroke-width="1.4"/>
  <text x="525" y="126" text-anchor="middle" class="label" fill="#0369a1">Round 2 (Partner 16)</text>
  <rect x="444" y="133" width="162" height="20" rx="4" fill="#0284c7"/>
  <text x="525" y="147" text-anchor="middle" class="pill">put_inline+sig (CQE=1)</text>
  <text x="525" y="167" text-anchor="middle" class="small">wait_signal + store sum</text>

  <line x1="616" y1="141" x2="634" y2="141" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>

  <!-- Trailing CQE polls stall -->
  <rect x="638" y="104" width="332" height="74" rx="8" fill="#fee2e2" stroke="#dc2626" stroke-width="1.8"/>
  <text x="804" y="123" text-anchor="middle" class="label" fill="#991b1b">Trailing CQE Poll Stall (3× rounds!)</text>
  <rect x="650" y="130" width="98" height="22" rx="4" fill="#dc2626"/>
  <text x="699" y="145" text-anchor="middle" class="pill">poll CQE #0</text>
  <rect x="755" y="130" width="98" height="22" rx="4" fill="#dc2626"/>
  <text x="804" y="145" text-anchor="middle" class="pill">poll CQE #1</text>
  <rect x="860" y="130" width="98" height="22" rx="4" fill="#b91c1c"/>
  <text x="909" y="145" text-anchor="middle" class="pill">poll CQE #2</text>
  <text x="804" y="169" text-anchor="middle" class="small" fill="#7f1d1d">Blocks for Round-2 IB ACK + 3× %clock64 + 3× st.relaxed.sys CQ DB</text>

  <line x1="970" y1="141" x2="988" y2="141" stroke="#dc2626" stroke-width="1.8" marker-end="url(#arr-red)"/>
  <rect x="992" y="116" width="88" height="50" rx="6" fill="#6b7280"/>
  <text x="1036" y="138" text-anchor="middle" class="pill">broadcast</text>
  <text x="1036" y="153" text-anchor="middle" class="pill">(delayed)</text>

  <!-- Summary bar BEFORE -->
  <rect x="40" y="190" width="1040" height="42" rx="6" fill="#fee2e2" stroke="#fca5a5"/>
  <text x="56" y="216" class="code" fill="#7f1d1d">32 H100s CG allreduce2_leaders_kernel: mean = 35.71 µs  (iter 100 = 32.2 µs)   |   BiCGStab reduce_leaders_kernel: mean = 38.57 µs</text>
  <rect x="910" y="199" width="156" height="24" rx="12" fill="#dc2626"/>
  <text x="988" y="215" text-anchor="middle" class="badge">3 CQEs / kernel</text>

  <!-- ==================== AFTER PANEL ==================== -->
  <rect x="24" y="262" width="1072" height="178" rx="10" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5"/>
  <text x="40" y="286" class="sec-after">AFTER (+rdma-lazy-inline-cqe, stride=128 slots) — 63/64 iterations skip CQE request &amp; poll; 1/64 retires all 64 batches cumulatively</text>

  <!-- Rounds 0, 1, 2 silent -->
  <rect x="40" y="300" width="175" height="66" rx="7" fill="#ffffff" stroke="#059669" stroke-width="1.5"/>
  <text x="127" y="318" text-anchor="middle" class="label" fill="#065f46">Round 0 (Partner 4)</text>
  <rect x="50" y="325" width="155" height="20" rx="4" fill="#059669"/>
  <text x="127" y="339" text-anchor="middle" class="pill">put_inline+sig (CQE=0)</text>
  <text x="127" y="359" text-anchor="middle" class="small">wait_signal + add</text>

  <line x1="215" y1="333" x2="233" y2="333" stroke="#059669" stroke-width="1.8" marker-end="url(#arr-green)"/>

  <rect x="237" y="300" width="175" height="66" rx="7" fill="#ffffff" stroke="#059669" stroke-width="1.5"/>
  <text x="324" y="318" text-anchor="middle" class="label" fill="#065f46">Round 1 (Partner 8)</text>
  <rect x="247" y="325" width="155" height="20" rx="4" fill="#059669"/>
  <text x="324" y="339" text-anchor="middle" class="pill">put_inline+sig (CQE=0)</text>
  <text x="324" y="359" text-anchor="middle" class="small">wait_signal + add</text>

  <line x1="412" y1="333" x2="430" y2="333" stroke="#059669" stroke-width="1.8" marker-end="url(#arr-green)"/>

  <rect x="434" y="300" width="182" height="66" rx="7" fill="#ffffff" stroke="#059669" stroke-width="1.5"/>
  <text x="525" y="318" text-anchor="middle" class="label" fill="#065f46">Round 2 (Partner 16)</text>
  <rect x="444" y="325" width="162" height="20" rx="4" fill="#059669"/>
  <text x="525" y="339" text-anchor="middle" class="pill">put_inline+sig (CQE=0)</text>
  <text x="525" y="359" text-anchor="middle" class="small">wait_signal + store sum</text>

  <line x1="616" y1="333" x2="636" y2="333" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-green)"/>

  <!-- Immediate return + broadcast -->
  <rect x="640" y="300" width="174" height="66" rx="8" fill="#065f46"/>
  <text x="727" y="322" text-anchor="middle" class="badge">RETURN IMMEDIATELY</text>
  <text x="727" y="340" text-anchor="middle" class="pill">if (due) skipped (63/64)</text>
  <text x="727" y="356" text-anchor="middle" class="small" fill="#a7f3d0">0 CQEs · 0 clock64 · 0 CQ DB</text>

  <line x1="814" y1="333" x2="834" y2="333" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-green)"/>

  <rect x="838" y="300" width="242" height="66" rx="8" fill="#d1fae5" stroke="#059669" stroke-width="1.5"/>
  <text x="959" y="320" text-anchor="middle" class="label" fill="#065f46">broadcast starts -11.5 µs earlier!</text>
  <text x="959" y="338" text-anchor="middle" class="code" fill="#064e3b">due = (base &amp; ~127) != (end &amp; ~127)</text>
  <text x="959" y="356" text-anchor="middle" class="small" fill="#065f46">On 64th send: 1 cumulative CQE frees 128 slots</text>

  <!-- Summary bar AFTER -->
  <rect x="40" y="382" width="1040" height="44" rx="6" fill="#d1fae5" stroke="#6ee7b7"/>
  <text x="56" y="409" class="code" fill="#064e3b">32 H100s CG allreduce2_leaders_kernel: mean = 30.90 µs (-13.5%), iter 100 = 20.7 µs (-35.7%)  |  CG Bump wall: -5.34% (-4.81 µs/it)</text>
  <rect x="910" y="392" width="156" height="24" rx="12" fill="#059669"/>
  <text x="988" y="408" text-anchor="middle" class="badge">0.047 CQEs / kernel</text>

  <!-- ==================== SHARED ENDPOINT TICKET PROTOCOL ==================== -->
  <rect x="24" y="456" width="1072" height="142" rx="10" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>
  <text x="40" y="480" class="sec-proto">Deadlock-Free Shared-Endpoint Serialization: cq_producer Ticket (word 5, offset +40B in completion_consumer)</text>

  <rect x="40" y="492" width="320" height="90" rx="7" fill="#ffffff" stroke="#60a5fa" stroke-width="1.4"/>
  <text x="54" y="510" class="label" fill="#1e40af">1. Inside ready_head critical section</text>
  <text x="54" y="528" class="code">if (tid == 0 &amp;&amp; signalCompletion):</text>
  <text x="54" y="544" class="code">  myCqe = ld.acquire.gpu(cq_producer)</text>
  <text x="54" y="560" class="code">  st.relaxed.gpu(cq_producer, myCqe + 1)</text>
  <text x="54" y="575" class="small" fill="#2563eb">Unsignaled inline batch (63/64): skips completely!</text>

  <line x1="360" y1="537" x2="386" y2="537" stroke="#2563eb" stroke-width="2" marker-end="url(#arr-blue)"/>

  <rect x="390" y="492" width="335" height="90" rx="7" fill="#ffffff" stroke="#60a5fa" stroke-width="1.4"/>
  <text x="404" y="510" class="label" fill="#1e40af">2. Mixed Concurrent Streams (No Deadlock)</text>
  <text x="404" y="528" class="code">Stream 7  halo_send  [10,12) CQE=1 → myCqe=4</text>
  <text x="404" y="544" class="code">Stream 173 leaders   [12,14) CQE=0 → (skipped)</text>
  <text x="404" y="560" class="code">Stream 7  halo_send  [14,16) CQE=1 → myCqe=5</text>
  <text x="404" y="575" class="small" fill="#2563eb">No gap in CQ tickets; CQE #5 retires [12,16)!</text>

  <line x1="725" y1="537" x2="751" y2="537" stroke="#2563eb" stroke-width="2" marker-end="url(#arr-blue)"/>

  <rect x="755" y="492" width="325" height="90" rx="7" fill="#ffffff" stroke="#60a5fa" stroke-width="1.4"/>
  <text x="769" y="510" class="label" fill="#1e40af">3. Single-Thread Poll &amp; Handoff</text>
  <text x="769" y="528" class="code">waitUntilEqual(cq_consumer, myCqe)</text>
  <text x="769" y="544" class="code">poll CQ[myCqe] → st.relaxed.gpu(completed)</text>
  <text x="769" y="560" class="code">st.release.gpu(cq_consumer, myCqe + 1)</text>
  <text x="769" y="575" class="small" fill="#2563eb">Trailing bar.sync 0 elided when before tt.return</text>
</svg>
"""
    (OUT_DIR / "04_rdma_lazy_cqe_before_after.svg").write_text(svg)


def write_results_svg() -> None:
    """Two-panel H100 32-GPU results chart: per-kernel latency & end-to-end wall-time speedup."""
    # Left panel: 32-GPU H100 per-kernel & allreduce times (us)
    kernel_data = [
        ("CG leaders\n(non-poll iter)", 32.20, 20.70, "-35.7%"),
        ("CG leaders\n(steady mean)", 35.71, 30.90, "-13.5%"),
        ("BiCG leaders\n(steady mean)", 38.57, 33.45, "-13.3%"),
        ("CG allreduce\n(32-rank mean)", 46.70, 42.20, "-9.6%"),
        ("BiCG allreduce\n(32-rank mean)", 107.60, 95.80, "-11.0%"),
    ]

    # Right panel: 32-GPU H100 same-node wall-time delta (%) — stride=128 (v2) vs stride=32 (v1)
    wall_data = [
        ("CG onekernel Bump", -6.27, -5.81, "99.76 → 93.51 µs"),
        ("CG split Bump_2911", -5.34, -5.18, "90.00 → 85.20 µs"),
        ("CG split Serena", -5.15, -1.88, "69.21 → 65.64 µs"),
        ("CG onekernel Serena", -4.38, -3.76, "77.88 → 74.47 µs"),
        ("BiCG split Serena", -3.54, -1.41, "145.13 → 139.99 µs"),
        ("BiCG split Bump", -2.21, -2.38, "187.27 → 183.13 µs"),
        ("BiCG onekernel Bump", -2.11, -2.16, "206.49 → 202.14 µs"),
        ("BiCG onekernel Serena", -1.88, -1.28, "158.07 → 155.11 µs"),
        ("CG split Queen_4147", -0.08, +0.77, "125.85 → 125.74 µs"),
        ("BiCG split Queen_4147", -0.07, +2.07, "265.27 → 265.09 µs"),
    ]

    parts: list[str] = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 540" width="1140" height="540">
  <defs>
    <style>
      .title { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 18px; font-weight: 700; fill: #111827; }
      .subtitle { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 12.5px; fill: #4b5563; }
      .panel { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 14px; font-weight: 700; fill: #1f2937; }
      .axis { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; fill: #4b5563; }
      .val { font-family: 'DejaVu Sans Mono', monospace; font-size: 10.5px; font-weight: 700; fill: #111827; }
      .gain { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #059669; }
      .legend { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 11px; fill: #374151; }
      .small { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10px; fill: #6b7280; }
    </style>
  </defs>
  <rect width="1140" height="540" fill="#ffffff" rx="10"/>
  <text x="28" y="34" class="title">Optimization #04: MareNostrum 5 32-GPU H100 Performance Results (100% Bitwise SAME)</text>
  <text x="28" y="54" class="subtitle">Same-node before (-rdma-lazy-inline-cqe) vs after (+rdma-lazy-inline-cqe, stride=128 + barrier elision), job 50939163 (8 nodes / 32 H100s)</text>
"""
    ]

    # --- Left Panel: Per-Kernel & Allreduce Latency ---
    parts.append("""  <rect x="24" y="72" width="516" height="444" rx="10" fill="#f9fafb" stroke="#e5e7eb" stroke-width="1.4"/>
  <text x="42" y="98" class="panel">A. 32-GPU Serena RDMA Reduction Latency (µs, lower is better)</text>
  <rect x="42" y="108" width="12" height="12" rx="2" fill="#94a3b8"/>
  <text x="58" y="118" class="legend">Before (-rdma-lazy-inline-cqe)</text>
  <rect x="246" y="108" width="12" height="12" rx="2" fill="#059669"/>
  <text x="262" y="118" class="legend">After (+rdma-lazy-inline-cqe)</text>
""")

    max_us = 115.0
    lx0 = 152
    bar_max_w = 290
    y = 144
    for name, before, after, pct in kernel_data:
        lines = name.split("\n")
        parts.append(f'  <text x="{lx0 - 10}" y="{y + 15}" text-anchor="end" class="axis" font-weight="700">{lines[0]}</text>')
        parts.append(f'  <text x="{lx0 - 10}" y="{y + 29}" text-anchor="end" class="small">{lines[1]}</text>')
        w0 = before / max_us * bar_max_w
        w1 = after / max_us * bar_max_w
        parts.append(f'  <rect x="{lx0}" y="{y}" width="{w0:.1f}" height="17" rx="3" fill="#94a3b8"/>')
        parts.append(f'  <text x="{lx0 + w0 + 6:.1f}" y="{y + 13}" class="val" fill="#475569">{before:.1f} µs</text>')
        parts.append(f'  <rect x="{lx0}" y="{y + 20}" width="{w1:.1f}" height="17" rx="3" fill="#059669"/>')
        parts.append(f'  <text x="{lx0 + w1 + 6:.1f}" y="{y + 33}" class="val" fill="#065f46">{after:.1f} µs</text>')
        parts.append(f'  <text x="524" y="{y + 32}" text-anchor="end" class="gain">{pct}</text>')
        y += 72

    # --- Right Panel: End-to-End Wall-Time Improvement + Stride Ablation ---
    parts.append("""  <rect x="558" y="72" width="558" height="444" rx="10" fill="#f9fafb" stroke="#e5e7eb" stroke-width="1.4"/>
  <text x="576" y="98" class="panel">B. 32-GPU End-to-End Wall-Time Change (% vs Before)</text>
  <rect x="576" y="108" width="12" height="12" rx="2" fill="#059669"/>
  <text x="592" y="118" class="legend">Final (stride=128 + barrier elision, 10/10 wins)</text>
  <circle cx="888" cy="114" r="4.5" fill="#f59e0b" stroke="#92400e" stroke-width="1"/>
  <text x="898" y="118" class="legend">v1 (stride=32, job 50938341)</text>
""")

    # Horizontal bars: -7% on left to +2.5% on right
    # 0% axis at x = 975, scale = 32 px per 1%
    x_zero = 980.0
    scale = 33.0
    # Grid lines
    for pct_tick in (-6, -4, -2, 0, 2):
        gx = x_zero + pct_tick * scale
        stroke = "#374151" if pct_tick == 0 else "#d1d5db"
        sw = "1.4" if pct_tick == 0 else "1"
        parts.append(f'  <line x1="{gx:.1f}" y1="132" x2="{gx:.1f}" y2="486" stroke="{stroke}" stroke-width="{sw}" stroke-dasharray="{"none" if pct_tick == 0 else "3,3"}"/>')
        lbl = f"{pct_tick:+d}%" if pct_tick != 0 else "0%"
        parts.append(f'  <text x="{gx:.1f}" y="502" text-anchor="middle" class="axis">{lbl}</text>')

    ry = 142
    for label, v2_pct, v1_pct, raw in wall_data:
        parts.append(f'  <text x="742" y="{ry + 14}" text-anchor="end" class="axis" font-weight="700">{label}</text>')
        parts.append(f'  <text x="742" y="{ry + 26}" text-anchor="end" class="small">{raw}</text>')
        bw = abs(v2_pct) * scale
        bx = x_zero - bw if v2_pct < 0 else x_zero
        parts.append(f'  <rect x="{bx:.1f}" y="{ry + 4}" width="{max(bw, 2.0):.1f}" height="16" rx="3" fill="#059669"/>')
        # v1 dot
        vx = x_zero + v1_pct * scale
        parts.append(f'  <circle cx="{vx:.1f}" cy="{ry + 12}" r="4.5" fill="#f59e0b" stroke="#92400e" stroke-width="1.2"/>')
        # Value label to the left of bar (or right if tiny)
        if v2_pct <= -1.0:
            parts.append(f'  <text x="{bx - 5:.1f}" y="{ry + 16}" text-anchor="end" class="gain">{v2_pct:+.2f}%</text>')
        else:
            parts.append(f'  <text x="{x_zero - 8:.1f}" y="{ry + 16}" text-anchor="end" class="gain">{v2_pct:+.2f}%</text>')
        ry += 34

    parts.append("</svg>\n")
    (OUT_DIR / "04_rdma_lazy_cqe_results.svg").write_text("".join(parts))


if __name__ == "__main__":
    write_protocol_svg()
    write_results_svg()
    print(f"Wrote SVGs to {OUT_DIR}")
