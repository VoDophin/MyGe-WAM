#!/usr/bin/env python3
"""Zero-dependency publication-grade SVG figure generator for Paper Fig 1 & Fig 2.

Generates clean, vector-editable SVG charts directly from stdlib (no matplotlib
required), consuming outputs from ``scripts/analyze_robotwin_repr.py`` and
``scripts/probe_aux_reliance.py``:

1. **Paper Figure 1 (Capability Radar Chart)**: 6-axis RoboTwin 2.0 capability
   profile comparing ``B0`` / ``LV0`` / ``flow`` / ``dino`` / ``MyGe-WAM``.
2. **Paper Figure 2 (Layer-Wise Action→Aux Attention Curve)**: Line chart of
   per-layer cross-stream attention mass across DiT layers 0..29.

Usage::

    python scripts/plot_repr_diagnostics.py radar --input episodes.csv --output research/reports/fig1_radar.svg
    python scripts/plot_repr_diagnostics.py attention --input probe_lv0.json --output research/reports/fig2_attn.svg
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path
from typing import Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PALETTE = (
    "#2563EB",  # Blue (B0 / Primary)
    "#059669",  # Emerald (LV0 / Depth)
    "#D97706",  # Amber (Flow)
    "#DC2626",  # Red (DINO)
    "#7C3AED",  # Violet (MyGe-WAM)
    "#0891B2",  # Cyan (A0 / Extra)
)


def render_capability_radar_svg(
    axes: Sequence[str],
    series: Mapping[str, Sequence[float]],
    *,
    title: str = "RoboTwin 2.0 Capability Profile by Representation (%)",
    width: int = 720,
    height: int = 560,
    max_val: float = 100.0,
) -> str:
    """Render a multi-arm vector SVG radar chart over capability axes."""
    n = len(axes)
    if n < 3:
        raise ValueError(f"Radar chart requires at least 3 axes, got {n}.")
    cx, cy = width * 0.44, height * 0.53
    radius = min(width, height) * 0.34

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{width / 2:.1f}" y="34" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="#111827">{html.escape(title)}</text>',
    ]

    # Concentric grid polygons (20%, 40%, 60%, 80%, 100%)
    for ring in (0.2, 0.4, 0.6, 0.8, 1.0):
        pts = []
        for i in range(n):
            ang = -math.pi / 2.0 + 2.0 * math.pi * i / n
            pts.append(f"{cx + radius * ring * math.cos(ang):.1f},{cy + radius * ring * math.sin(ang):.1f}")
        parts.append(f'<polygon points="{" ".join(pts)}" fill="none" stroke="#E5E7EB" stroke-width="1"/>')
        lbl_y = cy - radius * ring - 3
        parts.append(
            f'<text x="{cx + 4:.1f}" y="{lbl_y:.1f}" font-family="sans-serif" font-size="10" fill="#6B7280">{int(ring * max_val)}%</text>'
        )

    # Spokes & axis labels
    for i, axis in enumerate(axes):
        ang = -math.pi / 2.0 + 2.0 * math.pi * i / n
        x_end = cx + radius * math.cos(ang)
        y_end = cy + radius * math.sin(ang)
        parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_end:.1f}" y2="{y_end:.1f}" stroke="#D1D5DB" stroke-width="1"/>')
        lx = cx + (radius + 24) * math.cos(ang)
        ly = cy + (radius + 20) * math.sin(ang)
        anchor = "middle"
        if math.cos(ang) > 0.25:
            anchor = "start"
        elif math.cos(ang) < -0.25:
            anchor = "end"
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-family="sans-serif" font-size="12" font-weight="600" fill="#374151">{html.escape(axis)}</text>'
        )

    # Data polygons + legend
    leg_x = width * 0.78
    leg_y = 95
    for idx, (arm_name, values) in enumerate(series.items()):
        if len(values) != n:
            raise ValueError(f"Series {arm_name!r} has {len(values)} values, expected {n}.")
        color = PALETTE[idx % len(PALETTE)]
        pts = []
        for i, val in enumerate(values):
            frac = max(0.0, min(float(val) / max_val, 1.0))
            ang = -math.pi / 2.0 + 2.0 * math.pi * i / n
            pts.append(f"{cx + radius * frac * math.cos(ang):.1f},{cy + radius * frac * math.sin(ang):.1f}")
        parts.append(
            f'<polygon points="{" ".join(pts)}" fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="2.2"/>'
        )
        # Legend row
        ry = leg_y + idx * 24
        parts.append(f'<rect x="{leg_x:.1f}" y="{ry - 10:.1f}" width="14" height="14" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{leg_x + 20:.1f}" y="{ry + 2:.1f}" font-family="sans-serif" font-size="12" fill="#1F2937">{html.escape(arm_name)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_attention_curve_svg(
    layers: Sequence[int],
    curves: Mapping[str, Sequence[float]],
    *,
    title: str = "ActionDiT Cross-Stream Attention Mass by DiT Layer",
    width: int = 760,
    height: int = 440,
) -> str:
    """Render a clean vector SVG line chart of layer-wise Action→Aux attention mass."""
    if not layers:
        raise ValueError("layers must be non-empty.")
    ml, mr, mt, mb = 68, 150, 52, 54
    pw, ph = width - ml - mr, height - mt - mb
    max_x = max(layers) if max(layers) > min(layers) else min(layers) + 1
    min_x = min(layers)
    all_vals = [float(v) for seq in curves.values() for v in seq]
    max_y = max(all_vals + [0.1]) * 1.1

    def sx(x: float) -> float:
        return ml + (float(x - min_x) / float(max_x - min_x)) * pw

    def sy(y: float) -> float:
        return mt + ph - (float(y) / max_y) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">{html.escape(title)}</text>',
        f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#374151" stroke-width="1.2"/>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#374151" stroke-width="1.2"/>',
    ]

    for tick_i in range(5):
        yv = max_y * tick_i / 4.0
        py = sy(yv)
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
        parts.append(
            f'<text x="{ml - 8}" y="{py + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#4B5563">{yv:.2f}</text>'
        )

    for idx, (label, vals) in enumerate(curves.items()):
        color = PALETTE[idx % len(PALETTE)]
        pts = " ".join(f"{sx(l):.1f},{sy(v):.1f}" for l, v in zip(layers, vals))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        ry = mt + 16 + idx * 24
        lx = ml + pw + 18
        parts.append(f'<line x1="{lx}" y1="{ry}" x2="{lx + 18}" y2="{ry}" stroke="{color}" stroke-width="2.6"/>')
        parts.append(
            f'<text x="{lx + 24}" y="{ry + 4}" font-family="sans-serif" font-size="12" fill="#1F2937">{html.escape(label)}</text>'
        )

    parts.append(
        f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#374151">DiT Layer Index</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rad = sub.add_parser("radar", help="Generate Paper Fig 1 capability radar SVG from episodes CSV.")
    p_rad.add_argument("--input", type=Path, required=True)
    p_rad.add_argument("--domain", default="demo_clean")
    p_rad.add_argument("--output", type=Path, required=True)

    p_att = sub.add_parser("attention", help="Generate Paper Fig 2 attention curve SVG from probe JSON.")
    p_att.add_argument("--input", type=Path, required=True)
    p_att.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "radar":
        from scripts.analyze_robotwin_repr import analyze_outcomes, load_episodes_csv

        analysis = analyze_outcomes(load_episodes_csv(args.input))
        tax = analysis["taxonomy"][args.domain]
        axes = sorted(tax.keys())
        series = {
            arm: [tax[ax][arm]["rate_pct"] if arm in tax[ax] else 0.0 for ax in axes]
            for arm in analysis["arms"]
        }
        svg = render_capability_radar_svg(axes, series)
    else:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        recs = data["attention_by_layer"]
        layers = [int(r["layer_index"]) for r in recs]
        curves = {
            "Act->Aux480": [float(r["action_to_aux"]) for r in recs],
            "Act->VideoFirst": [float(r["action_to_video_first"]) for r in recs],
            "Act->ActionSelf": [float(r["action_to_action"]) for r in recs],
        }
        svg = render_attention_curve_svg(layers, curves, title=f"Attention Mass ({data.get('arm', 'arm')})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
