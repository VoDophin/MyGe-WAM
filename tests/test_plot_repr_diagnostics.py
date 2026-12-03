"""Pure-stdlib unit tests for scripts/plot_repr_diagnostics.py (W4-2)."""

from __future__ import annotations

from scripts.plot_repr_diagnostics import (
    render_attention_curve_svg,
    render_capability_radar_svg,
)


def test_render_capability_radar_svg_produces_valid_svg() -> None:
    axes = ["precision_grasp", "bimanual_coord", "depth_occlusion", "dynamic_motion", "articulation_rot", "long_horizon"]
    series = {
        "B0": [90.0, 88.0, 86.0, 91.0, 89.0, 87.0],
        "LV0": [82.0, 79.0, 88.0, 70.0, 78.0, 74.0],
        "MyGe-WAM": [93.0, 91.0, 94.0, 92.0, 90.0, 91.0],
    }
    svg = render_capability_radar_svg(axes, series)
    assert svg.startswith("<svg ") and svg.endswith("</svg>")
    assert "MyGe-WAM" in svg and "depth_occlusion" in svg


def test_render_attention_curve_svg_produces_valid_svg() -> None:
    layers = [0, 7, 14, 19, 24, 29]
    curves = {
        "Act->Aux480": [0.10, 0.22, 0.38, 0.45, 0.42, 0.35],
        "Act->VideoFirst": [0.60, 0.48, 0.35, 0.30, 0.32, 0.36],
    }
    svg = render_attention_curve_svg(layers, curves)
    assert svg.startswith("<svg ") and svg.endswith("</svg>")
    assert "<polyline" in svg and "Act-&gt;Aux480" in svg
