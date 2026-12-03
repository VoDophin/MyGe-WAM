"""Contract tests for the flow-group auxiliary stream.

These cover the parts that can be exercised without CoTracker:

* spec derivation and validation,
* the target builder (units, visibility, plausibility filter),
* the EPE loss (including the zero baseline, which is the number that decides
  whether a training run's "flow arm worked" claim is even true),
* the grid-query helper the teacher uses,
* the disabled path staying inert.
"""

from __future__ import annotations

import torch

from openwam.model.architectures.dual_system.depth_group import DepthGroupStream
from openwam.model.architectures.dual_system.flow_group import (
    DEFAULT_HORIZONS,
    FlowGroupSpec,
    FlowGroupStream,
    build_flow_targets,
    flow_group_epe_loss,
    flow_group_spec_from_config,
)
from openwam.model.video_backbone.flow_teacher_port import build_grid_queries

GRID = (4, 5)  # 20 slots: small but exercises the same code path
CANVAS = (64, 80)  # -> step_x = step_y = 16.0, matching the real 384x320 / 24x20


def _spec(**overrides) -> FlowGroupSpec:
    kwargs = dict(num_query_tokens=20, grid_h=GRID[0], grid_w=GRID[1], dim=32)
    kwargs.update(overrides)
    return FlowGroupSpec(**kwargs)


def _tracks_from_shift(shift_px: tuple[float, float], *, frames: int = 9, batch: int = 1, tokens: int = 20):
    """Constant-velocity tracks: ``track[k] = track[0] + k * shift``."""
    base = build_grid_queries(GRID, CANVAS, torch.device("cpu"), torch.float32)  # (1, N, 3)
    xy = base[0, :, 1:]  # (N, 2)
    tracks = torch.stack([xy + float(k) * torch.tensor(shift_px) for k in range(frames)], dim=0)
    tracks = tracks.unsqueeze(0).expand(batch, -1, -1, -1).contiguous()  # (B, T, N, 2)
    visibility = torch.ones(batch, frames, tokens, dtype=torch.bool)
    return tracks, visibility


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------


def test_spec_derives_teacher_dim_from_horizons() -> None:
    spec = _spec(horizons=(2, 4, 6, 8))
    assert spec.teacher_dim == 8
    assert spec.channels == 8

    spec_two = _spec(horizons=(4, 8))
    assert spec_two.teacher_dim == 4


def test_spec_rejects_unsorted_or_duplicate_horizons() -> None:
    for bad in ((4, 2), (2, 2, 8), (0, 4), (-1,)):
        try:
            _spec(horizons=bad)
        except ValueError:
            continue
        raise AssertionError(f"horizons={bad} should have been rejected")


def test_spec_rejects_non_positive_loss_scale() -> None:
    try:
        _spec(loss_scale=0.0)
    except ValueError:
        return
    raise AssertionError("loss_scale=0 must be rejected")


def test_spec_defaults_match_the_depth_arm_geometry() -> None:
    spec = FlowGroupSpec()
    assert spec.grid_h == 24 and spec.grid_w == 20
    assert spec.num_query_tokens == 480
    assert spec.readout_layers == (14, 19, 24, 29)
    assert spec.layer_weights == (1.0, 1.2, 1.4, 1.6)
    assert spec.horizons == DEFAULT_HORIZONS
    assert spec.timestep_mode == "zero"
    assert spec.inference_noise_std == 0.0


# ---------------------------------------------------------------------------
# Config resolution / disabled path
# ---------------------------------------------------------------------------


def test_spec_from_config_is_none_when_disabled_or_absent() -> None:
    assert flow_group_spec_from_config(None) is None
    assert flow_group_spec_from_config({}) is None
    assert flow_group_spec_from_config({"flow_group": {"enable": False}}) is None


def test_spec_from_config_reads_the_block() -> None:
    cfg = {
        "flow_group": {
            "enable": True,
            "horizons": [2, 8],
            "readout_layers": [3, 7],
            "dim": 64,
            "loss_scale": 2.5,
        }
    }
    spec = flow_group_spec_from_config(cfg)
    assert spec is not None
    assert spec.horizons == (2, 8)
    assert spec.teacher_dim == 4
    assert spec.readout_layers == (3, 7)
    assert spec.dim == 64
    assert spec.loss_scale == 2.5


# ---------------------------------------------------------------------------
# Stream (reuses DepthGroupStream)
# ---------------------------------------------------------------------------


def test_flow_stream_reuses_the_depth_stream_and_has_the_right_widths() -> None:
    spec = _spec()
    stream = FlowGroupStream(spec)
    assert isinstance(stream, DepthGroupStream)
    tokens = stream.build_tokens(2, torch.device("cpu"), torch.float32, add_noise=False)
    assert tuple(tokens.shape) == (2, spec.num_query_tokens, spec.dim)

    hidden = {layer: torch.randn(2, spec.num_query_tokens, spec.dim) for layer in spec.readout_layers}
    preds = stream.predict(hidden)
    assert len(preds) == len(spec.readout_layers)
    assert tuple(preds[0].shape) == (2, spec.num_query_tokens, spec.teacher_dim)


def test_inference_noise_switch_changes_the_block() -> None:
    """``add_noise=False`` must be deterministic — that is the deploy fix."""
    spec = _spec()
    stream = FlowGroupStream(spec)
    a = stream.build_tokens(1, torch.device("cpu"), torch.float32, add_noise=False)
    b = stream.build_tokens(1, torch.device("cpu"), torch.float32, add_noise=False)
    assert torch.equal(a, b)

    noisy_a = stream.build_tokens(1, torch.device("cpu"), torch.float32, add_noise=True)
    noisy_b = stream.build_tokens(1, torch.device("cpu"), torch.float32, add_noise=True)
    assert not torch.equal(noisy_a, noisy_b)


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def test_grid_queries_land_on_cell_centres() -> None:
    queries = build_grid_queries((2, 2), (32, 32), torch.device("cpu"), torch.float32)
    assert tuple(queries.shape) == (1, 4, 3)
    assert torch.allclose(queries[0, :, 0], torch.zeros(4))  # t = 0
    # 2x2 grid over 32px -> step 16 -> centres at 8 and 24.
    assert torch.allclose(queries[0, 0, 1:], torch.tensor([8.0, 8.0]))
    assert torch.allclose(queries[0, 3, 1:], torch.tensor([24.0, 24.0]))


def test_targets_convert_pixels_to_grid_units() -> None:
    tracks, vis = _tracks_from_shift((32.0, 0.0))  # 32 px = 2 grid cells
    targets = build_flow_targets(
        tracks, vis, horizons=(2, 4, 8), grid_hw=GRID, canvas_hw=CANVAS, max_disp_frac=100.0
    )
    assert tuple(targets.flow.shape) == (1, 20, 3, 2)
    # horizon k -> displacement k * 32 px -> 2k grid units in x, 0 in y
    for index, k in enumerate((2, 4, 8)):
        assert torch.allclose(targets.flow[:, :, index, 0], torch.full((1, 20), 2.0 * k))
        assert torch.allclose(targets.flow[:, :, index, 1], torch.zeros(1, 20))
    assert targets.valid.all()


def test_targets_drop_invisible_points() -> None:
    tracks, vis = _tracks_from_shift((16.0, 16.0))
    vis[:, 4, :] = False  # horizon 4 unusable
    targets = build_flow_targets(
        tracks, vis, horizons=(2, 4, 6), grid_hw=GRID, canvas_hw=CANVAS, max_disp_frac=100.0
    )
    assert targets.visible[:, :, 1].sum() == 0
    assert targets.valid[:, :, 1].sum() == 0
    assert targets.valid[:, :, 0].all()


def test_targets_drop_implausible_displacement() -> None:
    # 64 px per frame * 8 frames = 512 px, far beyond min(64,80)/3 = 21.3 px.
    tracks, vis = _tracks_from_shift((64.0, 0.0))
    targets = build_flow_targets(
        tracks, vis, horizons=(2, 8), grid_hw=GRID, canvas_hw=CANVAS, max_disp_frac=1 / 3
    )
    assert targets.valid[:, :, 0].sum() == 0  # 128 px > 21.3 px
    assert targets.visible[:, :, 0].all()  # still "visible", just implausible


def test_targets_reject_horizon_beyond_the_window() -> None:
    tracks, vis = _tracks_from_shift((16.0, 0.0), frames=9)
    try:
        build_flow_targets(tracks, vis, horizons=(9,), grid_hw=GRID, canvas_hw=CANVAS)
    except ValueError:
        return
    raise AssertionError("horizon == T must be rejected")


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def _loss_inputs(horizons=(2, 4, 6, 8), batch=2):
    spec = _spec(horizons=horizons)
    tracks, vis = _tracks_from_shift((32.0, 16.0), batch=batch)
    targets = build_flow_targets(
        tracks, vis, horizons=horizons, grid_hw=GRID, canvas_hw=CANVAS, max_disp_frac=100.0
    )
    preds = [torch.zeros(batch, spec.num_query_tokens, spec.teacher_dim) for _ in spec.readout_layers]
    return spec, targets, preds


def test_zero_prediction_reproduces_the_zero_baseline() -> None:
    """The whole point of the ``zero_baseline`` metric: a constant-zero head."""
    spec, targets, preds = _loss_inputs()
    _, _, metrics = flow_group_epe_loss(preds, targets, layer_weights=spec.layer_weights)
    assert abs(metrics["epe"] - metrics["zero_baseline"]) < 1e-6
    assert abs(metrics["ratio"]) < 1e-6


def test_perfect_prediction_has_zero_epe_and_beats_zero_baseline() -> None:
    spec, targets, _ = _loss_inputs()
    perfect = [targets.flow.reshape(targets.flow.shape[0], spec.num_query_tokens, -1)] * len(
        spec.readout_layers
    )
    loss, per_layer, metrics = flow_group_epe_loss(perfect, targets, layer_weights=spec.layer_weights)
    assert float(loss) < 1e-6
    assert metrics["epe"] < 1e-6
    assert metrics["zero_baseline"] > 0.0
    assert all(float(term) < 1e-6 for term in per_layer)


def test_loss_scales_linearly() -> None:
    spec, targets, preds = _loss_inputs()
    base, _, _ = flow_group_epe_loss(preds, targets, layer_weights=spec.layer_weights, loss_scale=1.0)
    scaled, _, _ = flow_group_epe_loss(preds, targets, layer_weights=spec.layer_weights, loss_scale=3.0)
    assert torch.allclose(scaled, base * 3.0, atol=1e-6)


def test_loss_reports_per_horizon_epe() -> None:
    spec, targets, preds = _loss_inputs()
    _, _, metrics = flow_group_epe_loss(preds, targets, layer_weights=spec.layer_weights)
    for horizon in spec.horizons:
        assert f"epe_h{horizon}" in metrics
    # displacement grows with the horizon, so must the zero baseline
    assert metrics["epe_h2"] < metrics["epe_h8"]


def test_loss_rejects_wrong_prediction_width() -> None:
    spec, targets, _ = _loss_inputs()
    bad = [torch.zeros(2, spec.num_query_tokens, 6) for _ in range(len(spec.readout_layers))]
    try:
        flow_group_epe_loss(bad, targets, layer_weights=spec.layer_weights)
    except ValueError:
        return
    raise AssertionError("a 6-channel prediction against 4 horizons must be rejected")


def test_all_invalid_targets_do_not_divide_by_zero() -> None:
    spec, targets, preds = _loss_inputs()
    targets.valid.zero_()
    loss, _, metrics = flow_group_epe_loss(preds, targets, layer_weights=spec.layer_weights)
    assert torch.isfinite(loss)
    assert metrics["valid_ratio"] == 0.0
