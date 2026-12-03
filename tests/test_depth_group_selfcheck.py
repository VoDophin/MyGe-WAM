"""T7: depth-group self-identification banner + DA3 teacher preflight (V3 / V4).

The banner is the V3 acceptance target — it must be greppable and carry the
arm, both lambdas, the teacher id and the layer tuple. The preflight is the
V4 gate's front half: it must fail loudly (not silently produce a poisoned
``loss_3d``) when the teacher misloads, returns the wrong shape, emits NaN, or
is accidentally non-deterministic.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from openwam.model.architectures.dual_system.depth_group import DepthGroupSpec
from openwam.model.architectures.dual_system.depth_group_selfcheck import (
    DEPTH_GROUP_MODE,
    format_depth_group_banner,
    log_depth_group_banner,
    make_synthetic_canvas_pixels,
    run_depth_group_preflight,
)


class _FakeDistiller(nn.Module):
    """Controllable stand-in for the frozen DA3 teacher."""

    def __init__(
        self,
        *,
        num_layers: int = 4,
        num_query: int = 480,
        dim: int = 2048,
        deterministic: bool = True,
        finite: bool = True,
    ) -> None:
        super().__init__()
        self._num_layers = num_layers
        self._num_query = num_query
        self._dim = dim
        self._deterministic = deterministic
        self._finite = finite
        self.calls = 0

    @property
    def num_query_tokens(self) -> int:
        return self._num_query

    @property
    def feature_dim(self) -> int:
        return self._dim

    def forward(self, pixels):
        self.calls += 1
        batch_size = pixels.shape[0]
        generator = torch.Generator().manual_seed(4242) if self._deterministic else None
        out = [
            torch.randn(batch_size, self._num_query, self._dim, generator=generator)
            for _ in range(self._num_layers)
        ]
        if not self._finite:
            out[1][0, 0, 0] = float("nan")
        return out


def _spec(**kwargs) -> DepthGroupSpec:
    defaults = dict(num_query_tokens=480, grid_h=24, grid_w=20, teacher_dim=2048)
    defaults.update(kwargs)
    return DepthGroupSpec(**defaults)


# ---------------------------------------------------------------------------
# Banner (V3)
# ---------------------------------------------------------------------------


def test_banner_carries_the_v3_contract() -> None:
    line = format_depth_group_banner(
        enabled=True,
        lambda_video=0.0,
        lambda_3d=0.1,
        teacher_id="/data/ganzhiwen/da3_weights",
        teacher_layers=(11, 15, 19, 23),
        spec=_spec(),
    )
    assert line.startswith("DEPTH_GROUP_MODE=3d-stream ")
    assert "lambda_video=0.0" in line
    assert "lambda_3d=0.1" in line
    assert "teacher=/data/ganzhiwen/da3_weights" in line
    assert "layers=(11,15,19,23)" in line
    assert "queries=480(24x20)" in line
    assert "readout=[14, 19, 24, 29]" in line
    assert "timestep_mode=zero" in line


def test_banner_disabled_mode_is_explicit() -> None:
    line = format_depth_group_banner(
        enabled=False, lambda_video=1.0, lambda_3d=0.0, teacher_layers=()
    )
    assert "DEPTH_GROUP_MODE=disabled" in line
    assert "teacher=none" in line
    assert "queries=" not in line  # no spec -> no geometry tail


def test_banner_emits_on_both_channels(caplog) -> None:
    """R5: module INFO gets filtered, so the banner must be WARNING + stdout."""
    import logging

    with caplog.at_level(logging.WARNING):
        line = log_depth_group_banner(
            enabled=True,
            lambda_video=0.0,
            lambda_3d=0.1,
            teacher_id="da3",
            teacher_layers=(11, 15, 19, 23),
            spec=_spec(),
        )
    assert any(record.levelno == logging.WARNING and record.message == line for record in caplog.records)


def test_banner_lambda_formatting() -> None:
    line = format_depth_group_banner(
        enabled=True, lambda_video=1, lambda_3d=0.25, teacher_layers=(0,)
    )
    assert "lambda_video=1.0" in line
    assert "lambda_3d=0.25" in line


# ---------------------------------------------------------------------------
# Synthetic pixels
# ---------------------------------------------------------------------------


def test_synthetic_canvas_pixels_shape_and_range() -> None:
    pixels = make_synthetic_canvas_pixels(2)
    assert pixels.shape == (2, 1, 3, 384, 320)
    assert pixels.dtype == torch.float32
    assert pixels.min() >= 0.0
    assert pixels.max() <= 255.0
    # Uniform 0-255 noise: the mean should sit near the midpoint.
    assert 110.0 < pixels.mean().item() < 140.0

    # Fresh draws are independent (the preflight reuses ONE tensor, which is
    # what makes its determinism check meaningful).
    again = make_synthetic_canvas_pixels(2)
    assert not torch.equal(pixels, again)


# ---------------------------------------------------------------------------
# Preflight (V4)
# ---------------------------------------------------------------------------


def test_preflight_passes_for_a_healthy_teacher() -> None:
    distiller = _FakeDistiller()
    report = run_depth_group_preflight(distiller, spec=_spec(), steps=3)
    assert report["layers"] == 4
    assert report["shape"] == (1, 480, 2048)
    assert report["finite"] is True
    assert report["deterministic"] is True
    assert distiller.calls == 4  # 3 timed + 1 determinism re-run
    assert report["mean_step_time_s"] > 0


def test_preflight_rejects_wrong_shape() -> None:
    distiller = _FakeDistiller(num_query=432)
    with pytest.raises(RuntimeError, match="expected \\(1, 480, 2048\\)"):
        run_depth_group_preflight(distiller, spec=_spec())


def test_preflight_rejects_nan() -> None:
    distiller = _FakeDistiller(finite=False)
    with pytest.raises(RuntimeError, match="NaN/Inf"):
        run_depth_group_preflight(distiller, spec=_spec())


def test_preflight_rejects_non_deterministic_teacher() -> None:
    """A frozen teacher that drifts is silently in train() mode — fail fast."""
    distiller = _FakeDistiller(deterministic=False)
    with pytest.raises(RuntimeError, match="not deterministic"):
        run_depth_group_preflight(distiller, spec=_spec(), steps=1)


def test_preflight_rejects_empty_output() -> None:
    class _Empty(_FakeDistiller):
        def forward(self, pixels):
            self.calls += 1
            return []

    with pytest.raises(RuntimeError, match="no layers"):
        run_depth_group_preflight(_Empty(), spec=_spec())


def test_preflight_rejects_bad_step_count() -> None:
    with pytest.raises(ValueError, match="steps must be >= 1"):
        run_depth_group_preflight(_FakeDistiller(), spec=_spec(), steps=0)


def test_preflight_respects_a_custom_canvas() -> None:
    distiller = _FakeDistiller()
    pixels = make_synthetic_canvas_pixels(3, height=320, width=256)
    report = run_depth_group_preflight(distiller, spec=_spec(), pixels=pixels, steps=1)
    assert report["shape"] == (3, 480, 2048)
