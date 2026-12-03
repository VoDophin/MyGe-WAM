"""T7b: SwanLab tracker adapter + depth-group metric plumbing (V7).

Contract:

* ``OPENWAM_TRACKER`` unset -> the official wandb path is taken unchanged (R1);
* ``OPENWAM_TRACKER=swanlab`` -> a wandb-shaped adapter (``.log``/``.finish``);
* swanlab missing, un-installable, or network-down -> ``_NoopRun`` (training
  must survive an offline tracker);
* every adapter method swallows its own errors — a tracker failure costs you a
  graph, never a run;
* the API key comes from the env or an R0 secrets file and is never logged;
* ``loss_3d`` / ``loss_3d_q{L}`` reach the tracker only when the arm is live.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from openwam.train.utils.training_utils import (
    _NoopRun,
    _SwanLabRun,
    init_swanlab,
    init_wandb,
    read_swanlab_api_key,
    reduce_step_metrics,
)


@pytest.fixture(autouse=True)
def _clean_tracker_env(monkeypatch):
    """Every test starts from a clean tracker environment."""
    for key in ("OPENWAM_TRACKER", "SWANLAB_API_KEY", "SWANLAB_API_KEY_FILE", "SWANLAB_MODE", "SWANLAB_LOG_DIR"):
        monkeypatch.delenv(key, raising=False)
    yield


def _cfg():
    """A DictConfig shaped exactly like the trainer's cfg (``cfg.project.wandb``)."""
    return OmegaConf.create(
        {"project": {"wandb": {"project": "openwam-depth-group", "run_name": "lv0-test"}}}
    )


# ---------------------------------------------------------------------------
# Noop / adapter behaviour
# ---------------------------------------------------------------------------


def test_noop_run_accepts_everything() -> None:
    run = _NoopRun()
    assert run.log({"train/loss": 1.0}, step=0) is None
    assert run.log({}, step=1, commit=True) is None
    assert run.finish() is None


def test_swanlab_run_forwards_log_and_finish() -> None:
    logged = []
    inner = SimpleNamespace(
        log=lambda payload, step=None: logged.append((payload, step)),
        finish=lambda: logged.append("finished"),
    )
    run = _SwanLabRun(inner)
    run.log({"train/loss": 0.5}, step=7)
    run.finish()
    assert logged == [({"train/loss": 0.5}, 7), "finished"]


def test_swanlab_run_survives_a_broken_tracker() -> None:
    """A tracker that raises must not propagate into the training loop."""

    class _Broken:
        def log(self, *args, **kwargs):
            raise ConnectionError("network down")

        def finish(self):
            raise ConnectionError("network down")

    run = _SwanLabRun(_Broken())
    run.log({"train/loss": 1.0}, step=0)  # must not raise
    run.finish()  # must not raise


# ---------------------------------------------------------------------------
# init_wandb dispatch (R1)
# ---------------------------------------------------------------------------


def test_init_wandb_dispatch_requires_the_env_var(monkeypatch) -> None:
    """Without OPENWAM_TRACKER=swanlab the official wandb path is untouched."""
    import sys

    # Force the official path's ``import wandb`` to fail so it returns None
    # instead of really contacting wandb.
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setattr(
        "openwam.train.utils.training_utils.init_swanlab",
        lambda cfg: pytest.fail("swanlab branch taken without OPENWAM_TRACKER"),
    )
    assert init_wandb(_cfg()) is None


def test_init_wandb_routes_to_swanlab(monkeypatch) -> None:
    sentinel = _NoopRun()
    monkeypatch.setenv("OPENWAM_TRACKER", "swanlab")
    monkeypatch.setattr("openwam.train.utils.training_utils.init_swanlab", lambda cfg: sentinel)
    assert init_wandb(_cfg()) is sentinel


def test_init_swanlab_requires_project() -> None:
    assert init_swanlab(OmegaConf.create({"project": {"wandb": None}})) is None
    assert init_swanlab(OmegaConf.create({"project": {"wandb": {"project": None}}})) is None


# ---------------------------------------------------------------------------
# API key handling (R0)
# ---------------------------------------------------------------------------


def test_api_key_from_env(monkeypatch) -> None:
    monkeypatch.setenv("SWANLAB_API_KEY", "  env-key  ")
    assert read_swanlab_api_key() == "env-key"


def test_api_key_from_secrets_file(monkeypatch, tmp_path) -> None:
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    key_file = secrets / "swanlab_api_key"
    key_file.write_text("file-key\n", encoding="utf-8")
    monkeypatch.setenv("SWANLAB_API_KEY_FILE", str(key_file))
    assert read_swanlab_api_key() == "file-key"


def test_api_key_missing_returns_none(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SWANLAB_API_KEY_FILE", str(tmp_path / "absent"))
    assert read_swanlab_api_key() is None


def test_api_key_empty_file_returns_none(monkeypatch, tmp_path) -> None:
    key_file = tmp_path / "empty"
    key_file.write_text("   \n", encoding="utf-8")
    monkeypatch.setenv("SWANLAB_API_KEY_FILE", str(key_file))
    assert read_swanlab_api_key() is None


def test_api_key_is_never_logged(monkeypatch, caplog) -> None:
    import logging

    monkeypatch.setenv("SWANLAB_API_KEY", "super-secret-key")
    with caplog.at_level(logging.DEBUG):
        read_swanlab_api_key()
    assert "super-secret-key" not in caplog.text


# ---------------------------------------------------------------------------
# swanlab unavailable -> NoopRun
# ---------------------------------------------------------------------------


def test_init_swanlab_falls_back_to_noop_when_not_installed(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def _blocked(name, *args, **kwargs):
        if name == "swanlab":
            raise ImportError("No module named 'swanlab'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)
    assert isinstance(init_swanlab(_cfg()), _NoopRun)


def test_init_swanlab_falls_back_to_noop_when_init_raises(monkeypatch, tmp_path) -> None:
    fake = SimpleNamespace(
        login=lambda **kwargs: None,
        init=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setitem(__import__("sys").modules, "swanlab", fake)
    monkeypatch.setenv("SWANLAB_LOG_DIR", str(tmp_path / "logs"))
    assert isinstance(init_swanlab(_cfg()), _NoopRun)


def test_init_swanlab_returns_a_working_adapter(monkeypatch, tmp_path) -> None:
    logged = []

    class _FakeRun:
        def log(self, payload, step=None):
            logged.append((payload, step))

        def finish(self):
            logged.append("finished")

    fake = SimpleNamespace(
        login=lambda **kwargs: logged.append(("login", kwargs)),
        init=lambda **kwargs: _FakeRun(),
    )
    monkeypatch.setitem(__import__("sys").modules, "swanlab", fake)
    monkeypatch.setenv("SWANLAB_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("SWANLAB_MODE", "local")
    monkeypatch.setenv("SWANLAB_API_KEY", "test-key")

    run = init_swanlab(_cfg())
    assert isinstance(run, _SwanLabRun)
    # login must be called with save=False (R0: never persist credentials).
    login_calls = [entry for entry in logged if isinstance(entry, tuple) and entry[0] == "login"]
    assert login_calls, "expected swanlab.login to be called with the API key"
    assert login_calls[0][1]["save"] is False
    assert login_calls[0][1]["api_key"] == "test-key"
    run.log({"train/loss": 1.0}, step=3)
    run.finish()
    assert ({"train/loss": 1.0}, 3) in logged
    assert "finished" in logged


# ---------------------------------------------------------------------------
# Metric plumbing
# ---------------------------------------------------------------------------


def test_reduce_metrics_without_depth_group_is_unchanged() -> None:
    """R1: no distill term -> exactly the four official keys."""
    losses = {
        "total": torch.tensor(1.5),
        "video": torch.tensor(0.5),
        "action": torch.tensor(1.0),
    }
    grad_norm = torch.tensor(0.3)
    out = reduce_step_metrics(None, losses, grad_norm)
    assert set(out) == {"loss_total", "loss_video", "loss_action", "grad_norm"}
    assert out["loss_total"] == pytest.approx(1.5)


def test_reduce_metrics_carries_loss_3d_when_present() -> None:
    losses = {
        "total": torch.tensor(1.5),
        "video": torch.tensor(0.0),
        "action": torch.tensor(1.0),
        "distill": torch.tensor(0.25),
    }
    out = reduce_step_metrics(None, losses, torch.tensor(0.3))
    assert out["loss_3d"] == pytest.approx(0.25)
    assert set(out) == {"loss_total", "loss_video", "loss_action", "grad_norm", "loss_3d"}
