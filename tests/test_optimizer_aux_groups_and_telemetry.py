"""Pure-stdlib unit tests for W14-6 optimizer aux LR/zero-WD groups & W14-7 live gate telemetry."""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(_REPO_ROOT / rel))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


build_trainable_parameters = _load_mod(
    "_local_optimizer_groups", "openwam/train/utils/optimizer_groups.py"
).build_trainable_parameters


class _FakeParam:
    def __init__(self, name: str, requires_grad: bool = True) -> None:
        self.name = name
        self.requires_grad = requires_grad


class _FakeMod:
    def __init__(self, named: list[tuple[str, _FakeParam]]) -> None:
        self._named = named

    def parameters(self):
        return [p for _, p in self._named]

    def named_parameters(self):
        return list(self._named)


class _FakeTrainer:
    def __init__(self, modules: dict[str, _FakeMod]) -> None:
        self.architecture = types.SimpleNamespace(get_trainable_modules=lambda: modules)


def test_build_trainable_parameters_preserves_flat_list_when_no_overrides() -> None:
    p_v = _FakeParam("v.w")
    p_a = _FakeParam("a.w")
    p_aux = _FakeParam("query")
    trainer = _FakeTrainer(
        {
            "video_backbone": _FakeMod([("w", p_v)]),
            "action_backbone": _FakeMod([("w", p_a)]),
            "gemo_group_stream": _FakeMod([("query_stream.query", p_aux)]),
        }
    )
    out = build_trainable_parameters(trainer)
    assert isinstance(out, list) and out == [p_a, p_v, p_aux]


def test_build_trainable_parameters_separates_aux_lr_and_zero_wd_gates() -> None:
    p_v = _FakeParam("v.w")
    p_a = _FakeParam("a.w")
    p_aux_head = _FakeParam("depth_readout.w")
    p_flamingo = _FakeParam("action_aux_gate_alpha")
    p_repr = _FakeParam("aux_gate.alpha")
    trainer = _FakeTrainer(
        {
            "video_backbone": _FakeMod([("w", p_v)]),
            "action_backbone": _FakeMod([("w", p_a)]),
            "gemo_group_stream": _FakeMod(
                [
                    ("depth_readout.w", p_aux_head),
                    ("action_aux_gate_alpha", p_flamingo),
                    ("aux_gate.alpha", p_repr),
                ]
            ),
        }
    )
    groups = build_trainable_parameters(
        trainer,
        action_lr=2e-5,
        video_lr=1e-5,
        aux_lr=1e-4,
        aux_gate_zero_wd=True,
    )
    assert isinstance(groups, list) and len(groups) == 4
    gate_group = [g for g in groups if g.get("weight_decay") == 0.0]
    assert len(gate_group) == 1
    assert gate_group[0]["params"] == [p_flamingo, p_repr]
    assert gate_group[0]["lr"] == 1e-4
    aux_regular = [g for g in groups if g.get("lr") == 1e-4 and "weight_decay" not in g]
    assert len(aux_regular) == 1 and aux_regular[0]["params"] == [p_aux_head]


def test_collect_aux_gate_telemetry_pure_python() -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "_test_aux_selfcheck",
        str(Path(__file__).resolve().parents[1] / "openwam/model/architectures/dual_system/aux_selfcheck.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Disabled B0 -> empty telemetry dict
    b0_arch = types.SimpleNamespace()
    assert mod.collect_aux_gate_telemetry(b0_arch) == {}

    # Active GeMo with Flamingo-MoT + per_view repr_gate
    gemo_arch = types.SimpleNamespace(
        gemo_group_spec=types.SimpleNamespace(),
        gemo_group_stream=types.SimpleNamespace(
            action_aux_gate_alpha=[0.0, 0.0, 0.5, 1.0],
            aux_gate=types.SimpleNamespace(alpha=[0.5, 0.25, 0.0]),
        ),
    )
    tel = mod.collect_aux_gate_telemetry(gemo_arch)
    assert tel["aux_flamingo_gate_shallow_mean"] == 0.0
    assert abs(tel["aux_flamingo_gate_deep_mean"] - (math.tanh(0.5) + math.tanh(1.0)) / 2.0) < 1e-4
    assert tel["aux_repr_gate_right"] == 0.0
    assert tel["aux_repr_gate_head"] > tel["aux_repr_gate_left"] > 0.0


def test_gemo_loss_balancer_state_dict_resume_continuity() -> None:
    gemo_mod = _load_mod("_local_gemo_state", "openwam/model/architectures/dual_system/gemo_group.py")
    bal1 = gemo_mod.GeMoLossBalancer(depth_weight=1.0, flow_weight=1.0, decay=0.9, enabled=True)
    bal1.update_and_get_scales(2.0, 0.2)
    bal1.update_and_get_scales(1.8, 0.25)
    saved = bal1.state_dict()
    assert saved["ema_depth"] is not None and saved["ema_flow"] is not None

    # Resumed balancer must produce bit-identical next scales vs un-interrupted balancer!
    bal2 = gemo_mod.GeMoLossBalancer(depth_weight=1.0, flow_weight=1.0, decay=0.9, enabled=True)
    bal2.load_state_dict(saved)
    assert bal1.update_and_get_scales(1.5, 0.3) == bal2.update_and_get_scales(1.5, 0.3)
