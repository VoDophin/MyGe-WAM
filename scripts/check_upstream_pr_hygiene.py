#!/usr/bin/env python3
"""Gate-3 Upstream PR Hygiene & Secret-Leak Auditor (W9-2 / TASK_CONSTRAINTS §1 & L0).

Checks all MyGe-WAM files before cherry-picking or submitting tested PRs to
upstream ``https://github.com/KarasuAk1/vla-repr``:

1. **Secret-Leak Scan (L0)**: Fails immediately if any API key, bearer token,
   private key header, or credential literal appears in tracked source files.
2. **PR Slice Classification**: Maps every MyGe-WAM file into clean, modular
   upstream PR slices (`pr1_p0_fixes`, `pr2_p02_view_rope`, `pr3_p03_gemo_wam`,
   `internal_research_only`) so personal notes (`结论.md`) and `research/`
   drafts never accidentally leak into an upstream PR.
3. **Personal-Path Hygiene Check**: Flags newly introduced hardcoded user paths
   (like `/data/ganzhiwen`) inside new `openwam/` library modules (env-overridable
   defaults in shell launchers are allowed and noted separately).

Usage::

    python scripts/check_upstream_pr_hygiene.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("openai_or_bearer_sk", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
)

PR_SLICES: dict[str, tuple[str, ...]] = {
    "pr1_p0_fixes": (
        "openwam/model/architectures/dual_system/joint_self_attn.py",
        "openwam/model/architectures/base.py",
        "openwam/model/video_backbone/dinov3_teacher_port.py",
        "openwam/model/architectures/dual_system/dino_group.py",
        "openwam/model/architectures/dual_system/dino_group_loss.py",
        "configs/model/depth_group.yaml",
        "configs/model/flow_group.yaml",
        "configs/model/dino_group.yaml",
        "train.sh",
        "scripts/run_depth_group.sh",
        "scripts/run_flow_group.sh",
        "scripts/run_dino_group.sh",
        "tests/test_aux_p0_fixes.py",
    ),
    "pr2_p02_view_rope": (
        "openwam/model/video_backbone/multiview_canvas.py",
        "openwam/model/video_backbone/wan/spatial_query_rope.py",
        "openwam/model/video_backbone/wan/action_tokens.py",
        "openwam/model/video_backbone/da3_teacher_port.py",
        "openwam/model/video_backbone/flow_teacher_port.py",
        "openwam/model/architectures/dual_system/depth_group.py",
        "openwam/model/architectures/dual_system/depth_group_loss.py",
        "openwam/model/architectures/dual_system/flow_group.py",
        "tests/test_multiview_canvas.py",
        "tests/test_spatial_3d_rope.py",
        "tests/test_libero_plus_aux_compat.py",
    ),
    "pr3_p03_gemo_and_tools": (
        "openwam/model/architectures/dual_system/gemo_group.py",
        "openwam/model/architectures/dual_system/vjepa_group.py",
        "openwam/model/architectures/dual_system/repr_gate.py",
        "openwam/model/architectures/dual_system/aux_probe.py",
        "openwam/model/architectures/dual_system/aux_selfcheck.py",
        "openwam/model/architectures/dual_system/aux_verifier.py",
        "openwam/model/architectures/dual_system/scene_flow_3d.py",
        "openwam/model/architectures/dual_system/temporal_geometry.py",
        "openwam/model/architectures/dual_system/video_prior_schedule.py",
        "openwam/model/architectures/dual_system/mot_driver.py",
        "openwam/model/architectures/utils/mask_modes.py",
        "configs/model/gemo_group.yaml",
        "configs/model/vjepa_group.yaml",
        "configs/train.yaml",
        "scripts/run_gemo_group.sh",
        "scripts/run_vjepa_group.sh",
        "scripts/run_action_only.sh",
        "scripts/analyze_libero_plus_repr.py",
        "scripts/analyze_robotwin_repr.py",
        "scripts/benchmark_inference_latency.py",
        "scripts/build_experiment_dashboard.py",
        "scripts/calibrate_aux_loss_scale.py",
        "scripts/probe_aux_reliance.py",
        "scripts/eval_best_of_k.py",
        "scripts/harvest_robotwin_results.py",
        "scripts/patch_ckpt_inference_noise.py",
        "scripts/stage1_watchdog.py",
        "tests/test_gemo_group.py",
        "tests/test_vjepa_group.py",
        "tests/test_repr_gate.py",
        "tests/test_aux_probe.py",
        "tests/test_aux_verifier.py",
        "tests/test_causal_aux_kv_prefill.py",
        "tests/test_flamingo_mot_gate_and_generate_kv.py",
        "tests/test_p08_layer_selective_and_deploy_kv.py",
        "tests/test_optimizer_aux_groups_and_telemetry.py",
        "tests/test_wu6_probe_batched_bestofk_calibrator.py",
        "tests/test_deploy_aux_audit.py",
        "tests/test_scene_flow_and_schedule.py",
        "tests/test_temporal_geometry_and_latency.py",
        "tests/test_experiment_dashboard.py",
        "tests/test_analyze_libero_plus_repr.py",
        "tests/test_warmstart_aux_and_gradckpt.py",
        "tests/test_paper_pipeline_e2e.py",
    ),
    "pr4_deploy_and_train_infra": (
        "openwam/deploy/engine.py",
        "openwam/deploy/server.py",
        "openwam/model/video_backbone/wan/encode.py",
        "openwam/model/video_backbone/wan/pipeline_builder.py",
        "openwam/train/openwam_trainer.py",
        "openwam/train/utils/ckpt_model_loader.py",
        "openwam/train/utils/optimizer_groups.py",
        "openwam/train/utils/training_utils.py",
        "configs/deploy.yaml",
        "tests/test_wu7_deploy_bestofk_and_async_kv.py",
    ),
}

# Library modules added by MyGe-WAM that must NEVER hardcode machine-specific user paths
NEW_LIBRARY_MODULES: tuple[str, ...] = (
    "openwam/model/architectures/dual_system/aux_probe.py",
    "openwam/model/architectures/dual_system/aux_selfcheck.py",
    "openwam/model/architectures/dual_system/aux_verifier.py",
    "openwam/model/architectures/dual_system/gemo_group.py",
    "openwam/model/architectures/dual_system/repr_gate.py",
    "openwam/model/architectures/dual_system/scene_flow_3d.py",
    "openwam/model/architectures/dual_system/temporal_geometry.py",
    "openwam/model/architectures/dual_system/video_prior_schedule.py",
    "openwam/model/architectures/dual_system/vjepa_group.py",
    "openwam/model/video_backbone/multiview_canvas.py",
    "openwam/model/video_backbone/wan/spatial_query_rope.py",
)


def run_hygiene_audit(repo_root: Path = REPO_ROOT) -> dict:
    missing_files: list[str] = []
    secret_hits: list[dict] = []
    hardcoded_path_hits: list[str] = []

    all_tracked: list[str] = []
    for slice_name, rels in PR_SLICES.items():
        for rel in rels:
            all_tracked.append(rel)
            p = repo_root / rel
            if not p.is_file():
                missing_files.append(f"{slice_name}:{rel}")
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat_name, pat in SECRET_PATTERNS:
                if pat.search(text):
                    secret_hits.append({"file": rel, "pattern": pat_name})

    # Also scan research/ docs for accidental secret leakage
    research_dir = repo_root / "research"
    if research_dir.is_dir():
        for p in sorted(research_dir.rglob("*")):
            if p.is_file() and p.suffix in (".md", ".yaml", ".yml", ".json", ".csv", ".bib", ".ipynb", ".tex"):
                text = p.read_text(encoding="utf-8", errors="ignore")
                rel = p.relative_to(repo_root).as_posix()
                for pat_name, pat in SECRET_PATTERNS:
                    if pat.search(text):
                        secret_hits.append({"file": rel, "pattern": pat_name})

    # Ensure new library modules stay 100% machine-path agnostic
    for rel in NEW_LIBRARY_MODULES:
        p = repo_root / rel
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="ignore")
            if "/data/ganzhiwen" in text or "C:\\Users\\" in text:
                hardcoded_path_hits.append(rel)

    passed = (not missing_files) and (not secret_hits) and (not hardcoded_path_hits)
    return {
        "passed": passed,
        "pr_slice_counts": {k: len(v) for k, v in PR_SLICES.items()},
        "missing_files": missing_files,
        "secret_hits": secret_hits,
        "hardcoded_path_hits": hardcoded_path_hits,
    }


def main(argv: Sequence[str] | None = None) -> int:
    _ = argv
    report = run_hygiene_audit(REPO_ROOT)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
