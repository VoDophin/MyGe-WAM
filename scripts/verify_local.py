#!/usr/bin/env python3
"""Zero-dependency local verification gate for Windows / non-GPU waves.

Runs:
1. ``py_compile`` syntax check across all MyGe-WAM modified/added Python files.
2. Pure-stdlib unit tests for ``scripts/analyze_robotwin_repr.py``.
3. Pure-math unit tests for ``scripts/calibrate_aux_loss_scale.py``.
4. Direct-loaded pure-stdlib unit tests for ``aux_probe.py`` (W1-1) &
   ``multiview_canvas.py`` (W1-2) without triggering ``openwam.model`` -> ``torch``.
5. Launcher script & YAML config hygiene assertions (P0 fixes).
6. Autonomous Research OS presence check.
"""

from __future__ import annotations

import importlib.util
import py_compile
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_direct(name: str, rel_path: str):
    """Load a pure-Python module by file path (bypasses package __init__ torch imports)."""
    full = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(full))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    py_files = [
        "openwam/model/architectures/dual_system/joint_self_attn.py",
        "openwam/model/architectures/dual_system/mot_driver.py",
        "openwam/model/architectures/utils/mask_modes.py",
        "openwam/model/architectures/base.py",
        "openwam/model/architectures/dual_system/depth_group.py",
        "openwam/model/architectures/dual_system/depth_group_loss.py",
        "openwam/model/architectures/dual_system/flow_group.py",
        "openwam/model/architectures/dual_system/dino_group.py",
        "openwam/model/architectures/dual_system/dino_group_loss.py",
        "openwam/model/architectures/dual_system/gemo_group.py",
        "openwam/model/architectures/dual_system/vjepa_group.py",
        "openwam/model/architectures/dual_system/repr_gate.py",
        "openwam/model/architectures/dual_system/aux_probe.py",
        "openwam/model/architectures/dual_system/aux_selfcheck.py",
        "openwam/model/architectures/dual_system/aux_verifier.py",
        "openwam/model/architectures/dual_system/scene_flow_3d.py",
        "openwam/model/architectures/dual_system/temporal_geometry.py",
        "openwam/model/architectures/dual_system/video_prior_schedule.py",
        "openwam/model/video_backbone/da3_teacher_port.py",
        "openwam/model/video_backbone/flow_teacher_port.py",
        "openwam/model/video_backbone/dinov3_teacher_port.py",
        "openwam/model/video_backbone/multiview_canvas.py",
        "openwam/model/video_backbone/wan/action_tokens.py",
        "openwam/model/video_backbone/wan/encode.py",
        "openwam/model/video_backbone/wan/pipeline_builder.py",
        "openwam/model/video_backbone/wan/spatial_query_rope.py",
        "openwam/deploy/engine.py",
        "openwam/deploy/server.py",
        "openwam/train/openwam_trainer.py",
        "openwam/train/utils/ckpt_model_loader.py",
        "openwam/train/utils/optimizer_groups.py",
        "openwam/train/utils/training_utils.py",
        "scripts/analyze_libero_plus_repr.py",
        "scripts/analyze_robotwin_repr.py",
        "scripts/benchmark_inference_latency.py",
        "scripts/build_experiment_dashboard.py",
        "scripts/calibrate_aux_loss_scale.py",
        "scripts/check_upstream_pr_hygiene.py",
        "scripts/eval_best_of_k.py",
        "scripts/export_latex_tables.py",
        "scripts/failure_taxonomy_summary.py",
        "scripts/harvest_robotwin_results.py",
        "scripts/patch_ckpt_inference_noise.py",
        "scripts/plot_repr_diagnostics.py",
        "scripts/probe_aux_reliance.py",
        "scripts/run_mechanism_micro_experiments.py",
        "scripts/run_wu4_experiments.py",
        "scripts/run_wu5_experiments.py",
        "scripts/run_wu6_experiments.py",
        "scripts/run_wu7_experiments.py",
        "scripts/run_colab_cuda_benchmarks.py",
        "scripts/stage1_watchdog.py",
        "scripts/verify_local.py",
        "tests/test_aux_p0_fixes.py",
        "tests/test_aux_probe.py",
        "tests/test_aux_verifier.py",
        "tests/test_causal_aux_kv_prefill.py",
        "tests/test_deploy_aux_audit.py",
        "tests/test_flamingo_mot_gate_and_generate_kv.py",
        "tests/test_p08_layer_selective_and_deploy_kv.py",
        "tests/test_optimizer_aux_groups_and_telemetry.py",
        "tests/test_wu6_probe_batched_bestofk_calibrator.py",
        "tests/test_wu7_deploy_bestofk_and_async_kv.py",
        "tests/test_multiview_canvas.py",
        "tests/test_spatial_3d_rope.py",
        "tests/test_gemo_group.py",
        "tests/test_vjepa_group.py",
        "tests/test_repr_gate.py",
        "tests/test_scene_flow_and_schedule.py",
        "tests/test_analyze_libero_plus_repr.py",
        "tests/test_analyze_robotwin_repr.py",
        "tests/test_experiment_dashboard.py",
        "tests/test_export_latex_tables.py",
        "tests/test_failure_taxonomy_summary.py",
        "tests/test_harvest_robotwin_results.py",
        "tests/test_libero_plus_aux_compat.py",
        "tests/test_paper_pipeline_e2e.py",
        "tests/test_plot_repr_diagnostics.py",
        "tests/test_stage1_watchdog.py",
        "tests/test_temporal_geometry_and_latency.py",
        "tests/test_warmstart_aux_and_gradckpt.py",
    ]
    for rel in py_files:
        py_compile.compile(str(REPO_ROOT / rel), doraise=True)
    print(f"[PASS] py_compile: {len(py_files)} files")

    # 2. Pure-stdlib RoboTwin analyzer tests
    import tests.test_analyze_robotwin_repr as t_analyze

    t_analyze.test_exact_mcnemar_test_known_cases()
    t_analyze.test_wilson_ci_bounds()
    t_analyze.test_classify_task_axes()
    with tempfile.TemporaryDirectory() as td:
        t_analyze.test_end_to_end_analysis_and_ood_retention(Path(td))
    with tempfile.TemporaryDirectory() as td:
        t_analyze.test_load_robotwin_eval_dir(Path(td))
    print("[PASS] test_analyze_robotwin_repr: 5/5 tests")

    # 3. Gradient calibrator pure-math tests
    from scripts.calibrate_aux_loss_scale import compute_recommended_loss_scale

    rep_ratio = compute_recommended_loss_scale([4.0, 4.0], [0.5, 0.5], target_ratio=0.25)
    assert abs(rep_ratio["recommended_loss_scale"] - 2.0) < 1e-9
    rep_ref = compute_recommended_loss_scale([4.0, 4.0], [0.5, 0.5], reference_aux_grad_norm=1.5)
    assert abs(rep_ref["recommended_loss_scale"] - 3.0) < 1e-9
    print("[PASS] calibrate_aux_loss_scale math: 2/2 tests")

    # 4. Direct-loaded W1-1 causal probe pure-stdlib tests
    aux_probe = _load_direct("_local_aux_probe", "openwam/model/architectures/dual_system/aux_probe.py")
    head = aux_probe.build_lcanvas_view_slot_mask((24, 20), "head")
    left = aux_probe.build_lcanvas_view_slot_mask((24, 20), "left")
    right = aux_probe.build_lcanvas_view_slot_mask((24, 20), "right")
    assert sum(head) == 320 and sum(left) == 80 and sum(right) == 80
    assert all((int(head[k]) + int(left[k]) + int(right[k])) == 1 for k in range(480))
    clean = [[1.0] * 20 for _ in range(4)]
    pert = [[(3.0 if d < 3 else 1.0) for d in range(20)] for _ in range(4)]
    div = aux_probe.compute_action_divergence(clean, pert)
    assert abs(div["per_group_rmse"]["left_xyz"] - 2.0) < 1e-12
    assert div["per_group_rmse"]["right_xyz"] == 0.0
    assert aux_probe.normalized_head_entropy([1.0, 0.0, 0.0, 0.0]) == 0.0
    assert abs(aux_probe.normalized_head_entropy([0.25, 0.25, 0.25, 0.25]) - 1.0) < 1e-12
    md = aux_probe.summarize_probe_report(
        [aux_probe.LayerAttentionRecord(0, 0.4, 0.0, 0.35, 0.25, [0.7, 0.0], 0.0)],
        {"zero": div},
        arm_name="LV0",
    )
    assert "Causal Auxiliary-Representation Probe Report (`LV0`)" in md
    print("[PASS] aux_probe (W1-1 stdlib): 4/4 tests")

    # 5. Direct-loaded W1-2 multiview_canvas pure-stdlib tests
    mv = _load_direct("_local_multiview_canvas", "openwam/model/video_backbone/multiview_canvas.py")
    layout = mv.DEFAULT_LCANVAS_LAYOUT
    idx_map = mv.slot_index_map(layout)
    assert sorted(idx_map["head"] + idx_map["left"] + idx_map["right"]) == list(range(480))
    mags = [0.0] * 480
    for i in idx_map["head"][:10]:
        mags[i] = 1.0
    for i in idx_map["left"] + idx_map["right"]:
        mags[i] = 10.0
    weights = mv.compute_per_view_motion_weights_pure(mags, layout=layout)
    assert weights[idx_map["head"][0]] == 5.0
    assert abs(weights[idx_map["left"][0]] - 1.0) < 1e-9
    print("[PASS] multiview_canvas (W1-2 stdlib): 2/2 tests")

    # 5b. Direct-loaded W2-1 3D spatial query RoPE pure-stdlib tests
    sr = _load_direct("_local_spatial_rope", "openwam/model/video_backbone/wan/spatial_query_rope.py")
    assert sr.wan3d_complex_pair_splits(128) == (22, 21, 21)
    assert all(sum(sr.wan3d_complex_pair_splits(hd)) == hd // 2 for hd in (8, 16, 32, 64, 96, 128))
    coords = sr.compute_spatial_3d_query_coords((24, 20), (12, 10), temporal_index=1.0)
    assert len(coords) == 480
    sub = [coords[0], coords[1], coords[20], coords[21]]
    assert abs(sum(c[1] for c in sub) / 4.0) < 1e-12 and abs(sum(c[2] for c in sub) / 4.0) < 1e-12
    assert sr.rope_inner_product_score((0.0, 0.0, 0.0), coords[0]) > sr.rope_inner_product_score((0.0, 0.0, 0.0), coords[479]) + 0.15
    print("[PASS] spatial_query_rope (W2-1 stdlib): 3/3 tests")

    # 5c. Direct-loaded W2-2 GeMo-WAM EMA loss balancer & YAML checks
    gemo = _load_direct("_local_gemo_group", "openwam/model/architectures/dual_system/gemo_group.py")
    bal = gemo.GeMoLossBalancer(depth_weight=1.0, flow_weight=1.0, decay=0.9, enabled=True)
    sd, sf = bal.update_and_get_scales(2.0, 0.2)
    assert abs((sd * 2.0) - (sf * 0.2)) < 1e-9
    bal2 = gemo.GeMoLossBalancer(depth_weight=3.0, flow_weight=1.0, decay=0.9, enabled=True)
    sd2, sf2 = bal2.update_and_get_scales(2.0, 0.2)
    assert abs((sd2 * 2.0) / (sf2 * 0.2) - 3.0) < 1e-9
    gemo_yaml = (REPO_ROOT / "configs/model/gemo_group.yaml").read_text(encoding="utf-8")
    assert "rope_mode: spatial_3d" in gemo_yaml
    assert "per_view_canvas: true" in gemo_yaml
    assert "fast_inference_first_frame_only: true" in gemo_yaml
    assert "lambda_gemo: 0.0" in (REPO_ROOT / "configs/train.yaml").read_text(encoding="utf-8")
    print("[PASS] gemo_group (W2-2 stdlib & config): 3/3 tests")

    # 5d. Direct-loaded W3-2 P04 test-time verifier pure-stdlib tests
    ver = _load_direct("_local_aux_verifier", "openwam/model/architectures/dual_system/aux_verifier.py")
    sc = ver.score_cross_layer_consistency_pure(
        [
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        ]
    )
    assert sc[0] > sc[1] > sc[2]
    ks = ver.score_kinematic_coherence_pure([1.0, 2.0, 2.0, 1.5], [1.0, 2.1, 0.02, 1.4])
    assert ks[2] < 0.05
    best_i, _ = ver.select_best_of_k([0.8, 0.9, 0.92, 0.85], ks)
    assert best_i == 1
    print("[PASS] aux_verifier (W3-2 stdlib): 2/2 tests")

    # 5e. Direct-loaded W3-3 RoboTwin multi-tag result harvester tests
    import tests.test_harvest_robotwin_results as t_harv

    t_harv.test_parse_harvest_spec_handles_windows_drive_paths()
    with tempfile.TemporaryDirectory() as td:
        t_harv.test_multi_tag_harvest_merges_and_audits(Path(td))
    print("[PASS] harvest_robotwin_results (W3-3 stdlib): 2/2 tests")

    # 5f. Direct-loaded W4-1 (3D scene flow), W4-3 (video annealing), W4-2 (SVG charts)
    sf = _load_direct("_local_scene_flow_3d", "openwam/model/architectures/dual_system/scene_flow_3d.py")
    m1 = sf.compute_pseudo_3d_displacement_pure(100.0, 100.0, 1.0, 132.0, 100.0, 2.0)
    m2 = sf.compute_pseudo_3d_displacement_pure(100.0, 100.0, 5.0, 132.0, 100.0, 10.0)
    assert m1.valid and abs(m1.dlog_z - m2.dlog_z) < 1e-12
    assert not sf.compute_pseudo_3d_displacement_pure(100.0, 100.0, 0.5, 100.0, 100.0, 50.0).valid
    vps = _load_direct("_local_video_sched", "openwam/model/architectures/dual_system/video_prior_schedule.py")
    assert vps.compute_scheduled_lambda_video(0, 30000, start=1.0, end=0.2, warmup_frac=0.1) == 1.0
    assert abs(vps.compute_scheduled_lambda_video(16500, 30000, start=1.0, end=0.2, warmup_frac=0.1) - 0.6) < 1e-9
    assert abs(vps.compute_scheduled_lambda_video(30000, 30000, start=1.0, end=0.2, warmup_frac=0.1) - 0.2) < 1e-9
    import tests.test_plot_repr_diagnostics as t_plot

    t_plot.test_render_capability_radar_svg_produces_valid_svg()
    t_plot.test_render_attention_curve_svg_produces_valid_svg()
    import tests.test_failure_taxonomy_summary as t_fail

    with tempfile.TemporaryDirectory() as td:
        t_fail.test_failure_taxonomy_end_to_end(Path(td))
    assert "lambda_video_schedule: constant" in (REPO_ROOT / "configs/train.yaml").read_text(encoding="utf-8")
    print("[PASS] scene_flow_3d + video_prior_schedule + plot + failure_taxonomy (W4-1..W5-2): 6/6 tests")

    # 5g. Wave B (W6-1..W6-5) direct-loaded pure-stdlib tests
    vj = _load_direct("_local_vjepa_group", "openwam/model/architectures/dual_system/vjepa_group.py")
    assert vj.verify_vjepa_grid_alignment((384, 320), spatial_compression=16, query_grid_hw=(24, 20)) == (24, 20)
    rg = _load_direct("_local_repr_gate", "openwam/model/architectures/dual_system/repr_gate.py")
    assert rg.compute_tanh_gate_pure(0.0) == 0.0
    gated_v = rg.apply_per_view_gate_pure([1.0] * 480, (1.0, 0.5, 0.0))
    assert gated_v[16 * 20 + 10] == 0.0 and gated_v[0] > 0.7
    lib_layout = mv.LCanvasLayout(active_views=("head", "left"))
    lib_mask = mv.active_slot_mask_pure(lib_layout)
    assert sum(lib_mask) == 400 and lib_mask[16 * 20 + 10] is False
    import tests.test_stage1_watchdog as t_wd
    import tests.test_export_latex_tables as t_tex

    t_wd.test_watchdog_passes_healthy_gemo_run()
    t_wd.test_watchdog_kills_collapsed_dino_and_unwired_flow_and_regressed_action()
    with tempfile.TemporaryDirectory() as td:
        t_wd.test_watchdog_loads_jsonl(Path(td))
    t_tex.test_export_latex_table_bolds_best_and_adds_significance_stars()
    t_tex.test_export_latex_table_handles_real_experiment_registry_csv()
    import tests.test_deploy_aux_audit as t_dep

    t_dep.test_probe_and_best_of_k_use_canonical_make_schedule()
    t_dep.test_base_set_dtype_device_covers_all_five_aux_streams()
    t_dep.test_colab_notebook_is_valid_nbformat_json()
    t_dep.test_joint_self_attn_skips_mot_compile_for_aux_streams_source_check()
    sc_mod = _load_direct("_local_aux_selfcheck", "openwam/model/architectures/dual_system/aux_selfcheck.py")
    import types as _types

    fake_arch = _types.SimpleNamespace(
        gemo_group_spec=_types.SimpleNamespace(
            num_query_tokens=480,
            grid_h=24,
            grid_w=20,
            readout_layers=(14, 19, 24, 29),
            timestep_mode="inherit",
            rope_mode="spatial_3d",
            per_view_canvas=True,
            aux_gate_mode="per_view",
            inference_noise_mode="fixed",
            fast_inference_first_frame_only=True,
        )
    )
    banner = sc_mod.format_aux_startup_banner(fake_arch, lambda_video=1.0, lambdas={"lambda_gemo": 0.1})
    assert "AUX_STREAM_ARM=gemo" in banner and "fast_eval_1frame=True" in banner and "aux_gate_mode=per_view" in banner
    import tests.test_paper_pipeline_e2e as t_e2e

    with tempfile.TemporaryDirectory() as td:
        t_e2e.test_full_paper_asset_pipeline_end_to_end(Path(td))
    from scripts.check_upstream_pr_hygiene import run_hygiene_audit

    hygiene = run_hygiene_audit(REPO_ROOT)
    assert hygiene["passed"], f"PR hygiene failed: {hygiene}"
    import tests.test_warmstart_aux_and_gradckpt as t_ws

    t_ws.test_ckpt_loader_enables_warmstart_missing_aux_keys_only_on_finetune()
    tg = _load_direct("_local_temporal_geom", "openwam/model/architectures/dual_system/temporal_geometry.py")
    assert tg.select_keyframe_indices_pure(9, (4, 8)) == [4, 8]
    assert tg.compute_temporal_delta_consistency_pure([0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [2.0, 0.0]) < 1e-12
    import tests.test_temporal_geometry_and_latency as t_lat

    t_lat.test_mot_token_budget_confirms_3x_attention_speedup_for_fast_1frame()
    t_lat.test_summarize_latencies_ms_statistics()
    import tests.test_experiment_dashboard as t_dash

    t_dash.test_parse_ledger_statuses_counts_correctly()
    t_dash.test_summarize_registry_computes_real_deltas_without_fabrication()
    t_dash.test_build_and_render_live_repo_dashboard()
    import tests.test_analyze_libero_plus_repr as t_lib

    with tempfile.TemporaryDirectory() as td:
        t_lib.test_analyze_libero_plus_7_axes_mcnemar_and_latex(Path(td))
    import tests.test_causal_aux_kv_prefill as t_p07

    t_p07.test_chunk_kv_prefill_budget_confirms_18x_trunk_and_22x_attn_speedup()
    import tests.test_flamingo_mot_gate_and_generate_kv as t_fg

    t_fg.test_source_wiring_for_flamingo_mot_gate_and_generate_kv_prefill()
    import tests.test_p08_layer_selective_and_deploy_kv as t_p08

    t_p08.test_deploy_yaml_and_server_expose_aux_kv_prefill()
    import tests.test_optimizer_aux_groups_and_telemetry as t_opt

    t_opt.test_build_trainable_parameters_preserves_flat_list_when_no_overrides()
    t_opt.test_build_trainable_parameters_separates_aux_lr_and_zero_wd_gates()
    t_opt.test_collect_aux_gate_telemetry_pure_python()
    t_opt.test_gemo_loss_balancer_state_dict_resume_continuity()
    import tests.test_wu6_probe_batched_bestofk_calibrator as t_wu6

    t_wu6.test_p07_batched_best_of_4_achieves_72x_trunk_reduction_and_medoid_rejects_outlier()
    import tests.test_wu7_deploy_bestofk_and_async_kv as t_wu7

    t_wu7.test_deploy_config_and_server_expose_best_of_k()
    print("[PASS] Wave B + W7..W16 audit, E2E pipeline, warmstart, P06/P07/P08/Flamingo-MoT, Batched Best-of-K deploy & PR hygiene: 33/33 tests")

    # 6. Launcher & YAML P0 invariants
    train_sh = (REPO_ROOT / "train.sh").read_text(encoding="utf-8")
    run_depth = (REPO_ROOT / "scripts/run_depth_group.sh").read_text(encoding="utf-8")
    run_flow = (REPO_ROOT / "scripts/run_flow_group.sh").read_text(encoding="utf-8")
    run_dino = (REPO_ROOT / "scripts/run_dino_group.sh").read_text(encoding="utf-8")

    assert "TIMESTEP_MODE=sampled" not in train_sh
    assert "TIMESTEP_MODE=inherit" in train_sh
    assert 'TIMESTEP_MODE="inherit"' in run_depth
    assert "++model.architecture.depth_group.timestep_mode=${TIMESTEP_MODE}" in run_depth
    assert "+training.run_name=${RUN_NAME}" in run_depth
    assert "project.wandb.run_name=${RUN_NAME}" in run_depth
    assert 'VARIANT="${FLOW_GROUP_VARIANT:-both}"' in run_flow
    assert "project.wandb.run_name=${RUN_NAME}" in run_flow
    assert "project.wandb.run_name=${RUN_NAME}" in run_dino

    depth_yaml = (REPO_ROOT / "configs/model/depth_group.yaml").read_text(encoding="utf-8")
    flow_yaml = (REPO_ROOT / "configs/model/flow_group.yaml").read_text(encoding="utf-8")
    dino_yaml = (REPO_ROOT / "configs/model/dino_group.yaml").read_text(encoding="utf-8")
    assert "inference_noise_mode: fixed" in depth_yaml
    assert 'inference_noise_mode: "off"' in flow_yaml
    assert "inference_noise_mode: fixed" in dino_yaml
    assert "teacher_layers: [3, 6, 9, 12]" in dino_yaml
    assert "readout_layers: [14, 19, 24, 29]" in dino_yaml
    assert "normalize_targets: true" in dino_yaml
    assert "regularize_all_layers: true" in dino_yaml
    print("[PASS] P0 launcher & YAML config invariants")

    # 7. Autonomous Research OS files
    required_docs = [
        "research/CHARTER.md",
        "research/TASK_CONSTRAINTS.md",
        "research/EXPERIMENT_PLAN.md",
        "research/EXPERIMENT_LOG.md",
        "research/UPSTREAM_DIFF_LOG.md",
        "research/ROADMAP.md",
        "research/LEDGER.md",
        "research/CONTEXT.md",
        "research/HANDOFF.md",
        "research/LITERATURE.md",
        "research/PROPOSALS/P01_diagnostic_matrix_and_causal_probing.md",
        "research/PROPOSALS/P02_view_decoupled_3d_rope_aux.md",
        "research/PROPOSALS/P03_hybrid_geometry_motion_3d_flow.md",
        "research/PROPOSALS/P04_test_time_aux_verifier.md",
        "research/PROPOSALS/P05_vjepa_latent_vs_explicit_gemo.md",
        "research/PROPOSALS/P06_multi_horizon_3d_dynamics.md",
        "research/PROPOSALS/P07_causal_aux_kv_prefill.md",
        "research/PROPOSALS/P08_layer_selective_aux_injection.md",
        "research/KNOWLEDGE_NOTES/README.md",
        "research/KNOWLEDGE_NOTES/01_wam_mot_and_flow_matching.md",
        "research/KNOWLEDGE_NOTES/02_3d_rope_and_multiview_geometry.md",
        "research/KNOWLEDGE_NOTES/03_representation_collapse_gating_and_probing.md",
        "research/KNOWLEDGE_NOTES/04_training_infra_grad_ckpt_and_deploy.md",
        "research/KNOWLEDGE_NOTES/05_scientific_experiments_and_diagnosis.md",
        "research/KNOWLEDGE_NOTES/06_frozen_vision_teachers_da3_cotracker3_dinov3_vjepa.md",
        "research/KNOWLEDGE_NOTES/07_optimizer_lr_schedules_and_warmstart_dynamics.md",
        "research/KNOWLEDGE_NOTES/08_end_to_end_code_walkthrough_and_faq.md",
        "research/KNOWLEDGE_NOTES/09_test_time_scaling_batched_kv_and_causal_probing.md",
        "research/KNOWLEDGE_NOTES/10_async_denoising_schedules_and_closed_loop_control.md",
        "research/reports/rtx5090_gpu_verified.json",
        "configs/experiment/robotwin_gemo_from_b0_5090.yaml",
        "scripts/lyouyou_env.sh",
        "scripts/run_lyouyou_stage0_shadow_eval.sh",
        "scripts/lyouyou_download_robotwin50.sh",
        "scripts/run_lyouyou_train_gemo_from_b0.sh",
        "research/PAPER_OUTLINE.md",
        "research/PAPER_DRAFT_SECTIONS.md",
        "research/paper/main.tex",
        "research/references.bib",
        "research/dev10_tasks.txt",
        "research/notebooks/myge_wam_gate1_colab.ipynb",
        "scripts/gcp_gpu_spot_plan.md",
        "scripts/run_stage0_eval_sweep.sh",
        "scripts/run_stage4_libero_plus_eval.sh",
        "configs/model/vjepa_group.yaml",
        "research/robotwin_dev10_taxonomy.json",
        "research/reports/experiment_registry.csv",
        "research/stage1_matrix.yaml",
        "scripts/cloud_gate1_runner.sh",
        "scripts/run_action_only.sh",
        "scripts/run_vjepa_group.sh",
    ]
    for doc in required_docs:
        p = REPO_ROOT / doc
        assert p.is_file() and p.stat().st_size > 100, f"Missing or empty doc: {doc}"
    print(f"[PASS] Research OS docs: {len(required_docs)}/{len(required_docs)} present")

    print("\nALL LOCAL VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
