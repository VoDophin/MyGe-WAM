# Proposal P06 — Multi-Horizon Keyframe 3D Geometry Dynamics & B0 Warm-Start Gating

> Status: `PROPOSED` (Track B — High-Efficiency Training & Temporal 3D Upgrade)

---

## 1. Two Synergistic Ideas

### Idea A: Zero-Shock B0 Warm-Start Finetuning (`allow_missing_aux_stream=True` + `aux_gate_mode="per_view"`)
Our W10-1 codebase audit revealed that `ckpt_model_loader.py` previously crashed under `strict=True` when warm-starting any auxiliary stream from a pretrained `B0` checkpoint. With our `W10-1` fix plus `W6-2`'s zero-initialized `tanh(alpha)` residual gate:
- Starting from `B0` (88.9% on RoboTwin 2.0) with `alpha_init = 0.0`, the initial forward pass is **mathematically identical to B0** (zero catastrophic forgetting of Wan2.2 + ActionDiT!).
- As the 480 GeMo query slots converge over **5k–10k finetuning steps** (3×–6× cheaper than 30k from scratch!), `tanh(alpha)` smoothly ramps open per camera view, adding 3D geometric precision & OOD invariance on top of B0's strong baseline!

### Idea B: Multi-Horizon Keyframe 3D Geometry + Geometric Delta Loss (`temporal_geometry.py`)
Single-frame DA3 distillation (`t = 8`) only tells the policy *where* objects end up, missing mid-chunk contact/approach geometry (`t = 4`). By predicting DA3 features at two keyframes `(t=4, t=8)` on the **same 480 slots** (zero extra attention cost!) and adding an **inter-keyframe geometric change loss** on `Y(t=8) - Y(t=4)`:
- The student explicitly learns **3D geometric evolution** across the grasp/approach/place trajectory without needing a separate optical-flow teacher (optional pure-DA3 temporal alternative to CoTracker3, also avoiding CoTracker3's CC-BY-NC non-commercial license constraint!).

---

## 2. Verification Plan
- `tests/test_warmstart_aux_and_gradckpt.py`: verifies strict deploy rejection vs. finetune warm-start + gradient checkpointing on `lv1` GeMo-WAM.
- `openwam/model/architectures/dual_system/temporal_geometry.py`: unit-tested for keyframe indexing, delta cosine distance, and Torch multi-keyframe loss backprop.
- Cloud/Lab ablation (10k steps warm-started from B0): `B0` vs. `B0 -> GeMo-WAM (zero-init gate, 10k)` vs. `B0 -> Temporal-DA3 (t=4,8 + delta, 10k)` on Dev-10 `demo_clean` & `demo_randomized`.
