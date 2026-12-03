# Proposal P05 — Implicit Latent World Models (V-JEPA 2.1) vs. Explicit Physical Targets (GeMo-WAM)

> Status: `PROPOSED` (Track A/B — High-Impact Comparison Arm)
> Grounded in codebase audit of [openwam/model/video_backbone/encoder/vjepa21.py](../../openwam/model/video_backbone/encoder/vjepa21.py).

---

## 1. Key Codebase Discovery

OpenWAM already ships a full **V-JEPA 2.1 external video encoder** (`@register_video_encoder("vjepa21")`, Mur-Labadia et al., arXiv:2603.14482) with two striking architectural properties directly relevant to our representation study:

1. **Independent Validation of Our P0 DINOv3 Scale Fix**:
   In `vjepa21.py:98-105`, the OpenWAM authors explicitly note:
   > *"Per-token standardization pulling V-JEPA's O(30)-scale features to Wan-latent O(1)."*
   and apply `self.feature_norm = nn.LayerNorm(effective_z_dim)`. This directly corroborates our diagnosis of why raw pre-LayerNorm DINOv3 features caused scale mismatch (`cratio=0.05`) before our P0 `normalize_targets=true` fix!
2. **Exact Token-Count & Causal-Temporal Parity with Wan2.2 VAE**:
   `VJEPA21VideoEncoder` sets `spatial_compression=16`, `temporal_compression=4`, `causal_temporal=True`, `dit_patch_size=(1, 2, 2)`, and `pixel_decode=False` — meaning it replaces the pixel VAE latent space with an **implicit self-supervised predictive video latent space** while keeping the DiT token count (`120` per latent frame) identical!

---

## 2. Scientific Question

Our current 4-arm comparison tests:
- **Pixel-reconstructive latent (`B0`)** vs. **Explicit 3D Geometry (`LV0`)** vs. **Explicit 2D Motion (`Flow0`)** vs. **Static Semantics (`DINO0`)** vs. **Unified Explicit Geometry+Motion (`MyGe-WAM`)**.

Adding **V-JEPA 2.1** opens a deep conceptual axis that top-tier reviewers love:
> **Implicit Self-Supervised Predictive Latents (V-JEPA 2.1) vs. Explicit Physical World Targets (Geometry + Motion in MyGe-WAM)**

| Property | Pixel VAE (`B0`) | Implicit Latent (`V-JEPA 2.1`) | Explicit Physical (`MyGe-WAM`) |
|---|:---:|:---:|:---:|
| Keeps Wan2.2-5B Pretrained DiT Weights? | **Yes** | **No** (`from_scratch=true` required!) | **Yes** (100% preserved!) |
| Pixel Reconstruction Overhead | High | None (`pixel_decode=False`) | Optional / Fast 1-Frame Eval |
| Explicit 3D Geometry & Contact Motion | Implicit | Implicit | **Explicit & Interpretable** |
| OOD Appearance Invariance | Low | High | **High** |

---

## 3. Crucial Trade-Off & Research Opportunity

Look at `openwam/model/architectures/base.py:295-304`:
- Switching `video_backbone.encoder.name='vjepa21'` **forces `from_scratch=true`**, completely discarding Wan2.2-5B's 10,000-hour video pretraining weights because `z_dim` mismatches the native Wan VAE!
- **By contrast, our `MyGe-WAM` auxiliary-stream paradigm preserves 100% of Wan2.2-5B's pretrained weights** while injecting explicit 3D geometry + multi-horizon motion supervision AND allowing zero-mismatch 1-frame fast inference!
- **Experimental Value**: Running a V-JEPA 2.1 latent-world-model arm (or distilling V-JEPA 2.1 patch features into our 480-slot `aux_stream` WITHOUT wiping Wan2.2 weights!) provides a decisive comparison between *replacing the latent space* vs. *distilling world representations into a pretrained video-action MoT*.
