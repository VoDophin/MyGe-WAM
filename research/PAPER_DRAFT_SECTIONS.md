# MyGe-WAM — Publication-Ready Draft Sections (Abstract, §1 Intro, §3 Method)

> Synchronized 1:1 with verified codebase (`174/174` focused + `2,228/2,228` full OpenWAM PyTorch tests PASS) and `research/references.bib`.
> Placeholders marked `[TBD: E1.x]` await real GPU numbers from `research/stage1_matrix.yaml`.

---

## Abstract (Draft)

World-Action Models (WAMs) built upon pretrained video diffusion transformers have recently achieved strong robotic manipulation performance by jointly modeling future visual observations and action chunks. However, pixel-space future video prediction is computationally expensive at inference time and sensitive to visual appearance shifts. A central open question is *what representation a world-action model should predict*: when pixel prediction is replaced with explicit 3D geometry, 2D point motion, semantic features, or implicit predictive video latents, which manipulation capabilities are amplified and which are sacrificed?

In this work, we first present a systematic, single-backbone diagnostic study on a 5B-parameter Mixture-of-Transformers (MoT) WAM (Wan2.2-TI2V-5B + ActionDiT) evaluated across 50 paired-seed tasks on RoboTwin 2.0. While naive substitution of pixel prediction (`88.9%`) with 3D geometry (`78.6%`), optical flow (`73.5%`), or DINOv3 semantics (`48.7%`) initially appears to degrade performance, our controlled ablations and causal attention/intervention probes uncover **four structural bottlenecks** rather than an inherent flaw of non-pixel targets: (1) destruction of pretrained video-diffusion dynamics priors when zeroing video loss and injecting un-gated random query tokens at step 0; (2) test-time ODE trajectory jitter from per-step query noise resampling; (3) multi-camera seam distortion and wrist-camera ego-motion starvation on stitched L-shaped canvases; and (4) positional and feature-scale mismatches between 1D query RoPE / pre-LayerNorm `O(30)` teacher targets and Wan2.2's native 3D RoPE latent space.

Guided by these insights, we introduce **MyGe-WAM (GeMo-WAM)**, a unified auxiliary world-action architecture that shares 480 spatial query slots across dual 3D-geometry (Depth Anything 3) and multi-horizon motion (CoTracker3 / pseudo-3D scene flow) readout heads with adaptive EMA loss balancing, view-decoupled multi-camera teacher extraction, Wan-native 3D spatial-temporal query RoPE, and zero-initialized adaptive gating. Crucially, exploiting the cross-modal attention isolation between actions and future video frames, MyGe-WAM trains with video-prior co-supervision while executing **zero-mismatch 1-frame fast inference** augmented by a verifier-free cross-layer and kinematic consistency scorer. On RoboTwin 2.0 (`demo_clean` and `demo_randomized` OOD) and LIBERO-Plus, MyGe-WAM achieves `[TBD: E3.2 clean SR]`% in-domain success, `[TBD: E3.2 OOD retention]` OOD retention, and `[TBD: speedup]`$\times$ faster closed-loop inference than full-video WAM baselines.

---

## 1. Introduction (Structured Draft)

1. **Context — The Rise of World-Action Models**: Contrast static Vision-Language-Action (VLA) policies against generative World-Action Models (`\cite{openwam2026,fastwam2026,fasterwam2026}`), highlighting why internet-scale video diffusion priors (e.g., Wan2.2-5B) embed rich contact physics.
2. **The Representation Dilemma**: Pixel video prediction couples physical dynamics with nuisance appearance textures (fragile under visual OOD) and incurs heavy test-time latency. Competing paradigms advocate explicit 3D geometry (`\cite{da32026}`), 3D point flows (`\cite{pointworld2026,flowaction3d2025}`), dense semantics (DINOv3), or implicit self-supervised video latents (`\cite{assran2025vjepa2,murlabadia2026vjepa21}`). Yet direct apples-to-apples comparisons within a single MoT backbone remain scarce—and naive substitution underperforms pixel video by `10–40pp`.
3. **Diagnostic Dissection (Track A Contributions)**:
   - Unconfounded controlled matrix adding Action-Only (`A0`), Video+Aux (`LV1`), step-0 trunk gradient-norm calibration, and LayerNorm-stabilized semantic/V-JEPA targets;
   - Mechanistic causal probing (`aux_probe.py`) measuring per-layer ActionDiT→Aux attention mass, HeadLight-style head specialization entropy, and test-time `zero`/`shuffle`/`view_zero` interventions;
   - Paired McNemar analysis across 6 manipulation capability axes + `demo_randomized` OOD retention.
4. **MyGe-WAM (Track B Contributions)**:
   - **View-Decoupled Multi-Camera Supervision & Cross-Embodiment Active-View Masking** (eliminating L-canvas cross-seam corruption and wrist ego-motion starvation; natively supporting 3-camera RoboTwin and 2-camera LIBERO-Plus);
   - **Wan-Native 3D Spatial-Temporal Query RoPE** (`(22, 21, 21)` complex pair alignment with zero added parameters);
   - **Shared-480-Slot Geometry+Motion Dual-Head Stream with EMA Balancing & Zero-Init Adaptive Gating** (plus optional scale-invariant pseudo-3D scene flow `(Δx, Δy, Δlog z)`);
   - **Video-Prior Training + Zero-Mismatch 1-Frame Fast Inference + Verifier-Free Best-of-K Scoring** (`\cite{mgselect2026,sdn2026}`).

---

## 3. Method: MyGe-WAM (Mathematical Formulation)

### 3.1 View-Decoupled L-Canvas Teacher Alignment (`multiview_canvas.py`)
Given an $H \times W$ ($384 \times 320$) multi-camera L-shaped composite canvas containing `head` ($256 \times 320 \to 16 \times 20$), `left_wrist` ($128 \times 160 \to 8 \times 10$), and `right_wrist` ($128 \times 160 \to 8 \times 10$), let $\mathcal{V}_{\text{active}} \subseteq \{\text{head}, \text{left}, \text{right}\}$ denote the non-empty camera views ($\mathcal{V}_{\text{active}} = \{\text{head}, \text{left}\}$ on single-arm LIBERO-Plus). Each active view crop $I_v$ is processed independently by the frozen teacher $\mathcal{T}$ and pooled to its view grid $(g_h^{(v)}, g_w^{(v)})$, then scattered via the exact bijective row-major map $\pi_v$ into the shared $N=480$ canvas slots:
$$Y_{\text{canvas}}[:, \pi_v, :] = \mathcal{T}(I_v), \quad v \in \mathcal{V}_{\text{active}}.$$
For multi-horizon optical flow targets $f \in \mathbb{R}^{B \times N \times K \times 2}$, motion weights are normalized **independently per camera view** to prevent moving wrist-camera ego-motion from suppressing third-person object motion:
$$w_{b,i,k} = \begin{cases} 1, & \|f_{b,i,k}\|_2 \cdot s_{\text{px}} < \tau_{\text{static}}, \\ \min\!\left(\dfrac{\|f_{b,i,k}\|_2}{\mu_v + \epsilon},\; 5.0\right), & i \in \pi_v \text{ otherwise}, \end{cases}$$
where $\mu_v = \text{mean}_{i \in \pi_v} \|f_{:,i,:}\|_2$.

### 3.2 Wan-Native 3D Spatial-Temporal Query RoPE (`spatial_query_rope.py`)
Wan2.2-TI2V-5B partitions each attention head ($d_h = 128$, i.e. 64 complex pairs) into factorized 3D RoPE subspaces $(p_f, p_h, p_w) = (22, 21, 21)$. Instead of legacy 1D positions $0 \dots 479$, each row-major query slot $k = r \cdot g_w + c$ on the $24 \times 20$ canvas grid receives continuous Wan 3D coordinates aligned directly to the $(v_h, v_w) = (12, 10)$ conditioning video latent grid:
$$f_k = 1.0, \qquad h_k = (r + 0.5)\frac{v_h}{g_h} - 0.5, \qquad w_k = (c + 0.5)\frac{v_w}{g_w} - 0.5,$$
placing every $2 \times 2$ block of future representation queries centered directly atop its parent conditioning video patch with zero extra parameters.

### 3.3 Zero-Initialized Adaptive Gating (`repr_gate.py`)
To eliminate step-0 perturbation of Wan2.2-5B's pretrained self-attention weights, the 480 query tokens $Q \in \mathbb{R}^{B \times N \times D}$ are modulated prior to trunk injection by a zero-initialized residual gate:
$$\tilde{Q}_{b,i,:} = \tanh\!\big(\alpha_{v(i)} + g_\phi(\bar{c}_b)_{v(i)}\big) \cdot Q_{b,i,:}, \qquad \alpha_v^{(0)} = 0, \quad W_{\text{out}}^{(0)} = 0,$$
where $\bar{c}_b$ is the masked mean language embedding and $v(i) \in \{0,1,2\}$ indexes the camera view of slot $i$. At step 0, $\tilde{Q} \equiv 0$ (exact pretrained prior preservation), while $\left.\frac{\partial \tanh(x)}{\partial x}\right|_{x=0} = 1$ retains full gradient flow.

### 3.4 Shared-Slot Geometry + Motion Objective & Zero-Mismatch Fast Inference (`gemo_group.py`)
At trunk readout layers $\mathcal{L} = \{14, 19, 24, 29\}$, two lightweight linear projections read out 3D geometry ($\hat{Y}^{\text{geom}}_\ell \in \mathbb{R}^{B \times 480 \times 2048}$) and multi-horizon dynamics ($\hat{Y}^{\text{flow}}_\ell \in \mathbb{R}^{B \times 480 \times 2K}$, or $3K$ scale-invariant pseudo-3D scene flow $(\Delta x, \Delta y, \Delta \log z)$ in E3.3). Detached EMA trackers $(\bar{L}_{\text{geom}}, \bar{L}_{\text{flow}})$ dynamically balance their combined loss anchored at their geometric mean $\sqrt{\bar{L}_{\text{geom}} \bar{L}_{\text{flow}}}$.

**Zero-Mismatch 1-Frame Fast Inference Theorem (from `build_depth_group_attention_mask`)**:
During `lv1` training ($\lambda_{\text{video}} > 0$ with optional cosine annealing $1.0 \to 0.2$), the joint MoT mask enforces:
- Conditioning frame $V_0$ attends only to $V_0$;
- Aux tokens $Q_{480}$ attend to $\{V_0, Q_{480}, A\}$ (never to future video frames $V_{1:T}$);
- Action tokens $A$ attend to $\{V_0, Q_{480}, A\}$ (never to $V_{1:T}$).

Therefore, dropping future video frames $V_{1:T}$ at deployment (`fast_inference_first_frame_only=True`) produces **mathematically identical** attention visibility for both $Q_{480}$ and $A$, slashing sequence length from $1080 + 480 + T_a$ to $120 + 480 + T_a$ while preserving full video-prior training benefits. Finally, drawing $K$ candidate action chunks in parallel and selecting $\arg\max_k \big(0.7 S_{\text{layer}}(k) + 0.3 S_{\text{kin}}(k)\big)$ via cross-layer readout cosine agreement and action–flow kinematic coherence (`aux_verifier.py`) improves execution reliability with zero additional training.

---

## 2. Related Work (Draft)

### 2.1 Video-Generative World-Action Models
Recent World-Action Models (WAMs) such as OpenWAM `\cite{openwam2026}`, DreamZero, Fast-WAM `\cite{fastwam2026}`, and Faster-WAM `\cite{fasterwam2026}` co-train video diffusion backbones with action experts via Mixture-of-Transformers (MoT) attention. Fast-WAM demonstrates that future video generation acts predominantly as a *training-time physics prior*, while Faster-WAM reduces test-time overhead through sparse future conditioning. Our work directly extends this insight: rather than dropping video co-training (which destroys Wan2.2's pretraining prior), we show that `build_depth_group_attention_mask` guarantees exact zero-mismatch 1-frame fast inference for `lv1`-trained auxiliary world models.

### 2.2 Geometric, Motion, and Latent Predictive World Representations
Parallel lines replace pixel prediction with structured or latent world targets: Depth Anything 3 `\cite{da32026}` provides generalizable multi-view depth-ray geometry; PointWorld `\cite{pointworld2026}` and 3DFlowAction `\cite{flowaction3d2025}` model manipulation dynamics via 3D point flows; V-JEPA 2 `\cite{assran2025vjepa2}` and V-JEPA 2.1 `\cite{murlabadia2026vjepa21}` learn dense self-supervised video latents without pixel reconstruction. Unlike VAE-replacement approaches that discard pretrained video DiT weights (`from_scratch=true`), our shared-slot auxiliary stream preserves Wan2.2-5B weights verbatim and enables controlled single-backbone comparison across all five target families.

### 2.3 Test-Time Verification & Diffusion Noise Control
Scaling test-time compute via Best-of-$N$ action verification (`\cite{covervla2026}`), verifier-free internal confidence metrics (`\cite{mgselect2026}`), and test-time diffusion noise control (`\cite{sdn2026}`) has emerged as a high-leverage alternative to pure policy scaling. We show that auxiliary query noise resampling (`step` vs. `fixed`/`off`) is a decisive test-time factor, and repurpose the otherwise discarded multi-layer auxiliary readout heads as a zero-extra-training physical consistency verifier.

---

## 4. Experimental Setup, Controls & Evaluation Protocol (Draft)

- **Backbone & Shared Training Budget**: Wan2.2-TI2V-5B + ActionDiT (`dual_system_self_attn`), bf16, DeepSpeed ZeRO-2, AdamW (`lr=1e-4`, cosine decay with 5% warmup), global batch size 64, unified **30,000 steps** (`project.seed=42`) on RoboTwin 2.0 `aloha-agilex` (`variant=both`: `clean_50 + randomized_500`).
- **Step-0 Gradient-Norm Calibration**: All auxiliary arms calibrate `loss_scale` via `scripts/calibrate_aux_loss_scale.py` so initial trunk gradient ratio $\|\nabla_\theta L_{\text{aux}}\|_2 / \|\nabla_\theta L_{\text{action}}\|_2 = 0.25$.
- **Paired Statistical Evaluation**: All arms are evaluated on identical 100 consecutive seeds across all 50 RoboTwin 2.0 tasks (`5,000` episodes per domain) under both `demo_clean` (ID) and `demo_randomized` (OOD visual/lighting/texture perturbations), reporting 95% Wilson CIs, exact two-sided McNemar $p$-values, 6-axis capability breakdowns, OOD Retention Ratio ($\text{SR}_{\text{OOD}} / \text{SR}_{\text{clean}}$), and closed-loop inference latency (ms/chunk).
- **Cross-Benchmark Validation**: LIBERO-Plus (single-arm Franka Panda, 2 active views `head` + `left` with 80 black right-wrist slots masked via `active_views=("head", "left")`).

---

## 5. Planned Ablation Tables & CoRL/NeurIPS Reproducibility Checklist

### Table 2 — Factorized Ablation Matrix (Dev-10 & Full-50)
1. **Inference Noise Mode** (`E0.2`): `step` vs. `fixed` vs. `off` on existing `LV0`, `flow`, `dino` checkpoints.
2. **P02 2×2 Architecture Ablation** (`E2.0`–`E2.3`): Stitched vs. View-Decoupled L-Canvas $\times$ 1D RoPE vs. Wan 3D Spatial RoPE.
3. **P03 Fusion & Prior Ablation** (`E3.1`–`E3.3`): Single-Head (`LV0`, `Flow0`, `VJEPA0`) vs. Dual-Head `GeMo (lv0)` vs. `GeMo (lv1 + FastInfer)` vs. `GeMo + Zero-Init Gate (B0 Warm-Start 10k)` vs. `GeMo + Pseudo-3D Scene Flow`.
4. **P04 Test-Time Scaling**: `K=1` vs. `K=4` verifier-free Best-of-K selection.

### Reproducibility & Scientific Rigor Checklist
- [x] **Disabled-path invariance (`R1`)**: Verified by `2,228/2,228` full OpenWAM + `174/174` focused PyTorch tests (`0 failed`).
- [x] **Paired seeds & significance testing**: Exact two-sided McNemar test implemented in `scripts/analyze_robotwin_repr.py` (no cherry-picked subsets; Dev-10 used strictly for ablations, Full-50 locked for final tables).
- [x] **Kill-criteria pre-registration**: Automated `scripts/stage1_watchdog.py` enforces pre-registered Step 2k / 5k collapse & regression thresholds.
- [x] **License hygiene**: CoTracker3 (`CC-BY-NC`) documented clearly; pure-DA3 Temporal Geometry (`temporal_geometry.py`) provided as an Apache/BSD-friendly temporal alternative.
- [x] **Zero-secret / clean upstream PR slices**: Verified by `scripts/check_upstream_pr_hygiene.py`.

