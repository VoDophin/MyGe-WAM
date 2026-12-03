# Literature Survey & Synthesis — World-Action Models & Auxiliary Representations (2025–2026)

> Maintained by: MyGe-WAM Autonomous Research Agent
> Last Updated: 2026-12-02 (Wave 0)
> Focus: What prediction targets build the strongest physical & generalizable representations inside World-Action Models (WAMs)?

---

## 1. Landscape Summary: From VLAs to World-Action Models (WAMs)

Traditional Vision-Language-Action (VLA) models attach an action head to a static VLM backbone. While strong at semantic instruction following, static VLMs suffer from **3D spatial blindness, feature collapse on fine geometry, and poor physical dynamics** because their pretraining objective describes static scenes rather than predicting physical state evolution.

2025–2026 robotics has converged on **World-Action Models (WAMs)** built atop video-generative foundation backbones (e.g., Wan2.2-5B, Cosmos-Predict2.5) that jointly model future world evolution and robot actions via Mixture-of-Transformers (MoT) attention.

---

## 2. Core Reference Papers & Direct Takeaways for MyGe-WAM

| Work | Backbone / Paradigm | Key Mechanism | Direct Lesson for `MyGe-WAM` |
|---|---|---|---|
| **OpenWAM** (2026, arXiv:2609.07398) | Modular MoT (Wan2.2-5B + ActionDiT) | Untangles video-action interaction programs (joint, video-then-action, IDM, decoupled); counterfactual transitions | Our direct codebase. Its B0 (`lambda_video=1.0`, **88.9%** on RoboTwin 2.0) demonstrates the enormous value of Wan2.2's pretrained video prior. |
| **DreamZero** (NVIDIA, 2026) | 14B Video-Diffusion WAM | Joint future video + action generation at ~7 Hz; 2x zero-shot generalization over VLAs; cross-embodiment transfer from video-only data | Confirms joint future prediction gives strong zero-shot & physical priors, but pays heavy compute/latency at inference if decoding full video. |
| **FastWAM & Faster-WAM** (2025–2026) | MoT + `SparseMoT` / `Interval KV-Fusion` | **Training vs. Inference decoupling**: video prediction is vital as a *training prior* to embed physics in weights, while test-time future conditioning can be sparse/cached (~190ms, 4x speedup, SOTA OOD on LIBERO-Plus) | **Crucial diagnostic clue for our LV0/Flow/DINO drop**: Turning off `lambda_video=0` during *training* strips away the video-diffusion prior that FastWAM proved is essential! Keeping `lambda_video > 0` (or annealing/sparse latent video) during training while relying on lightweight aux streams at inference (`lv1` + fast inference) is a huge opportunity! |
| **HeadLight** (2026) | Attention-head interpretability in WAMs | Specific MoT attention heads naturally specialize into motion-tracking heads vs. gripper/interaction heads | Directly motivates **Proposal P01 (Causal Attention Probing)**: check whether ActionDiT heads actually attend to our 480 aux tokens, and whether Geometry vs. Motion activate distinct head circuits. |
| **WSA** (World-Space-Action, LeRobot) | Future 3D query tokens + DA3 distillation | Injects learnable 3D query tokens with **fixed** seed-0 noise at inference (`inference_noise_mode="fixed"`), supervising multi-layer DA3 features **alongside** video/subgoal prediction | Source of our `depth_group` arm. Critically, our `lv0` dropped video (`lambda_video=0`) AND used `inference_noise_mode="step"` (per-step random redraw), diverging from WSA's own `fixed` inference and `lv1` video co-supervision! |
| **PointWorld / 3DFlowAction / PointWAM** (2025–2026) | 3D Point-Flow World Models | Represents both actions and world dynamics as unified **3D point trajectories** (`Δx, Δy, Δz` over multiple horizons), handling rigid, articulated, and deformable objects | Explains why 2D CoTracker3 flow (`flow_group`) captures temporal dynamics (`t=2,4,6,8`) that static last-frame DA3 (`depth_group`) misses, while lacking DA3's 3D depth/occlusion geometry. **Combining Geometry + Multi-Horizon Motion (3D Scene/Point Flow)** is the natural next step (`Proposal P03`). |
| **Lift3D-VLA / Pose-VLA / VGGTWorld-VLA** (2025–2026) | 3D-grounded / Multi-view Geometry VLAs | Preserves per-camera 3D geometry & aligns 3D positional embeddings with 2D visual tokens; conditions multi-view 4D futures on action tokens | Directly exposes two flaws in our current repo: (1) feeding an L-shaped 3-camera stitched image as `num_views=1` into DA3 breaks single-camera pinhole geometry; (2) assigning 1D RoPE (`0..479`) to a 2D/3D spatial grid breaks positional alignment with Wan2.2's 3D RoPE (`Proposal P02`). |

---

## 3. Synthesized Research Gaps (Why Our Current Numbers Look Like `88.9% vs 78.6% vs 73.5% vs 48.7%`)

Connecting the literature with our codebase audit yields **five testable hypotheses**:

1. **Pretraining-Prior Destruction Hypothesis**: B0 leverages Wan2.2-5B's pretrained flow-matching prior (`lambda_video=1.0`, `t ~ U[0,1]`), whereas `LV0`/`Flow`/`DINO` force the trunk into an out-of-distribution regime (`t=0`, 1-frame video, 480 random query tokens trained from scratch). Without an **Action-Only (`A0`, `lambda_video=0`, no aux)** baseline and **`LV1` (`lambda_video=1.0 + aux`)** arm, we cannot separate *prior loss* from *representation value*.
2. **Test-Time Noise Jitter Hypothesis**: `depth_group` and `dino_group` defaulted to `inference_noise_mode="step"` with `noise_std=0.5` (25× larger than query init `0.02`), injecting fresh massive noise on *every* ODE denoising step. Switching existing checkpoints to `fixed` or `off` may immediately recover several percentage points at zero training cost.
3. **Seam & Ego-Motion Corruption Hypothesis**: Running single-view DA3 / DINOv3 / CoTracker3 on a stitched 3-camera L-canvas corrupts cross-seam attention/pooling and lets wrist-camera ego-motion dominate `motion_w` in optical flow.
4. **Positional Encoding Mismatch Hypothesis**: Video tokens (`12×10`) use Wan2.2 3D RoPE `(t, h, w)`, while aux tokens (`24×20`) use 1D RoPE `0..479`. Aligning them in 3D RoPE space should sharply accelerate convergence and spatial grounding.
5. **Static Geometry vs. Dynamic Motion Complementarity Hypothesis**: Last-frame DA3 encodes *where objects end up in 3D* (helping stacking/occlusion/precision), while multi-horizon CoTracker3 encodes *how things move over time* (helping hammering/sweeping/dynamic contact), and pixel video captures *appearance* (fragile under `demo_randomized` visual OOD). Testing `demo_randomized` + task taxonomy + fusing Geometry+Motion directly targets a top-tier paper story.

---

## 4. Literature Update v2 (Wave WU-1 Deep Dive — Verified 2025–2026 Citations)

All references below are cataloged in BibTeX format in [`research/references.bib`](references.bib).

| Paper | Exact ID / Venue | Key Quantitative / Architectural Insight | Direct Positioning for `MyGe-WAM` |
|---|---|---|---|
| **V-JEPA 2** (Assran et al.) | `arXiv:2506.09985` (Jun 2025) | 1M-hour action-free video JEPA + latent action-conditioned planning (`V-JEPA 2-AC`) | Motivates implicit predictive world latents without pixel reconstruction. |
| **V-JEPA 2.1** (Mur-Labadia et al.) | `arXiv:2603.14482` (Mar 2026) | Dense predictive loss + intermediate layer supervision yields ~20-pt real-robot grasping gain over V-JEPA 2-AC | Directly motivates our **W6-1 `vjepa_group.py`** (distilling dense V-JEPA 2.1 features onto 480 slots *without* wiping Wan2.2-5B weights, unlike swapping the native VAE!). |
| **Depth Anything 3 (DA3)** | `arXiv:2511.10647` (ICLR 2026) | Unified depth-ray geometry ViT from arbitrary views | Supports multi-view inputs natively when views are **properly separated**, confirming why our P02 `multiview_canvas.py` view-decoupling beats feeding a stitched L-canvas as `num_views=1`. |
| **PointWorld** | `arXiv:2601.03782` (Jan 2026) | Unifies 3D states & actions via dense 3D point flows from RGB-D | Validates our **P03 `GeMo-WAM` + E3.3 `scene_flow_3d.py`** thesis: combining 3D geometry with multi-horizon point dynamics captures rigid, articulated, and contact physics. |
| **3DFlowAction** | `arXiv:2506.06199` (Jun 2025) | Embodiment-agnostic 3D object flow world model (`ManiFlow-110k`) | Reinforces why 3D/2D motion transfers better across visual domain shifts (`demo_randomized`) and embodiments (`LIBERO-Plus`). |
| **Fast-WAM / Faster-WAM** | NeurIPS 2026 / `arXiv:2608.02365` | Video co-training builds physics priors while sparse/decoupled future conditioning slashes inference latency & boosts LIBERO-Plus OOD | Directly validates our **P03 `lv1` train + `eval()` 1-frame fast inference** architecture (achieving zero train-test attention mismatch for ActionDiT via `build_depth_group_attention_mask`). |
| **MG-Select / CoVer-VLA / SDN** | ICLR 2026 / Feb–Jun 2026 | Verifier-free internal-metric Best-of-N (`MG-Select`) & test-time diffusion noise control (`SDN`) yield large VLA gains without policy retraining | Directly validates **both** our P0 `inference_noise_mode` diagnosis (`step` vs `fixed`/`off`) **and** our P04 verifier-free `aux_verifier.py` (cross-layer + kinematic consistency)! |

### Draft Related-Work Positioning Paragraph (Ready for Paper §2)

> Recent World-Action Models (WAMs) such as OpenWAM, DreamZero, and Fast-WAM demonstrate that video-generative pretraining imparts strong physical priors to robot manipulation policies, yet incurs high inference latency and appearance sensitivity. Parallel lines replace pixel prediction with implicit predictive latents (V-JEPA 2 / 2.1) or explicit 3D point-flow dynamics (PointWorld, 3DFlowAction). However, a rigorous single-backbone dissection comparing pixel, 3D geometric (DA3), 2D motion (CoTracker3), semantic (DINOv3), and implicit latent (V-JEPA 2.1) world targets—and explaining *why* naive substitution degrades performance—has remained missing. Our work bridges this gap by identifying four concrete failure mechanisms (video-prior loss, inference noise jitter, multi-camera seam/ego-motion corruption, and RoPE/scale mismatch) and introducing **MyGe-WAM**, which unifies view-decoupled 3D geometry and multi-horizon motion with Wan-native 3D RoPE, zero-initialized adaptive gating, video-prior co-training, and zero-mismatch 1-frame fast inference augmented by verifier-free internal consistency scoring.
