# Proposal P02 — View-Decoupled Multi-Camera Teachers & 3D Spatial RoPE Alignment

> Status: `PROPOSED` (Track B — Architectural Bottleneck Removal)
> Targets two structural flaws shared by all three auxiliary representation arms.

---

## 1. Structural Bottlenecks Identified in Current Codebase

### Bottleneck A: Stitched 3-Camera L-Canvas Corrupts Single-View Foundation Teachers
In [configs/dataloader/robotwin.yaml](../../configs/dataloader/robotwin.yaml), three physically distinct cameras are stitched into a single `384×320` image:
- Top (`256×320`, grid `16×20 = 320` slots): `head_camera` (static third-person workspace view)
- Bottom-left (`128×160`, grid `8×10 = 80` slots): `left_camera` (egocentric moving wrist view)
- Bottom-right (`128×160`, grid `8×10 = 80` slots): `right_camera` (egocentric moving wrist view)

Currently:
- `DA3TeacherPort` feeds the whole composite canvas as `num_views=1` resized to `504×504` into Depth Anything 3 (a pinhole single-camera geometry ViT), then `adaptive_avg_pool2d` pools `36×36 → 24×20` directly across the horizontal (`row=16`) and vertical (`col=10`) camera seams.
- `FlowTeacherPort` runs CoTracker3 across the stitched canvas: moving wrist cameras produce huge ego-motion displacements on nearly all bottom 160 slots, skewing `mean_mag` and starving the `head_camera` object motion of `motion_w` weight!
- `Dinov3TeacherPort` runs global self-attention across unnatural multi-camera boundaries.

### Bottleneck B: 1D Query RoPE vs. 3D Video RoPE Coordinate Mismatch
In [action_tokens.py](../../openwam/model/video_backbone/wan/action_tokens.py), the 480 auxiliary query tokens receive **1D RoPE (`positions = 0..479`)**, whereas the conditioning video frame tokens (`12×10 = 120` tokens) use Wan2.2's **factorized 3D RoPE `(t, h, w)`**. Because the two RoPE subspaces do not align geometrically, cross-token attention between the first frame and the 480 future query slots cannot leverage Wan2.2's pretrained spatial locality and must re-learn spatial correspondence from scratch via `slot_pe`.

---

## 2. Proposed Architecture Upgrade

### Component 1: View-Decoupled Teacher Extraction (`per_view_canvas=True`)
Add an opt-in canvas-splitting wrapper (`openwam/model/video_backbone/multiview_canvas.py`) that:
1. Splits `(B, ..., 3, 384, 320)` cleanly into 3 authentic single-camera views:
   - `head`: `(B, ..., 3, 256, 320)` → target grid `(16, 20)`
   - `left`: `(B, ..., 3, 128, 160)` → target grid `(8, 10)`
   - `right`: `(B, ..., 3, 128, 160)` → target grid `(8, 10)`
2. Runs the frozen teacher independently per camera view (batching `left` and `right` together since they share resolution `128×160`!).
3. Re-assembles the per-view pooled outputs back into exact row-major `(B, 480, D)` canvas slot order—so **student architecture, slot ordering, and checkpoints remain 100% compatible**!
4. For `flow_group`, computes `motion_w` normalization **per view** (separately for `head` vs `left_wrist` vs `right_wrist`), eliminating wrist ego-motion starvation of head-camera object motion!

### Component 2: 3D Spatial-Temporal Query RoPE (`rope_mode="spatial_3d"`)
Replace `build_1d_query_freqs` (opt-in via `spec.rope_mode: "1d" | "spatial_3d"`, default `"1d"` for `R1` backward compatibility) with Wan-native factorized 3D complex RoPE matching Wan2.2's `(f_dim, h_dim, w_dim)` head-dim split:
- Temporal index `t = 1` (immediately following the conditioning frame `t = 0`, matching Wan's first future latent frame!)
- Spatial indices `(h, w)` scaled cleanly to the `12×10` video latent coordinate frame: `h_q = (row + 0.5) / 2.0 - 0.5`, `w_q = (col + 0.5) / 2.0 - 0.5` (or integer `row // 2, col // 2` + sub-cell offset in `slot_pe`).
- Zero extra parameters! Purely exploits Wan2.2-5B's pretrained spatial attention geometry.

---

## 3. Expected Impact & Verification Plan
- **Hypothesis**: View-decoupled teachers + 3D spatial RoPE will yield faster aux loss convergence (measured by step-5k `cos` / `epe` / `action_loss`) and a +3–6pp jump on RoboTwin 2.0 `demo_clean` & `demo_randomized` compared to stitched-canvas 1D-RoPE `LV0` and `flow`.
- **Ablation**:
  1. `LV0` (stitched + 1D RoPE)
  2. `LV0 + View-Decoupled DA3`
  3. `LV0 + 3D Spatial RoPE`
  4. `LV0 + Both`
- **Minimum Viable Verification**:
  - CPU unit tests proving exact slot-to-pixel alignment (`row < 16` comes solely from `head_camera`, `row >= 16, col < 10` from `left_camera`, `row >= 16, col >= 10` from `right_camera`, zero cross-seam leakage!).
  - CPU unit tests proving 3D RoPE frequency shape, complex dtype, and spatial locality monotonicity vs. Wan video grid frequencies.
