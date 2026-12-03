# Proposal P08 — Layer-Selective Auxiliary Representation Injection (`aux_injection_start_layer`)

## 1. Architectural Observation
In 30-layer Wan2.2-5B + ActionDiT (`DualSystemSelfAttnArchitecture`):
- Auxiliary supervision taps sit exclusively in the **upper half of the trunk**: `readout_layers = [14, 19, 24, 29]`.
- At layers `0..13`, the 480 auxiliary query tokens start as **random learnable vectors + Gaussian noise (`noise_std=0.5`)** and are still extracting visual-geometric context from the conditioning frame $V_0$.
- Yet legacy `build_depth_group_attention_mask` forces `ActionDiT` to attend to all 480 noisy aux tokens across **all 30 layers (`0..29`)** — exposing low-level action denoising layers (`0..13`) to unformed, high-noise query tokens and spending unnecessary Action→Aux cross-attention compute.

## 2. Mechanism (`aux_injection_start_layer: int = 0`)
- Default `0`: 100% bit-identical (`R1`) with legacy all-layer injection.
- Opt-in `L_start > 0` (e.g. `14` on 30-layer Wan2.2-5B):
  - **Layers `l < L_start`**: `[V | Aux]` executes normally so aux tokens form 3D geometry & motion features, while ActionDiT attends **strictly to `[V_first | Action]`** (zero early-layer noisy aux dilution; skips `Q_a × K_aux` completely!).
  - **Layers `l >= L_start`**: ActionDiT attends to `[V_first | Aux | Action]` (or via Flamingo-MoT exact zero-shock residual gate `action_aux_residual_gate=True`).
- Composes with **strict mathematical exactness (`max_abs_diff = 0.0`)** with P07 `AuxKVCache` 1-pass prefill (`run_action_with_cached_kv` slices out the 480 aux keys for `l < L_start`)!

## 3. Falsifiable Hypothesis
On Stage 2/3 RoboTwin 2.0 training (especially `B0` warm-start finetuning), setting `aux_injection_start_layer = 14` (aligned with `readout_layers[0] = 14`):
1. Reduces early-layer noise shock to ActionDiT and cuts Action→Aux attention work in half;
2. Preserves or improves RoboTwin clean & OOD SR vs all-layer (`0`) injection while keeping `lv1` + P07 KV-prefill exact equivalence intact.
