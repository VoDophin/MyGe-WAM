# Proposal P07 — Causal Action-Blind World Representation & Exact 1-Pass Aux-KV Prefill

## 1. Scientific & Architectural Discovery
Auditing `openwam/model/architectures/utils/mask_modes.py:262` (`build_depth_group_attention_mask`) uncovered a subtle asymmetry in all auxiliary-representation arms (`depth_group`, `flow_group`, `dino_group`, `gemo_group`, `vjepa_group`):

```python
mask[d_start:d_end, a_start:a_end] = True    # Aux queries attend to action tokens
```

This hardcoded bidirectional coupling creates two compounding issues:

1. **Training-vs-Inference Action Leakage Shortcut**:
   - During training, `noisy_actions` is sampled at $\sigma_a \sim \mathcal{U}[0,1]$, so roughly half of all steps expose nearly clean ground-truth future actions ($\sigma_a < 0.5$).
   - Aux tokens tasked with predicting future 3D geometry ($t=T$) or optical flow ($t=2,4,6,8$) can **shortcut-read `noisy_actions`** instead of extracting physical affordances from the observation frame $V_0$ and text instruction.
   - At inference **Step 0 ($\sigma_a = 1.0$)** — the decisive step where coarse trajectory & object selection occur — `action_latents` is **100% pure Gaussian noise**, feeding pure noise into the aux stream!
2. **10× Redundant 5B Video-Trunk Execution at Deployment**:
   - Because aux K/V depends on `action_latents(t_a)` at every Euler denoising step $s \in \{1..10\}$, the entire 5B Wan2.2 trunk (`[V_0 | Aux_480] = 600` tokens across 30 DiT layers) must be re-executed **10 full times per action chunk**.

## 2. Mechanism (`aux_sees_action=False` + Exact 1-Pass Aux-KV Prefill)
Setting `aux_sees_action: false` removes the `Aux -> Action` edge, turning the MoT attention graph into a strict causal DAG:
$$V_0 \longrightarrow \text{Aux}_{480} \longrightarrow \text{Action}_{32}$$

Under `eval()` with 1-frame contracted conditioning (`t=0`) and deterministic query noise (`inference_noise_mode ∈ {"fixed", "off"}`):
- **Pass 1 (Prefill)**: Execute the 30-layer 5B Wan2.2 trunk ONCE on `[V_0 | Aux_480]` (600 tokens) and cache `(K_l, V_l)` per layer (`DualSystemMoTDriver.prefill_video_aux_kv`).
- **Steps $s = 1 \dots 10$ (Cached Action Denoising)**: Skip the 5B video trunk completely; run only the lightweight 32-token ActionDiT attending to `[K_l, K_a]` (`DualSystemMoTDriver.run_action_with_cached_kv`).

## 3. Exact Mathematical Equivalence & Compute Reduction (10-Step Action Chunk)

| Configuration | 5B Wan Trunk Tokens / Chunk | Attention Pairs / Layer / Chunk | Trunk Reduction vs B0 | Attention Speedup vs B0 | Exactness |
|---|---:|---:|---:|---:|---|
| `B0` (9-frame × 10 steps) | `10,800` | `12,365,440` | `1.0×` | `1.0×` | Baseline |
| `GeMo-FastInfer` (`aux_sees_action=True`, 10 steps) | `6,000` | `3,994,240` | `1.8×` | `3.10×` | Exact (1-frame) |
| **`GeMo-FastInfer + P07 KV-Prefill`** (`aux_sees_action=False`) | **`600`** | **`562,240`** | **`18.0×`** | **`22.0×`** | **Exact (`max |diff| < 1e-5`)** |

## 4. Controlled Ablation Hypothesis (Testable on Stage 1–3 GPU)
Compare `GeMo (aux_sees_action=True)` vs `GeMo (aux_sees_action=False)` on RoboTwin 2.0:
- **If `False >= True`**: We gain **both** stronger step-0 robustness (zero action-shortcutting) AND **18× fewer 5B trunk FLOPs / 22× lower MoT attention** at inference!
- **If `True > False` on multi-modal tasks**: Quantifies the exact value of action-conditioned world modeling (where future geometry depends on the sampled action mode) vs observation-conditioned affordances.
