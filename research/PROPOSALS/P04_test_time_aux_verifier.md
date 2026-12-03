# Proposal P04 — Test-Time Representation-Guided Action Verifier (Best-of-N Consistency Scoring)

> Status: `PROPOSED` (Track B — Zero-Extra-Training Inference Stretch Innovation)
> Builds directly on **MyGe-WAM (P03)** and **Causal Probing (P01)**.

---

## 1. Key Insight

In `MyGe-WAM` (and `LV0` / `Flow0` / `LV1`), the auxiliary readout heads are normally **discarded at test time** after training. Yet look at `build_depth_group_attention_mask` ([mask_modes.py:260-262](../../openwam/model/architectures/utils/mask_modes.py#L260-L262)):
- The 480 aux tokens attend bidirectionally to the **action tokens** (`mask[d_start:d_end, a_start:a_end] = True`).
- That means the aux readout predictions `(pred_depth_l, pred_flow_l)` are **action-conditioned mental simulations** of the future 3D geometry and multi-horizon 2D motion induced by a candidate action chunk!

When sampling `K` candidate action chunks (`K ∈ {4, 8}`, batched in parallel via `batch_size=K` on the fast 1-frame inference path!):
1. **Cross-Layer Self-Consistency Score**: Compare the normalized geometry/motion predictions across layers `[14, 19, 24, 29]` — physically coherent action trajectories produce high inter-layer agreement (low variance across readout depths), whereas hallucinated/out-of-manifold action samples yield discordant early vs. late predictions.
2. **Action–Flow Kinematic Consistency Score (Zero Extra Teacher!)**: Project the candidate end-effector delta `Δeef` from the generated action chunk and check directional correlation with the predicted wrist/gripper motion vector from `flow_readout` (`t=2,4,6,8`)! Physically inconsistent action chunks (e.g., gripper moving left while predicted scene motion moves right or stalls) are immediately penalized.

---

## 2. Why This Fits Our Fast 1-Frame Inference Architecture
- Because `MyGe-WAM` runs fast 1-frame inference (`120 + 480 + 32 = 632` tokens instead of `1080 + 32 = 1112`), batching `K=4` candidate denoising trajectories on a single GPU fits easily in memory with minimal wall-clock latency overhead!
- **Zero extra training cost**: Works out-of-the-box on any trained `LV0` / `Flow0` / `LV1` / `GeMo-WAM` checkpoint!

---

## 3. Verification Plan (Post-Stage 2/3)
1. Prototype `openwam/model/architectures/dual_system/aux_verifier.py` (`score_cross_layer_consistency` + `select_best_of_k_chunk`) + CPU unit tests.
2. Evaluate `K=1` vs `K=4` Best-of-N selection on RoboTwin Dev-10 `demo_clean` & `demo_randomized` (measuring both SR gain and ms/chunk latency).
