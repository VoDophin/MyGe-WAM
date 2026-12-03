# GCP GPU Spot VM Launch Playbook (Post-Quota Approval)

> **Pre-condition**: Run this ONLY after GCP project `project-ee47e65e-e3f6-4559-b5f` has
> `GPUS_ALL_REGIONS >= 1` and regional L4/A100 Spot quota approved in **IAM & Admin -> Quotas**.
>
> **Compliance (`gcloud` skill)**: Never hardcode unvalidated CLI flags here. Before executing
> any `gcloud` creation command, the agent MUST follow the mandatory 4-step workflow live:
>
> 1. **Step 1**: Syntax validation via `gcloud help compute instances create` and
>    `gcloud help compute project-info describe` (verify `GPUS_ALL_REGIONS >= 1`).
> 2. **Step 2**: Verify zone GPU availability (`gcloud compute accelerator-types list --filter=... --limit=10`),
>    machine-type / accelerator pairing (e.g., `g2-standard-8` for 1× NVIDIA L4 24 GB Spot, or
>    `a2-highgpu-1g` for 1× A100 40 GB Spot), `--provisioning-model=SPOT`, `--max-run-duration=4h`,
>    and `--instance-termination-action=STOP`.
> 3. **Step 3**: Confirm `--dry-run` / `--validate-only` availability and check existing VM list.
> 4. **Step 4**: Present exact validated command and estimated hourly Spot cost to the human for
>    explicit authorization before executing.
>
> Once the GPU VM is up, upload the repo (or `git clone https://github.com/VoDophin/MyGe-WAM.git`)
> and run `AUTO_SHUTDOWN=1 bash scripts/cloud_gate1_runner.sh` followed by Stage 0 / Stage 1 experiments
> in `research/stage1_matrix.yaml`.
