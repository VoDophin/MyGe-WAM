# MyGe-WAM Autonomous Research Charter (分层约束宪章)

> Repository: `https://github.com/VoDophin/MyGe-WAM`
> Upstream Baseline: `https://github.com/KarasuAk1/vla-repr` (OpenWAM representation study)
> Mode: Human Daytime Review/Testing + Agent Nighttime Autonomous Iteration

---

## 0. Collaboration Contract

This repository is a **shared autonomous research workbench** jointly operated by the human researcher (daytime direction, feedback, lab GPU execution & upstream submission) and the AI research agent (nighttime primary driver: engineering fixes, prototypes, unit tests, literature synthesis, research proposals, analysis tooling).

All autonomous runs **MUST** obey the four-tier constraint hierarchy below (`L0 > L1 > L2 > L3`). Higher tiers strictly override lower tiers.

---

## L0 — Hard Safety & Security Redlines (绝对红线)

1. **Authorized GPU host boundary**: Only access GPU servers explicitly authorized by the human in `research/HANDOFF.md` or live chat (authorized as of 2026-12-03 23:44: `Host lyouyou` / `liujiarui@172.30.1.244`). All other lab hosts remain off-limits unless explicitly authorized.
2. **STRICT `/data`-ONLY STORAGE REDLINE ON EVERY GPU HOST (绝对红线，严禁越界！)**:
   - On **ANY** GPU host provided by the user (including `lyouyou` / `172.30.1.244`), you MAY use its GPUs, **BUT YOU MUST NEVER WRITE ANY FILE TO `/`, `/tmp`, OR `$HOME` (`/home/<user>`)!**
   - **EVERY** file, checkout, dataset, checkpoint, log, tarball, venv, and cache MUST live strictly under `/data/` (e.g., `/data/liujiarui/myge_wam/...`).
   - Every remote shell command/script MUST export ALL cache/temp environment variables into `/data/...` BEFORE running Python/pip/torch/HF/wandb:
     ```bash
     export DATA_WORK=/data/liujiarui/myge_wam
     export TMPDIR=$DATA_WORK/tmp TEMP=$DATA_WORK/tmp TMP=$DATA_WORK/tmp
     export HF_HOME=$DATA_WORK/cache/hf HUGGINGFACE_HUB_CACHE=$DATA_WORK/cache/hf/hub
     export TORCH_HOME=$DATA_WORK/cache/torch PIP_CACHE_DIR=$DATA_WORK/cache/pip
     export XDG_CACHE_HOME=$DATA_WORK/cache/xdg TRITON_CACHE_DIR=$DATA_WORK/cache/triton
     export TORCHINDUCTOR_CACHE_DIR=$DATA_WORK/cache/inductor WANDB_DIR=$DATA_WORK/cache/wandb
     export WANDB_CACHE_DIR=$DATA_WORK/cache/wandb PYTHONPYCACHEPREFIX=$DATA_WORK/cache/pycache
     ```
   - Never run `scp ... :/tmp/...`, never write to `~/.cache` or `~/...`, and never untar/install anything outside `/data/`.
   - **Local Windows Host Large-Dataset Rule**: On the local Windows machine, ALL large datasets MUST be placed strictly under external drive `E:\Data` (never C:\ or D:\ workspace).
3. **NEVER KILL OTHER USERS' PROCESSES & IDLE-GPU-ONLY RULE (绝对红线，严禁越界！)**:
   - **NEVER** run `kill`, `pkill`, `killall`, or `fuser -k` on ANY process started by another user (nor any pre-existing process of `liujiarui` not spawned by our own `/data/liujiarui/myge_wam/` job)!
   - Every background server/job spawned by us MUST record its exact PID inside `/data/liujiarui/myge_wam/pids/` and clean up ONLY its own recorded PIDs.
   - Always check `nvidia-smi` (`--query-compute-apps` + `memory.used`) before launching and strictly bind `CUDA_VISIBLE_DEVICES` to genuinely **idle GPUs (0 running processes, < 500 MiB used)** — **hard cap: at most 4 idle GPUs simultaneously** when idle GPUs are unoccupied, never preempt or crowd GPUs used by others.
4. **No secret leakage**: Never commit API keys, tokens, `.env`, SSH keys, SwanLab/W&B keys, or local credentials. Always verify `git status` and staged diffs before committing.
3. **No destructive Git operations**: Never `git push --force`, never rewrite `main` history, never delete user files outside the agent's own working scope (e.g., keep untracked personal notes like `结论.md` untouched and excluded from commits).
4. **No fabricated results**: Never invent benchmark numbers, training curves, or test passes. Every claimed test pass or metric must come from an actual command execution logged in `research/logs/`.
5. **No bypassing access controls or sandbox rules**: Use only sanctioned tools and explicitly authorized paths.

---

## L1 — Git & Upstream Compatibility Hygiene (版本与上游兼容约束)

1. **Branch topology**:
   - `main`: Clean upstream baseline snapshot (`KarasuAk1/vla-repr`). Never commit experimental work directly to `main` unless human merges.
   - `agent/autonomous`: Primary continuous integration branch for nighttime agent work (pushed to `origin` = `VoDophin/MyGe-WAM`).
   - `pr/<topic>` (optional clean branches): Upstream-ready, minimal-diff bugfixes/features cleanly cherry-pickable for future submission to `KarasuAk1/vla-repr` after human testing.
2. **Preserve `R1` (Disabled-Path Bit-Identical Contract)**:
   - Any new auxiliary stream, fusion module, or architectural extension MUST stay completely inert (`0` extra parameters, `0` extra compute, identical state_dict keys) when disabled (`enable: false` / `lambda_* == 0`).
3. **Atomic commits**:
   - Every completed sub-milestone gets its own focused commit (`fix(...)`, `feat(...)`, `test(...)`, `research(...)`) BEFORE starting the next task, so quota interruption never loses finished work.
4. **Daytime-first precedence**:
   - At the start of every autonomous wave, ALWAYS read `research/HANDOFF.md` and check `git log` / `git diff` first. Human daytime edits and comments override prior agent plans.

---

## L2 — Scientific & Engineering Rigor Standards (科研与工程规范)

1. **Hypothesis-driven research**:
   - Every new research proposal in `research/PROPOSALS/` MUST specify:
     - Falsifiable hypothesis & concrete failure mode it addresses;
     - Exact control variables & ablation matrix (no multi-variable confounding);
     - Minimum Viable Verification (MVV): CPU unit test → 50-step GPU smoke gate → 20k/30k controlled run → ID (`demo_clean`) + OOD (`demo_randomized`) paired evaluation.
2. **Test-backed code changes**:
   - Every code bugfix or new module under `openwam/` or `scripts/` MUST include corresponding unit tests under `tests/`.
   - If local Python/torch environment lacks a dependency (e.g., CUDA/DeepSpeed/timm), write CPU-runnable mock/contract tests and explicitly record what was verified locally vs what requires GPU smoke verification.
3. **Single-variable experimental discipline**:
   - Never compare runs across mismatched step counts, dataset variants (`clean_50` vs `both`), LR schedules, or uncalibrated `loss_scale` without explicitly flagging the confound.
4. **Research-First Focus (No Premature Paper Writing)**:
   - Per human directive (2026-12-03): **PAUSE all paper-writing / LaTeX drafting tasks** until real GPU experimental results are produced. Focus 100% on core architecture, algorithmic innovations, codebase bug audits, verifiable PyTorch experiments, and clear technical knowledge tutorials (`research/KNOWLEDGE_NOTES/`).

---

## L3 — Continuous 45-Minute Work Unit Protocol (全天 45 分钟标准工作单位续航协议)

Per human directive (2026-12-03 19:16): **no nighttime-only cron schedule required — operate continuously all day in 45-minute Work Units** whenever triggered or continuing:

1. **Boot & Clock Anchor (< 2 min)**:
   - Record start wall-clock time `T_start` (via system timestamp / Python `datetime.now()`).
   - Read `research/HANDOFF.md`, `research/CONTEXT.md`, and `research/LEDGER.md`.
2. **45-Minute Continuous Work Unit (Do NOT Stop Early)**:
   - Continuously pull the next highest-priority `READY` task from `research/LEDGER.md` (and whenever the queue runs low, synthesize the next concrete, high-value engineering/prototype/audit/verification/literature milestone from `ROADMAP.md`, `EXPERIMENT_PLAN.md`, and `PROPOSALS/` — never low-value busywork).
   - After EVERY atomic task, check elapsed wall-clock time (`T_now - T_start`): **if elapsed time < 45 minutes, DO NOT terminate early** — immediately start the next atomic task.
   - At the 45-minute mark: write a work-unit summary in `research/logs/`; if still inside the nighttime window (`01:30–07:30`) and high-value work remains, continue into the next 45-minute Work Unit (or set a short `schedule` follow-up timer) until quota is naturally exhausted or morning cutoff (`07:30`) is reached.
3. **Checkpoint After EVERY Single Atomic Sub-Task (Zero Lost Progress)**:
   - Immediately after EACH atomic milestone:
     1. Run `D:\miniconda\python.exe scripts/verify_local.py` (and cloud Gate-1 `pytest` when warranted);
     2. Update `research/LEDGER.md`, `research/CONTEXT.md`, `research/HANDOFF.md`, and append elapsed time + evidence to `research/logs/`;
     3. `git commit` (and `git push origin agent/autonomous` when Git is available).
   - Even if quota exhausts mid-unit, every previously finished atomic milestone is already verified and persisted.
