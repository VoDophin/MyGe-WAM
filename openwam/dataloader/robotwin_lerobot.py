"""RoboTwin 2.0 in LeRobot v3 layout (``data/chunk-*/episode_*.parquet``).

Why a separate reader
---------------------
The registered ``robotwin`` type (:mod:`openwam.dataloader.robotwin`) reads the
*upstream* RoboTwin HDF5 layout::

    {dataset_dir}/{task}/{embodiment}_{variant}/data/episode*.hdf5
    observation/{camera_key}/rgb

The corpus that actually exists on disk (both on the training cluster and on
the pro6000 working copy) is a **LeRobot v3 export** of the same benchmark::

    {dataset_dir}/data/chunk-*/episode_*.parquet      # action / observation.state / task_index
    {dataset_dir}/videos/chunk-*/{camera}/episode_*.mp4
    {dataset_dir}/meta/episodes.jsonl                 # per-episode task instructions

That is exactly the layout :class:`LeRobotV3Reader` consumes, so this subclass
only has to supply RoboTwin's semantics: 14-D **joint** actions (not eef), three
cameras, and the language instruction source.

Action space
------------
RoboTwin's exported action/state are 14-D joint positions (7 per arm for the
dual-arm aloha-agilex embodiment). Unlike LIBERO (10-D eef) this reader has no
rot6d block, so no dimension needs the "preserve rotation exactly" treatment —
plain per-dimension affine normalization is safe.

``unify_action_map`` decides where the 14 raw dims land in the shared 80-D
unified vector. ``"0-13"`` (the default here) mirrors what LIBERO does for its
10 dims (``["0-9"]``): in-order into the head of the unified space, with the
remaining 66 dims masked out of the loss. A dual-arm-aware alternative would be
``["0-6", "34-40"]``; pick one and keep both arms of an experiment on the same
map, otherwise the action head is not comparable across arms.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, ClassVar, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from openwam.dataloader.bases.lerobot_v3_reader import LeRobotV3Reader

logger = logging.getLogger(__name__)

#: RoboTwin's exported action/state width (dual-arm joint positions).
RAW_JOINT_DIM = 14
#: Only action space this reader understands — RoboTwin's export is joint-space.
_ACTION_MODE = "joint"
#: Camera keys as they appear under ``videos/chunk-*/`` and in the parquet's
# ``observation.images.*`` feature names.
HEAD_CAMERA = "observation.images.cam_high"
WRIST_CAMERA = "observation.images.cam_left_wrist"
THIRD_CAMERA = "observation.images.cam_right_wrist"

#: Where the language instruction comes from. ``meta/episodes.jsonl`` carries a
#: ``tasks`` list per episode; ``task_index`` in the parquet selects one.
TASKS_FILENAME = "episodes.jsonl"

__all__ = ["RoboTwinLeRobotDataset", "RAW_JOINT_DIM"]


def _as_priority(value: Optional[Sequence[str]], default: Tuple[str, ...]) -> Tuple[str, ...]:
    if value is None:
        return default
    resolved = tuple(str(v) for v in value if v)
    return resolved or default


class RoboTwinLeRobotDataset(LeRobotV3Reader):
    """RoboTwin 2.0 LeRobot-v3 reader (3 cameras, 14-D joint actions)."""

    DATASET_NAME: ClassVar[str] = "RoboTwinLeRobot"
    ACTION_DIM: ClassVar[int] = RAW_JOINT_DIM
    NEEDED_COLS: ClassVar[Tuple[str, ...]] = ("action", "observation.state", "task_index")
    DEPLOY_ACTION_MODE: ClassVar[str] = _ACTION_MODE

    #: Camera resolution order. ``camera_layout`` in the yaml overrides this.
    HEAD_CAMERA_PRIORITY: ClassVar[Tuple[str, ...]] = (HEAD_CAMERA,)
    WRIST_CAMERA_PRIORITY: ClassVar[Tuple[str, ...]] = (WRIST_CAMERA,)
    THIRD_CAMERA_PRIORITY: ClassVar[Tuple[str, ...]] = (THIRD_CAMERA,)

    CONFIG_KEYS: ClassVar[Tuple[str, ...]] = LeRobotV3Reader.CONFIG_KEYS + (
        "head_camera_priority",
        "wrist_camera_priority",
        "third_camera_priority",
        "max_episodes",
    )

    def __init__(
        self,
        dataset_dir: str,
        *,
        action_mode: str = _ACTION_MODE,
        head_camera_priority: Optional[Sequence[str]] = None,
        wrist_camera_priority: Optional[Sequence[str]] = None,
        third_camera_priority: Optional[Sequence[str]] = None,
        max_episodes: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        mode = str(action_mode).strip().lower()
        if mode != _ACTION_MODE:
            raise ValueError(
                f"RoboTwin LeRobot export supports only action_mode={_ACTION_MODE!r} "
                f"(14-D joint), got {action_mode!r}. The eef variant needs the "
                "upstream HDF5 corpus read by the 'robotwin' dataloader type."
            )
        self.action_mode = mode
        self._max_episodes = int(max_episodes) if max_episodes else None
        self._head_priority = _as_priority(head_camera_priority, self.HEAD_CAMERA_PRIORITY)
        self._wrist_priority = _as_priority(wrist_camera_priority, self.WRIST_CAMERA_PRIORITY)
        self._third_priority = _as_priority(third_camera_priority, self.THIRD_CAMERA_PRIORITY)
        super().__init__(dataset_dir, **kwargs)
        self._normalize_path_templates()

    def _normalize_path_templates(self) -> None:
        """Rewrite the dataset's own path templates to the base class's convention.

        ``info.json`` declares one file per episode::

            data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet
            videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4

        while :class:`LeRobotV3Reader` formats the templates with
        ``chunk_index`` / ``file_index`` (v3's many-episodes-per-shard naming).
        For a one-file-per-episode corpus ``file_index == episode_index``, which
        is exactly what ``_build_episode_index`` recorded — so the placeholders
        can be renamed rather than the files moved.
        """
        for attr in ("_data_path_template", "_video_path_template"):
            template = getattr(self, attr, None)
            if not isinstance(template, str):
                continue
            setattr(
                self,
                attr,
                template.replace("{episode_chunk", "{chunk_index").replace(
                    "{episode_index", "{file_index"
                ),
            )

    # -- cameras -----------------------------------------------------------

    def _resolve_cameras(self, info: dict):
        """Resolve (head, wrist, third) camera keys.

        ``camera_layout`` from the yaml wins when given (it is the documented
        knob); otherwise fall back to the per-role priority lists, then to
        whatever the dataset's ``info.json`` actually declares.
        """
        if self._target_camera is not None:
            return self._target_camera, None, None

        if self._camera_layout_param is not None:
            requested = list(self._camera_layout_param)[:3]
            while len(requested) < 3:
                requested.append(None)
            return requested[0], requested[1], requested[2]

        features = info.get("features", {}) or {}
        available = {k for k in features if k.startswith("observation.images.")}

        def _pick(priorities: Tuple[str, ...]) -> Optional[str]:
            for key in priorities:
                if not available or key in available:
                    return key
            return None

        return (
            _pick(self._head_priority),
            _pick(self._wrist_priority),
            _pick(self._third_priority),
        )

    # -- validation --------------------------------------------------------

    def _post_init(self, info: dict) -> None:
        features = info.get("features", {}) or {}
        for column in ("action", "observation.state"):
            if column not in features:
                raise KeyError(f"RoboTwin LeRobot export requires {column!r} in info.json features")
            shape = tuple(features[column].get("shape", ()))
            if shape != (RAW_JOINT_DIM,):
                raise ValueError(
                    f"RoboTwin LeRobot {column!r} must have shape [{RAW_JOINT_DIM}] "
                    f"(joint space), got {shape}"
                )
        tasks_path = self._dataset_dir / "meta" / TASKS_FILENAME
        if not tasks_path.is_file():
            raise FileNotFoundError(
                f"RoboTwin task instructions missing: {tasks_path} "
                "(the model needs a language condition)"
            )
        self._task_instructions = self._load_task_instructions(tasks_path)
        if not self._task_instructions:
            raise ValueError(f"{tasks_path} contained no task instructions")

    @staticmethod
    def _load_task_instructions(path: Path) -> list:
        """Flatten ``meta/episodes.jsonl`` into a list indexed by task_index."""
        import json

        instructions: list = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                for task in record.get("tasks") or []:
                    if task not in instructions:
                        instructions.append(str(task))
        return instructions

    # -- episode index ------------------------------------------------------

    def _build_episode_index(self, info: dict) -> pd.DataFrame:
        """Build the episode frame from ``meta/episodes.jsonl``.

        This corpus ships the v2.1-style layout (``meta/episodes.jsonl``) rather
        than v3's ``meta/episodes/*.parquet``, which is exactly the case the base
        class docstring says to override for.

        Shard locations are **derived** from ``episode_index`` and the
        ``chunks_size`` declared in ``info.json`` — the templates are
        ``data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet``,
        i.e. one file per episode. Deriving them matters: the alternative is
        rglob-ing the tree, which costs ~110k stat calls over ``/share`` (a
        network mount) and dominated the startup time. The filesystem scan is
        kept only as a fallback when ``chunks_size`` is absent.
        """
        import json
        import re

        root = self._dataset_dir

        # 1. episode_index / tasks / length from the jsonl sidecar.
        records = []
        with (root / "meta" / "episodes.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if not records:
            raise ValueError(f"{root}/meta/episodes.jsonl contained no episodes")

        # 2. Ground-truth shard locations: derived when possible, scanned otherwise.
        chunks_size = info.get("chunks_size") or None
        shard_re = re.compile(r"chunk-(\d+)[/\\]episode_(\d+)\.(?:parquet|mp4)$")

        def _scan(subdir: str) -> dict:
            found = {}
            base = root / subdir
            if not base.is_dir():
                return found
            for path in base.rglob("*"):
                match = shard_re.search(path.as_posix())
                if match:
                    found[int(match.group(2))] = (int(match.group(1)), int(match.group(2)))
            return found

        if chunks_size:
            def _derive(episode_index: int) -> tuple:
                return episode_index // int(chunks_size), episode_index

            data_shards = None
            video_shards = None
        else:
            data_shards = _scan("data")
            video_shards = {
                camera: _scan(f"videos/{camera}") for camera in self._resolved_video_cameras()
            }

            def _derive(episode_index: int) -> tuple:  # noqa: F811 - fallback path
                return data_shards.get(episode_index, (episode_index // 1000, episode_index))

        # 3. Assemble the frame, ordered by (chunk, file) to match shard order.
        rows = []
        for record in records:
            episode_index = int(record["episode_index"])
            chunk, file_index = _derive(episode_index)
            row = {
                "episode_index": episode_index,
                "length": int(record["length"]),
                "tasks": list(record.get("tasks") or []),
                "data/chunk_index": chunk,
                "data/file_index": file_index,
            }
            for camera in self._resolved_video_cameras():
                if video_shards is None:
                    v_chunk, v_file = chunk, file_index
                else:
                    v_chunk, v_file = video_shards.get(camera, {}).get(episode_index, (chunk, file_index))
                row[f"videos/{camera}/chunk_index"] = v_chunk
                row[f"videos/{camera}/file_index"] = v_file
            rows.append(row)

        eps = pd.DataFrame(rows).sort_values(["data/chunk_index", "data/file_index"]).reset_index(drop=True)

        # Optional subset (smoke runs): keep only the first N episodes so the
        # scan + video decode stay small.
        if self._max_episodes is not None and self._max_episodes > 0:
            eps = eps.iloc[: int(self._max_episodes)].reset_index(drop=True)

        eps["dataset_from_index"] = eps["length"].cumsum() - eps["length"]
        eps["dataset_to_index"] = eps["dataset_from_index"] + eps["length"]

        self._add_episode_offsets(eps)
        info_splits = info.get("splits", {}) or {}
        from openwam.dataloader.utils.lerobotv3 import apply_info_splits

        return apply_info_splits(
            eps, self._split, info_splits, source_name=f"{self.DATASET_NAME}({self._dataset_id})"
        )

    def _resolved_video_cameras(self) -> list:
        """Camera keys resolved during __init__ (head/wrist/third, non-null)."""
        cameras = []
        for camera in (self._head_camera, self._left_wrist_camera, self._right_wrist_camera):
            if camera and camera not in cameras:
                cameras.append(camera)
        return cameras

    # -- prompts ------------------------------------------------------------

    def _load_prompts(self) -> None:
        """Populate the task_index -> text lookup.

        The base class reads ``meta/tasks.parquet`` (index=text, ``task_index``
        column=int). This corpus ships ``meta/tasks.jsonl`` with
        ``{"task_index": N, "task": "..."}`` per line — same information, different
        container. Prefer the parquet when present (it is the canonical v3 form),
        fall back to the jsonl otherwise.
        """
        tasks_parquet = self._dataset_dir / "meta" / "tasks.parquet"
        tasks_jsonl = self._dataset_dir / "meta" / "tasks.jsonl"
        if tasks_parquet.is_file():
            super()._load_prompts()
            return
        if not tasks_jsonl.is_file():
            if self.PROMPT_FILE_REQUIRED:
                raise FileNotFoundError(f"task instructions missing: {tasks_jsonl}")
            self._task_idx_to_text = {}
            return

        import json

        lookup: dict = {}
        with tasks_jsonl.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                lookup[int(record["task_index"])] = str(record["task"]).strip()
        if not lookup:
            raise ValueError(f"{tasks_jsonl} contained no task instructions")
        self._task_idx_to_text = lookup

    # -- stats -------------------------------------------------------------

    def _load_stats(self, info: dict):
        """Load normalization stats, or disable normalization entirely.

        RoboTwin's joint angles are already roughly bounded, so the first run
        can pass ``normalize_mode: null`` and skip stats altogether. To enable
        normalization, drop a stats file at
        ``<dataset_dir>/meta/robotwin_<variant>_normalization_stats.npy``
        (same contract as the other readers) or point ``normalization_stats_path``
        at one — the base class then applies it per dimension.
        """
        if not self._normalize_mode or self._normalize_mode in ("none", "null"):
            logger.info(
                "RoboTwinLeRobot(%s): normalize_mode=%r — joint angles used raw",
                self._dataset_id,
                self._normalize_mode,
            )
            return None
        return super()._load_stats(info)

    # -- action / proprio --------------------------------------------------

    def _n_supervised_action_steps(self, actual_raw_len: int) -> int:
        # action[t] targets state[t+1]; the window-closing step repeats the
        # terminal target and must stay out of the loss.
        return max(0, actual_raw_len - 1)

    @staticmethod
    def _read_joint_column(win: pd.DataFrame, column: str) -> np.ndarray:
        if column not in win:
            raise KeyError(f"RoboTwin window is missing {column!r}")
        values = np.stack(win[column].values).astype(np.float32)
        if values.ndim != 2 or values.shape[1] != RAW_JOINT_DIM:
            raise ValueError(
                f"RoboTwin {column!r} must be (T, {RAW_JOINT_DIM}), got {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"RoboTwin {column!r} contains NaN or infinity")
        return values

    def _normalize_joint(self, arr: np.ndarray) -> np.ndarray:
        if not self._normalize_mode or self._normalize_mode in ("none", "null"):
            return np.asarray(arr, dtype=np.float32)
        from openwam.dataloader.utils.normalization import apply_normalization

        return np.asarray(
            apply_normalization(arr, self._normalization_stats, self._normalize_mode),
            dtype=np.float32,
        )

    def _action_20d(self, win: pd.DataFrame) -> Optional[np.ndarray]:
        """Normalized 14-D joint action for the window (T-1, 14)."""
        return self._normalize_joint(self._read_joint_column(win, "action"))

    def _proprio_20d(self, win: pd.DataFrame) -> Optional[np.ndarray]:
        """Normalized 14-D joint state, first row only (1, 14)."""
        state = self._read_joint_column(win, "observation.state")
        return self._normalize_joint(state[0:1])
