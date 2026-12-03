#!/usr/bin/env python3
"""Safe zero-retrain ``inference_noise_mode`` patcher for Experiment E0.2 (W8-3).

Enables 1-command sweeps of ``inference_noise_mode in {"step", "fixed", "off"}``
over existing saved OpenWAM checkpoints (``LV0@20k``, ``flow@60k``, ``dino@20k``)
without touching weights or manually editing ``config.yaml`` on remote servers:

- Automatically saves a pristine ``config.yaml.orig`` backup on first patch;
- Always quotes ``"off"`` to prevent YAML 1.1 boolean ``False`` parsing bugs;
- Supports ``--dry-run`` preview and ``--restore`` to restore the exact original
  ``config.yaml`` after the sweep;
- Pure Python stdlib (zero external YAML dependency required).

Usage::

    python scripts/patch_ckpt_inference_noise.py \
        --ckpt-dir /data/ganzhiwen/openwam_eval/ckpt_lv0_orig \
        --mode fixed --dry-run

    python scripts/patch_ckpt_inference_noise.py \
        --ckpt-dir /data/ganzhiwen/openwam_eval/ckpt_lv0_orig \
        --mode fixed

    python scripts/patch_ckpt_inference_noise.py \
        --ckpt-dir /data/ganzhiwen/openwam_eval/ckpt_lv0_orig \
        --restore
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import Sequence

VALID_MODES = ("step", "fixed", "off")
AUX_BLOCK_NAMES = ("depth_group", "flow_group", "dino_group", "gemo_group", "vjepa_group")


def _render_yaml_mode(mode: str) -> str:
    # Always quote "off" so YAML 1.1 loaders (PyYAML / OmegaConf) never coerce it to False!
    return '"off"' if mode == "off" else mode


def patch_config_yaml_text(yaml_text: str, mode: str) -> tuple[str, str]:
    """Set ``inference_noise_mode`` inside the active aux block of a saved ``config.yaml``.

    Returns ``(new_text, detected_block_name)``.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}.")

    lines = yaml_text.splitlines(keepends=True)
    rendered = _render_yaml_mode(mode)

    # Locate active aux block (e.g. "    depth_group:")
    block_idx: int | None = None
    block_indent: int = 0
    block_name: str = ""
    block_pattern = re.compile(r"^(\s*)(" + "|".join(AUX_BLOCK_NAMES) + r"):\s*$")

    for i, line in enumerate(lines):
        m = block_pattern.match(line)
        if m:
            block_idx = i
            block_indent = len(m.group(1))
            block_name = m.group(2)
            break

    if block_idx is None:
        raise ValueError(f"No auxiliary block ({', '.join(AUX_BLOCK_NAMES)}) found in config.yaml.")

    # Scan child lines inside this block (indent > block_indent)
    child_indent: int | None = None
    existing_idx: int | None = None
    insert_at = block_idx + 1

    for j in range(block_idx + 1, len(lines)):
        raw = lines[j]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent <= block_indent:
            break
        if child_indent is None:
            child_indent = indent
        insert_at = j + 1
        if re.match(r"^\s*inference_noise_mode\s*:", raw):
            existing_idx = j
            break

    pad = " " * (child_indent if child_indent is not None else block_indent + 2)
    newline = "\n"
    new_line = f"{pad}inference_noise_mode: {rendered}{newline}"

    if existing_idx is not None:
        lines[existing_idx] = new_line
    else:
        lines.insert(insert_at, new_line)

    return "".join(lines), block_name


def patch_checkpoint_dir(ckpt_dir: Path, *, mode: str | None = None, restore: bool = False, dry_run: bool = False) -> dict:
    cfg_path = ckpt_dir / "config.yaml"
    backup_path = ckpt_dir / "config.yaml.orig"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.yaml not found in {ckpt_dir}")

    if restore:
        if not backup_path.is_file():
            raise FileNotFoundError(f"No backup found at {backup_path}; nothing to restore.")
        if not dry_run:
            shutil.copy2(backup_path, cfg_path)
        return {"action": "restore", "dry_run": dry_run, "config_path": str(cfg_path)}

    if mode is None:
        raise ValueError("Provide --mode (step|fixed|off) or --restore.")

    orig_text = cfg_path.read_text(encoding="utf-8")
    new_text, block_name = patch_config_yaml_text(orig_text, mode)
    if not dry_run:
        if not backup_path.exists():
            shutil.copy2(cfg_path, backup_path)
        cfg_path.write_text(new_text, encoding="utf-8")
    return {
        "action": "patch",
        "block": block_name,
        "mode": mode,
        "rendered_value": _render_yaml_mode(mode),
        "backup_path": str(backup_path),
        "dry_run": dry_run,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=VALID_MODES, default=None)
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    import json

    result = patch_checkpoint_dir(args.ckpt_dir, mode=args.mode, restore=args.restore, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
