"""Diagnostic: dump the resolved hydra config for the V1 baseline run.

Used to diff the *effective* config between two checkouts when a V1
bit-exact comparison fails — most "code is different" mysteries are actually
"config is different" mysteries (a default that moved, a key one side lacks).

Usage::

    python scripts/depth_group_dump_config.py <configs_dir> <out.yaml> [hydra overrides...]
"""

from __future__ import annotations

import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def main(argv: list) -> int:
    if len(argv) < 2:
        print("usage: depth_group_dump_config.py <configs_dir> <out.yaml> [overrides...]", file=sys.stderr)
        return 2
    configs_dir = str(Path(argv[0]).resolve())
    out_path = Path(argv[1])
    overrides = list(argv[2:])

    with initialize_config_dir(config_dir=configs_dir, version_base=None):
        cfg = compose(config_name="train", overrides=overrides)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
