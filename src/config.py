"""Configuration loader for Echophobia Hybrid Anti-Cheat."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve repo-relative paths cleanly
    paths = cfg.get("paths", {})
    for key in ("cache_dir", "processed_dir", "models_dir", "reports_dir", "figures_dir"):
        if key in paths:
            p = Path(paths[key])
            if not p.is_absolute():
                paths[key] = str((REPO_ROOT / p).resolve())
    cfg["paths"] = paths
    return cfg
