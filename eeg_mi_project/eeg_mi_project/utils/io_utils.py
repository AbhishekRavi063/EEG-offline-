"""I/O utilities: config loading and directory management."""

import os
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load YAML config. Default: config.yaml in project root."""
    if config_path is None:
        root = Path(__file__).resolve().parents[2]
        config_path = root / "config.yaml"
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_project_root() -> Path:
    """Return project root (eeg_mi_project/)."""
    return Path(__file__).resolve().parents[2]
