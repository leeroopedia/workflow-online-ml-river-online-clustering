"""
Configuration loading and validation.

Reads YAML configuration files and provides sensible defaults for all
workflow parameters.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "source": "synthetic",
        "csv_path": None,
        "n_samples": 500,
        "n_features": 2,
        "n_clusters": 3,
        "cluster_std": 1.0,
        "seed": 42,
    },
    "preprocessing": {
        "scaler": "standard",
    },
    "model": {
        "algorithm": "kmeans",
        "params": {},
    },
    "evaluation": {
        "metric": "silhouette",
        "print_every": 100,
    },
}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration from a YAML file, merged with defaults.

    Args:
        path: Path to a YAML configuration file. If ``None``, only the
            built-in defaults are returned.

    Returns:
        A nested dict of configuration values.
    """
    config = _deep_copy_dict(DEFAULT_CONFIG)

    if path is not None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        try:
            import yaml
        except ImportError:
            raise ImportError(
                "PyYAML is required to load config files. "
                "Install it with: pip install pyyaml"
            )

        with open(path) as f:
            user_config = yaml.safe_load(f) or {}

        config = _merge_dicts(config, user_config)
        logger.info("Loaded config from %s", path)
    else:
        logger.info("Using default configuration")

    return config


def _deep_copy_dict(d: dict) -> dict:
    """Return a deep copy of a nested dict (no external dependency needed)."""
    result = {}
    for k, v in d.items():
        if isinstance(v, dict):
            result[k] = _deep_copy_dict(v)
        else:
            result[k] = v
    return result


def _merge_dicts(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (override wins)."""
    merged = _deep_copy_dict(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _merge_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged
