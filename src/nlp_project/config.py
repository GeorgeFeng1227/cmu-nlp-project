"""Configuration loading, validation, and stable hashing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILES = ("data.yaml", "topics.yaml", "models.yaml", "splits.yaml")

REQUIRED_TOP_LEVEL: dict[str, frozenset[str]] = {
    "data.yaml": frozenset({"schema_version", "status", "project", "sources", "period"}),
    "topics.yaml": frozenset({"schema_version", "status", "representation", "nmf", "evaluation"}),
    "models.yaml": frozenset({"schema_version", "status", "primary_task", "models"}),
    "splits.yaml": frozenset(
        {"schema_version", "status", "history_buffer", "development_folds", "final_holdout"}
    ),
}


class ConfigError(ValueError):
    """Raised when a project configuration is missing or invalid."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load one YAML mapping and perform common structural validation."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file does not exist: {config_path}")

    with config_path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)

    if not isinstance(payload, dict):
        raise ConfigError(f"Configuration must contain a top-level mapping: {config_path}")
    if payload.get("schema_version") != 1:
        raise ConfigError(
            f"Unsupported schema_version in {config_path}: {payload.get('schema_version')}"
        )
    if payload.get("status") not in {"draft", "frozen"}:
        raise ConfigError(f"status must be 'draft' or 'frozen' in {config_path}")

    required = REQUIRED_TOP_LEVEL.get(config_path.name, frozenset())
    missing = sorted(required.difference(payload))
    if missing:
        raise ConfigError(f"Missing keys in {config_path}: {', '.join(missing)}")
    return payload


def load_config_bundle(config_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Load and validate the complete four-file project configuration bundle."""
    directory = Path(config_dir)
    if not directory.is_dir():
        raise ConfigError(f"Configuration directory does not exist: {directory}")
    return {name.removesuffix(".yaml"): load_yaml(directory / name) for name in CONFIG_FILES}


def _json_default(value: object) -> str:
    """Normalize scalar types produced by YAML but unsupported by JSON."""
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def canonical_json(value: Mapping[str, Any] | list[Any]) -> str:
    """Serialize configuration-like data deterministically."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=_json_default,
    )


def config_digest(value: Mapping[str, Any] | list[Any]) -> str:
    """Return a SHA-256 digest of canonicalized configuration data."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
