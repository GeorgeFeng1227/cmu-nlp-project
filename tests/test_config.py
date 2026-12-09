from datetime import date
from pathlib import Path

import pytest

from nlp_project.config import ConfigError, config_digest, load_config_bundle, load_yaml


def test_project_config_bundle_loads() -> None:
    bundle = load_config_bundle("configs")
    assert set(bundle) == {"data", "models", "splits", "topics"}
    assert bundle["data"]["project"]["name"] == "nlp-project"


def test_config_digest_is_order_independent() -> None:
    assert config_digest({"a": 1, "b": 2}) == config_digest({"b": 2, "a": 1})


def test_config_digest_normalizes_yaml_dates() -> None:
    assert config_digest({"date": date(2024, 1, 1)}) == config_digest({"date": "2024-01-01"})


def test_invalid_config_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "data.yaml"
    path.write_text("schema_version: 2\nstatus: draft\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unsupported schema_version"):
        load_yaml(path)
