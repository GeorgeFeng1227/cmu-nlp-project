"""Run IDs, input checksums, and reproducibility manifests."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nlp_project.config import config_digest


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a streaming SHA-256 checksum."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(project_root: str | Path | None = None) -> str | None:
    """Return the current Git commit, or None before the repository has a commit."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip()


def stable_run_id(stage: str, config: dict[str, Any]) -> str:
    """Build a readable run ID from a stage and deterministic configuration hash."""
    normalized_stage = stage.strip().lower().replace("_", "-").replace(" ", "-")
    if not normalized_stage:
        raise ValueError("stage must not be empty")
    return f"{normalized_stage}-{config_digest(config)[:12]}"


@dataclass(frozen=True)
class RunManifest:
    """Serializable provenance record for one pipeline stage."""

    schema_version: int
    run_id: str
    stage: str
    created_at: str
    config_sha256: str
    git_commit: str | None
    inputs: dict[str, str] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        stage: str,
        config: dict[str, Any],
        *,
        inputs: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
        project_root: str | Path | None = None,
    ) -> RunManifest:
        return cls(
            schema_version=1,
            run_id=stable_run_id(stage, config),
            stage=stage,
            created_at=datetime.now(UTC).isoformat(),
            config_sha256=config_digest(config),
            git_commit=git_commit(project_root),
            inputs=inputs or {},
            environment={
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> Path:
        """Atomically write the manifest as formatted JSON."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            delete=False,
        ) as handle:
            handle.write(payload)
            temporary_path = Path(handle.name)
        os.replace(temporary_path, output)
        return output
