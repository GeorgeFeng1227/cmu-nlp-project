import json
from pathlib import Path

from nlp_project.manifests import RunManifest, sha256_file, stable_run_id


def test_stable_run_id() -> None:
    config = {"alpha": 1, "nested": {"value": True}}
    assert stable_run_id("Topic Grid", config) == stable_run_id("Topic Grid", config)
    assert stable_run_id("Topic Grid", config).startswith("topic-grid-")


def test_file_checksum_and_manifest_write(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("deterministic\n", encoding="utf-8")
    checksum = sha256_file(source)

    manifest = RunManifest.create(
        "test-stage",
        {"schema_version": 1},
        inputs={"source.txt": checksum},
        project_root=tmp_path,
    )
    output = manifest.write(tmp_path / "manifest.json")
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert len(checksum) == 64
    assert payload["run_id"] == manifest.run_id
    assert payload["inputs"]["source.txt"] == checksum
