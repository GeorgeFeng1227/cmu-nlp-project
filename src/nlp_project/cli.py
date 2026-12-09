"""Small local CLI for configuration and provenance operations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nlp_project.config import config_digest, load_config_bundle
from nlp_project.manifests import RunManifest


def _validate_config(args: argparse.Namespace) -> int:
    bundle = load_config_bundle(args.config_dir)
    print(
        json.dumps(
            {
                "config_dir": str(Path(args.config_dir).resolve()),
                "files": sorted(f"{key}.yaml" for key in bundle),
                "sha256": config_digest(bundle),
                "status": "valid",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _create_manifest(args: argparse.Namespace) -> int:
    bundle: dict[str, Any] = load_config_bundle(args.config_dir)
    manifest = RunManifest.create(args.stage, bundle, project_root=args.project_root)
    output = manifest.write(args.output)
    print(output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nlp-project")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config", help="validate all project YAML files")
    validate.add_argument("--config-dir", default="configs")
    validate.set_defaults(handler=_validate_config)

    manifest = subparsers.add_parser("create-manifest", help="write a run manifest")
    manifest.add_argument("--stage", required=True)
    manifest.add_argument("--config-dir", default="configs")
    manifest.add_argument("--project-root", default=".")
    manifest.add_argument("--output", required=True)
    manifest.set_defaults(handler=_create_manifest)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(args.handler(args))


if __name__ == "__main__":
    main()
