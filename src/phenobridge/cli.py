"""Command-line interface for PhenoBridge."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict

from .core import PhenoBridgeConfig, run_phenobridge


def build_template_config() -> Dict[str, Any]:
    """Return a starter configuration that users can edit."""

    cfg = PhenoBridgeConfig(
        results_dir="./phenobridge_run",
        bulk_csv="/absolute/path/to/bulk_matrix.csv",
        sc_h5ad="/absolute/path/to/target_data.h5ad",
        phenotype_column="phenotype",
        task_type="binary",
        gene_list_csv=None,
    )
    return asdict(cfg)


def load_config_dict(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def config_from_dict(raw_config: Dict[str, Any]) -> PhenoBridgeConfig:
    allowed = {item.name for item in fields(PhenoBridgeConfig)}
    unknown = sorted(set(raw_config) - allowed)
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}")

    cleaned = dict(raw_config)
    if "threshold_grid" in cleaned and isinstance(cleaned["threshold_grid"], list):
        cleaned["threshold_grid"] = tuple(cleaned["threshold_grid"])

    config = PhenoBridgeConfig(**cleaned)
    config.validate()
    return config


def parse_override(value: str) -> tuple[str, Any]:
    if "=" not in value:
        raise ValueError(f"Overrides must look like key=value. Got: {value}")
    key, raw_value = value.split("=", 1)
    key = key.strip()
    raw_value = raw_value.strip()
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError:
        parsed = raw_value
    return key, parsed


def apply_overrides(raw_config: Dict[str, Any], overrides: list[str]) -> Dict[str, Any]:
    updated = dict(raw_config)
    for item in overrides:
        key, value = parse_override(item)
        updated[key] = value
    return updated


def command_init_config(args: argparse.Namespace) -> None:
    output_path = Path(args.output)
    if output_path.exists() and not args.force:
        raise FileExistsError(f"{output_path} already exists. Use --force to overwrite it.")
    output_path.write_text(json.dumps(build_template_config(), indent=2), encoding="utf-8")
    print(f"Wrote template config to {output_path}")


def command_validate_config(args: argparse.Namespace) -> None:
    raw = load_config_dict(args.config)
    raw = apply_overrides(raw, args.set or [])
    config = config_from_dict(raw)
    print(json.dumps(asdict(config), indent=2))


def command_run(args: argparse.Namespace) -> None:
    raw = load_config_dict(args.config)
    raw = apply_overrides(raw, args.set or [])
    config = config_from_dict(raw)
    result = run_phenobridge(config)
    print(json.dumps({"silhouette": result["silhouette"], "files": result["files"]}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phenobridge",
        description="Graph-guided contrastive phenotype mapping for single-cell and spatial transcriptomics.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init-config", help="Write a starter JSON config file.")
    init_parser.add_argument("-o", "--output", default="phenobridge_config.json", help="Output path.")
    init_parser.add_argument("--force", action="store_true", help="Overwrite an existing file.")
    init_parser.set_defaults(func=command_init_config)

    validate_parser = subparsers.add_parser("validate-config", help="Validate a JSON config file.")
    validate_parser.add_argument("--config", required=True, help="Path to a JSON config file.")
    validate_parser.add_argument(
        "--set",
        action="append",
        default=[],
        help='Override a config key, for example --set num_epochs=10 or --set task_type="multitask".',
    )
    validate_parser.set_defaults(func=command_validate_config)

    run_parser = subparsers.add_parser("run", help="Run the PhenoBridge pipeline from a JSON config.")
    run_parser.add_argument("--config", required=True, help="Path to a JSON config file.")
    run_parser.add_argument(
        "--set",
        action="append",
        default=[],
        help='Override a config key, for example --set results_dir="./rerun" or --set batch_size=64.',
    )
    run_parser.set_defaults(func=command_run)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


__all__ = [
    "apply_overrides",
    "build_parser",
    "build_template_config",
    "config_from_dict",
    "load_config_dict",
    "main",
]
