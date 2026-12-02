"""Unified command-line entry point for spectroscopy calculations."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from qsceom_spectroscopy.run_config import RunConfig, load_run_config
from qsceom_spectroscopy.runner import run


def _build_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser for all supported workflows."""

    parser = argparse.ArgumentParser(
        prog="qsceom",
        description="Run q-sc-EOM spectroscopy workflows",
    )
    parser.add_argument("-c", "--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Override export.output_directory from the YAML config",
    )
    return parser


def _with_output_directory(config: RunConfig, output: Path) -> RunConfig:
    """Return a config that writes every run artifact below ``output``."""

    output_root = output.expanduser().resolve()
    bundle_name = (
        None
        if config.export.bundle_output_path is None
        else Path(config.export.bundle_output_path).name
    )
    export = replace(
        config.export,
        output_directory=str(output_root),
        bundle_output_path=(None if bundle_name is None else str(output_root / bundle_name)),
    )
    return replace(config, export=export)


def main(argv: list[str] | None = None) -> int:
    """Run the selected workflow and export its artifacts; return a shell status."""

    arguments = _build_parser().parse_args(argv)
    config = load_run_config(arguments.config)
    if arguments.output is not None:
        config = _with_output_directory(config, arguments.output)
    result = run(config)
    print(
        f"{config.workflow.upper()} workflow completed: {result.export_artifacts.output_directory}"
    )
    return 0


__all__ = ["main"]
