"""Command-line interface.

Phase 0 exposes only environment/config utilities. Compression commands are
added in later phases, and each will call the same library functions the
Python API and the dashboard use.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nncompress import __version__
from nncompress.config import ConfigError, ExperimentConfig


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the ``nncompress`` command."""
    parser = argparse.ArgumentParser(
        prog="nncompress",
        description="Compress and benchmark PyTorch neural networks.",
    )
    parser.add_argument(
        "--version", action="version", version=f"nncompress {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    subparsers.add_parser("version", help="print the toolkit version")

    env_parser = subparsers.add_parser(
        "env", help="print the software and hardware environment"
    )
    env_parser.add_argument(
        "--json", action="store_true", help="emit JSON instead of a table"
    )

    check_parser = subparsers.add_parser(
        "config-check", help="validate an experiment configuration file"
    )
    check_parser.add_argument("path", type=Path, help="path to a YAML config file")

    return parser


def _cmd_version() -> int:
    print(f"nncompress {__version__}")
    return 0


def _cmd_env(as_json: bool) -> int:
    # Imported lazily so that `nncompress version` does not pay the torch import.
    from nncompress.environment import collect_environment, format_environment

    environment = collect_environment()
    if as_json:
        print(json.dumps(environment, indent=2))
    else:
        print(format_environment(environment))
    return 0


def _cmd_config_check(path: Path) -> int:
    try:
        config = ExperimentConfig.load(path)
    except (FileNotFoundError, ConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"OK  {path}")
    print(f"    name   : {config.name}")
    print(f"    method : {config.method}")
    print(f"    seed   : {config.seed}")
    print(f"    params : {len(config.params)} key(s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "version":
        return _cmd_version()
    if args.command == "env":
        return _cmd_env(args.json)
    if args.command == "config-check":
        return _cmd_config_check(args.path)

    parser.error(f"unknown command {args.command!r}")  # pragma: no cover
    return 2
