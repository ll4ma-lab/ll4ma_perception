"""``ll4ma-perception config``: write the default configuration to edit."""

from __future__ import annotations

import argparse

from ..config.schema import PipelineConfig


def register(subparsers) -> None:
    parser = subparsers.add_parser("config", help="write the default config as YAML")
    parser.add_argument("output", help="YAML file to write")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    PipelineConfig().to_yaml(args.output)
    print(f"wrote {args.output}")
    return 0
