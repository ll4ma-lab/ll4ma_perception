"""Command-line options shared by the commands that build a pipeline."""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from ..config.schema import PipelineConfig


def add_pipeline_options(parser: argparse.ArgumentParser) -> None:
    """``--config`` and ``--sam``."""
    parser.add_argument("--config", type=Path, help="pipeline config YAML")
    parser.add_argument(
        "--sam",
        choices=("sam1", "sam2", "fastsam"),
        help="mask proposer: sam1 (SAM ViT-H, closest to the reference), sam2 (SAM 2.1 "
        "base-plus, about twice as fast, finds fewer objects) or fastsam (FastSAM, needs the "
        "fastsam extra); default: the config's sam.backend",
    )


def pipeline_config(args: argparse.Namespace) -> PipelineConfig:
    """The ``--config`` file (or the defaults), with ``--sam`` applied."""
    from ..pipeline import load_config

    cfg = load_config(args.config)
    if args.sam is not None:
        cfg = cfg.replace(sam=dataclasses.replace(cfg.sam, backend=args.sam))
    return cfg
