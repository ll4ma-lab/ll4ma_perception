"""``ll4ma-perception segment``: segment an RGB-D image pair or a captured frame bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..fileio.calibration import load_intrinsics
from ..fileio.frame_bundle import FrameBundle
from ..fileio.images import load_depth, load_gray, load_rgb
from ..fileio.result_writer import save_result
from .options import add_pipeline_options, pipeline_config


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "segment", help="segment --rgb/--depth/--intrinsics files, or a --bundle folder"
    )
    parser.add_argument("--rgb", type=Path, help="colour image")
    parser.add_argument(
        "--depth", type=Path, help="depth registered to --rgb (16-bit mm PNG or .npy m)"
    )
    parser.add_argument(
        "--intrinsics", type=Path, help="YAML/JSON with fx, fy, cx, cy, width, height"
    )
    parser.add_argument(
        "--bundle", type=Path, help="frame bundle folder (from realsense-demo --save)"
    )
    parser.add_argument(
        "--depth-source",
        choices=("ffs", "sensor"),
        default="ffs",
        help="with --bundle: stereo depth (FFS) or the saved sensor depth",
    )
    parser.add_argument(
        "--table-mask", type=Path, help="optional table mask image (non-zero = table)"
    )
    add_pipeline_options(parser)
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="output folder")
    parser.set_defaults(handler=run)


def validate(args: argparse.Namespace) -> None:
    files = (args.rgb, args.depth, args.intrinsics)
    if args.bundle is None and not all(files):
        raise SystemExit("give either --bundle, or all of --rgb, --depth and --intrinsics")
    if args.bundle is not None and any(files):
        raise SystemExit("--bundle cannot be combined with --rgb/--depth/--intrinsics")


def run(args: argparse.Namespace) -> int:
    from ..pipeline import PerceptionPipeline

    validate(args)
    table = load_gray(args.table_mask) > 0 if args.table_mask else None
    pipeline = PerceptionPipeline.from_config(pipeline_config(args))
    if args.bundle is not None:
        bundle = FrameBundle.load(args.bundle)
        if args.depth_source == "sensor":
            result = pipeline.segment(bundle.to_rgbd_frame(), table)
        else:
            result = pipeline.segment(bundle.to_stereo_frame(), table)
    else:
        result = pipeline.segment_rgbd(
            load_rgb(args.rgb), load_depth(args.depth), load_intrinsics(args.intrinsics), table
        )
    out = save_result(result, args.out)
    print(f"{result.num_objects} objects, {len(result.pointcloud)} points -> {out}")
    return 0
