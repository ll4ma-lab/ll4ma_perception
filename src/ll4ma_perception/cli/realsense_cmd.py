"""``ll4ma-perception realsense-demo``: live segmentation from a RealSense D4xx."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from .options import add_pipeline_options, pipeline_config

logger = logging.getLogger(__name__)


def register(subparsers) -> None:
    parser = subparsers.add_parser("realsense-demo", help="segment live RealSense frames")
    parser.add_argument(
        "--depth-source",
        choices=("ffs", "sensor"),
        default="ffs",
        help="Fast-FoundationStereo on the IR pair, or the RealSense SDK depth",
    )
    parser.add_argument(
        "--emitter", choices=("on", "off"), default="on", help="IR dot projector (not on D405)"
    )
    parser.add_argument("--serial", help="camera serial number (default: first found)")
    add_pipeline_options(parser)
    parser.add_argument(
        "--save", type=Path, help="save each frame bundle + result under this folder"
    )
    parser.add_argument(
        "--frames", type=int, default=0, help="stop after N frames (0: until q/Esc)"
    )
    parser.add_argument("--no-window", action="store_true", help="do not open OpenCV windows")
    parser.add_argument("--show-cloud", action="store_true", help="open3d view of each result")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    import cv2

    from ..cameras.realsense import RealSenseCamera, RealSenseSettings
    from ..fileio.result_writer import save_result
    from ..pipeline import PerceptionPipeline
    from ..viz.overlay import debug_grid

    settings = RealSenseSettings(emitter=args.emitter == "on", serial=args.serial)
    count = 0
    with RealSenseCamera(settings) as camera:  # open the camera first: its errors come fast
        pipeline = PerceptionPipeline.from_config(pipeline_config(args))
        while args.frames == 0 or count < args.frames:
            bundle = camera.capture()
            start = time.perf_counter()
            if args.depth_source == "sensor":
                result = pipeline.segment(bundle.to_rgbd_frame())
            else:
                result = pipeline.segment(bundle.to_stereo_frame())
            logger.info(
                "frame %d: %d objects, %d points in %.2f s",
                count,
                result.num_objects,
                len(result.pointcloud),
                time.perf_counter() - start,
            )
            if args.save:
                stamp = f"{count:05d}"
                bundle.save(args.save / stamp / "bundle")
                save_result(result, args.save / stamp / "result")
            if args.show_cloud:
                from ..viz.cloud_viewer import show_pointcloud

                show_pointcloud(result.pointcloud)
            count += 1
            if not args.no_window:
                grid = debug_grid(result, tile_size=(427, 320))
                cv2.imshow("ll4ma_perception", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    return 0
