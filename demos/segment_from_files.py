"""Segment one RGB-D image from files and save the results.

uv run python demos/segment_from_files.py color.png depth.png intrinsics.yaml outputs/
"""

import sys

from ll4ma_perception import PerceptionPipeline
from ll4ma_perception.fileio.calibration import load_intrinsics
from ll4ma_perception.fileio.images import load_depth, load_rgb
from ll4ma_perception.fileio.result_writer import save_result


def main(rgb_path: str, depth_path: str, intrinsics_path: str, out_dir: str) -> None:
    pipeline = PerceptionPipeline.from_config()  # downloads weights on first use
    result = pipeline.segment_rgbd(
        load_rgb(rgb_path),  # HxWx3 uint8, RGB
        load_depth(depth_path),  # HxW float32 metres, registered to the colour image
        load_intrinsics(intrinsics_path),
    )
    for label, cloud in result.pointcloud.objects().items():
        print(f"object {label}: {len(cloud)} points, centroid {cloud.points.mean(axis=0)}")
    save_result(result, out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:5])
