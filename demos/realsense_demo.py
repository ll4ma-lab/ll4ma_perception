"""Minimal live loop: RealSense IR pair -> Fast-FoundationStereo depth -> SAM + QuBER -> cloud.

The full-featured version is `uv run ll4ma-perception realsense-demo --help`.

    uv run python demos/realsense_demo.py
"""

from ll4ma_perception import PerceptionPipeline
from ll4ma_perception.cameras.realsense import RealSenseCamera, RealSenseSettings
from ll4ma_perception.viz.cloud_viewer import show_pointcloud


def main() -> None:
    with RealSenseCamera(RealSenseSettings(emitter=True)) as camera:  # D405 has no emitter
        bundle = camera.capture()
    pipeline = PerceptionPipeline.from_config()
    result = pipeline.segment_stereo(bundle.to_stereo_frame())  # depth registered to colour
    print(f"{result.num_objects} objects")
    show_pointcloud(result.pointcloud)  # needs the `viz` extra (open3d)


if __name__ == "__main__":
    main()
