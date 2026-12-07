# ll4ma_perception

Images in, segmented point cloud out, for LL4MA lab robots. No ROS, no Docker: a uv package.

- **Instance segmentation:** SAM proposes masks, QuBER's LMFFNet drops background, QuBER regroups
  the masks into one per object using colour + depth, and SAM's sharper outlines are put back
  (the method of the lab's `quber_plus_sam` service). By default SAM uses 16×16 prompt points,
  for about 1 s per frame; set `sam.points_per_side: 32` to reproduce the service exactly
  (about 2 s per frame).
- **Depth:** from your sensor, or from a stereo pair with **Fast-FoundationStereo**. On a
  RealSense, FFS runs on the IR pair and its depth is reprojected into the colour camera.
- **Output:** a `SegmentedPointCloud` (points in metres, colours, a label per point) plus masks.

```python
from ll4ma_perception import PerceptionPipeline

pipe = PerceptionPipeline.from_config()  # loads models (weights download on first use)
result = pipe.segment_rgbd(rgb, depth_m, intrinsics)  # rgb HxWx3 uint8 RGB, depth HxW metres
result = pipe.segment_stereo(stereo_frame)  # depth from Fast-FoundationStereo

cloud = result.pointcloud  # .points (N,3), .colors, .labels (0 = background)
mug = cloud.object(1).points  # one object
in_base = cloud.transformed(base_from_camera)
result.masks, result.label_image  # 2D masks at the input resolution
```

## Install

Needs Linux, an NVIDIA GPU (SAM ViT-H + QuBER use about 7 GB, FFS a few more) and
[uv](https://docs.astral.sh/uv/). It is developed in a `perception_stack/` folder next to the
lab's forks of QuBER and Fast-FoundationStereo, which it installs from (editable) paths.

**We use the `ll4ma` branch of both forks.** It holds our changes (packaging, fixes); the forks'
default branches only track upstream, and the code will not install from them.

```
perception_stack/
  ll4ma_perception/         this repo
  QuBER/                    git@github.com:ll4ma-lab/QuBER.git                 (branch ll4ma)
  Fast-FoundationStereo/    git@github.com:ll4ma-lab/Fast-FoundationStereo.git (branch ll4ma)
```

```bash
mkdir perception_stack && cd perception_stack
git clone git@github.com:ll4ma-lab/ll4ma_perception.git
git clone -b ll4ma git@github.com:ll4ma-lab/QuBER.git
git clone -b ll4ma git@github.com:ll4ma-lab/Fast-FoundationStereo.git

cd ll4ma_perception
uv sync --all-extras        # torch 2.6 (cu124), detectron2 built from source (~5 min first time)
uv run pytest               # unit tests: CPU only, no weights needed, a few seconds
```

Extras: `sam2` (SAM 2.1 backend), `realsense` (pyrealsense2), `viz` (open3d), `all`.

### Weights

QuBER, LMFFNet and Fast-FoundationStereo weights are in **private** ll4ma-lab Hugging Face repos
(QuBER has no upstream license, FFS is NVIDIA non-commercial: lab research use only). SAM comes
from Meta. Log in once, then download:

```bash
hf auth login                                   # a read token with access to ll4ma-lab
uv run ll4ma-perception weights download        # quber, lmffnet, sam_vit_h, ffs_23-36-37
uv run ll4ma-perception weights list
```

Files are cached in `~/.cache/ll4ma_perception` (`LL4MA_PERCEPTION_CACHE`). To use copies you
already have, set `LL4MA_PERCEPTION_WEIGHTS_DIR` to a folder laid out like the HF repos
(`quber.pth`, `rgbd_lmffnet.pth`, `sam_vit_h_4b8939.pth`, `23-36-37/model_best_bp2_serialize.pth`,
...; `ll4ma-perception weights list` shows each path). Checksums are still verified.

## Command line

```bash
uv run ll4ma-perception segment --rgb color.png --depth depth.png --intrinsics k.yaml --out outputs/
uv run ll4ma-perception segment --bundle captures/00000/bundle      # stereo bundle (FFS depth)
uv run ll4ma-perception realsense-demo [--depth-source ffs|sensor] [--emitter on|off] [--save DIR]
uv run ll4ma-perception config my_config.yaml                        # write defaults to edit
```

`realsense-demo` works with the D435/D455 and the D405. The D405 streams colour from its stereo
module, so colour and IR both run at 640×480, and it has no IR projector (`--emitter` is ignored).

`depth.png` is 16-bit millimetres (or `.npy` in metres); `k.yaml` holds `fx fy cx cy width height`.
Outputs: `labels.png` (16-bit, 0 = background), `overlay.png`, `debug.png` (every stage),
`depth.png`, `cloud.ply` (x y z rgb label).

## What to send

- Depth must be registered to the colour image (same size and viewpoint), in metres.
- Keep objects **0.25–1.5 m** from the camera. QuBER and LMFFNet were trained on depth in that
  range; nearer depth is clipped to "missing" and those objects tend to be dropped as background.
  On a D405 (made for 7–50 cm) that means 25–50 cm.
- Everything is resized to 640×480 for the models (masks come back at your resolution). Use a 4:3
  image, cropped around the objects if they are small in a wide view.
- `table_mask` (optional): keep only objects that are at least half on the table.

## Configuration

`PipelineConfig` (YAML via `ll4ma-perception config`). The defaults follow the reference
`quber_plus_sam` service, with one exception: SAM uses 16×16 prompt points instead of 32×32. That
halves the time per frame and finds slightly fewer objects (27 instead of 29 on the sample frame).
To reproduce the reference exactly, use a config file containing:

```yaml
sam:
  points_per_side: 32
```

Notable options:

| Option | Default | |
|---|---|---|
| `sam.points_per_side` | `16` | SAM prompt grid (16×16). `32` is the reference: 2.1 s per frame instead of 1.0 s |
| `sam.backend` | `sam1` | `sam2` uses SAM 2.1 (`sam2_weights`, `sam2_config`); slower than the default and misses large objects, see [docs/benchmark.md](docs/benchmark.md#sam-model-ablation) |
| `sam.color_order` | `bgr` | the reference passes BGR to SAM (inherited quirk); `rgb` is what SAM was trained on |
| `stereo.weights` | `ffs_23-36-37` | most accurate FFS model; `ffs_20-30-48` is fastest |
| `stereo.scale` | `1.0` | run FFS on downscaled images (faster) |
| `stereo.use_torch_compile` | `true` | set `false` if Triton/`torch.compile` fails on your driver |
| `pointcloud.mask_erosion_px` | `2` | shrink masks before back-projection (drops edge pixels) |
| `pointcloud.max_depth` | `3.0` | metres |

## Speed

On an RTX 4090 with a 640×480 frame:

| Setting | Per frame |
|---|---|
| Default (SAM 16×16 prompt points) | 1.0 s |
| Reference (`sam.points_per_side: 32`) | 2.1 s |

Most of the time is SAM's mask proposals; FFS depth takes about 45 ms. Loading the models takes
about 9 s. [docs/benchmark.md](docs/benchmark.md) has the per-stage breakdown and the other settings
that were compared.
[docs/speedups.md](docs/speedups.md) lists measured ways to bring a frame down to roughly 0.3 s;
none is implemented yet.

## Layout

```
src/ll4ma_perception/
  structures/     CameraIntrinsics, RigidTransform, RGBDFrame, StereoFrame, InstanceMasks,
                  SegmentedPointCloud, PerceptionResult  (numpy only)
  config/         PipelineConfig and its sections
  weights/        registry of weight files, HF/URL sources, the verifying cache
  preprocessing/  depth normalization/inpainting and resizing exactly as QuBER expects
  segmentation/   SAM 1/2 proposers, LMFFNet foreground, QuBER refiner, combiner, filters,
                  InstanceSegmenter (the whole 2D pipeline)
  depth/          Fast-FoundationStereo estimator, disparity -> depth, depth registration
  geometry/       projection and PointCloudBuilder
  pipeline.py     PerceptionPipeline
  fileio/ viz/ cameras/ cli/
tests/            mirrors src/; integration/ needs a GPU and weights
demos/            short scripts using the public API
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions and how to test a change.

## Known limitations (from the reference)

- Transparent objects can split; touching objects of the same colour and material can merge.
- Background clutter is only removed with a table mask.
- Results depend slightly on the order SAM returns masks.

## Credits

QuBER: Back et al., *High-Quality Unknown Object Instance Segmentation via Quadruple Boundary
Error Refinement*, ICRA 2025. Fast-FoundationStereo: Wen et al., CVPR 2026 (NVIDIA, non-commercial
license). Segment Anything / SAM 2: Meta (Apache 2.0). The SAM + QuBER combination follows the
lab's `quber_plus_sam` service.
