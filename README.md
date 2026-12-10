# ll4ma_perception

Images in, segmented point cloud out, for LL4MA lab robots. No ROS, no Docker: a uv package.

- **Instance segmentation:** SAM proposes masks, QuBER's LMFFNet drops background, QuBER regroups
  the masks into one per object using colour + depth, and SAM's sharper outlines are put back
  (the method of the lab's `quber_plus_sam` service). About 0.3 s per frame by default, 0.16 s
  with SAM 2.1 (`--sam sam2`) or 0.14 s with FastSAM (`--sam fastsam`), on an RTX 4090; see
  [Speed](#speed).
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

## Demos

`ll4ma-perception realsense-demo` live on a RealSense. Panels: colour, depth, LMFFNet foreground,
SAM proposals, QuBER, and the final result with its object count.

**`--sam sam1`** (SAM ViT-H, the default)

![realsense-demo with SAM ViT-H](docs/images/ll4ma_perception_demo_sam1.gif)

**`--sam sam2`** (SAM 2.1 base-plus)

![realsense-demo with SAM 2.1](docs/images/ll4ma_perception_demo_sam2.gif)

## Install

Needs Linux, an NVIDIA GPU (about 8 GB for SAM ViT-H, QuBER and FFS) and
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

Extras: `sam2` (SAM 2.1 backend), `fastsam` (FastSAM backend, through `ultralytics`, which is
AGPL-3.0), `realsense` (pyrealsense2), `viz` (open3d), `all`.

For 6D poses of known objects (CAD models) from these segments, also clone
[ll4ma_pose_estimation](https://github.com/ll4ma-lab/ll4ma_pose_estimation) and the FoundationPose fork
into `perception_stack/`, and set them up as ll4ma_pose_estimation's README says:

```bash
git clone git@github.com:ll4ma-lab/ll4ma_pose_estimation.git
git clone -b ll4ma git@github.com:ll4ma-lab/FoundationPose.git
```

### Weights

QuBER, LMFFNet and Fast-FoundationStereo weights are in **private** ll4ma-lab Hugging Face repos
(QuBER has no upstream license, FFS is NVIDIA non-commercial: lab research use only). SAM comes
from Meta and FastSAM from Ultralytics. Log in once, then download:

```bash
hf auth login                                   # a read token with access to ll4ma-lab
uv run ll4ma-perception weights download        # quber, lmffnet, sam_vit_h, sam2.1_hiera_base_plus, fastsam_x, ffs_23-36-37
uv run ll4ma-perception weights list
```

Files are downloaded into `weights/` in this checkout (gitignored; delete it to clean up). Set
`LL4MA_PERCEPTION_CACHE` to put them elsewhere. To use copies you
already have, set `LL4MA_PERCEPTION_WEIGHTS_DIR` to a folder laid out like the HF repos
(`quber.pth`, `rgbd_lmffnet.pth`, `sam_vit_h_4b8939.pth`, `23-36-37/model_best_bp2_serialize.pth`,
...; `ll4ma-perception weights list` shows each path). Checksums are still verified.

## Command line

```bash
uv run ll4ma-perception segment --rgb color.png --depth depth.png --intrinsics k.yaml --out outputs/
uv run ll4ma-perception segment --bundle captures/00000/bundle      # stereo bundle (FFS depth)
uv run ll4ma-perception segment --bundle captures/00000/bundle --sam sam2   # SAM 2.1 instead
uv run ll4ma-perception segment --bundle captures/00000/bundle --sam fastsam   # FastSAM instead
uv run ll4ma-perception realsense-demo [--sam sam1|sam2|fastsam] [--depth-source ffs|sensor] [--emitter on|off] [--save DIR]
uv run ll4ma-perception config my_config.yaml                        # write defaults to edit
```

`--sam` picks the mask proposer for that run. It overrides `sam.backend` from `--config`.

- `sam1`: SAM ViT-H, the default, closest to the reference.
- `sam2`: SAM 2.1 base-plus. About twice as fast, finds fewer objects.
- `fastsam`: FastSAM-x, from the `fastsam` extra. A little faster than `sam2` and starts in a few
  seconds. It finds more of the reference's objects than `sam2`, fewer than `sam1`, and more
  objects the reference doesn't have.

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
`quber_plus_sam` service, except for speed:

- SAM uses 16×16 prompt points instead of 32×32. It finds slightly fewer objects: 27 instead of
  29 on the sample frame.
- SAM runs in fp16 and compiled, with our GPU version of its mask generator and TF32 matrix
  maths, and its proposals overlap with depth estimation. These keep the same objects (SAM's
  proposals agree at IoU ≥ 0.999).

To reproduce the reference exactly (about 1.9 s per frame), use a config file containing:

```yaml
allow_tf32: false
sam:
  points_per_side: 32
  precision: fp32
  compile: false
  mask_generator: sam
```

With only `points_per_side: 32`, you get the reference's 29 objects (mean IoU 0.985) in 0.53 s per
frame.

Notable options:

| Option | Default | |
|---|---|---|
| `sam.backend` | `sam1` | `sam2`: SAM 2.1 (`sam.sam2_weights`, base-plus by default), about twice as fast, finds fewer of the reference's objects; see [docs/benchmark.md](docs/benchmark.md#sam-model-ablation). `fastsam`: FastSAM (`sam.fastsam_weights`), see [docs/benchmark.md](docs/benchmark.md#fastsam). Also `--sam` on the command line |
| `sam.fastsam_weights` | `fastsam_x` | `fastsam_s` is smaller, but no faster per frame and splits more objects |
| `sam.fastsam_imgsz` | `640` | FastSAM's input size. Its usual `1024` gave the same objects on the sample frame. Only `sam.precision` of the other `sam.*` settings applies to FastSAM |
| `sam.points_per_side` | `16` | SAM prompt grid (16×16). `32` is the reference's: 0.53 s per frame instead of 0.30 s |
| `sam.precision` | `fp16` | `fp32` runs SAM's networks in full precision |
| `sam.compile` | `true` | `torch.compile` SAM's networks: the first frame takes about 15 s. Set `false` if Triton/`torch.compile` fails on your driver |
| `sam.mask_generator` | `gpu` | our mask generator, which gives the same masks as SAM's; `sam` uses SAM's own (slower) |
| `allow_tf32` | `true` | TF32 matrix maths on Ampere and newer GPUs |
| `overlap_depth` | `true` | on CUDA, compute SAM's proposals while depth is estimated (from the second frame of each kind); same masks |
| `sam.color_order` | `bgr` | the reference passes BGR to SAM (inherited quirk); `rgb` is what SAM was trained on |
| `stereo.weights` | `ffs_23-36-37` | most accurate FFS model; `ffs_20-30-48` is fastest |
| `stereo.scale` | `1.0` | run FFS on downscaled images (faster) |
| `stereo.use_torch_compile` | `true` | set `false` if Triton/`torch.compile` fails on your driver |
| `pointcloud.mask_erosion_px` | `2` | shrink masks before back-projection (drops edge pixels) |
| `pointcloud.max_depth` | `3.0` | metres |

## Speed

On an RTX 4090 with a 640×480 stereo frame (FFS depth):

| Setting | Per frame | Objects on the sample frame (match the reference's 29) |
|---|---|---|
| Default (`--sam sam1`: SAM ViT-H, 16×16 points) | 0.30 s | 27 (23) |
| `--sam sam2` (SAM 2.1 base-plus) | 0.16 s | 22 (17) |
| `--sam fastsam` (FastSAM-x) | 0.14 s | 30 (20) |
| `sam.points_per_side: 32` | 0.53 s | 29 (29) |
| Reference, exactly (config above) | 1.85 s | 29 (29) |

With the camera's own depth instead of FFS, a frame takes about 25 ms less. Loading the models
takes about 9 s (4 s with `--sam sam2`, 3 s with `--sam fastsam`). The first frame then compiles
SAM: about 15 s (4 s with `--sam sam2`), or about 40 s the first time on a new machine. FastSAM is
not compiled: its first frame takes about 3 s. Later frames run at full speed.
[docs/benchmark.md](docs/benchmark.md) has the per-stage breakdown and the other settings that
were compared; [docs/speedups.md](docs/speedups.md) describes the speed-ups and what is left.

## Layout

```
src/ll4ma_perception/
  structures/     CameraIntrinsics, RigidTransform, RGBDFrame, StereoFrame, InstanceMasks,
                  SegmentedPointCloud, PerceptionResult  (numpy only)
  config/         PipelineConfig and its sections
  weights/        registry of weight files, HF/URL sources, the verifying cache
  preprocessing/  depth normalization/inpainting and resizing exactly as QuBER expects
  segmentation/   SAM 1/2 and FastSAM proposers, our GPU mask generator, LMFFNet foreground,
                  QuBER refiner, combiner, filters, InstanceSegmenter (the whole 2D pipeline)
  depth/          Fast-FoundationStereo estimator, disparity -> depth, depth registration
  geometry/       projection and PointCloudBuilder
  pipeline.py     PerceptionPipeline
  torch_utils.py  helpers that keep the torch versions of numpy stages exact
  fileio/ viz/ cameras/ cli/
tests/            mirrors src/; integration/ needs a GPU and weights; reference_impls.py holds
                  the numpy versions the torch stages are checked against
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
license). Segment Anything / SAM 2: Meta (Apache 2.0). FastSAM: Zhao et al., *Fast Segment
Anything*, 2023, run through Ultralytics (AGPL-3.0). The SAM + QuBER combination follows the
lab's `quber_plus_sam` service.
