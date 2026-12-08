# Speed benchmark

How fast the pipeline runs, and which settings change that. Measured on 2026-12-07, after the
speed-ups in [speedups.md](speedups.md) were implemented. The measurements from before them,
earlier the same day, are kept under [Before the speed-ups](#before-the-speed-ups).

The settings on this page:

- **Default:** `PipelineConfig()`. SAM ViT-H with 16×16 prompt points, with the speed-ups: fp16
  and `torch.compile`, our GPU mask generator, TF32, and SAM's proposals overlapped with the depth
  branch.
- **`--sam sam2`:** the default with `sam.backend: sam2`: SAM 2.1 base-plus with the same
  speed-ups (its image encoder is not compiled: that saved at most 5 ms).
- **`--sam fastsam`:** the default with `sam.backend: fastsam`: FastSAM-x at 640 pixels, in fp16
  (added and measured on 2026-12-08; see [FastSAM](#fastsam)).
- **Reference:** reproduces the lab's `quber_plus_sam` service exactly. 32×32 prompt points, fp32,
  no `torch.compile`, SAM's own mask generator, no TF32 (the config is in the
  [README](../README.md#configuration)).

## Summary

- **The default takes 0.30 s per frame,** down from 0.98 s before the speed-ups. It finds the same
  27 objects; each matches its mask from before at IoU ≥ 0.97.
- **`--sam sam2` takes 0.16 s per frame.** It finds 22 objects, 17 of which match the reference's
  29 (the default matches 23).
- **`--sam fastsam` takes 0.14 s per frame.** Its proposals take 12 ms instead of about 190 ms, and it
  starts in 6 s instead of 24 s. It finds 30 objects, 20 of which match the reference's 29. See
  [FastSAM](#fastsam).
- **With the speed-ups, SAM ViT-H at 32×32 points takes 0.53 s and finds the reference's 29
  objects** (mean IoU 0.985; the lowest, one object, 0.86). That is nearly the reference's result,
  in about half the time the old 16×16 default took.
- **The reference itself now takes 1.85 s,** against 2.08 s before. The ported stages give
  identical results, so they are on in every setting.
- **SAM's proposals are still most of the time:** 192 of the default's 325 ms when the stages
  run one after another. Overlapping SAM with the depth branch then saves 28 ms (36 ms with
  `--sam sam2`).
- **Startup:** 9 s to load the models, then 15 s for the first frame, which compiles SAM (42 s the
  first time on a machine, before PyTorch's compile cache is filled). With `--sam sam2`: 4 s, then
  4 s (12 s the first time). With `--sam fastsam`: 3 s, then 3 s (FastSAM is not compiled).
- **GPU memory:** 4.6 GB allocated and 7.7 GB reserved at peak with the default.

## Setup

| | |
|---|---|
| GPU | NVIDIA RTX 4090, 24 GB, driver 535.309.01 |
| CPU | AMD Ryzen 7 5700X (8 cores, 16 threads) |
| Software | torch 2.6.0+cu124, ll4ma_perception with the speed-up changes, on top of commit `66e7518`; ultralytics 8.4.230 for [FastSAM](#fastsam) |
| Input | `tests/data/sample_bundle/00000/bundle`: a RealSense D405 capture, 640×480, of a cluttered desk |
| Depth | FFS `ffs_23-36-37` on the IR pair, registered to the colour camera (unless noted) |

**Method:**
- Each setting ran in its own process: loading, one first frame, 2 warm-up runs, then 10 timed
  runs on the same frame. The tables show the median.
- Each stage is timed with `torch.cuda.synchronize()` before and after it, so GPU work is counted
  in the stage that launched it.
- For per-stage times, the overlap was turned off (`overlap_depth: false`), so that each stage is
  timed on its own. Totals with the overlap are given separately.
- First frames on a new machine were measured with empty `TORCHINDUCTOR_CACHE_DIR` and
  `TRITON_CACHE_DIR` folders.
- **Agreement with the reference:** each setting's final objects were matched one-to-one to the
  reference's 29 objects, greedily by mask IoU, a match at IoU ≥ 0.5 (as in the
  [SAM model ablation](#sam-model-ablation)).
- Nothing else was using the GPU.

## Startup

| Step | Default | `--sam sam2` | `--sam fastsam` | Reference |
|---|---|---|---|---|
| Load SAM, LMFFNet and QuBER (`PerceptionPipeline.from_config`) | 9.0 s | 4.0 s | 2.6 s | 10.1 s |
| First frame: loads FFS, compiles SAM | 14.6 s | 3.7 s | 3.3 s | 3.7 s |
| First frame, the first time on a machine (empty compile caches) | 41.7 s | 11.8 s | n/m | n/m |
| Every frame after that | 0.30 s | 0.16 s | 0.14 s | 1.85 s |

- **The first frame is slow because SAM is compiled on it.** PyTorch caches the compiled code on
  disk, so later processes compile faster. FFS was already compiled before the speed-ups.
- **The first frame of each kind is not overlapped.** That is the first stereo frame, the first
  RGB-D frame, and the first frame after a change of image size. While one thread compiles,
  compiled code in another thread fails, so these frames run their stages one after another.

## Where the time goes

Per stage, in ms, with the stages run one after another (`overlap_depth: false`):

| Stage | Default | `--sam sam2` | `--sam fastsam` | Before the speed-ups (default) |
|---|---:|---:|---:|---:|
| **SAM proposals** | **192** | **71** | **12** | **673** |
| QuBER refine | 50 | 43 | 52 | 83 |
| FFS stereo depth | 43 | 42 | 43 | 43 |
| Preprocess (resize, normalize, inpaint depth) | 15 | 15 | 15 | 30 |
| LMFFNet foreground | 8 | 7 | 7 | 18 |
| Point cloud | 6 | 5 | 7 | 6 |
| Combine masks | 5 | 5 | 7 | 45 |
| Foreground filter | 4 | 3 | 4 | 52 |
| Register depth to the colour camera | 2 | 2 | 2 | 26 |
| Other | 1 | 0 | 1 | 2 |
| **Total, one stage after another** | **325** | **192** | **150** | **977** |
| **Total, SAM overlapped with depth, preprocessing and LMFFNet (default)** | **297** | **156** | **141** | |

The `--sam fastsam` column was measured on 2026-12-08, in a run that measured the default at 322
and 300 ms and `--sam sam2` at 198 and 157 ms.

**What is left:**
- **SAM:** its image encoder and prompt decoder, now in fp16 and compiled, plus the small-region
  cleanup on the CPU (SAM ViT-H only).
- **QuBER:** its network takes about 16 ms. The rest is its post-processing: panoptic grouping and
  per-instance loops on the CPU ([speedups.md](speedups.md) item 18, not implemented).
- **FFS:** already compiled and in fp16. TensorRT might save up to about 30 ms (item 17).

## Settings compared

| Setting | Per frame, median (min–max) | Objects found | Match the reference's 29 (mean IoU) | Points in cloud |
|---|---|---:|---:|---:|
| **Default** | **0.30 s** (0.28–0.34) | 27 | 23 (0.87) | 132,208 |
| `--sam sam2` | 0.16 s (0.15–0.17) | 22 | 17 (0.89) | 88,030 |
| `--sam fastsam` (FastSAM-x, 640) | 0.14 s (0.14–0.15) | 30 | 20 (0.85) | 152,328 |
| Default with 32×32 points (`sam.points_per_side: 32`) | 0.53 s (0.52–0.55) | 29 | 29 (0.985) | 155,943 |
| Default, with D405 sensor depth instead of FFS | 0.27 s (0.26–0.28) | 26 | n/a | 184,898 |
| `--sam sam2`, with D405 sensor depth | 0.13 s (0.13–0.14) | 22 | n/a | 68,072 |
| Reference | 1.85 s (1.83–1.87) | 29 | 29 (1.00) | 156,203 |
| The old default without the speed-ups that change numbers (16×16, `sam.precision: fp32`, `sam.compile: false`, `sam.mask_generator: sam`, `allow_tf32: false`) | 0.81 s (0.81–0.83) | 27 | 23 (0.87) | 132,258 |

n/a: the sensor-depth rows segment a different depth image, so their objects are not comparable
with the reference's.

- **The speed-ups keep the default's objects.** Against the last row (the old default, computed
  as before): the same 27 objects, each at IoU ≥ 0.97. SAM's proposals themselves match at IoU
  ≥ 0.999; QuBER and the combine step pass small differences on.
- **32×32 points are now affordable.** They cost 0.23 s more per frame than the default and give
  the reference's objects. Consider making them the default (see [speedups.md](speedups.md#implemented)).
- How to select each setting: `sam.points_per_side: 32`; sensor depth: pass an `RGBDFrame`, or use
  `realsense-demo --depth-source sensor`; the reference: the config in the
  [README](../README.md#configuration).

## Before the speed-ups

Measured earlier on 2026-12-07, at commit `b6fa265`, before any speed-up was implemented. Here
"Default" means SAM ViT-H at 16×16 as shipped then (fp32, SAM's own mask generator), and
"Reference" the same at 32×32. Each setting got 2 warm-up runs and 10 timed runs; individual runs
were within about 2% of the median.

### Startup

| Step | Default (16×16) | Reference (32×32) |
|---|---|---|
| Load SAM, LMFFNet and QuBER (`PerceptionPipeline.from_config`) | 8.1 s | 8.0 s |
| Load Fast-FoundationStereo (on the first stereo frame) | 1.3 s | 1.3 s |
| First frame (GPU warm-up and `torch.compile` for FFS) | 2.8 s | 3.8 s |
| Every frame after that | 1.0 s | 2.1 s |

The first result arrives about 12 s after the program starts (13 s with the reference settings).

### Where the time went

| Stage | Default (ms) | Share | Reference (ms) | Share |
|---|---:|---:|---:|---:|
| **SAM proposals** | **673** | **68.9%** | **1691** | **81.3%** |
| &nbsp;&nbsp;of which: prompt decoding and mask filtering | 310 | 31.7% | 1227 | 59.0% |
| &nbsp;&nbsp;of which: image encoder | 226 | 23.2% | 229 | 11.0% |
| &nbsp;&nbsp;of which: small-region cleanup (CPU) | 137 | 14.0% | 235 | 11.3% |
| QuBER refine | 83 | 8.5% | 106 | 5.1% |
| Foreground filter (CPU) | 52 | 5.3% | 90 | 4.3% |
| Combine masks (CPU) | 45 | 4.6% | 60 | 2.9% |
| FFS stereo depth | 43 | 4.4% | 43 | 2.1% |
| Preprocess (resize, normalize, inpaint depth) | 30 | 3.0% | 29 | 1.4% |
| Register depth to the colour camera | 26 | 2.6% | 26 | 1.2% |
| LMFFNet foreground | 18 | 1.9% | 18 | 0.9% |
| Point cloud | 6 | 0.6% | 7 | 0.3% |
| Other (resizing masks back, bookkeeping) | 2 | 0.2% | 9 | 0.4% |
| **Total** | **977** | | **2079** | |

**Why 16×16 is faster:**
- SAM's automatic mask generator checks a grid of prompt points: 256 with the default, 1,024 with
  the reference. It then filters, de-duplicates and cleans up the masks they produce.
- The image encoder costs the same either way (about 230 ms). Decoding and filtering the prompts
  shrinks from 1,227 ms to 310 ms.
- The default also gives fewer proposals: 77 instead of 127. That speeds up the foreground filter,
  QuBER and the combine step, which handle every proposal.

### Settings compared

| Setting | Per frame, median (min–max) | Speed-up over reference | Objects found | Points in cloud |
|---|---|---:|---:|---:|
| **Default**: SAM ViT-H 16×16 | **0.98 s** (0.97–1.00) | 2.13× | 27 | 132,258 |
| Reference: SAM ViT-H 32×32 | 2.08 s (2.06–2.10) | 1.00× | 29 | 156,203 |
| Reference, with D405 sensor depth instead of FFS | 2.01 s (1.99–2.03) | 1.03× | 28 | 189,599 |
| Reference, with the fastest FFS model (`ffs_20-30-48`) | 2.06 s (2.05–2.08) | 1.01× | 28 | 156,049 |
| SAM 2.1 large (32×32) instead of SAM ViT-H | 1.20 s (1.19–1.21) | 1.74× | 26 | 129,169 |

The depth-source and FFS-model rows were measured with the reference SAM setting. Those stages do
not depend on SAM, so the savings are the same with the default: about 70 ms for sensor depth
(no FFS and no registration), and about 2 ms for the fastest FFS model.

How to select each setting in `PipelineConfig` or the YAML config:
- Reference: `sam.points_per_side: 32`.
- Sensor depth: pass an `RGBDFrame`, or use `realsense-demo --depth-source sensor`.
- Fastest FFS model: `stereo.weights: ffs_20-30-48`.
- SAM 2.1: `sam.backend: sam2`. The [SAM model ablation](#sam-model-ablation) shows how to pick a
  model size.

#### Per-stage times for each setting (ms)

| Stage | Default | Reference | Reference + sensor depth | Reference + FFS 20-30-48 | SAM 2.1 large |
|---|---:|---:|---:|---:|---:|
| FFS stereo depth | 43 | 43 | – | 41 | 43 |
| Register depth to colour | 26 | 26 | – | 25 | 25 |
| Preprocess | 30 | 29 | 31 | 30 | 30 |
| SAM proposals | 673 | 1691 | 1685 | 1683 | 957 |
| &nbsp;&nbsp;SAM image encoder | 226 | 229 | 227 | 226 | n/m |
| &nbsp;&nbsp;SAM small-region cleanup (CPU) | 137 | 235 | 236 | 235 | n/m |
| LMFFNet foreground | 18 | 18 | 18 | 18 | 18 |
| Foreground filter | 52 | 90 | 88 | 91 | 22 |
| QuBER refine | 83 | 106 | 111 | 103 | 64 |
| Combine masks | 45 | 60 | 65 | 60 | 30 |
| Point cloud | 6 | 7 | 8 | 7 | 6 |
| **Total** | **977** | **2079** | **2009** | **2060** | **1198** |

n/m: not measured separately for SAM 2.1.

#### SAM batch size (no effect)

SAM's automatic mask generator checks its prompt points in batches of `points_per_batch` (64 by
default). Larger batches did not help. This was measured on SAM alone, with the reference 32×32
grid, in a separate run:

| `points_per_batch` | SAM proposals | Masks |
|---:|---:|---|
| 64 (default) | 1794 ms | 127 |
| 128 | 1784 ms | 127, identical |
| 256 | 1785 ms | 127, identical |
| 512 | 1721 ms | 127, differing in 0.00004% of pixels |

## SAM model ablation

Which mask proposer to use, judged on speed and on how closely its objects match the reference's.
This was a separate run on the same frame, with the same method, **before the speed-ups**: the
times are from then. With the speed-ups, see [Settings compared](#settings-compared) and
[speedups.md](speedups.md#sam-21). FFS `23-36-37` depth and the rest of the pipeline were
unchanged.

**Agreement with the reference:** each setting's final objects were matched one-to-one to the
reference's 29 objects, with greedy matching by mask IoU. A pair counts as a match at IoU ≥ 0.5.
"Extra" objects are ones the setting found that match nothing in the reference. The reference is
not ground truth, so this measures agreement with the `quber_plus_sam` method, not accuracy.

| Proposer | Parameters | Per frame, median (min–max) | SAM step | SAM proposals | Objects found | Match the reference | Mean IoU of matches | Extra objects |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| SAM ViT-H, 32×32 (reference) | 641 M | 2.06 s (2.05–2.09) | 1684 ms | 127 | 29 | 29 / 29 | 1.00 | 0 |
| **SAM ViT-H, 16×16 (default)** | 641 M | **0.98 s** (0.96–0.99) | 676 ms | 77 | 27 | 23 / 29 | 0.87 | 4 |
| SAM 2.1 tiny | 39 M | 1.06 s (1.05–1.08) | 839 ms | 29 | 19 | 15 / 29 | 0.89 | 4 |
| SAM 2.1 small | 46 M | 1.06 s (1.06–1.06) | 835 ms | 27 | 25 | 16 / 29 | 0.88 | 9 |
| SAM 2.1 base-plus | 81 M | 1.14 s (1.14–1.15) | 900 ms | 43 | 22 | 15 / 29 | 0.88 | 7 |
| SAM 2.1 large | 224 M | 1.22 s (1.18–1.34) | 977 ms | 35 | 26 | 17 / 29 | 0.90 | 9 |

![Final objects from each SAM setting on the sample frame](images/sam_ablation.jpg)

**Findings:**
- **SAM ViT-H at 16×16, now the default, is the fastest setting here and the closest to the
  reference.** It takes 0.98 s and matches 23 of 29 objects; every SAM 2.1 size matches only 15–17.
  SAM 2.1 at 16×16, measured later, is about twice as fast as the default but matches only 12–17
  ([speedups.md](speedups.md#sam-21)).
- **A smaller SAM 2.1 model barely helps.** Tiny is nearly 6× smaller than large but only 14% faster
  (1.06 s vs 1.22 s). With 32×32 prompt points, most of SAM 2.1's time goes on decoding and
  filtering the 1,024 prompts, not on the image encoder.
- **What SAM 2.1 gets wrong here, in every size, is large objects.** The monitor is missing, or
  broken into fragments (large). Tiny, small and base-plus also miss the sleeve, and small and large
  leave speckled fragments along the monitor edge. Small objects (pens, bottles, cups) come out in
  every setting.

**Caveats for SAM 2.1:**
- It ran with the pipeline's settings at the time: 32×32 points, the SAM 1 thresholds
  (`pred_iou_thresh` 0.88, `stability_score_thresh` 0.95) and BGR input. With the new default,
  `sam.backend: sam2` would use 16×16 points. That was measured later, for segmentation time and
  agreement only: see [speedups.md](speedups.md#sam-21).
- SAM 2's own automatic-mode settings, and its hole and speck cleanup, were tested later: see
  [SAM 2.1 with SAM 2's own settings](#sam-21-with-sam-2s-own-settings).

### SAM 2.1 with SAM 2's own settings

Whether SAM 2.1 catches up when configured the way its authors run automatic mode. Same frame,
same agreement measure.

- **Speed-ups:** every run used the speed-ups from [speedups.md](speedups.md): TF32, fp16, a
  compiled decoder and masks kept on the GPU.
  - They do not change which objects are found. Checked on tiny with the tuned setting: 30/30
    objects against plain fp32, mean IoU 0.971.
  - Times are for segmentation only (`segment()`); depth adds about 70 ms per frame.
- **Comparison, with the same speed-ups:**
  - SAM ViT-H at 16×16 (the default) takes 386 ms and matches 23 of the reference's 29 objects.
  - SAM ViT-H at 32×32 takes 695 ms and matches all 29.

The settings compared:

| Setting | What it is |
|---|---|
| **Ours** | What `sam.backend: sam2` runs: 16×16 points, `pred_iou_thresh` 0.88, `stability_score_thresh` 0.95, BGR input, no hole and speck cleanup |
| **+ cleanup** | Ours, with SAM 2's hole and speck cleanup (300 px), using its CUDA kernel compiled separately for this test |
| **+ cleanup, RGB** | The same, with RGB input, which is what SAM 2 was trained on |
| **SAM 2 defaults** | `SAM2AutomaticMaskGenerator(model)`: 32×32 points, `pred_iou_thresh` 0.8, RGB, no cleanup |
| **SAM 2 defaults at 16×16** | The same with 16×16 points |
| **Notebook tuned** | The second setting in SAM 2's automatic mask generator notebook: 64×64 points plus a second pass over 4 crops, `pred_iou_thresh` 0.7, `stability_score_thresh` 0.92, `use_m2m=True`, 25 px cleanup, RGB |

**Segmentation time** (ms):

| Setting | tiny | small | base-plus | large |
|---|---:|---:|---:|---:|
| Ours (as shipped) | 183 | 193 | 207 | 217 |
| + cleanup | 243 | 246 | 261 | 283 |
| + cleanup, RGB | 227 | 240 | 254 | 283 |
| SAM 2 defaults at 16×16 | 175 | 191 | 200 | 220 |
| SAM 2 defaults (32×32) | 361 | 356 | 383 | 401 |
| Notebook tuned | 11,647 | 10,961 | 11,667 | 11,729 |

**Objects.** Each cell gives the objects found, then how many of the reference's 29 they match,
then how many of the default's 27.

| Setting | tiny | small | base-plus | large |
|---|---|---|---|---|
| Ours (as shipped) | 18 · 12 · 13 | 23 · 14 · 15 | 22 · 17 · 19 | 24 · 16 · 16 |
| + cleanup | 16 · 8 · 9 | 21 · 12 · 12 | 18 · 13 · 14 | 21 · 13 · 13 |
| + cleanup, RGB | 8 · 6 · 7 | 15 · 10 · 11 | 16 · 12 · 13 | 21 · 15 · 14 |
| SAM 2 defaults at 16×16 | 15 · 10 · 11 | 21 · 12 · 12 | 19 · 15 · 17 | 23 · 17 · 16 |
| SAM 2 defaults (32×32) | 23 · 12 · 14 | 22 · 17 · 16 | 23 · 15 · 18 | 24 · 18 · 20 |
| Notebook tuned | 30 · 20 · 20 | 30 · 19 · 20 | 29 · 19 · 17 | 32 · 18 · 19 |

![SAM 2.1 large with each setting, next to the reference and the default](images/sam2_settings.jpg)

**Findings:**
- **No SAM 2 setting catches up with SAM ViT-H on agreement.** The best is 20 of the reference's
  29 objects (notebook tuned), against 23 for the default.
- **The notebook's tuned setting is too slow to use.**
  - It takes 11–12 s per frame even with the speed-ups, and 32 s for tiny without them. That is
    about 30 times the default with the same speed-ups.
  - It finds 29–32 objects, 10–14 of which match nothing in the reference. It splits surfaces
    such as the box at the bottom right into several pieces.
- **SAM 2's defaults at 32×32 fix the large-object problem.**
  - For large, the monitor and the arm come out whole (see the image). Our thresholds, in
    particular `pred_iou_thresh` 0.88, are what break the monitor into fragments.
  - They take 356–401 ms, about the same as the default with the same speed-ups (386 ms). They
    match only 12–18 of the reference's objects.
- **Don't build SAM 2's CUDA extension for this pipeline.** Its hole and speck cleanup costs
  53–66 ms per frame and lowers agreement for every size (base-plus: 17 → 13 of the reference).
  It also breaks the pens into pieces.
- **RGB or BGR input makes no consistent difference.**
- **Agreement favours SAM ViT-H.** The reference is itself SAM ViT-H output, so another SAM ViT-H
  setting is bound to agree with it more. By eye, SAM 2's defaults at 32×32 look about as good as
  the default. To choose between the models on accuracy, compare them on a labelled dataset such
  as OSD.

`--sam sam2` uses base-plus, the size that matched the most of the default's objects. To pick
another size, set `sam.sam2_weights: sam2.1_hiera_<size>` (`tiny`, `small`, `base_plus`,
`large`); `sam.sam2_config` follows it.

## FastSAM

FastSAM (`--sam fastsam`) instead of SAM, measured on 2026-12-08. FastSAM is a YOLOv8 instance
segmentation network trained on SAM's SA-1B masks. It proposes every object in one pass, with no
prompt grid. It runs through `ultralytics` 8.4.230 (the `fastsam` extra, AGPL-3.0).

**Method:** the same frame and [method](#setup) as above: one process per setting, 2 warm-up runs,
then 10 timed runs, median. The reference, the default and `--sam sam2` were measured again in the
same session, and agreed with the tables above: 1.85 s, 0.30 s and 0.16 s. The rest of the
pipeline is unchanged: LMFFNet, QuBER, the combine step and FFS depth.

**Summary:**
- **FastSAM's proposals take 12 ms,** against 189 ms for SAM ViT-H and 72 ms for SAM 2.1.
- **A frame takes 0.14 s,** against 0.30 s for the default and 0.16 s for `--sam sam2`. That is
  less of a saving than the proposals suggest:
  - Without SAM, the other stages take about 130 ms: QuBER 52 ms, FFS 43 ms, preprocessing 15 ms.
  - SAM 2.1's proposals were already mostly hidden behind the depth branch by the overlap.
- **Startup is much shorter:** 2.6 s to load the models and 3.3 s for the first frame, because
  nothing is compiled. The default takes 9 s and then 15 s.
- **GPU memory:** at peak, 1.2 GB allocated and 1.6 GB reserved. The default took 4.3 GB and
  7.2 GB in the same run.
- **Agreement with the reference is between SAM 2.1's and the default's.**
  - It finds 30 objects, and 20 of them match the reference's 29. SAM 2.1 matches 17, and the
    default 23.
  - It finds 10 objects the reference doesn't, against 4 for the default.
  - In the image below, the monitor, keyboard, bottle, mouse pad and pens come out whole. The hand
    on the mouse is split into pieces, and there are specks in the bottom-left corner.

| Setting | Per frame, median (min–max) | Proposals step | Proposals (after foreground filter) | Objects found | Match the reference's 29 (mean IoU) | Match the default's 27 | Extra objects |
|---|---|---:|---:|---:|---:|---:|---:|
| SAM ViT-H 16×16 (default) | 0.30 s (0.29–0.31) | 189 ms | 77 (56) | 27 | 23 (0.87) | 27 | 4 |
| SAM 2.1 base-plus (`--sam sam2`) | 0.16 s (0.16–0.17) | 72 ms | 31 (26) | 22 | 17 (0.89) | 19 | 5 |
| **FastSAM-x, 640 (`--sam fastsam`)** | **0.14 s** (0.14–0.15) | **12 ms** | 74 (51) | 30 | 20 (0.85) | 20 | 10 |
| FastSAM-x, 1024 | 0.14 s (0.14–0.15) | 15 ms | 75 (54) | 31 | 19 (0.85) | 19 | 12 |
| FastSAM-s, 640 | 0.14 s (0.14–0.16) | 10 ms | 77 (52) | 29 | 20 (0.79) | 23 | 9 |
| FastSAM-s, 1024 | 0.13 s (0.13–0.15) | 10 ms | 74 (54) | 22 | 17 (0.81) | 18 | 5 |
| FastSAM-x, 640, fp32 | 0.14 s (0.14–0.16) | 13 ms | 74 (51) | 30 | 20 (0.85) | 20 | 10 |
| FastSAM-x, 1024, fp32 | 0.15 s (0.15–0.17) | 27 ms | 75 (54) | 31 | 21 (0.86) | 20 | 10 |
| FastSAM-x, 640, `fastsam_conf: 0.25` | 0.15 s (0.14–0.17) | 13 ms | 95 (65) | 31 | 19 (0.86) | 19 | 12 |
| FastSAM-x, 640, `fastsam_iou: 0.7` | 0.14 s (0.14–0.16) | 12 ms | 69 (47) | 31 | 22 (0.84) | 22 | 9 |
| FastSAM-x, 1024, `fastsam_conf: 0.25` | 0.15 s (0.15–0.18) | 15 ms | 103 (74) | 30 | 20 (0.82) | 20 | 10 |
| FastSAM-x, 1024, `fastsam_iou: 0.7` | 0.14 s (0.14–0.16) | 14 ms | 72 (51) | 30 | 20 (0.83) | 18 | 10 |

Unless noted, FastSAM runs in fp16 with `fastsam_conf: 0.4` and `fastsam_iou: 0.9`, the FastSAM
authors' settings. 640 and 1024 are the network's input size (`fastsam_imgsz`). "Extra objects"
match nothing in the reference.

![Final objects with FastSAM, next to the reference, the default and SAM 2.1](images/fastsam_ablation.jpg)

**Findings:**
- **640 pixels is the default size.**
  - It matches the working image's width, so nothing is upscaled.
  - It gives the same frame time and agreement as FastSAM's usual 1024, and its proposals are 3 ms
    faster.
- **FastSAM-s is no faster per frame and splits objects.**
  - Its proposals save 2 ms over FastSAM-x, and the overlap hides most of that.
  - It breaks the bottle into pieces and misses the mouse pad (see the image).
  - At 1024 it finds only 22 objects.
- **fp16 makes no difference at 640.** At 1024 it halves the proposal time (27 ms to 15 ms) and
  changes two matches.
- **The thresholds barely matter on this frame.**
  - `fastsam_conf: 0.25` adds 20–30 proposals and 6–7 ms, with no more matches.
  - `fastsam_iou: 0.7` (ultralytics' own default for FastSAM) matched 22 instead of 20 at 640,
    but 20 instead of 19 at 1024. One frame is not enough to change the default; compare on more
    scenes.
- **`torch.compile` does not work.** With ultralytics' `compile=True`, FastSAM returned no masks,
  in fp16 and in fp32, so `sam.compile` does not apply to it.
- **To speed the pipeline up further with FastSAM, look at the other stages.** QuBER's
  post-processing ([speedups.md](speedups.md) item 18) and FFS through TensorRT (item 17) are the
  largest.

**Caveats:**
- This is one frame, and agreement is not accuracy. The reference is SAM ViT-H output, so the SAM
  ViT-H default is bound to agree with it more. To choose between the proposers on accuracy,
  compare them on a labelled dataset such as OSD.
- ultralytics is AGPL-3.0. The `fastsam` extra is optional, and nothing else imports it.
- ultralytics sends usage analytics and installs missing packages unless it is offline. The
  backend sets `YOLO_OFFLINE=1` before loading it, unless that variable is already set.

## Other measurements

These are spot checks from the same day, not the timed benchmark above, all with the old
reference settings (before the 16×16 default and before the speed-ups).

| Run | First frame | Later frames | Objects |
|---|---|---|---|
| Live `realsense-demo` on the D405 (640×480), a person in view | 5.2 s (includes loading FFS) | 2.2 s | 9–13 |
| Fast-FoundationStereo demo pair (960×540, a cluttered desk; no separate colour camera) | 5.5 s | 2.3 s | 15 |

- On the 960×540 demo pair, FFS alone took about 60 ms. Segmentation runs at 640×480 whatever
  the input size, so per-frame time stays close to that of a 640×480 frame.
- `realsense-demo` opens the camera before loading the models. The segmentation models take about
  8 s to load, and FFS loads during the first frame.

## Caveats

- **Only the reference settings reproduce `quber_plus_sam` exactly** (the config is in the
  [README](../README.md#configuration)). The default finds fewer objects (27 vs 29 here) and
  matches 23 of the reference's 29. With `sam.points_per_side: 32` and the speed-ups, the reference's
  29 objects all come out, at mean IoU 0.985 (the lowest, one object, 0.86). Check on your own
  scenes.
- **The compiled SAM ViT-H is not bit-for-bit repeatable between processes.** Two runs of the
  default once differed in 25 pixels over the 27 objects (lowest IoU 0.997). Repeated frames in
  one process were identical, and so were runs without `sam.compile`.
- **With `sam.mask_generator: sam`, SAM 2.1 prints a warning on every frame.** We install it
  without its optional CUDA extension (`SAM2_BUILD_CUDA=0` in `pyproject.toml`), so SAM 2's own
  generator skips a hole-filling step. Our generator never runs that step, so it does not warn.
- **This is one frame on one machine.** The time depends on how many masks SAM proposes: busier
  scenes produce more of them. On a smaller GPU, the SAM image encoder and FFS will take longer.
- **GPU memory is PyTorch's figure:** at peak, 4.6 GB allocated and 7.7 GB reserved with the
  default (5.6 GB reserved without the overlap), 2.3 and 4.4 GB with `--sam sam2`, 1.2 and 1.6 GB
  with `--sam fastsam`, and 6.4 and 7.3 GB with the reference. `nvidia-smi` will show somewhat more, for the CUDA context.
