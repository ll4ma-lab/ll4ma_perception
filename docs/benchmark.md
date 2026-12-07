# Speed benchmark

How fast the pipeline runs, and which settings change that. Measured on 2026-12-07.

Two settings appear throughout this page:

- **Default:** `PipelineConfig()`. SAM ViT-H with **16×16** prompt points
  (`sam.points_per_side: 16`).
- **Reference:** the same with `sam.points_per_side: 32`. This reproduces the lab's
  `quber_plus_sam` service exactly, and was the default until these results showed 16×16 is about
  twice as fast.

## Summary

- **About 1.0 s per frame with the default settings.** The reference settings take 2.1 s.
- **SAM's mask proposals are most of the time:** 69% with the default, 81% with the reference.
  Depth is cheap: FFS takes 43 ms, and registering its depth to the colour image another 26 ms.
- **The default finds slightly fewer objects:** 27 on the sample frame, against 29 for the
  reference. 23 of them match the reference's objects (see the
  [SAM model ablation](#sam-model-ablation)).
- Using the camera's own depth or the fastest FFS model saves at most 70 ms.
- SAM 2.1 with 32×32 prompt points is slower than the default at every model size (1.06–1.22 s).
  It matches only 15–17 of the reference's objects and misses large objects such as the monitor.
  With 16×16 points it is about twice as fast as the default, but matches only 12–17 (see
  [speedups.md](speedups.md#sam-21)). SAM 2's own settings keep the monitor whole but match at
  most 20 (see [below](#sam-21-with-sam-2s-own-settings)).
- Startup: about 9.4 s to load the models, then 2.8 s for the first frame.
- GPU memory: about 7.3 GB at peak, the same for both settings.
- What could make it faster, measured but not yet implemented: [speedups.md](speedups.md).

## Setup

| | |
|---|---|
| GPU | NVIDIA RTX 4090, 24 GB, driver 535.309.01 |
| CPU | AMD Ryzen 7 5700X (8 cores, 16 threads) |
| Software | torch 2.6.0+cu124, ll4ma_perception commit `b6fa265` |
| Input | `tests/data/sample_bundle/00000/bundle`: a RealSense D405 capture, 640×480, of a cluttered desk |
| Depth | FFS `ffs_23-36-37` on the IR pair, registered to the colour camera (unless noted) |

**Method:**
- Each stage is timed with `torch.cuda.synchronize()` before and after it, so GPU work is counted
  in the stage that launched it.
- Each setting got 2 warm-up runs and 10 timed runs on the same frame. The tables show the median.
  Individual runs were within about 2% of the median.
- Nothing else was using the GPU.
- The default's startup numbers come from a separate run of `PerceptionPipeline.from_config()` with
  no overrides. Its per-frame median there was 1.03 s (1.01–1.07 s), against 0.98 s in the main
  benchmark: normal variation between runs.

## Startup

| Step | Default (16×16) | Reference (32×32) |
|---|---|---|
| Load SAM, LMFFNet and QuBER (`PerceptionPipeline.from_config`) | 8.1 s | 8.0 s |
| Load Fast-FoundationStereo (on the first stereo frame) | 1.3 s | 1.3 s |
| First frame (GPU warm-up and `torch.compile` for FFS) | 2.8 s | 3.8 s |
| Every frame after that | 1.0 s | 2.1 s |

The first result arrives about 12 s after the program starts (13 s with the reference settings).

## Where the time goes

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

## Settings compared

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

### Per-stage times for each setting (ms)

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

### SAM batch size (no effect)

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
This was a separate run on the same frame, with the same method. FFS `23-36-37` depth and the rest
of the pipeline were unchanged.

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
| **Ours** | What `sam.backend: sam2` runs today: 16×16 points, `pred_iou_thresh` 0.88, `stability_score_thresh` 0.95, BGR input. The cleanup is skipped because the CUDA extension is not built |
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

To pick a SAM 2.1 size, set `sam.backend: sam2`, `sam.sam2_weights: sam2.1_hiera_<size>` (`tiny`,
`small`, `base_plus`, `large`) and the matching `sam.sam2_config`
(`configs/sam2.1/sam2.1_hiera_<t|s|b+|l>.yaml`).

## Other measurements

These are spot checks from the same day, not the timed benchmark above, all with the reference
settings (before the default changed).

| Run | First frame | Later frames | Objects |
|---|---|---|---|
| Live `realsense-demo` on the D405 (640×480), a person in view | 5.2 s (includes loading FFS) | 2.2 s | 9–13 |
| Fast-FoundationStereo demo pair (960×540, a cluttered desk; no separate colour camera) | 5.5 s | 2.3 s | 15 |

- On the 960×540 demo pair, FFS alone took about 60 ms. Segmentation runs at 640×480 whatever
  the input size, so per-frame time stays close to that of a 640×480 frame.
- `realsense-demo` opens the camera before loading the models. The segmentation models take about
  8 s to load, and FFS loads during the first frame.

## Caveats

- **Only the reference setting (`sam.points_per_side: 32`) reproduces `quber_plus_sam` exactly.**
  The default finds fewer objects (27 vs 29 here) and matches 23 of the reference's 29. Check it on
  your own scenes; switch back if it misses objects you need.
- **SAM 2.1 prints a warning on every frame.** We install it without its optional CUDA extension
  (`SAM2_BUILD_CUDA=0` in `pyproject.toml`), so it skips a hole-filling step. SAM 2's documentation
  says this does not affect results in most cases.
- **This is one frame on one machine.** The time depends on how many masks SAM proposes: busier
  scenes produce more of them. On a smaller GPU, the SAM image encoder and FFS will take longer.
- **GPU memory is PyTorch's figure:** 6.4 GB allocated and 7.3 GB reserved at peak, with both the
  default and the reference settings. `nvidia-smi` will show somewhat more, for the CUDA context.
