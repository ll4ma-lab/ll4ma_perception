# Speed-up audit

What could make the pipeline faster, with each idea measured on the real models. Measured on
2026-12-07. **Group A (items 1–13) is now implemented and on by default; group B is not.** See
[Implemented](#implemented) for what shipped and the measured result. The rest of the page is the
audit as it was done, before implementation.

## Summary

- **The default pipeline takes about 1.0 s per frame**: about 0.93 s of segmentation, plus about 70 ms
  for depth (Fast-FoundationStereo and registration).
- **The SAM speed-ups (items 1–6) were measured together: segmentation went from 933 ms to 386 ms,
  with the same 27 objects** (IoU 0.999). With depth, that is about 0.46 s per frame.
- **Doing all of [group A](#a-big-savings-output-unchanged) should bring a frame to roughly
  0.30–0.35 s** (see [Projection](#projection)).
- **With the same speed-ups, the reference's 32×32 prompt grid takes 695 ms** and finds the
  reference's 29 objects. That is faster than today's 16×16 default (933 ms), so once the speed-ups
  are in, 32×32 could be the default again.
- **[SAM 2.1](#sam-21) at 16×16 is about twice as fast as SAM ViT-H**, with or without the
  speed-ups: 181–213 ms with them. But it matches only 13–19 of the default's 27 objects.
- **Most of SAM's time** goes to its image encoder and prompt decoder (fixed by fp16 and
  `torch.compile`), to mask format conversions, and to CPU work done one mask at a time.
- **`torch.compile` helps a lot, the decoder especially; CUDA graphs barely help** (see
  [why](#why-cuda-graphs-dont-help-much)).

## Implemented

Group A, items 1–13, implemented on 2026-12-07 and on by default. Measured on the same frame with
the [benchmark](benchmark.md) method:

| Per frame (stereo, FFS depth) | Before | After |
|---|---:|---:|
| SAM ViT-H, 16×16 (the default, `--sam sam1`) | 0.98 s | **0.30 s** |
| SAM 2.1 base-plus, 16×16 (`--sam sam2`) | ~0.5 s | **0.16 s** |
| SAM ViT-H, 32×32 (the reference's grid) | 2.08 s | 0.53 s |

| # | Where | Turned off by | Output |
|---|---|---|---|
| 1 | `segmentation/torch_speedups.py`, set in `PerceptionPipeline.from_config` | `allow_tf32: false` | same objects |
| 2, 3 | `segmentation/torch_speedups.py`, applied in `sam1.py` and `sam2.py` (SAM 2.1: decoder compiled, encoder not) | `sam.precision: fp32`, `sam.compile: false` | proposals at IoU ≥ 0.999 |
| 4 | `structures/masks.py`: `InstanceMasks` stores C-contiguous masks | always on | identical |
| 5, 6 | `segmentation/sam_generator.py` (`GpuMaskGenerator`), `sam_predictors.py`, `sam_cleanup.py` | `sam.mask_generator: sam` | identical to SAM's own generator, for SAM 1 and SAM 2.1 |
| 7 | `segmentation/fg_filter.py` | always on | identical |
| 8 | `segmentation/combine.py`: the painting loop became a per-pixel "smallest mask wins" | always on | identical |
| 9 | `segmentation/quber_inputs.py` (`QuberInputBuilder`); the QuBER fork is unchanged | always on | identical to QuBER's `predict` |
| 10 | `segmentation/background.py`, `pipeline.py` | `overlap_depth: false` | identical |
| 11 | `depth/registration.py` | always on | identical |
| 12 | `preprocessing/depth.py` | always on | identical |
| 13 | `segmentation/lmffnet.py` (`lmffnet_input_tensor`) | always on | identical |

"Identical" is checked by tests, on the CPU and on CUDA: against the code each item replaced
(kept in `tests/reference_impls.py`), against QuBER's `predict`, or against SAM's generators
(`tests/integration/test_sam_paths.py` with the real models).

**What changed from the audit's prototypes:**
- **Items 9, 11 and 13 are now exact.** The prototypes differed slightly; two things fixed that:
  - On CUDA, PyTorch divides by a Python number by multiplying with its reciprocal. For float32
    that differs from numpy's division for most values, so every division is now by a tensor.
  - Each stage now computes in the dtypes numpy used. Registration reproduces numpy's float32
    rigid transform (the BLAS fused multiply-adds) exactly.
- **Item 10 saves 28 ms** for SAM ViT-H and 36 ms for SAM 2.1 (24–35 ms on RGB-D frames), with
  identical masks. The first frame of each kind is not overlapped. That frame compiles the
  models, and while one thread compiles, compiled code in another thread fails: PyTorch's "FX
  tracing" flag is global.
- **Item 2, the compiled SAM ViT-H encoder, is not bit-for-bit repeatable between processes.**
  Two runs once differed in 25 pixels over 27 objects (lowest IoU 0.997). Repeated frames in one
  process are identical, and so are runs without `sam.compile`.
- **Startup:** the first frame compiles SAM: about 15 s for SAM ViT-H (42 s the first time on a
  machine), 4 s for SAM 2.1 (12 s).

**Next:**
- **Consider 32×32 as the default again.** With the speed-ups it takes 0.53 s per frame and gives
  the reference's 29 objects (mean IoU 0.985). The 16×16 default gives 23 of them.
- What is left is in [group B](#b-depends-on-the-scene-or-changes-the-output-slightly). QuBER's
  post-processing (#18, about 29 ms) and FFS through TensorRT (#17) are the largest.

## Setup and method

| | |
|---|---|
| GPU / CPU | NVIDIA RTX 4090 (24 GB, driver 535.309.01) / AMD Ryzen 7 5700X (8 cores, 16 threads) |
| Software | torch 2.6.0+cu124, ll4ma_perception at commit `b0b0768` (the 16×16 default) |
| Input | `tests/data/sample_bundle/00000/bundle` (RealSense D405, 640×480, cluttered desk) |
| Settings | the default `PipelineConfig()`: SAM ViT-H with 16×16 prompt points, FFS `ffs_23-36-37` |

- **How each idea was tested:** prototyped in a throwaway script, outside the package, against the
  real models on the sample frame.
  - The SAM steps (items 1–6, and the [SAM 2.1](#sam-21) runs) were applied one after another,
    each model in its own process, timing `InstanceSegmenter.segment` (segmentation without depth)
    after each step.
  - The other items were timed one step at a time.
- **Timing:** `torch.cuda.synchronize()` before and after each timed call. The median of 6–10 runs
  after 2–3 warm-up runs.
- **Output check:** for a whole-pipeline change, the final objects were matched one-to-one to the
  current default's 27 objects by mask IoU (greedy, a match at IoU ≥ 0.5). For a single-step change,
  the step's output was compared directly: identical arrays, or the largest difference.
- **Caveats:**
  - The baseline `segment()` time varied between 900 and 940 ms from one process to the next, so
    compare savings, not absolute numbers, across tables.
  - This is one frame. Repeat the output checks on more scenes before changing a default.
- The prototype scripts are not in the repo. Each row below says what was changed.

## Where the time goes now

Inside each stage, with the default settings. The median of 8 runs of `InstanceSegmenter.segment`,
which excludes depth; the depth numbers come from [benchmark.md](benchmark.md).

| Stage | Part | ms |
|---|---|---:|
| **SAM proposals** | **total** | **689** |
| | image encoder (ViT-H, fp32) | 229 |
| | prompt decoder, 256 points × 3 masks, in 4 batches (`predict_torch`) | 188 |
| | small-region cleanup: per-mask OpenCV connected components, on the CPU | 136 |
| | converting masks to run-length encoding (RLE), a Python loop that waits on the GPU once per mask | 72 |
| | other filtering (stability score, boxes, NMS) | ~49 |
| | building the output: decoding the RLEs back to masks | ~15 |
| **QuBER refine** | **total** | **84** |
| | building its inputs (centre heatmap and offsets), a per-mask numpy loop | 35 |
| | backbone + head (the network itself) | 16 |
| | post-processing (panoptic grouping, copies to the CPU) | ~29 |
| | wrapper | ~4 |
| **Foreground filter** | numpy, over every proposal (34 ms of it is the masks' memory layout, #4) | 52 |
| **Combine masks** | numpy, plus Python loops (13 ms of it is the masks' memory layout, #4) | 45 |
| **Fast-FoundationStereo** | already compiled, fp16 | 43 |
| **Register depth** | numpy forward warp | 26 |
| **LMFFNet** | **total** | **19** |
| | building the input in float64 numpy | 11 |
| | network | 7 |
| **Preprocess** | Telea inpainting of the depth image | 16 |
| | normalisation | 2 |
| **Point cloud** | | 6 |

## A. Big savings, output unchanged

Each change was checked against the current default: 27/27 objects matched at IoU ≥ 0.999, or
identical step outputs. Items 1–6 apply to SAM 2.1 as well; see [SAM 2.1](#sam-21).

| # | Change | Before → after | Saves per frame | Output check | Effort | Where |
|---|---|---|---:|---|---|---|
| 1 | Turn on TF32 matrix maths (`torch.backends.cuda.matmul.allow_tf32 = True`) | segment 933 → 868 ms | ~65 ms | 27/27, IoU 0.999 | trivial | pipeline setup, as a config option |
| 2 | SAM image encoder under fp16 autocast, then `torch.compile` | encoder 229 → 77 ms | ~150 ms | 27/27, IoU 0.999 | small | `segmentation/sam1.py` |
| 3 | SAM prompt decoder under fp16 autocast, then `torch.compile`, with outputs cast back to fp32 | decoder 202 → 57 ms (fp16 alone: 130 ms) | ~145 ms | 27/27, IoU 0.999 | small | `segmentation/sam1.py` |
| 4 | Make SAM's masks C-contiguous (`np.ascontiguousarray`). SAM's RLE decoder returns transposed arrays and `np.stack` keeps that layout, which slows every later numpy step | foreground filter 50.7 → 16.8 ms, combine 44.6 → 31.3 ms | ~47 ms | identical | trivial (one line) | `masks_from_generator_output` in `segmentation/sam1.py` |
| 5 | Keep SAM's masks on the GPU as bool tensors, instead of the RLE encode/decode steps | RLE 77 → 0 ms, other conversions 73 → 25 ms | ~125 ms | identical by construction (RLE is lossless) | medium: our own version of SAM's `generate()`, around SAM's `_generate_masks` | `segmentation/` |
| 6 | SAM's small-region cleanup in 8 threads (OpenCV releases Python's lock while it runs) | 143 → 64 ms | ~80 ms | identical | small | the version from #5 |
| 7 | Foreground filter on the GPU (masks already there, from #5) | 50.1 → 1.3 ms (16.8 ms after #4) | ~15 ms after #4 | identical | small | `segmentation/fg_filter.py` |
| 8 | Combine masks on the GPU | 43.6 → 3.4 ms (31.3 ms after #4) | ~28 ms after #4 | identical | small | `segmentation/combine.py` |
| 9 | Build QuBER's inputs on the GPU, vectorised | 35.4 → 3.6 ms | ~32 ms | prototype: max difference 6e-8. As implemented: identical | small | QuBER fork `predictor.py`, or our `QuberRefiner` |
| 10 | Run the depth branch (FFS, registration, preprocess, LMFFNet) at the same time as SAM, using a thread and a CUDA stream | both branches 851 → 753 ms, measured before #1–6 | up to ~45 ms once SAM is mostly GPU work (not re-measured) | same work, reordered | medium | `pipeline.py` |
| 11 | Register depth on the GPU (`scatter_reduce` with `amin`) | 27.7 → 2.7 ms | ~25 ms | prototype: 0.004% of pixels differ by > 1 mm (float32 maths). As implemented: identical | small | `depth/registration.py` |
| 12 | Inpaint one depth channel and copy it, instead of three identical channels | 16.0 → 7.7 ms | ~8 ms | identical | trivial | `preprocessing/depth.py` |
| 13 | Build LMFFNet's input on the GPU | 11.1 → 0.2 ms | ~11 ms | prototype in float32: max difference 7e-7, and a few foreground pixels flipped. As implemented, in float64: identical | small | `segmentation/lmffnet.py` |

### Items 1–6 measured together

Each row adds one change to the row above. SAM ViT-H, 16×16 prompt points. Times are for
`segment()`, which excludes depth.

| Step | segment() (ms) | SAM part (ms) | Objects vs the default |
|---|---:|---:|---|
| As shipped (fp32) | 933 | 715 | 27/27 |
| + TF32 (#1) | 868 | 653 | 27/27, IoU 0.999 |
| + fp16 encoder and decoder (#2, #3) | 758 | 536 | 27/27, IoU 0.999 |
| + compiled encoder (#2) | 709 | 487 | 27/27, IoU 0.999 |
| + compiled decoder (#3) | 626 | 405 | 27/27, IoU 0.999 |
| + masks on the GPU, cleanup in threads (#5, #6; includes #4) | **386** | **209** | 27/27, IoU 0.999 |
| Same, with the reference's 32×32 prompt points | 695 | 477 | 29/29 of the reference, IoU 0.999 |

**Notes:**
- **Inside SAM after these steps** (ms, from a separate timed pass):
  - encoder 239 → 77
  - decoder, including upsampling the masks, 202 → 57
  - RLE 77 → 0
  - small-region cleanup 143 → 64
  - other filtering 73 → 25
- **The last step saves more than SAM's own time** (240 ms of `segment()`, against 195 ms of SAM).
  The other ~45 ms is #4: masks built from a GPU tensor are contiguous, so the foreground filter
  and combine steps run faster. It is not garbage collection, which takes 0.4 ms per frame.
- **fp16, not bf16:** bf16 was slower (785 ms instead of 758) and changed objects (26/27 at IoU
  0.951).
- **Compiling the encoder takes up to 30 s the first time.** PyTorch then caches it on disk, as it
  already does for FFS. Later processes took 2–11 s per compiled model.

### Projection

| Stage | Now (ms) | After group A (ms) | Items |
|---|---:|---:|---|
| SAM proposals | 689 | 209 (measured) | #1–#6 |
| QuBER | 84 | ~52 | #9 |
| Foreground filter + combine | 97 | ~5 | #4, #7, #8 |
| Preprocess + LMFFNet | 37 | ~18 | #12, #13 |
| Depth: FFS + registration | 69 | ~46, which can overlap with SAM | #10, #11 |
| Point cloud, other | 8 | 8 | |
| **Total** | **~1000** | **~300–345** | |

The low end assumes the depth branch fully overlaps SAM; the high end assumes no overlap.

## SAM 2.1

The same SAM steps, applied to each SAM 2.1 size (`sam.backend: sam2`), with the pipeline's SAM
settings: 16×16 prompt points, the same thresholds and BGR input. SAM ViT-H is repeated from above
for comparison.

**`segment()` time in ms.** Each row adds one change to the row above.

| Step | SAM ViT-H | 2.1 tiny | 2.1 small | 2.1 base-plus | 2.1 large |
|---|---:|---:|---:|---:|---:|
| Parameters | 641 M | 39 M | 46 M | 81 M | 224 M |
| As shipped (fp32) | 933 | 362 | 394 | 425 | 482 |
| + TF32 | 868 | 348 | 373 | 403 | 441 |
| + fp16 encoder and decoder | 758 | 291 | 315 | 342 | 354 |
| + compiled encoder | 709 | 302 | 314 | 338 | 349 |
| + compiled decoder | 626 | 212 | 224 | 247 | 262 |
| + masks on the GPU (for ViT-H, also cleanup in threads) | **386** | **181** | **191** | **200** | **213** |
| SAM's part of the last row | 209 | 69 | 71 | 75 | 87 |

**Inside SAM**, as shipped → with every step (ms, from a separate timed pass):

| Part | SAM ViT-H | 2.1 tiny | 2.1 small | 2.1 base-plus | 2.1 large |
|---|---|---|---|---|---|
| Image encoder | 239 → 77 | 20 → 11 | 25 → 13 | 40 → 17 | 88 → 28 |
| Prompt decoder, 256 prompts, including upsampling | 202 → 57 | 193 → 47 | 204 → 47 | 204 → 48 | 203 → 47 |
| Masks to RLE | 77 → 0 | 10 → 0 | 12 → 0 | 17 → 0 | 21 → 0 |
| Small-region cleanup | 143 → 64 | not run | not run | not run | not run |
| Other filtering and conversions | 73 → 25 | 16 → 11 | 17 → 12 | 21 → 13 | 24 → 12 |
| **Total** | **733 → 223** | **239 → 69** | **257 → 72** | **282 → 78** | **336 → 88** |

**Objects.** With fp16, the speed-ups do not change any model's objects (IoU ≥ 0.999 against its own
fp32 output), so these numbers hold with or without them.

| | SAM ViT-H | 2.1 tiny | 2.1 small | 2.1 base-plus | 2.1 large |
|---|---:|---:|---:|---:|---:|
| Objects found (16×16) | 27 | 18 | 23 | 22 | 24 |
| Match the default's 27 | 27 | 13 | 15 | 19 | 16 |
| Match the reference's 29 | 23 | 12 | 14 | 17 | 16 |
| At 32×32 with every step: `segment()` (ms) | 695 | 351 | 361 | 372 | 387 |
| At 32×32: match the reference's 29 | 29 | 15 | 16 | 15 | 17 |

**Findings:**
- **At 16×16, SAM 2.1 is already 1.9–2.6× faster than SAM ViT-H as shipped** (362–482 ms against
  933 ms). The earlier [SAM model ablation](benchmark.md#sam-model-ablation) ran SAM 2.1 at 32×32,
  where it was slower than the 16×16 default.
- **With every step, SAM 2.1 takes 181–213 ms**: about half of SAM ViT-H with the same steps
  (386 ms). With depth, that is about 0.26–0.29 s per frame; with the rest of group A, roughly
  0.2 s.
- **Once sped up, model size hardly matters.** The prompt decoder is the same size in every SAM 2.1
  model and takes most of the time. The Hiera image encoders take only 11–28 ms in fp16.
- **The best single step for SAM 2.1 is compiling the decoder** (−87 to −91 ms). Compiling the
  encoder saves at most 5 ms for SAM 2.1.
- **fp16, not bf16.** SAM 2 is usually run in bf16, but here bf16 was not meaningfully faster, and
  it changed the objects for tiny (15 instead of 18), small and large.
- **Keeping masks on the GPU saves 31–49 ms**, less than for ViT-H. SAM 2's `generate()` has no
  small-region cleanup to speed up (see below), and it produces fewer masks to convert.
- **Speed does not fix agreement.**
  - Every SAM 2.1 size matches only 13–19 of the default's 27 objects, and 12–17 of the
    reference's 29 at either grid density.
  - SAM 2.1 is the faster choice only if those missing objects are acceptable.
  - SAM 2's own settings do not close the gap either: see
    [SAM 2.1 with SAM 2's own settings](benchmark.md#sam-21-with-sam-2s-own-settings).
- **SAM 2.1 skips small-region cleanup, and that is fine.**
  - Its `generate()` does not call `postprocess_small_regions`. It relies instead on a CUDA
    extension inside the predictor to fill holes and remove specks.
  - We build SAM 2 without that extension (`SAM2_BUILD_CUDA=0`), so the step is skipped with a
    warning.
  - With the extension, the step costs 53–66 ms per frame and lowers agreement (see
    [benchmark.md](benchmark.md#sam-21-with-sam-2s-own-settings)).

## B. Depends on the scene, or changes the output slightly

| # | Change | Result | Effect on output |
|---|---|---|---|
| 14 | Prompt SAM only where LMFFNet sees foreground (dilated by 10 px). LMFFNet then runs before SAM's decoder | Measured before #1–6: 210 of 256 points used, segment 938 → 853 ms (−85 ms). Less once the decoder is compiled (not re-measured) | Identical to the default on this frame (27/27, IoU 1.000) |
| 14b | Same idea with a 32×32 grid: a middle ground between the default and the reference | Measured before #1–6: 864 of 1,024 points (dilated): 1.86 s; 671 points (not dilated): 1.52 s | Matches 28 and 27 of the reference's 29 objects (the default matches 23) |
| 15 | FFS with 4 refinement iterations instead of 8 (`stereo.valid_iters: 4`) | 44.7 → 37.9 ms (−7 ms) | Depth differs by 1.3 mm (median), 13 mm (95th percentile) |
| 16 | LMFFNet with CUDA graphs (`torch.compile(mode="reduce-overhead")`) | 5.8 → 1.8 ms (−4 ms) | A few foreground pixels differ |
| 17 | FFS through TensorRT (the FFS repo has export scripts) | Not measured; FFS takes 43 ms, so it saves at most ~30 ms | Small, expected |
| 18 | Faster QuBER post-processing (panoptic grouping and per-instance CPU loops, ~29 ms) | Not measured; perhaps −15 ms | Should be identical |

**Notes:**
- **#14** saves little here because LMFFNet labels most of this cluttered desk as foreground. On a
  sparse tabletop the saving grows with the share of background. It makes SAM's decoder wait for
  LMFFNet, which waits for depth. It still combines with #10 if only SAM's image encoder (which needs
  no prompts) runs alongside the depth branch.
- **#14b** matters less now: with #1–6, the full 32×32 grid takes 695 ms and matches all 29 of the
  reference's objects.

## Tested, not worth it

| Idea | Result |
|---|---|
| CUDA graphs for QuBER's backbone (`torch.compile(mode="reduce-overhead")`) | 86.0 → 85.0 ms, and the masks were not identical. The network is only 16 ms of QuBER's 84 ms; the rest is CPU work |
| `torch.backends.cudnn.benchmark = True` | No change (839 vs 831 ms with TF32) |
| Larger SAM point batches (`points_per_batch` 128–512) | No change, before or after #1–6 (386.3 vs 386.6 ms for ViT-H; within 5 ms for SAM 2.1); see also [benchmark.md](benchmark.md#sam-batch-size-no-effect) |
| Upsample only the SAM masks that pass the IoU filter | −13 ms. 555 of 768 masks pass anyway, and logits differ by up to 0.009, so the output is not exact |
| Sort-based registration on the CPU instead of `np.minimum.at` | Slower: 27.3 → 55.9 ms (use the GPU, #11) |
| bf16 instead of fp16 for SAM | No faster for any model. It changed objects for ViT-H (26/27 at IoU 0.951) and for three of the four SAM 2.1 sizes |
| Pausing Python's garbage collector (`gc.freeze()` after loading, or `gc.disable()`) | No change (931 vs 929 ms). It runs about once per frame and takes 0.4 ms |

### Why CUDA graphs don't help much

CUDA graphs remove the CPU cost of launching many small GPU operations. That only matters when a
model is made of many tiny kernels. Here that applies only to LMFFNet, which is 6 ms (#16).

- **SAM's encoder and decoder** are limited by moving data, not by launch overhead.
  - A profile of SAM 2.1's decoder (one 64-prompt batch in fp16) shows about three-quarters of its
    GPU time in element-wise kernels: additions, type conversions, GELU, layer norm.
  - These run over each prompt's own copy of the 64×64 image embedding, and over its masks
    upscaled to 256×256.
  - `torch.compile` fuses those operations into fewer kernels. That is why compiling the decoder
    saves 83–91 ms. fp16 halves the bytes moved.
- **QuBER, the foreground filter and the combine step** are limited by CPU work done one mask at a
  time. Moving it to the GPU or threads addresses that.
- **FFS** is already compiled and takes 43 ms.

## Suggested order

Steps 1–4 are done (see [Implemented](#implemented)); this is the order as planned.

1. **Small changes: #1, #2, #3, #4.**
   - Each is a few lines behind a config option, in `segmentation/sam1.py` and
     `segmentation/sam2.py`.
   - #1–3 were measured at 933 → 626 ms. #4 should take off another ~45 ms.
2. **Our own mask generator: #5, #6.**
   - It keeps masks on the GPU and runs the cleanup in threads: 626 → 386 ms, measured.
   - One version can serve both SAM backends, because SAM 2's generator has the same structure.
3. **The remaining GPU ports: #7, #8, #9, #11, #12, #13.** About −120 ms, to roughly 0.3 s per frame.
4. **Overlap: #10**, and possibly **#14**. Worth it for `realsense-demo` and other live use.
5. **Then reconsider the default.**
   - The reference's 32×32 grid (695 ms with #1–6) becomes cheaper than today's 16×16 default.
   - SAM 2.1 at 16×16 (about 0.2 s per frame) is the fastest option, if its lower agreement is
     acceptable.
6. **For every change:**
   - Keep the current behaviour available.
   - Add a test that runs the sample bundle and checks the objects still match the current
     default.
   - Re-run [benchmark.md](benchmark.md) afterwards.
