# Contributing

## Checking a change

```bash
uv run pytest                      # all unit tests (CPU, no weights, seconds)
uv run pytest tests/segmentation   # just the part you touched
uv run pytest -m gpu -s            # real models on real images (GPU + downloaded weights)
uv run ruff check . && uv run ruff format --check .
```

Every module in `src/ll4ma_perception/<pkg>/<module>.py` has its tests in
`tests/<pkg>/test_<module>.py`. If you change a class or method, run its test file; if you add
one, add tests next to the existing ones.

Some tests pin behaviour to the reference `quber_plus_sam` pipeline on purpose
(`test_combine.py` compares against a verbatim copy of its `combine_masks`; the preprocessing
tests compare against `quber.preprocess_utils`). If one of those fails, you changed results, not
just code; say so in your PR.

Other tests pin the speed-ups (docs/speedups.md) to the code they replaced:

- **Stages ported from numpy to torch** (foreground filter, combine, depth registration,
  inpainting, LMFFNet's input) are compared with their numpy versions, kept in
  `tests/reference_impls.py` or, for LMFFNet, as `build_lmffnet_input`. QuBER's inputs are
  compared with QuBER's own `predict`. The results must be identical, on the CPU and, with a GPU,
  on CUDA (the `device` fixture). Two rules keep torch code exact on CUDA: divide by a device
  tensor (`torch_utils.scalar`), never by a Python number, and compute in the dtype numpy would
  use (`torch_utils.NUMPY_SCALAR_DTYPE`).
- **Our SAM mask generator** is compared with SAM's own generators: with a fake predictor in
  `tests/segmentation/test_sam_generator.py`, and with the real models in
  `tests/integration/test_sam_paths.py` (identical in fp32; IoU ≥ 0.99 with the fp16 defaults).

## Conventions

- **Small files, one main class each.** Aim for files under ~200 lines.
- **Inject models.** Wrappers (`Sam1Proposer`, `LmffnetForeground`, `QuberRefiner`,
  `FoundationStereoEstimator`) take the underlying model in their constructor and build the real
  one in `from_config()` / `from_weights()`. Unit tests pass small fakes; only
  `tests/integration` loads real weights.
- **Interfaces in `base.py`** (`MaskProposer`, `ForegroundSegmenter`, `MaskRefiner`,
  `DepthEstimator`): a new backend implements one and is selected in the config.
- **No work at import time.** No global seeds, no prints, no model loading. Import torch,
  detectron2, SAM and FFS inside the functions that need them, so `import ll4ma_perception` stays
  fast and the numpy-only parts can be tested anywhere. Use `logging`.
- **Conventions for data:** colour images are RGB `uint8`; depth is `float32` metres with 0 as
  invalid; masks are `bool`; transforms are named `target_from_source`.
- **Config, not constants.** Thresholds live in `config/schema.py` with defaults that match the
  reference, except `sam.points_per_side` (16 instead of 32) and the speed settings
  (`sam.precision`, `sam.compile`, `sam.mask_generator`, `allow_tf32`, `overlap_depth`); see
  `docs/benchmark.md`.
  YAML keys are checked, so typos fail loudly. Keep `config/default.yaml` in sync (a test checks).
- Type hints and a docstring on every public class and function.

## Forks

`QuBER` and `Fast-FoundationStereo` are ll4ma-lab forks installed from the sibling folders
(editable path sources in `pyproject.toml`). **We use their `ll4ma` branch:** make fork changes
there and push them, since CI checks out `ll4ma`. To install this repo without the sibling
folders, switch the sources to pinned git revisions on that branch (see the comment in
`pyproject.toml`).

## Weights

Add new weight files to `weights/registry.py` with a sha256 (`ll4ma-perception weights hash
FILE`). Never commit weights to git.
