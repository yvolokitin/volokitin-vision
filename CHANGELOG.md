# Changelog

## Python package 0.6.0 · 1 January 2027

Changes since the 0.5.0 wheel. Between the two releases the source
checkout called itself 0.5.1. No package of that version was published.

- Recognize the weights of VV Field v0.6.0 by SHA-256. `tools.fetch_field`
  downloads them with `--version 0.6.0` and accepts the release ZIP or the
  `.pt` with `--archive`. The default download stays v0.4.0.
- Give each model its own default score cutoff: 0.283 for the exact v0.6.0
  file and 0.25 for everything else, models fine-tuned from it included.
  The defaults of `--score` in `predict` and `evaluate` and of `score=` in
  Python are now empty and resolve to that value. An explicit score works
  as before, and results of earlier models do not change. An adapter can
  set `default_score` to use its own.
- Identify the v0.4.0 and v0.5.0 checkpoints by SHA-256 too. Any other file in the
  v0.4.0 format now reports `custom` with `verified_release: false`
  instead of `0.4.0`. A file named after a release that holds other bytes
  raises a warning. The evaluation report adds `model_version` for the
  exact v0.4.0 file as well.
- Fine-tuned checkpoints report `custom`. Their `config.json` and
  `report.json` carry the same label and always record `parent_version`:
  `0.4.0`, `0.5.0` or `custom`.
- Rename the E60 adapter label from `0.5.0a1` to `e60-research-1`. E60 is a
  separate model and not a pre-release of v0.5.0. Reports written earlier
  carry the old label.
- Return no boxes for a view of one exact color in the adapter shared by
  v0.4.0, v0.5.0 and v0.6.0, as the E60 adapter already did. Gray areas inside a frame,
  such as padding added by the caller, still produce false boxes.
- Use the contiguous memory layout on Apple Silicon CPUs. On one such
  machine a forward pass with decoding took 0.22 s instead of 1.57 s on one
  thread. The order and classes of the boxes were the same and coordinates
  agreed to within 0.003 px, so `predictions_sha256` from such a CPU
  differs from one written by package 0.5.0. Other platforms keep the
  earlier layout and their results are unchanged.
- `evaluate-coco` runs in FP32. It turns off TF32 and reduced precision in
  CUDA and oneDNN, suspends automatic mixed precision, and puts every
  setting back afterwards, so a setting that followed a broader one follows
  it again. `report.json` records the `precision` (`FP32` or `mixed`) and
  `tf32` settings read from PyTorch during the run, with the Python,
  platform and package versions.
  On PyTorch 2.9 and later, code that reads the older
  `torch.backends.cudnn.allow_tf32` flag during the evaluation can get an
  error from PyTorch.
- `tools.fetch_field` accepts the v0.5.0 release ZIP with `--archive`, names
  the release when a genuine file meets another `--version`, and prints a
  notice when it falls back to the v0.4.0 default.
- The CLI names both install routes when optional dependencies are missing
  and suggests `--adapter field` when a local file was given. `load_model`
  adds a shorter note to its exception. With RF-DETR installed, a VV Field
  file passed to the default adapter via `--checkpoint` is named as such. A damaged, cut,
  empty or foreign file, a TorchScript archive included, gets a plain
  message without a traceback and without PyTorch's advice to load it
  another way.
- Accept Python 3.14. Describe the package without "high-resolution" until
  tiled detection is validated for v0.5.0.
- Add an opt-in test that opens the published weights,
  `tests/test_field_release_weights.py`.
- Correct the documentation after an internal audit with automated checks
  and a second review: the score-scale shift at the default cutoff with the
  matched cutoffs 0.267653 and 0.232265, the objects exchanged at those
  cutoffs, significance of the twelve metrics, the per-class observations,
  the calibration panel, pretraining of the feature extractor, a comparison
  with other detectors and the status of the fine-tuning trial.
  See the [errata](docs/releases/field-0.5.0/README.md#errata-since-publication).

## Python package 0.5.0 · 30 December 2026

- Select VV Field v0.5.0 explicitly with `VV-Field-v0.5.0.pt`. The Field
  downloader still defaults to v0.4.0. [Offline examples](docs/package/README.md).
- Identify the model by checkpoint digest and report the version separately
  from the Python package. Preserve reports from third-party adapters.
- Keep the E60 research preview separate. Validate tiled detection and
  false alarms independently before deploying v0.5.0.

## Model releases

- [VV Field v0.6.0 · Research Preview](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.6.0)
  reached 43.810 box AP on COCO val2017 with the same 5,903,772
  parameters, 2.881 points above v0.5.0 measured on the same computer
  (95% interval +2.464 to +3.278). It also gained on PASCAL VOC 2007 and
  VisDrone. Its default cutoff is 0.283, which package 0.6.0 applies. On
  images without objects it returned more false boxes than v0.5.0. Part
  of its training boxes came from D-FINE-L. See the [results and
  limits](README.md#vv-field-v060-results) and the [release
  files](docs/releases/field-0.6.0/README.md). The code and checkpoint use
  Apache-2.0. Extract the ZIP and install the included wheel.

- [VV Field v0.5.0 · Research Preview](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0)
  reached 40.929 box AP on COCO val2017, up 0.156 points over v0.4.0
  (95% interval +0.06 to +0.25) with the same 5,903,772 parameters. Its
  scores run slightly lower. At the unchanged default cutoff of 0.25 it
  returned 5,485 fewer false boxes and 328 fewer true detections. v0.4.0
  returns the same number of false boxes at a cutoff of 0.267653, with 19
  more true detections, within noise. The 0.178-point drop in
  small-object recall is within image-sampling noise. See the [paired
  results and limitations](docs/releases/field-0.5.0/README.md). The code
  and checkpoint use Apache-2.0. Extract the ZIP and install the included
  wheel.

- [VV Field v0.4.0](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.4.0)
  reached 40.77 box AP on COCO val2017 with 5,903,772 parameters.
  Compared with v0.2.0, box AP rose by 5.36 points. Tiled person AP on
  81 high-resolution development images fell from 19.84 to 16.88.
  The v0.4.0 code and weights use Apache-2.0. [Evaluation and limits](README.md#coco-results).

- [VV Field v0.2.0](benchmarks/fieldnext.md#results) reached 35.42 COCO
  box AP with 9,838,084 parameters. Download the checkpoint, runnable ZIP,
  class scores and checksums from [GitHub Releases](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.2.0)
  or [Hugging Face](https://huggingface.co/yuravolokitin/vv-field-coco80). The
  [verified downloader](tools/fetch_field.py) tries GitHub first and
  falls back to the same version on Hugging Face.
- [VV Field v0.1.0](benchmarks/cocolab.md) introduced four COCO-80 models
  with [standalone downloads](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.1.0).
  Use `--version 0.1.0` or `--variant` for these weights.

## Source checkout

The Python package version is independent of the selected checkpoint.
See [installation from source](docs/backend.md#install).

### 0.6.0 · 1 January 2027

- Added the [v0.6.0 quick start](README.md#quick-start), its
  [release files](docs/releases/field-0.6.0/README.md) and the
  [training tools](experiments/ptl01/README.md) behind the weights.
  The comparison of v0.5.0 with v0.4.0 moved under
  [COCO results](README.md#coco-results).

### 0.5.0 · 30 December 2026

- Added the [v0.5.0 quick start](README.md#quick-start), the
  [80-class comparison](docs/releases/field-0.5.0/VV-Field-v0.5.0-classes.csv)
  and the [operating points](docs/releases/field-0.5.0/VV-Field-v0.5.0-points.csv).
  Updated the [research record](docs/research.md) to separate the public
  checkpoint from the E60 tests and to track the K11 comparison.

### 0.5.0a1 · earlier development

0.5.0a1 was the package version of the checkout during this work. Until
package 0.6.0 the same string also served as the E60 adapter label.

- Added local inference and COCO evaluation for the E60 preview, with
  checkpoint verification and empty output for uniform RGB frames.
  [Preview instructions and limitations](docs/backend.md#local-e60-preview).
- Updated the [research record](docs/research.md) through 28 December 2026
  with the E60 comparison, release checks, resolution sweep, aerial windows
  and Origin experiments. The default Field download remains v0.4.0.

- Indexed 295 research questions, including the eight Origin 693 results,
  high-resolution input controls, Q300 and separate Field51 decisions.
  The [agent guide](docs/agent-guide.md) explains how to search and verify them.
- Expanded the [CLI help](docs/commands.md) and added source-only tools for
  checking the register and [local CPU experiments](docs/ptl-windows.md).

- Added a [Russian research summary](docs/start-ru.md), a [map of source
  tools](docs/toolbox.md) and a [K10 table](docs/research/k10-results.csv)
  with 334 completed reports. V09 met the screen on VisDrone B. The
  Windows CPU lab added comparisons of two detail grids and whole
  frames under three image changes and can resume after interruption.

### Earlier checkout changes

- Since the v0.4.0 tag, `predict` no longer defaults `iou` to 0.5 for every
  adapter. VV Field v0.4.0, v0.5.0 and E60 use a fixed 0.55 in whole mode
  and reject another value. Other cases keep 0.5. Fine-tuning takes its
  default `lr` from the adapter: 0.0003 for VV Field and 0.0001 otherwise.
- Integrated the v0.4.0 checkpoint with the CLI and Python API. The downloader
  defaults to v0.4.0. Use `--version 0.2.0` or `--version 0.1.0` for prior releases.
  Added head fine-tuning, portable custom weights and `evaluate-coco` for the
  fixed val2017 protocol. [Usage](docs/backend.md).
- Preserved odd image dimensions during BF16 decoding of legacy Field models.
  Class transfer now reserves rows matched by name before considering renamed classes.
- Added a [reproduction guide](papers/paper01/README.md) for the Songdo
  car detection experiments, including offline verification of the abstract
  and a replay of saved predictions. The checkout includes the numerical
  inputs, VV-CarMap v2 selector and their SHA-256 checksums.
- Made the VV Field training kit buildable from the published parent and
  the pinned pycocotools wheel. See [training instructions](benchmarks/fieldnext.md#build-and-run).
- Kept the public benchmarks focused on the released models, the research
  protocol and Songdo. Earlier experiments remain available in the
  [previous source snapshot](https://github.com/yvolokitin/volokitin-vision/tree/80d1e749236fb35f4e5075d1dbb46aa67e0fc963).
- Added VV Field prediction, fine-tuning, evaluation and offline checkpoint
  loading to the common model API. The CLI keeps RF-DETR Small as its
  default adapter for compatibility. Specify `--adapter field` for VV Field.
- Improved seam handling and training coverage for large objects. Older
  tiled checkpoints may produce different results with the current merger.
- Added atomic output writes and protections against overwriting inputs.
  RF-DETR training saves format version 2 and supports loading versions 1 and 2.
