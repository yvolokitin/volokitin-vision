# Changelog

## Python package 0.5.0 · 30 December 2026

- Select VV Field v0.5.0 explicitly with `VV-Field-v0.5.0.pt`. The Field
  downloader still defaults to v0.4.0. [Offline examples](docs/package/README.md).
- Identify the model by checkpoint digest and report the version separately
  from the Python package. Preserve reports from third-party adapters.
- Keep the E60 research preview separate. Validate tiled detection and
  false alarms independently before deploying v0.5.0.

## Model releases

- [VV Field v0.5.0 · Research Preview](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0)
  reached 40.929 box AP on COCO val2017, up 0.156 points over v0.4.0
  with the same 5,903,772 parameters. At the default score cutoff of
  0.25 it returned 5,485 fewer false boxes and 328 fewer true detections.
  Small-object recall fell by 0.178 points. See the [paired results and
  limitations](docs/releases/field-0.5.0/README.md). The code and checkpoint
  use Apache-2.0. Extract the ZIP and install the included wheel.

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

### 0.5.0 · 30 December 2026

- Added the [v0.5.0 quick start](README.md#quick-start), the
  [80-class comparison](docs/releases/field-0.5.0/VV-Field-v0.5.0-classes.csv)
  and the [operating points](docs/releases/field-0.5.0/VV-Field-v0.5.0-points.csv).
  Updated the [research record](docs/research.md) to separate the public
  checkpoint from the E60 tests and to track the K11 comparison.

### 0.5.0a1 · earlier development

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
