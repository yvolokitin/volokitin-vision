# Command reference

[VV Field v0.5.0 release](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0) ·
[Model card and validation results](releases/field-0.5.0/MODEL-CARD.md) ·
[Offline wheel setup](package/README.md)

Use `volokitin-vision COMMAND --help` or `python -m volokitin_vision COMMAND --help`.
Both entry points use the same [argument parser](../src/volokitin_vision/cli.py).
Run `volokitin-vision --help` for the command list and
`volokitin-vision --version` for the **installed package** version.
The checkout builds `0.5.1` (unreleased). The default Field download is **v0.4.0**.
[Select v0.5.0 explicitly](package/README.md) using its local checkpoint.
The checkpoint determines which Field model runs. The checkout also recognizes
[v0.6.0](../README.md#vv-field-v060-not-released), which is not released.

| Command | Use it to | Minimum installation |
|---|---|---|
| [doctor](#doctor) | Inspect dependencies and available devices | Base |
| [classes](#classes) | Look up names, dataset IDs and head indices | Base for the built-in COCO list |
| [predict](#predict) | Detect objects in one image | Detector extra and weights |
| [train](#train) | Fit a trainable adapter on local annotations | Training extra for the adapter |
| [evaluate](#evaluate) | Measure a local validation split, including optional AP on a 0–1 scale | Detector extra and weights |
| [evaluate-coco](#evaluate-coco) | Reproduce Field AP and AR on COCO val2017 on a 0–100 scale | `field,coco` and COCO-80 Field weights |

For research questions, local CPU runs and weights, see
[tools in the checkout](#tools-in-the-checkout). Run examples from the
repository root. Replace the sample paths with your own inputs. Use a
new file or directory for every output.

The [source tool map](toolbox.md) lists research, packaging and historical
entry points with their dependencies. On Windows 11, `.\PTL.cmd help` lists
the local CPU experiment commands. The [Russian handoff](start-ru.md)
explains which studies to read first.

## Installation

Use Python 3.11–3.13 in a virtual environment. The source checkout also
accepts 3.14. Pick the installation
that covers the commands you need. The base install includes help for
all six commands. See the [backend guide](backend.md#install) for setup.
After a version change in [pyproject.toml](../pyproject.toml), repeat
your install command in the same environment. An editable installation
can load updated source while reporting older package metadata.

| From a checkout | Installs |
|---|---|
| `python -m pip install -e .` | Base package |
| `python -m pip install -e ".[field]"` | Field detection, local evaluation and head training |
| `python -m pip install -e ".[field,coco]"` | Field plus pycocotools for the benchmark |
| `python -m pip install -e ".[rfdetr]"` | RF-DETR Small inference and evaluation |
| `python -m pip install -e ".[train]"` | RF-DETR Small training and inference |
| `python -m pip install -e ".[detail]"` | Experimental DetailNet and Spatial adapters |

On Windows, use the interpreter directly if the environment is inactive.

```powershell
.\.venv\Scripts\python.exe -m volokitin_vision --help
.\.venv\Scripts\python.exe -m volokitin_vision doctor
```

## Doctor

```sh
volokitin-vision doctor
```

The JSON contains Python and system details and versions of Volokitin
Vision, torch, torchvision, RF-DETR, Pillow and NumPy. Missing packages
appear as `null`. If torch is installed, the command also queries
`cuda` and `mps`. A reported device still needs a test of the intended
operation. The command accepts no model or device arguments.

## Model options

These apply to `classes`, `predict`, `train` and `evaluate`. All commands
except `doctor` accept `--device`. The [COCO benchmark](#evaluate-coco)
has a dedicated Field interface.

| Option | Meaning |
|---|---|
| `--adapter NAME` | Defaults to `rfdetr`. Choose `field`, `detail`, `spatial` or an [installed plugin](adapters.md#registration) explicitly. |
| `--device auto` | The built-in PyTorch resolver tries `cuda`, `mps`, then `cpu`. Use `--device cpu` for a reproducible CPU baseline on Panther Lake. The CLI has no XPU, NPU or OpenVINO option. |
| `--checkpoint FILE` | Trusted local detector checkpoint. Use this for Field files such as `VV-Field-v0.5.0.pt` and for trained `model.pt` files. |
| `--weights FILE` | Local adapter weights, for example RF-DETR Small COCO weights. Mutually exclusive with `--checkpoint`. |

Field needs exactly one local file. The examples use `VV-Field-v0.4.0.pt` for the
default v0.4.0 download and `VV-Field-v0.5.0.pt` for the optional v0.5.0
checkpoint. Both accept the same flags and defaults. The unreleased v0.6.0
takes the same flags and has its own default `--score`. The adapter reports
`0.4.0`, `0.5.0` or `0.6.0` only for the exact file and `custom` for any
other file in this format. The separate
[E60 preview](backend.md#local-e60-preview) reports model version
`e60-research-1`, formerly `0.5.0a1`,
and accepts a pinned local file for whole-frame inference and evaluation.
The public downloader has no E60, Origin or experimental drone weights.
RF-DETR may download weights on first use. See
[offline options](backend.md#rf-detr-small).

## Classes

```sh
volokitin-vision classes
volokitin-vision classes --adapter field --checkpoint VV-Field-v0.4.0.pt
```

The first command prints the static RF-DETR table of 80 COCO classes
without loading weights. The second reads the Field category mapping.
Each JSON entry contains `category_id`, `name` and `head_index`. Use
the exact names for `predict --classes`. IDs can have gaps and may
differ from head indices.

## Predict

```sh
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.5.0.pt --json result.json
volokitin-vision predict photo.jpg --adapter field --checkpoint VV-Field-v0.4.0.pt --device cpu --classes person "traffic light" --json boxes.json --overlay marked.jpg
volokitin-vision predict photo.jpg --adapter field --checkpoint VV-Field-v0.4.0.pt --mode tiled --tile-size 448 --overlap 192 --coco detections.json --image-id 8
```

Supply one 8-bit image. The primary JSON uses upright source pixel
edges `[left, top, right, bottom]` with exclusive right and bottom bounds.
With Field, check `version` and `weights_sha256` in the prediction JSON.
The installed library has its own `package_version`. For tiny targets,
compare tiled and whole modes at the same false positive budget. The
v0.5.0 release measurements cover whole images only. See
[detection examples](backend.md#detect-without-training).

| Prediction only | Meaning |
|---|---|
| `--classes NAME [NAME ...]` | Filter detections by one or more names. Quote names containing spaces. Omit for all classes. |
| `--overlay FILE` | Save a copy of the image with detections drawn on it. |
| `--coco FILE` and `--image-id ID` | Supply both together to export COCO results with an integer image ID and boxes in `[left, top, width, height]` format. |

### Options shared by predict and evaluate

| Option | Default and limits |
|---|---|
| `--mode MODE` | Field v0.4.0, v0.5.0 and v0.6.0 default to `whole` and support experimental `tiled`. E60 supports `whole` only. Earlier Field releases use `native`. RF-DETR supports `tiled` (default), `whole` and experimental `context`. |
| `--tile-size PX`, `--overlap PX` | Source window and minimum overlap. Omit both in `whole` mode. Field v0.4.0, v0.5.0 and v0.6.0 accept 640/256 (default) and 448/192. The RF-DETR grid defaults to 1024/192 unless training settings override it. |
| `--input-size PX` | Network side where configurable. Field v0.4.0, v0.5.0, v0.6.0 and E60 require 640. Changing the source crop leaves this size fixed. RF-DETR defaults to 512 and accepts multiples of 32. |
| `--batch-size N` | Windows per batch, default 4. Field v0.4.0, v0.5.0, v0.6.0 and E60 accept 1–8. Leave native adapters at their defaults. |
| `--score S` | Only scores strictly above this value count at the operating point. Range 0–1. Default 0.283 for the exact Field v0.6.0 file and 0.25 for every other model, one fine-tuned from v0.6.0 included. |
| `--iou X` | Overlap threshold for merging predictions. Default 0.50. Field v0.4.0, v0.5.0, v0.6.0 and E60 fix whole-frame NMS at 0.55. |
| `--json FILE` | Save JSON and print the saved path as JSON. Omit or use `--json -` to print the result. Only this option accepts `-`. |

The CLI sends progress to stderr. Structured files can survive an
overlay failure. Use a filesystem that supports hard links for these
exports. See [output details](backend.md#reading-and-saving-results).

## Train

```sh
volokitin-vision train --adapter field --checkpoint VV-Field-v0.4.0.pt --dataset my_dataset --output-dir trained --epochs 1 --batch-size 2 --seed 42
```

Both `train` and `evaluate` require `--dataset ROOT` with `train/` and
`valid/`, each containing full images and `_annotations.coco.json`.
Use `--require-groups` to require one common grouping key on every
image. Keep related scenes in one split. See the
[annotation example and group keys](backend.md#train-on-your-own-classes).

| Training option | Meaning |
|---|---|
| `--output-dir DIR` | Required new directory for `model.pt`, `config.json` and `report.json`. |
| `--epochs N`, `--batch-size N` | Positive integers, defaults 1 epoch and 2 examples per batch. |
| `--lr RATE` | Positive learning rate. Field v0.4.0, v0.5.0 and v0.6.0 use 0.0003. The general fallback is 0.0001. |
| `--seed N` | Integer from 0 through 2⁶³ − 1. Default 42. |
| `--input-size PX` | Adapter-specific network input. Field v0.4.0, v0.5.0 and v0.6.0 require 640. |
| `--tile-size PX`, `--overlap PX` | Training crop size and minimum overlap for crop-based training, defaults 1024 and 192. |
| `--min-side PX`, `--min-visibility F` | Minimum clipped box side and visible area fraction for training crops, defaults 1 and 0.25. |

With Field v0.4.0, v0.5.0 and v0.6.0, omit crop and visibility options.
Training uses whole images, freezes the feature extractor and batch statistics and updates
the detection heads. The report records `parent_version` (`0.4.0`,
`0.5.0`, `0.6.0` or `custom`) alongside `parent_sha256`. The new checkpoint is a
custom model and reports the version `custom`. MPS falls back to CPU for this training step.
Loading a checkpoint starts a fresh optimizer. Spatial can also start
from a checkpoint. RF-DETR and DetailNet reject `train --checkpoint`.
E60 cannot train through this CLI.

## Evaluate

```sh
volokitin-vision evaluate --adapter field --checkpoint trained/model.pt --dataset my_dataset --score 0.25 --match-iou 0.5 --ap --json metrics.json
```

This example uses the [training output](#train). Match the dataset's
category IDs and names to the model. The evaluator checks both splits,
rejects crowd annotations and scores the full `valid` images. Save JSON
outside both splits. See [shared inference options](#options-shared-by-predict-and-evaluate).

| Evaluation option | Meaning |
|---|---|
| `--match-iou X` | Minimum IoU with an unused ground-truth box of the same class at the operating point. Default 0.50. |
| `--ap` | Also rank scores above zero across IoUs 0.50–0.95 and report AP by size. Values are fractions on a 0–1 scale. |
| `--max-detections N` | AP limit after merging across classes, default 500 per frame. Lower detector limits still apply. |

The per-class counts, precision and recall use `--score` and
`--match-iou`. The AP calculation uses its own thresholds. Undefined
metrics appear as `null`.

## Evaluate-coco

```sh
volokitin-vision evaluate-coco --checkpoint VV-Field-v0.4.0.pt --root coco --output eval040 --batch-size 8
volokitin-vision evaluate-coco --checkpoint VV-Field-v0.5.0.pt --root coco --output eval050 --batch-size 1
```

The first example uses the default batch size. The second uses the
v0.5.0 release setting. The command turns off TF32 and automatic mixed
precision and records the precision settings it read and the environment
in `report.json`. For a [paired COCO comparison](backend.md#compare-the-two-public-checkpoints-on-coco),
use batch size one for both checkpoints. The command selects Field
automatically. Omit `--adapter`.

PyTorch precision settings apply to the whole process. Run concurrent
evaluations in separate CLI processes. In Python, keep unrelated PyTorch
computations out of the evaluation process while it changes these settings.

| Option | Meaning |
|---|---|
| `--checkpoint FILE` | Required COCO-80 Field file for v0.4.0, v0.5.0, v0.6.0 or E60. `--weights` is an alias here. |
| `--root DIR` | Required. Include the original `val2017/` JPEGs and `annotations/instances_val2017.json`. The evaluator checks the annotation digest. |
| `--output DIR` | Required new directory for `predictions.jsonl` and `report.json`. |
| `--batch-size N` | Images per batch, default 8, range 1–8. |
| `--device DEVICE` | Same [device options](#model-options) as above. |

The evaluator uses the raw JPEG orientation, single-view predictions
and up to 100 detections per image. It prints 12 AP and AR metrics
in points on a 0–100 scale. The full report includes per-category AP
and digests for the model, annotations and predictions.

## Tools in the checkout

These modules live in the source tree. Run them from the repository
root. The installed wheel contains the six commands above.

| Help | Purpose |
|---|---|
| `python -m tools.fetch_field --help` | [Download or verify a Field checkpoint](backend.md#choose-the-field-checkpoint) and write a fresh `.pt` file. |
| `python -m tools.research --help` | `check` validates the register, `find` searches evidence and `show` reads one question. See the [agent guide](agent-guide.md). |
| `python -m tools.ptl --help` | `run`, `status` and `stop` manage local CPU checks. See [Panther Lake on Windows](ptl-windows.md). |

### Fetch Field weights

The first command downloads v0.4.0. The second selects v0.5.0 explicitly.
The third verifies and copies a local v0.5.0 file without a network request.

```sh
python -m tools.fetch_field --output VV-Field-v0.4.0.pt
python -m tools.fetch_field --version 0.5.0 --output VV-Field-v0.5.0.pt
python -m tools.fetch_field --version 0.5.0 --archive VV-Field-v0.5.0.pt --output verified050.pt
```

With `--archive`, the published `.pt` and the release ZIP both work for
v0.4.0 and v0.5.0. A genuine file passed with another `--version` is named
in the error. Without `--version` the downloader fetches v0.4.0 and says
so on standard error. The downloader rejects a digest mismatch. A v0.5.0 request never
falls back to v0.4.0. The `--version` option belongs to the downloader
here. Select the checkpoint file itself when running `predict`.

### Local CPU and research tools

Use `python -m tools.ptl run --help` for local options. The default cycle
checks geometry without weights. PTL requires the exact v0.4.0 checkpoint
for model runs. Use [predict](#predict) to run v0.5.0 on CPU.
With PTL's `--checkpoint` choose `--mode whole`,
`tiled` or `compare`. The last option takes a single image or a directory
of 1–32 photos via `--image`. Use a distinct `--output` directory outside
Git per plan. Choose `--hours N` or `--forever`, set `--interval` in
seconds and use `--threads` for CPU inference. With `--forever`,
`--resume-only` recovers an interrupted continuous run. It leaves a
deliberate stop in effect.

For example, review existing results before designing a new experiment.

```sh
python -m tools.research check
python -m tools.research find "small objects"
python -m tools.research show O18
```
