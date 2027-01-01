# Volokitin Vision backend guide

Start with [VV Field](../README.md) to detect objects in photographs or
train on your own categories. Select `--adapter field`
for `classes`, `predict`, `train` and `evaluate`. These commands default
to [RF-DETR Small](#rf-detr-small). The dedicated `evaluate-coco` command
selects Field automatically.

[All six commands and flags](commands.md) · [Windows CPU setup](ptl-windows.md) · [Experiment handoff](agent-guide.md)

## Install

Use Python 3.11–3.14 in a virtual environment. The package is not on
PyPI. For prediction without a checkout, extract the
[v0.6.0 bundle](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/VV-Field-v0.6.0.zip)
and install the wheel from the directory containing the extracted files.
The SHA-256 of the ZIP is
`1fd458aa6fe1ebaec51a69f9c70088e407b9e8966c4b072aced3f3b7d7b0e50c`.

```bash
python -m pip install "./volokitin_vision-0.6.0-py3-none-any.whl[field]"
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.6.0.pt --json result.json
```

Supply your own `photo.jpg`. For [offline installation](package/README.md),
bring compatible dependency wheels. The bundle contains the library and
checkpoint, but PyTorch and torchvision are separate dependencies.

For the source tools, start in the root of a current checkout. These
macOS and Linux commands install the package in editable mode.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[field]'
volokitin-vision doctor
```

| Install from the checkout | Purpose |
|---|---|
| `python -m pip install -e .` | Dataset validation, geometry, metrics and adapter registration |
| `python -m pip install -e '.[field]'` | VV Field inference and fine-tuning |
| `python -m pip install -e '.[field,coco]'` | VV Field and the official COCO val2017 evaluator |
| `python -m pip install -e '.[rfdetr]'` | RF-DETR inference and evaluation |
| `python -m pip install -e '.[train]'` | RF-DETR inference and training |
| `python -m pip install -e '.[detail]'` | Experimental Spatial and DetailNet adapters |
| `python -m pip install -e '.[legacy]'` | OpenCV for [historical Songdo scripts](legacy.md) |

Use `python -m volokitin_vision` as an alternative to `volokitin-vision`.
Run `volokitin-vision --version` to check the installed package version.
The current package is `0.6.0`. The Field adapter reads the model type
from the checkpoint. Installing the package leaves your weights unchanged.
On Linux with NVIDIA hardware, install compatible [PyTorch and torchvision
builds](https://pytorch.org/get-started/locally/) before the extras.
`--device auto` tries CUDA, MPS and CPU in that order. To choose a device,
pass `--device cuda`, `--device mps` or `--device cpu` to the model command.

### Choose the Field checkpoint

The [source downloader](../tools/fetch_field.py) defaults to **v0.4.0**.
Choose **v0.6.0** explicitly for the most accurate weights. In its
[validation](releases/field-0.6.0/MODEL-CARD.md#validation) it gained
2.88 box AP over v0.5.0 on COCO val2017 and also gained on PASCAL VOC
2007 and VisDrone. Its scores run higher, and the package applies a
cutoff of 0.283 to that exact file when you give none. Every other
checkpoint keeps 0.25. On images without objects it returned more false
boxes than v0.5.0. See its [results and limits](../README.md#vv-field-v060-results).

**v0.5.0** updated the detection heads of v0.4.0. In the
[paired COCO comparison](releases/field-0.5.0/MODEL-CARD.md), v0.5.0
improved box AP. Its scores run slightly lower, so the unchanged default
cutoff keeps fewer boxes, true and false. On COCO val2017 a v0.5.0 cutoff
of 0.232265 matched the false-box count of v0.4.0 at 0.25, while the two
models detected different objects. Use it as a reference and validate the
cutoff on your own scenes before migrating.

Run any command below, or all three to compare checkpoints. Each requires
a fresh output path. The downloader verifies the SHA-256 before saving.

```bash
python -m tools.fetch_field --output VV-Field-v0.4.0.pt
python -m tools.fetch_field --version 0.5.0 --output VV-Field-v0.5.0.pt
python -m tools.fetch_field --version 0.6.0 --output VV-Field-v0.6.0.pt
```

| Model | Online source | Accepted local input to `--archive` |
|---|---|---|
| [v0.4.0](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.4.0) | GitHub, then a pinned Hugging Face revision | The original v0.4.0 standalone ZIP or its published `.pt` |
| [v0.5.0](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0) | [GitHub checkpoint](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.pt) only | The published `.pt` or the original release ZIP. Specify `--version 0.5.0` |
| [v0.6.0](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.6.0) | [GitHub checkpoint](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/VV-Field-v0.6.0.pt) only | The published `.pt` or the original release ZIP. Specify `--version 0.6.0` |

If you already have the checkpoint, pass it directly to the adapter.
To verify and copy it offline from a checkout, use the matching command.

```bash
python -m tools.fetch_field --version 0.6.0 --archive VV-Field-v0.6.0.zip --output verified060.pt
python -m tools.fetch_field --version 0.5.0 --archive VV-Field-v0.5.0.pt --output verified050.pt
python -m tools.fetch_field --version 0.4.0 --archive VV-Field-v0.4.0.zip --output verified040.pt
```

For earlier releases use `--version 0.2.0` or `--version 0.1.0`.
Load only trusted files. See the checksums of [v0.6.0](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/SHA256SUMS)
and [v0.5.0](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/SHA256SUMS)
and [distribution checks](toolbox.md#distribution-checks).

## Detect without training

The remaining examples use `VV-Field-v0.4.0.pt` from the default download.
To use v0.5.0 or v0.6.0, substitute its file. Every file name carries its
version, so two checkpoints cannot be confused in a comparison.
Replace `photo.jpg` with an 8-bit image. Omit `--classes` for all classes,
or list names exactly as reported by `classes`. Quote multi-word names.

```bash
volokitin-vision classes --adapter field --checkpoint VV-Field-v0.4.0.pt
volokitin-vision predict photo.jpg --adapter field --checkpoint VV-Field-v0.4.0.pt \
  --classes person bicycle car "traffic light" --score 0.25 \
  --json boxes.json --overlay marked.jpg --coco results.json --image-id 8
```

```python
from volokitin_vision import load_model

model = load_model("field", checkpoint="VV-Field-v0.4.0.pt", device="auto")
result = model.predict("photo.jpg", classes=["person"], score=0.25)
result.save_json("people.json")
result.save_overlay("people.jpg")
result.save_coco("people.coco.json", image_id=8)
```

VV Field v0.4.0, v0.5.0 and v0.6.0 default to `--mode whole`. Each scales the longer side to
640 pixels, pads the bottom or right and maps detections to the original
photo. Each view retains up to 100 detections after class-wise NMS at
IoU 0.55. Filtering by class happens after this limit.

For tiny objects, try `--mode tiled` on representative validation images.
It combines the overview with overlapping crops. The supported combinations
are 640 pixels with 256 pixels of overlap (default) or 448 with 192.
Use `--tile-size 448` to switch. When the longer image side is at most
640 pixels, both settings use only the overview. The default batch size
is four, with a range of one to eight. The merger discards tile detections
less than four pixels from an interior edge or with a side longer than
the overlap minus eight pixels. Cross-view NMS defaults to IoU 0.50.

```bash
volokitin-vision predict photo.jpg --adapter field --checkpoint VV-Field-v0.4.0.pt \
  --mode tiled --classes person --score 0.65 --overlay tiled.jpg --json tiled.json
```

In Python use `model.predict("photo.jpg", mode="tiled", classes=["person"], score=0.65)`.
The [v0.4.0 high-resolution checks](../README.md#people-in-4k-and-8k-images)
found many false positives at the default score. The v0.5.0 comparison
covers one whole-image view. Tiling remains experimental. Validate thresholds
separately for each model and mode, including on empty scenes.

The tile size specifies a region of the source photograph. Both sizes
feed the same 640 × 640 network. The [640–1280 resolution study](research/controls.md#a07)
used an experimental evaluation path. The v0.4.0, v0.5.0, v0.6.0 and E60
adapters reject `--input-size 1024`.

VV Field v0.1.0, v0.2.0 and custom dense checkpoints use `native` mode.
They manage their own windows, batching and duplicate suppression. Leave
crop size, overlap, input size, batch size and NMS at their inference defaults.
These models retain up to 500 detections before class filtering. In every
mode the decoded photo must fit in host memory. Scores must exceed `--score`.

### Reading and saving results

- Coordinates refer to the upright image after applying EXIF orientation.
  JSON uses pixel edges `[left, top, right, bottom]` with exclusive right and
  bottom bounds. COCO uses `[left, top, width, height]` and requires an
  integer image ID. In Python, supply a sequence of names or `classes=None`.
- For Field, prediction JSON reports the selected model in `version`, the
  library in `package_version` and the file digest in `weights_sha256`.
  The published v0.5.0 checkpoint reports `"version": "0.5.0"` and
  `"field_architecture": "vv-field-0.4.0"` under `stats`. It shares the
  v0.4.0 format. Renaming a file preserves the digest, but re-saving
  the model can change it and lose the v0.5.0 identification.
  `stats.timings_ms.total` excludes image decoding and file export.
- CLI results go to stdout as JSON and logs go to stderr. With `--json FILE`,
  stdout reports the saved path. Use fresh output filenames on a filesystem
  that supports hard links. Each file is published atomically. If overlay
  rendering fails after inference, previously written JSON and COCO files
  remain available.
- Convert high-bit-depth and floating-point inputs explicitly to 8-bit
  images. Some decoders discard the original depth before validation.

## Train on your own classes

Prepare two splits of **full images** with COCO Detection annotations.

```text
my_dataset/
  train/
    _annotations.coco.json
    block-a.jpg
  valid/
    _annotations.coco.json
    block-b.jpg
```

Here is a minimal `train/_annotations.coco.json`. Use a different photograph,
scene group and annotations in the validation split. Keep the same categories.

```json
{
  "categories": [{"id": 7, "name": "worker"}, {"id": 42, "name": "cart"}],
  "images": [{"id": 8, "file_name": "block-a.jpg", "width": 3840, "height": 2160, "group_id": "site-a"}],
  "annotations": [
    {"id": 1, "image_id": 8, "category_id": 42, "bbox": [53, 78, 41, 90]},
    {"id": 2, "image_id": 8, "category_id": 7, "bbox": [410, 110, 75, 186]}
  ]
}
```

Use nonnegative integer IDs, split-relative filenames and upright image
dimensions. Label all targets with boxes inside the frame and at least one
pixel per side. Images without boxes are valid negatives. The training split
needs at least one usable box per class. For compatibility with both training
and evaluation, omit `ignore` and `iscrowd` or set them to zero. The shared Field
trainer also accepts `iscrowd: 1` and masks those regions in its loss.
Its validation split needs at least one usable non-crowd object after resizing.
The general `evaluate` command rejects crowd flags in either split.

Keep related captures together. The loader rejects duplicate decoded pixels
and scene identifiers shared across splits. Use `--require-groups` on
`train` and `evaluate` to require one common key on every image. Supported
keys are `group_id`, `sequence_id`, `video_id` and `scene_id`. Re-encoding
or cropping can defeat a pixel-only duplicate check.

```bash
volokitin-vision train --adapter field --checkpoint VV-Field-v0.4.0.pt \
  --dataset my_dataset --epochs 1 --batch-size 2 --output-dir trained
volokitin-vision classes --adapter field --checkpoint trained/model.pt
volokitin-vision predict unseen.jpg --adapter field \
  --checkpoint trained/model.pt --json predictions.json
```

The trainer for v0.4.0, v0.5.0 and v0.6.0 accepts 1–512 classes and at most
256 annotations per frame. It has not been tried on v0.6.0.
It resizes the full frame to the same padded 640-pixel square used for
inference. It masks targets with a side below two pixels after resizing.
For tiny targets, split by scene before cropping. Use tighter source
crops so each target fills more of the input, then remap the annotations.
Omit tiling and visibility options for this trainer.

Both `config.json` and `report.json` record `parent_version` (`0.4.0`,
`0.5.0`, `0.6.0` or `custom`) and `parent_sha256`. Your custom weights retain the
v0.4.0 format, report the version `custom` and do not inherit a release
identifier.

The trainer updates all four detection heads with AdamW (default learning
rate 0.0003) and freezes the feature extractor and batch statistics.
An exact class name match reuses the parent classifier row. Other classes
start with new rows. Check `copied_classes` in the report. Training uses
CUDA or CPU. If the detector runs on MPS, the training step uses CPU
and the returned detector runs on MPS again.

The v0.4.0 standalone ZIP and the repository share the same checkpoint format.
For close numerical comparisons, match the PyTorch build, device, seed
and batch size. The v0.4.0 app uses two CPU threads. Set `OMP_NUM_THREADS=2`
and `MKL_NUM_THREADS=2` before starting the CLI to reproduce that setting.

Earlier v0.1.0 and v0.2.0 checkpoints keep the legacy training strategy.
They use a focused crop per object plus one extra crop per training image
each epoch. The default training side is 384. For these models see
`initial_rows` and `association` in the training report.

In Python, choose a fresh output directory for each run.

```python
from volokitin_vision import load_model

source = load_model("field", checkpoint="VV-Field-v0.4.0.pt")
run = source.train(dataset="my_dataset", epochs=1, output_dir="api-run")
restored = load_model("field", checkpoint=run.checkpoint)
restored.predict("unseen.jpg").save_json("api-predictions.json")
```

The starting model stays unchanged. Keep `model.pt`, `config.json` and
`report.json` together for reproducibility. Only `model.pt` is needed for
inference with the installed package. A new Field training run can start
from this checkpoint with a fresh optimizer. One epoch checks the workflow.
Measure quality on independent scenes before deployment.

## Evaluate

```bash
volokitin-vision evaluate --adapter field --checkpoint trained/model.pt \
  --dataset my_dataset --match-iou 0.5 --score 0.25 --ap --json metrics.json
```

The evaluator validates both splits and scores the full `valid` images.
Category IDs and names must match the model. Write results outside the
dataset splits. When evaluating the exact file of v0.4.0, v0.5.0 or
v0.6.0, the local report adds `model_version` to `package_version` and
`weights_sha256`.
Treat `model_version` as optional when reading reports for other models.

- At the operating threshold, detections above the requested score match
  unused boxes of the same class in descending score order. The minimum
  overlap defaults to IoU 0.50. The report lists true positives, false
  positives, misses, precision and recall per class.
- `--ap` additionally ranks detections above zero and averages 101-point
  interpolated precision over IoU 0.50–0.95. It reports AP, AP50,
  small-object AP (area below 1,024 pixel²) and AP by height. The default
  budget is 500 predictions per frame across classes. Model limits still
  apply. The JSON uses fractions from 0 to 1 and `null` for undefined values.
  For published COCO results use the [benchmark protocol](../benchmarks/README.md).

### Local E60 preview

Use a trusted local `VV-E60-research.pt` checkpoint with SHA-256
`0cd7d5ffaf959d3ec581487ca9e5a412fa1afcfb632720abec9bbaafa1d86b93`.
The adapter checks the exact file and its COCO-80 label order. It reports
the model version `e60-research-1`. Before package 0.6.0 the label was
`0.5.0a1`, which never denoted an alpha of the published v0.5.0 model.
The [public v0.5.0 weights](#choose-the-field-checkpoint)
use a different architecture and have separate results.
The checkpoint is unavailable through the public downloader and the
Python package. The downloader defaults to the published v0.4.0 weights.
Use the [public example](#detect-without-training) unless you already
have the exact E60 file. The [preview results](research/preview.md)
explain the open calibration, background and speed issues.

```python
from volokitin_vision import load_model

model = load_model("field", checkpoint="VV-E60-research.pt", device="auto")
result = model.predict("photo.jpg", score=0.25)
print(result.detections)
```

```bash
volokitin-vision classes --adapter field --checkpoint VV-E60-research.pt
volokitin-vision predict photo.jpg --adapter field --checkpoint VV-E60-research.pt --score 0.25
volokitin-vision evaluate-coco --checkpoint VV-E60-research.pt --root /path/to/coco --output e60-eval
```

E60 is an inference preview for 80 COCO classes. The 9,959,669-parameter
model uses HGNetv2-B2, single-view 640 × 640 inputs and up to 100 detections
per image across all classes. It rescales the long side to 640 and stretches
the short side by up to 1.5 before padding. It selects 800 proposals, performs
class-wise suppression at IoU 0.55 and refines the surviving coordinates and
scores. Proposal voting and the two small refinement heads run on the CPU.

Use `whole` mode with batches of one to eight. Tiling, training and other network input sizes are unavailable
for this checkpoint. The preview returns an empty result for exactly uniform
RGB images, tested before resizing. Near-uniform frames may still produce
false detections. Check your camera backgrounds and small targets separately.
Use the COCO evaluation command above with the `field,coco` extras, a fresh
output directory and the original val2017 files.

**Known numerical edge case.** On synthetic inputs, extremely narrow
boxes can collapse during class-wise suppression. E60 can raise a box
ownership error for the batch. The released adapter can retain duplicates.
The [CPU regression study](research/preview.md#e09) describes the
reproduction and the limits of testing on real photographs.

### Compare the public checkpoints on COCO

Use the [downloads](#choose-the-field-checkpoint) above and identical
settings for all runs. The [v0.5.0 release comparison](releases/field-0.5.0/MODEL-CARD.md#validation)
used batch size one, FP32 and TF32 disabled on an RTX 3090. The
[v0.6.0 release](releases/field-0.6.0/README.md#evaluation-protocol) ran
the command on a CPU with batch size 8. From package 0.6.0 the
command turns off TF32 and automatic mixed precision itself and writes the
precision settings it read, the device and the software versions to
`report.json`. The 0.5.0 wheel leaves PyTorch's defaults, which allow
TF32 in CUDA convolutions. Treat ±0.01 AP across environments as a rough
guide.

```bash
python -m pip install -e '.[field,coco]'
volokitin-vision evaluate-coco --checkpoint VV-Field-v0.4.0.pt --root coco --batch-size 1 --output eval040
volokitin-vision evaluate-coco --checkpoint VV-Field-v0.5.0.pt --root coco --batch-size 1 --output eval050
volokitin-vision evaluate-coco --checkpoint VV-Field-v0.6.0.pt --root coco --batch-size 1 --output eval060
```

Verify `version`, `weights_sha256` and `frames` in each `report.json`.
The COCO evaluator ranks the full capped list without a 0.25 score filter.
For the separate threshold comparisons, see the operating points of
[v0.5.0](releases/field-0.5.0/VV-Field-v0.5.0-points.csv) and
[v0.6.0](releases/field-0.6.0/VV-Field-v0.6.0-points.csv).

### Reproduce VV Field v0.4.0 on COCO val2017

```bash
python -m pip install -e '.[field,coco]'
volokitin-vision evaluate-coco --checkpoint VV-Field-v0.4.0.pt \
  --root /path/to/coco --batch-size 1 --output evaluation
```

Use the original COCO-80 weights, `val2017/` and
`annotations/instances_val2017.json` under the same COCO root. The evaluator
checks the annotation file digest, reads the original JPEG orientation
and scores up to 100 detections per image with pycocotools. This protocol
uses the 0–100 AP scale. The fresh output directory contains
`predictions.jsonl` and `report.json`, including all 12 aggregate metrics,
per-category AP, weight and prediction digests and evaluation settings.
Compare with the [published results](../README.md#coco-results), which
used batch size one. The earlier v0.4.0 run with batch size 8 differed in
the third decimal of AP, and the cause was not isolated.

## RF-DETR Small

This optional adapter uses `rfdetr==1.13.2`. On first use it downloads the
official Small COCO weights. For offline use set `HF_HUB_OFFLINE=1` and
pass `--weights rf-detr-small.pth` or point `RF_HOME` at the cache directory
containing that file. Use `--checkpoint` for a fine-tuned model.

```bash
python -m pip install -e '.[rfdetr]'
volokitin-vision predict photo.jpg --adapter rfdetr --classes person --json tiled.json
volokitin-vision predict photo.jpg --adapter rfdetr --mode whole --input-size 960 --json whole.json
volokitin-vision predict photo.jpg --adapter rfdetr --mode context --json context.json
```

| Mode | Behavior and limits |
|---|---|
| `tiled` (default) | 1024-pixel windows overlap by at least 192 pixels. Shared evidence can join box fragments. Occlusion and nearby objects can cause duplicates or incorrect joins. |
| `whole` | One view of the entire image. Useful for close-ups. Small objects may disappear after resizing. |
| `context` | An experimental overview helps resolve tile boundaries. It adds no new boxes and can merge neighbors. If the overview runs out of memory the result falls back to `tiled`. Check `stats.mode` and `stats.fallback`. |

The default network input is 512 × 512. Use multiples of 32 for
`--input-size`. The default batch of four crops shrinks on allocation
failure. For the original grid merger in Python, pass `mode="tiled"` and
`merger=nms` after importing `nms` from `volokitin_vision.tiling`.

```bash
python -m pip install -e '.[train]'
volokitin-vision train --adapter rfdetr --dataset my_dataset --epochs 1 --output-dir rf-run
volokitin-vision predict unseen.jpg --adapter rfdetr --checkpoint rf-run/model.pt --json rf.json
```

The trainer freezes the backbone, resets the classifiers and updates the
decoder and heads. Inspect the [training crop manifest](training-tiles.md)
for masked regions and recovered boxes. The CLI starts training from
pretrained weights. Prediction and evaluation inherit the saved tiling and
input settings. The current reader accepts `vv-hires/1` and `vv-hires/2`
files. The [Python examples](../examples) use VV Field.

## Development

From a source checkout with the desired extras installed, run
`python -m unittest discover -s tests -v`. Tests that need external data
or additional dependencies can be skipped. See the [adapter guide](adapters.md)
for custom detectors and experimental models, [dataset notes](../DATASETS.md)
for provenance and [Paper 01](../papers/paper01/README.md) for reproduction.
