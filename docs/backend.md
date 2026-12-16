# Volokitin Vision backend guide

Start with [VV Field](../README.md) to detect objects in high-resolution
photographs or train on your own categories. The examples below specify
`--adapter field` explicitly. Omitting `--adapter` selects
[RF-DETR Small](#rf-detr-small) for compatibility with existing scripts.

## Install

Use Python 3.11–3.13. In a checkout of this repository, run the following
commands from the top-level directory. The shell examples use macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[field]'
volokitin-vision doctor
python -m tools.fetch_field --version 0.2.0 --output field.pt
volokitin-vision classes --adapter field --checkpoint field.pt
```

The downloader tries [GitHub Releases](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.2.0)
and falls back to a pinned Hugging Face revision. It checks the ZIP's
SHA-256 before extracting the checkpoint. For an offline installation with dependencies already installed,
pass `--archive VV-Field-v0.2.0.zip` to the downloader or use the
[PyTorch checkpoint](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.2.0/VV-Field-v0.2.0.pt)
directly as `field.pt`. Only load files from a trusted source.

| Install from the checkout | Purpose |
|---|---|
| `python -m pip install -e .` | Dataset validation, geometry, metrics and adapter registration |
| `python -m pip install -e '.[field]'` | VV Field inference and fine-tuning |
| `python -m pip install -e '.[rfdetr]'` | RF-DETR inference and evaluation |
| `python -m pip install -e '.[train]'` | RF-DETR inference and training |
| `python -m pip install -e '.[detail]'` | Experimental Spatial and DetailNet adapters |
| `python -m pip install -e '.[legacy]'` | OpenCV for [historical Songdo scripts](legacy.md) |

Use `python -m volokitin_vision` as an alternative to `volokitin-vision`.
On Linux with NVIDIA hardware, install compatible [PyTorch and torchvision
builds](https://pytorch.org/get-started/locally/) before the extras.
`--device auto` tries CUDA, MPS and CPU in that order. To choose a device,
pass `--device cuda`, `--device mps` or `--device cpu` to the model command.

## Detect without training

Replace `photo.jpg` with an 8-bit image. Omit `--classes` for all classes,
or list names exactly as reported by `classes`. Quote multi-word names.

```bash
volokitin-vision predict photo.jpg --adapter field --checkpoint field.pt \
  --classes person bicycle car "traffic light" --score 0.25 \
  --json boxes.json --overlay marked.jpg --coco results.json --image-id 8
```

```python
from volokitin_vision import load_model

model = load_model("field", checkpoint="field.pt", device="auto")
result = model.predict("photo.jpg", classes=["person"], score=0.25)
result.save_json("people.json")
result.save_overlay("people.jpg")
result.save_coco("people.coco.json", image_id=8)
```

VV Field uses `native` mode. It manages its own windows, batching and
duplicate suppression. Leave crop size, overlap, input size, batch size and
NMS options at their inference defaults. The decoded image must fit in host
memory. The adapter retains up to 500 detections across all categories
before the requested class filter. Scores must exceed `--score`.

### Reading and saving results

- Coordinates refer to the upright image after applying EXIF orientation.
  JSON uses pixel edges `[left, top, right, bottom]` with exclusive right and
  bottom bounds. COCO uses `[left, top, width, height]` and requires an
  integer image ID. In Python, supply a sequence of names or `classes=None`.
- JSON reports the adapter in `backend`, its interface version in `version`,
  the library version in `package_version` and the file digest in
  `weights_sha256`. Record the model release alongside the digest.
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
  "annotations": [{"id": 1, "image_id": 8, "category_id": 42, "bbox": [53, 78, 41, 90]}]
}
```

Use nonnegative integer IDs, split-relative filenames and upright image
dimensions. Label all targets with boxes inside the frame and at least one
pixel per side. Images without boxes are valid negatives. The training split
needs a positive example. Crowd and ignore flags must be zero or absent.

Keep related captures together. The loader rejects duplicate decoded pixels
and scene identifiers shared across splits. Use `--require-groups` on
`train` and `evaluate` to require one common key on every image. Supported
keys are `group_id`, `sequence_id`, `video_id` and `scene_id`. Re-encoding
or cropping can defeat a pixel-only duplicate check.

```bash
volokitin-vision train --adapter field --checkpoint field.pt \
  --dataset my_dataset --epochs 1 --batch-size 2 --output-dir trained
volokitin-vision classes --adapter field --checkpoint trained/model.pt
volokitin-vision predict unseen.jpg --adapter field \
  --checkpoint trained/model.pt --json predictions.json
```

For each epoch, VV Field takes one focused crop per labeled object plus
one extra crop per training image. `--input-size` sets the training crop
resolution, default 384, in multiples of 32 from 128 to 1024. The trainer
chooses the source regions. Omit external tiling and visibility options.
The new classifier uses the dataset categories. Review `initial_rows` and
`association` in the report to see how source classes initialized new ones.

In Python, choose a fresh output directory for each run.

```python
from volokitin_vision import load_model

source = load_model("field", checkpoint="field.pt")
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
dataset splits.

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
