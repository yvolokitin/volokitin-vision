# Volokitin Vision

Detect people and other objects in large photographs, train on your own COCO
Detection export, and load the resulting model in a new Python process.
**VV-HiRes Small runs [RF-DETR Small](https://github.com/roboflow/rf-detr)**
with a full-resolution image pipeline. RF-DETR predicts the classes, scores and
boxes. Volokitin Vision handles coverage, batching, coordinate restoration,
merging, dataset checks, fine-tuning, checkpoints and evaluation.

[Apache-2.0](LICENSE) · [Training](#train-on-your-own-classes) · [Measurements](experiments/hires/README.md) ·
[Benchmarks](benchmarks/README.md) · [Research roadmap](docs/hires-research.md) ·
[Songdo compatibility](docs/legacy.md)

To reproduce the earlier car detection experiments, start with
[Pilot 01](experiments/pilot01/README.md) for grid baselines,
[Pilot 02](experiments/pilot02/README.md) for dynamic windows,
[Pilot 03](experiments/pilot03/README.md) for held-out frames at previously seen locations or
[Pilots 04 and 04b](experiments/pilot04/README.md) for the fallback grid.
In those car experiments one Mac session reached 2.078×. On a
[3090](experiments/rtx/README.md) the same candidate achieved 1.507×.
The 2× target remains unmet on that GPU.
See [Pilot 07](benchmarks/pilot07.md) for person detection across grid
offsets, native 4K and 8K frames, and the full-frame routing baseline.

## Install

Use Python 3.11–3.13. The full local workflow was exercised with Python 3.12
on Apple Silicon. From the checkout on macOS or Linux run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[train]'
vv doctor
vv --help
vv classes
```

For inference alone use `python -m pip install '.[rfdetr]'`. For geometry, COCO
validation and offline tests use `python -m pip install .`. On Linux with an
NVIDIA GPU install a [matching PyTorch and torchvision build](https://pytorch.org/get-started/locally/)
before installing the extras. Use `--device auto` to prefer CUDA, then MPS,
then CPU. An explicitly requested unavailable device raises an error.
Use `--device mps` on an Apple Silicon Mac or
`CUDA_VISIBLE_DEVICES=0 vv predict street_4k.jpg --device cuda --classes person --json people.json`
on a single RTX 3090.

By default RF-DETR downloads its official Small COCO weights on first use.
Set `RF_HOME` to a directory containing `rf-detr-small.pth` to use that cache.
You can also pass `--weights /path/to/rf-detr-small.pth` or
`VVHiResSmall(weights="rf-detr-small.pth")`. Supply only trusted local files.
With `HF_HUB_OFFLINE=1`, supply a local file or populate the RF-DETR
cache first. For a trained VV model use `--checkpoint` or `from_checkpoint`.

## Detect without training

Place your own files at the example paths or use absolute paths. The package
does not include images or weights. Use **new** output filenames each time.
CLI predictions go to stdout as JSON and logs to stderr. With `--json` the
JSON response gives the saved path. Output paths are checked before model
loading, including aliases of existing inputs. Files are staged privately
on the target filesystem and each is published atomically using a hard link.
Use a filesystem that supports hard links. Normal file permissions apply
(0644 with umask 022). A race or interruption between publications may leave
a subset of complete files. Use explicitly converted 8-bit inputs. High-bit
depth integer and floating point samples are rejected before RGB conversion
where Pillow exposes their original depth.

```bash
vv predict street_4k.jpg --classes person --json people.json --overlay people.jpg
vv predict street_8k.jpg --classes person bicycle car --batch-size 4 \
  --tile-size 1024 --overlap 192 --score 0.25 --iou 0.5 \
  --json scene.json --overlay scene.jpg --coco results.json --image-id 8
vv predict street_4k.jpg --mode whole --input-size 960 --json whole.json
vv predict street_4k.jpg --classes person --mode context --overlay people-context.jpg
```

```python
from volokitin_vision import VVHiResSmall

model = VVHiResSmall(pretrained=True, device="auto")
people = model.predict("street_4k.jpg", classes=["person"])
scene = model.predict("street_8k.jpg", classes=["person", "bicycle", "car"])
everything = model.predict("street_4k.jpg")
people.save_json("api-people.json")
scene.save_overlay("api-scene.jpg")
scene.save_coco("api-results.json", image_id=8)
```

- `classes=None` keeps all supported classes. The COCO map contains 80 names.
  An empty list, a single string or an unknown name raises `ValueError`.
  Quote multi-word CLI names such as `"traffic light"`. Use `vv classes` offline.
- Coordinates are absolute xyxy pixel edges after EXIF orientation. Right and
  bottom are exclusive. JSON includes backend, version, device, width, height,
  package version, weight hash, rejection counters, stage timings in milliseconds, window origins, class name, dataset category ID
  and score. COCO results use xywh with `width = x2 - x1`, `height = y2 - y1`.
- The default grid crops the original before resizing. A 1024-pixel tile with
  192 pixels of minimum overlap gives 15 windows at 4K and 45 at 8K in either
  orientation. Edge windows align to the final pixel. Short axes stay short.
  The detector resizes each crop to 512² and returns crop pixels. Only the
  crop offset is added. `--input-size` must be a positive multiple of 32.
- Batch size defaults to four. Memory pressure retries smaller batches and
  records the change. A one-image failure propagates. The decoded RGB frame
  must fit in host memory. Scores must exceed `--score`.
- The default `tiled` mode matches same-class observations that agree inside the
  shared part of overlapping windows (visible IoU ≥ 0.65). A partial view
  can yield to a larger one even at higher confidence. Aligned opposite
  cuts can form a single box across tiles (`tile_id=-1`, contributing tile
  IDs under `stats.joins`). Greedy same-class NMS suppresses IoU above `--iou`.
- Try `--mode context` when large people cross tile boundaries. A separate
  full-frame pass at the same network input size can confirm fragments or
  distinguish neighbors. It contributes no extra output boxes. A single
  full-frame window needs no second pass. Overlapping or nested people
  can still merge if the overview misses them. The overview costs an extra
  batch. See [measurements and limitations](benchmarks/pilot07.md).
- For the original grid policy use `mode="tiled", merger=volokitin_vision.tiling.nms`
  in Python. This also lets you reproduce earlier checkpoint evaluations.

## Train on your own classes

Prepare two **full-image** COCO splits before running the command.

```text
my_dataset/
  train/
    _annotations.coco.json
    block-a.jpg
  valid/
    _annotations.coco.json
    block-b.jpg
```

A minimal training JSON looks like this. Use a different photograph and its
annotations for validation. Keep the same categories in both files.

```json
{
  "categories": [{"id": 7, "name": "worker"}, {"id": 42, "name": "cart"}],
  "images": [{"id": 8, "file_name": "block-a.jpg", "width": 3840, "height": 2160, "group_id": "site-a"}],
  "annotations": [{"id": 1, "image_id": 8, "category_id": 42, "bbox": [53, 78, 41, 90]}]
}
```

Use split-relative image paths, upright dimensions and at least one pixel per side in xywh
boxes inside each frame. Category IDs are nonnegative integers. Label **all**
targets. Images with no annotations are valid negatives. The training split
needs a positive example. Crowd and ignore flags are rejected. The loader
rejects matching RGB pixels and shared `group_id`, `sequence_id` or `video_id`
across splits. Keep related captures together yourself, including re-encodes
the pixel check cannot identify. Use COCO Detection from AnnotateIt if it
matches this schema. A native AnnotateIt export was unavailable for validation.

```bash
vv train --dataset my_dataset --epochs 1 --batch-size 2 --output-dir my_run
vv classes --checkpoint my_run/model.pt
vv predict unseen_8k.jpg --checkpoint my_run/model.pt --json predictions.json --overlay custom.jpg
vv evaluate --checkpoint my_run/model.pt --dataset my_dataset --match-iou 0.5 --json metrics.json
```

The Python equivalent below uses a new output directory. The two example
files in [examples](examples) can also be run directly.

```python
from volokitin_vision import VVHiResSmall

model = VVHiResSmall(pretrained=True, device="auto")
run = model.train(dataset="my_dataset", epochs=1, output_dir="api-run")
restored = VVHiResSmall.from_checkpoint(run.checkpoint, device="auto")
result = restored.predict("unseen_8k.jpg")
result.save_json("api-predictions.json")
```

RF-DETR training makes lossless PNG tiles on train only. Validation uses
full images. A visible fragment must retain ≥25% of the original box area
and measure ≥1 px per side. Tune `--min-visibility` and `--min-side` for your
data. Excluded regions are filled with neutral gray except where a retained
box overlaps. Inspect the excluded IDs, visibility and masks in
`tiles/manifest.json`. If an eligible object is lost across the entire grid,
the trainer adds a crop containing it in full and skips otherwise negative
windows that mask it. See [coverage and exceptions](docs/training-tiles.md).
Sorted dataset IDs map to contiguous head
indices, e.g. 7 → 0 and 42 → 1. One extra logit is reserved. The COCO head
uses sparse indices, including person 1 and car 3.

The single-device trainer copies the base model, freezes the backbone, resets
the primary and proposal classifiers and updates the decoder and heads with
RF-DETR's own matching and loss functions. It defaults to 512² inputs, AdamW,
gradient clipping, seed 42 and a default learning rate of 0.0001. It saves the
last epoch. `run.model` holds the trained copy. The starting object stays
unchanged. Use a **new output directory** per run.

`model.pt` is self-contained with the full state dict, class map, base hash,
settings and versions. Keep `config.json` and `report.json` for provenance.
Loading uses a fresh architecture with starter weights disabled, followed by
strict parameter restoration. Initialization warnings about random weights
can appear before the state is loaded. A missing or incompatible checkpoint
fails. Prediction and evaluation inherit tile size, overlap and detector input
size from the saved RF settings. Explicit changes emit a warning. A seed fixes
sampling and initialization but cannot guarantee bit-identical MPS training.
Failed runs are staged privately so the requested output path can be retried.
Training resume and optimizer restoration are outside this format.

Evaluation matches score-sorted predictions to unused objects of the same
class at IoU ≥ 0.5 by default on merged, full validation frames. It outputs
TP, FP, FN, precision and recall per class. Undefined ratios are `null`.
Add `--ap` to measure 101-point AP at IoU 0.50–0.95, AP50, small area
(<1024 source px²) and height strata for the evaluated classes. AP uses the
top 500 merged detections per frame across classes by default. Per-input
candidate limits still apply. The score floor defaults to zero with `--ap`.
In `tiled` and `context`, only candidates above 0.25 can change seam geometry.
The detector supplies candidates above `min(score, 0.25)`. Lower scores
participate in ordinary NMS, then the requested output threshold applies.
For fixed candidate scores this keeps the AP sweep consistent with a direct
prediction at the deployment threshold. This evaluator accepts standard
non-crowd boxes. Use the official evaluator for each public benchmark.
A one-epoch run tests the workflow. Measure accuracy on independent scenes.

## Native detector development

The built-in `detail` adapter is experimental and has no pretrained weights.
Its pilot failed the full-frame quality check. Start on **small** images
with well-separated object centers. Full-frame gradients are memory-intensive
and the head can represent one center per class per 8 × 8 cell.

```bash
python -m pip install '.[detail]'
vv train --adapter detail --dataset small_dataset --tile-size 128 --output-dir native_run
vv predict example.png --adapter detail --mode native --checkpoint native_run/model.pt
```

[Adapter registration and checkpoint ownership](docs/adapters.md) cover
installed plugins and Python factories. [The locked diagnostic](benchmarks/decision.md)
defines the evidence needed before the next routing study.

## Development

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m pip wheel --no-deps . -w dist
```

The fast tests run offline. To include real training and a fresh-process
round trip with a small local dataset, install the training extra and set

```bash
VV_INTEGRATION=1 VV_WEIGHTS="$RF_HOME/rf-detr-small.pth" VV_DATASET=my_dataset \
  python -m unittest discover -s tests -p test_hires_integration.py -v
```

The library lives in [src/volokitin_vision](src/volokitin_vision). The
independent [vv](vv) package retains Songdo commands, original algorithms and
model export entry points. D-FINE is [planned](src/volokitin_vision/detectors/dfine/README.md).
The [paper directory](papers/paper01/README.md) only describes reproducibility.
See [dataset provenance](DATASETS.md) and [the legacy guide](docs/legacy.md).
