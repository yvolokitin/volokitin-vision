![Volokitin Vision — high-resolution object detection. Four cars marked on a highway interchange.](https://raw.githubusercontent.com/yvolokitin/volokitin-vision/main/assets/volokitin-vision-1280x640.jpg)

# Volokitin Vision

Detect people and other objects in large photographs, train on your own COCO
Detection export, and load the resulting model in a new Python process.
**[VV Field](benchmarks/field32.md)** is our standalone high-resolution
detector in the source checkout. It learns where objects are, what they are
and how closely each box fits. Its exported weights run offline.

The default **VV-HiRes Small** runs [RF-DETR Small](https://github.com/roboflow/rf-detr)
with a full-resolution image pipeline. RF-DETR predicts the classes, scores and
boxes. Volokitin Vision handles coverage, batching, coordinate restoration,
merging, dataset checks, fine-tuning, checkpoints and evaluation.

**0.4.0a1** is the first public alpha. Pin the version for reproducible runs.
The Python API, CLI options and checkpoint formats may change during the alpha.

[Install](https://github.com/yvolokitin/volokitin-vision#install) · [Detect](https://github.com/yvolokitin/volokitin-vision#detect-without-training) ·
[Training](https://github.com/yvolokitin/volokitin-vision#train-on-your-own-classes) · [Apache-2.0](https://github.com/yvolokitin/volokitin-vision/blob/main/LICENSE) ·
[Detector adapters](https://github.com/yvolokitin/volokitin-vision/blob/main/docs/adapters.md) · [Changelog](https://github.com/yvolokitin/volokitin-vision/blob/main/CHANGELOG.md) ·
[Measurements](https://github.com/yvolokitin/volokitin-vision/blob/main/experiments/hires/README.md) · [Benchmarks](https://github.com/yvolokitin/volokitin-vision/blob/main/benchmarks/README.md) ·
[Research roadmap](https://github.com/yvolokitin/volokitin-vision/blob/main/docs/hires-research.md) · [Songdo compatibility](https://github.com/yvolokitin/volokitin-vision/blob/main/docs/legacy.md)

## VV Field

The R50 variant combines subpixel detail from the input image with three
feature scales. Each prediction uses surrounding context across tile boundaries.
We initialize the trunk from an ImageNet classifier and train the detection
layers ourselves. No other detector supplies proposals or labels.

### VisDrone DET · 548 validation images, 10 classes

**VV Field Context R50 reaches 34.64 AP** with three scales and consensus.
It leads our [H2-DETR-S run](benchmarks/baselines18.md#h2-detr-s-on-visdrone2019-det-val)
by **3.65 AP**. At a single scale it trails by **0.93 AP**. All rows use
the same images and [VisDrone evaluator](benchmarks/vismetric17.md).

| Metric | VV Spatial | VV Field R18 | Context R50 · single | Context R50 · consensus | H2-DETR-S |
|---|---:|---:|---:|---:|---:|
| Inference | 1 scale | 1 scale | 1 scale | **3 scales + consensus** | Whole 640² |
| AP ↑ | 2.62 | 19.65 | 🔴 30.05 | 🟢 **34.64** | 30.99 |
| AP50 ↑ | 7.70 | 39.42 | 🟡 54.15 | 🟢 **59.81** | 53.86 |
| AP75 ↑ | 1.12 | 17.16 | 🔴 28.78 | 🟢 **34.47** | 30.07 |
| Pedestrian AP ↑ | 2.58 | 21.59 | 🟢 29.80 | 🟢 **35.60** | 26.29 |
| AR500 ↑ | 10.61 | 38.30 | 🟢 46.58 | 🟢 **50.75** | 45.47 |
| Parameters ↓ | 65,134 | 3,510,207 | 🟡 9,564,541 | 🟡 9,564,541 | 9,885,775 |
| Input pixels vs H2 ↓ | 4.1× | 7.4× | 🔴 7.4× | 🔴 35.6× | 1× |

🟢 Better · 🟡 Close · 🔴 Worse for the highlighted Field variants against
the best external value in each row. Close means within 0.5 AP or AR points,
1 percentage point for precision or recall, or 5% for size. Colors are a
reading aid. They do not measure statistical significance.

**What the extra resolution buys.** A separate diagnostic gave Context
R50 and H2 one 640×640 input and at most 300 boxes per image. Context
scored **15.18 AP** and H2 scored **30.99**. Restoring three scales while
keeping that 300-box cap raised Context to **34.51**. The advantage thus
depends on processing more pixels. Pixel counts include overlap and
padding. We have no matched speed or memory measurement.

AP summarizes precision and recall across confidence thresholds and box
overlaps, in points out of 100. AP50 and AP75 require IoU of at least
0.50 and 0.75. AR500 measures average recall with up to 500 detections per
image. H2 returned at most 300 per image in all experiments.

<details>
<summary>How the training and inference changes contributed</summary>

| VV Field on the same 548 images | One scale | Multiple views | Multiple views + consensus |
|---|---:|---:|---:|
| R18 · four views | 19.65 | 22.91 | 23.16 |
| R50 · three views | 29.73 | 33.93 | 34.12 |
| Context R50 · three views | 30.05 | 34.43 | 34.64 |

Each row uses one checkpoint. Context continues R50 training for 8,000
updates on 512×512 crops. Field results use one training run per model.
Spatial was trained from scratch and averaged over three seeds. Training
budgets, initialization and model capacity differ. See the [paired checks
on 519 images](benchmarks/field32.md#are-the-gains-stable-across-image-groups)
and the [per-class comparison](benchmarks/field32.md#visdrone-by-class).

</details>

### People at original resolution · 81 images

**General R50** learns to detect people from VisDrone and COCO. The
original R50 merges the two human classes learned on VisDrone. Each Field
column uses one checkpoint at native scale for all three datasets. The
three [external models](benchmarks/spatial-comparison.csv) use COCO weights
and 640×640 inputs per tile. The comparison uses identical frames, person labels and a 500-box limit.
AP uses all retained scores. Precision and recall use score > 0.25 and
IoU ≥ 0.50. Small AP covers boxes
under 1,024 pixels². Colors compare General R50 with the best external
value in each row.

| Dataset | Metric | Field R50 | **General R50** | RF-DETR Small | H2-DETR-S | EdgeCrafter ECDet-S |
|---|---|---:|---:|---:|---:|---:|
| Network | Parameters ↓ | 9,564,541 | 🟡 9,562,498 | 32,111,170 | 9,926,235 | 9,811,307 |
| **UAVid 4K** | AP ↑ | 6.84 | 🟢 **7.82** | 3.61 | 3.06 | 1.98 |
| 32 frames | Small AP ↑ | 6.97 | 🟢 7.86 | 3.75 | 3.43 | 2.33 |
| | Precision ↑ | 49.1% | 🟢 44.3% | 29.2% | 26.1% | 19.7% |
| | Recall ↑ | 33.9% | 🟢 42.0% | 24.8% | 19.7% | 16.5% |
| **SeaDronesSee 4K** | AP ↑ | 6.74 | 🔴 **8.85** | 20.52 | 14.42 | 20.52 |
| 45 frames | Small AP ↑ | 6.18 | 🔴 8.57 | 13.20 | 11.73 | 19.96 |
| | Precision ↑ | 25.9% | 🟡 33.2% | 33.9% | 28.0% | 28.3% |
| | Recall ↑ | 33.1% | 🔴 45.9% | 72.7% | 56.4% | 76.7% |
| **Native 8K** | AP ↑ | 47.33 | 🔴 **53.04** | 55.07 | 56.84 | 53.34 |
| 4 frames | Small AP ↑ | 18.30 | 🔴 28.62 | 24.48 | 31.87 | 30.18 |
| | Precision ↑ | 80.4% | 🟢 85.6% | 76.1% | 69.1% | 68.6% |
| | Recall ↑ | 79.2% | 🔴 83.3% | 82.8% | 83.9% | 84.4% |

General R50 found **160 of 192 people with 27 false positives** on 8K,
up from 152 with 37 false positives for R50 and 147 with 94 for R18.
One group accounts for 190 of the 192 labels. On UAVid General R50 found just
**23 of 127** people shorter than 12 pixels. SeaDronesSee measures swimmers.
These are development results. In the [wider RF-DETR input sweep](benchmarks/baselines18.md),
its best AP was 4.91 on UAVid, 21.69 on SeaDronesSee and 56.92 on 8K.
Training and input budgets differ. These tests establish no overall ranking.

#### All 81 frames pooled · 771 people

This diagnostic ranks all detections together. It depends on scene mix and
score calibration between domains. The table shows the strongest RF-DETR Small
input by pooled AP. [All seven configurations](benchmarks/field32-pooled.csv)
use the same 81 images and the same final box limit.

| Metric | **General R50** | RF-DETR Small 1024 | H2-DETR-S 640 | ECDet-S 640 |
|---|---:|---:|---:|---:|
| AP ↑ | 🟡 **18.91** | 18.42 | 17.63 | 17.41 |
| AP50 ↑ | 🟢 **43.67** | 40.64 | 34.14 | 35.78 |
| AP75 ↑ | 🔴 14.19 | 14.42 | 14.76 | 14.37 |
| Small AP ↑ | 🟢 **8.36** | 7.49 | 5.49 | 5.47 |
| Precision ↑ | 🟢 **50.6%** | 45.5% | 38.1% | 34.6% |
| Recall ↑ | 🔴 53.2% | 55.4% | 43.8% | 46.8% |
| Correct / extra / missed | 410 / 401 / 361 | 427 / 511 / 344 | 338 / 548 / 433 | 361 / 682 / 410 |

General produced **110 fewer false positives** than RF-DETR Small 1024
and missed **17 more people**. The AP difference was +0.496 points with
a [95% group bootstrap interval](benchmarks/field32.md#sensitivity-to-the-mix-of-scenes)
of −3.42 to +2.56. Neither model has a reliable overall lead on this sample.

Use the **current checkout** and a trusted local Field checkpoint. The
published alpha predates this model. Research weights stay outside Git.

```bash
python -m pip install '.[field]'
volokitin-vision predict photo.jpg --adapter field --checkpoint model.pt \
  --json boxes.json --overlay marked.jpg
```

[Training, export and evaluation](benchmarks/field32.md) ·
[Per-class AP](benchmarks/field32-vis.csv) ·
[4K and 8K counts](benchmarks/field32-native.csv) ·
[CPU optimization](benchmarks/field32_cpu.md) ·
[Field Lab](benchmarks/fieldlab.md)

<details>
<summary>Earlier compact detector · VV Spatial vs other detectors</summary>

## VV Spatial vs other detectors

**VV Spatial** is our earlier compact detector. You can [train it from scratch, fine-tune it and run inference](https://github.com/yvolokitin/volokitin-vision#native-detector-development)
with PyTorch. The single-class model has **0.66% of the parameters** of EdgeCrafter ECDet-S,
the smallest reference below. Its precision and recall trail all three references
on these development images. For pretrained detection, start with RF-DETR Small.

### People in 4K and 8K

🟢 Better · 🟡 Close · 🔴 Worse for VV Spatial against the best reference per metric.
Arrows show the preferred direction. “Close” means within 0.5 AP or AR points,
1 percentage point for precision or recall, or 5% for parameter count.
These are visual guides only.

| Dataset | Metric | **VV Spatial** | RF-DETR Small | H2-DETR-S | EdgeCrafter ECDet-S |
|---|---|---:|---:|---:|---:|
| Model size | Parameters ↓ | 🟢 **64,837** | 32,111,170 | 9,926,235 | 9,811,307 |
| **UAVid 4K** | AP ↑ | 🔴 0.417 | 3.610 | 3.057 | 1.984 |
| 32 frames | Small AP ↑ | 🔴 0.418 | 3.754 | 3.428 | 2.333 |
| | Precision ↑ | 🔴 2.5% | 29.2% | 26.1% | 19.7% |
| | Recall ↑ | 🔴 15.0% | 24.8% | 19.7% | 16.5% |
| **SeaDronesSee 4K** | AP ↑ | 🔴 0.425 | 20.524 | 14.419 | 20.524 |
| 45 frames | Small AP ↑ | 🔴 3.330 | 13.198 | 11.726 | 19.957 |
| | Precision ↑ | 🔴 1.2% | 33.9% | 28.0% | 28.3% |
| | Recall ↑ | 🔴 43.4% | 72.7% | 56.4% | 76.7% |
| **Native 8K** | AP ↑ | 🔴 0.037 | 55.067 | 56.838 | 53.336 |
| 4 frames | Small AP ↑ | 🔴 0.107 | 24.480 | 31.869 | 30.182 |
| | Precision ↑ | 🔴 1.1% | 76.1% | 69.1% | 68.6% |
| | Recall ↑ | 🔴 4.9% | 82.8% | 83.9% | 84.4% |

- **Precision** is the share of returned boxes that match a label. **Recall** is the share of labels found.
  Both use score > 0.25 and IoU ≥ 0.50. SeaDronesSee labels swimmers.
- **AP** (average precision) summarizes precision and recall across confidence thresholds
  and box overlaps (IoU 0.50–0.95), in points out of 100. **Small AP** covers boxes under
  1,024 square pixels in the original image. All 40 small 8K labels came from one scene.
- **Training and compute differ.** The three COCO models use 640² inputs per tile.
  VV Spatial reads original pixels. We fine-tuned it from VisDrone on five UAVid or
  50 SeaDronesSee frames and averaged each metric over three seeds. The 8K rows use the
  SeaDronesSee weights. On the same 8K images, the UAVid weights reached 0.220 AP,
  0.360 small AP, 9.8% precision and 1.4% recall.
  We omit speed and memory comparisons because the runs used different devices.

[Per-run metrics and counts (CSV)](https://github.com/yvolokitin/volokitin-vision/blob/main/benchmarks/spatial-comparison.csv) ·
[VV Spatial training](https://github.com/yvolokitin/volokitin-vision/blob/main/benchmarks/pilot17.md) ·
[Reference models and evaluation](https://github.com/yvolokitin/volokitin-vision/blob/main/benchmarks/baselines18.md)

### VisDrone validation · 548 images, 10 classes

H2-DETR-S was the only external model we evaluated with a VisDrone checkpoint.
VV Spatial trained from scratch (mean of three seeds). H2-DETR-S used a pretrained backbone.

| Detector | Parameters ↓ | AP ↑ | AP50 ↑ | AP75 ↑ | Pedestrian AP ↑ | AR500 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **VV Spatial** | 🟢 65,134 | 🔴 2.623 | 🔴 7.699 | 🔴 1.122 | 🔴 2.581 | 🔴 10.614 |
| H2-DETR-S | 9,885,775 | 30.985 | 53.857 | 30.065 | 26.295 | 45.468 |

The [VisDrone evaluator](https://github.com/yvolokitin/volokitin-vision/blob/main/benchmarks/vismetric17.md)
measures AP50 and AP75 at IoU 0.50 and 0.75. AR500 is average recall with up to 500 detections per image.

</details>

## Install

Use Python 3.11–3.13. For inference on macOS or Linux, start in a clean environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'volokitin-vision[rfdetr]==0.4.0a1'
volokitin-vision doctor
volokitin-vision --help
volokitin-vision classes
```

| Install with `python -m pip install` | Features |
| --- | --- |
| `volokitin-vision==0.4.0a1` | Offline classes, image geometry, tiling, COCO validation, metrics and custom adapters. Only NumPy and Pillow are required. |
| `'volokitin-vision[rfdetr]==0.4.0a1'` | Pretrained RF-DETR Small inference and evaluation. |
| `'volokitin-vision[train]==0.4.0a1'` | RF-DETR inference and fine-tuning. Install this extra before the training example below. |
| `'volokitin-vision[detail]==0.4.0a1'` | PyTorch for native detectors. The current source checkout adds VV Spatial. |
| `'volokitin-vision[legacy]==0.4.0a1'` | OpenCV dependency for historical scripts in the source checkout. |

The command also works as `python -m volokitin_vision`. For scripts written
against the development checkout, replace the leading `vv` with
`volokitin-vision` or see the [compatibility instructions](https://github.com/yvolokitin/volokitin-vision/blob/main/docs/legacy.md).
The unrelated [vv project](https://pypi.org/project/vv/) installs a command of that name.
This wheel installs only `volokitin-vision`.

On Linux with an NVIDIA GPU install a [matching PyTorch and torchvision build](https://pytorch.org/get-started/locally/)
before installing the extras. Use `--device auto` to prefer CUDA, then MPS,
then CPU. An explicitly requested unavailable device raises an error.
Use `--device mps` on an Apple Silicon Mac or
`CUDA_VISIBLE_DEVICES=0 volokitin-vision predict street_4k.jpg --device cuda --classes person --json people.json`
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
CLI predictions go to stdout as JSON and logs to stderr. Use `--json -` for
stdout or `--json FILE` for a file and a JSON response giving its path.
Use `--image-id` together with `--coco`. Output paths are checked before model
loading, including aliases of existing inputs. Files are staged privately
on the target filesystem and each is published atomically using a hard link.
Use a filesystem that supports hard links. Normal file permissions apply
(0644 with umask 022). A race or interruption between publications may leave
a subset of complete files. If rendering an overlay fails after inference,
the command reports a failure and keeps the published JSON and COCO results.
SIGTERM and SIGHUP with default handlers allow normal cleanup. SIGKILL can
leave temporary files. Use explicitly converted 8-bit inputs. High-bit
depth integer and floating point samples are rejected before RGB conversion
where Pillow exposes their original depth. Prefer a path when in doubt.
A previously decoded Pillow RGB image may already have lost this information.

```bash
volokitin-vision predict street_4k.jpg --classes person --json people.json --overlay people.jpg
volokitin-vision predict street_8k.jpg --classes person bicycle car --batch-size 4 \
  --tile-size 1024 --overlap 192 --score 0.25 --iou 0.5 \
  --json scene.json --overlay scene.jpg --coco results.json --image-id 8
volokitin-vision predict street_4k.jpg --mode whole --input-size 960 --json whole.json
volokitin-vision predict street_4k.jpg --classes person --mode context --overlay people-context.jpg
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
  Quote multi-word CLI names such as `"traffic light"`. Use `volokitin-vision classes` offline.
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
  Unobserved gaps, occlusion and dense overlapping people can still produce
  incorrect joins or duplicates. Compare `--mode whole --input-size 960` on
  close-ups.
- The experimental `--mode context` targets large people crossing tile boundaries. A separate
  full-frame pass at the same network input size can confirm fragments or
  distinguish neighbors. It contributes no extra output boxes. A single
  full-frame window needs no second pass. Overlapping or nested people
  can still merge if the overview misses them. The overview costs an extra
  batch. An out-of-memory error on that batch alone triggers a warning
  and falls back to tiled inference. Check `stats.mode`, `stats.fallback`
  and [measurements and limitations](https://github.com/yvolokitin/volokitin-vision/blob/main/benchmarks/pilot07.md).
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
volokitin-vision train --dataset my_dataset --epochs 1 --batch-size 2 --output-dir my_run
volokitin-vision classes --checkpoint my_run/model.pt
volokitin-vision predict unseen_8k.jpg --checkpoint my_run/model.pt --json predictions.json --overlay custom.jpg
volokitin-vision evaluate --checkpoint my_run/model.pt --dataset my_dataset --match-iou 0.5 --json metrics.json
```

The Python equivalent below uses a new output directory. The two example
files in [examples](https://github.com/yvolokitin/volokitin-vision/tree/main/examples) can also be run directly.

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
and measure ≥1 px per side both at source and after resizing to the network
input. Tune `--min-visibility` and the source-pixel `--min-side` for your
data. Excluded regions are filled with neutral gray except where a retained
box overlaps. Inspect the excluded IDs, visibility and masks in
`tiles/manifest.json`. If an eligible object is lost across the entire grid,
the trainer adds a crop containing it in full and skips otherwise negative
windows that mask it. See [coverage and exceptions](https://github.com/yvolokitin/volokitin-vision/blob/main/docs/training-tiles.md).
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
settings and versions. The current checkout writes RF checkpoints in
`vv-hires/2` with mandatory input and tiling settings. It still loads
`vv-hires/1` checkpoints. Older readers only supporting v1 cannot open v2.
Keep `config.json` and `report.json` for provenance.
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
candidate limits still apply. AP uses all scores above zero. TP, FP and FN
use `--score` (default 0.25), including when `--ap` is set. The JSON reports
these thresholds in `average_precision.score_exclusive` and `score_exclusive`.
In `tiled` and `context`, only candidates above 0.25 can change seam geometry.
The detector supplies candidates above `min(score, 0.25)`. Lower scores
participate in ordinary NMS, then the requested output threshold applies.
For fixed candidate scores this keeps the AP sweep consistent with a direct
prediction at the deployment threshold. This evaluator accepts standard
non-crowd boxes. Use the official evaluator for each public benchmark.
A one-epoch run tests the workflow. Measure accuracy on independent scenes.

## Native detector development

**VV Spatial** is a source-checkout research model. It reads a full image,
processes bounded blocks of original pixels and learns classes and box
geometry in separate heads. It supports training from scratch or from a
local, trusted Spatial checkpoint. No trained weights ship with the project.
Use pretrained RF-DETR Small for the default person workflow.

```bash
python -m pip install -e '.[detail]'
volokitin-vision train --adapter spatial --dataset my_dataset --output-dir spatial_run --epochs 1 --lr 0.002
volokitin-vision predict example.png --adapter spatial --checkpoint spatial_run/model.pt --json detections.json
volokitin-vision train --adapter spatial --checkpoint spatial_run/model.pt --dataset another_dataset --output-dir transfer_run
```

In Python, load `load_model("spatial", checkpoint="spatial_run/model.pt")`.
The checkpoint carries the class map. Transfer keeps matching class names
and reinitializes new outputs. The optimizer starts a new run. The example
checks the workflow. See [training and evaluation](https://github.com/yvolokitin/volokitin-vision/blob/main/benchmarks/pilot17.md)
for the separate research protocol and limitations.

The built-in `detail` adapter is experimental and has no pretrained weights.
Its pilot failed the full-frame quality check. Start on **small** images
with well-separated object centers. Full-frame gradients are memory-intensive
and the head can represent one center per class per 8 × 8 cell.

```bash
python -m pip install 'volokitin-vision[detail]==0.4.0a1'
volokitin-vision train --adapter detail --dataset small_dataset --tile-size 128 --output-dir native_run
volokitin-vision predict example.png --adapter detail --mode native --checkpoint native_run/model.pt
```

[Adapter registration and checkpoint ownership](https://github.com/yvolokitin/volokitin-vision/blob/main/docs/adapters.md) cover
installed plugins and Python factories. [The locked diagnostic](https://github.com/yvolokitin/volokitin-vision/blob/main/benchmarks/decision.md)
defines the evidence needed before the next routing study.

## Development

Run these commands from a [source checkout](https://github.com/yvolokitin/volokitin-vision) in a fresh environment.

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

The library lives in [src/volokitin_vision](https://github.com/yvolokitin/volokitin-vision/tree/main/src/volokitin_vision). The
checkout also contains [vv](https://github.com/yvolokitin/volokitin-vision/tree/main/vv) for historical Songdo commands, original
algorithms and model export. This code and VV-CarMap are source-only. D-FINE is [planned](https://github.com/yvolokitin/volokitin-vision/blob/main/src/volokitin_vision/detectors/dfine/README.md).
The [paper directory](https://github.com/yvolokitin/volokitin-vision/blob/main/papers/paper01/README.md) only describes reproducibility.
See [dataset provenance](https://github.com/yvolokitin/volokitin-vision/blob/main/DATASETS.md) and [the legacy guide](https://github.com/yvolokitin/volokitin-vision/blob/main/docs/legacy.md).
