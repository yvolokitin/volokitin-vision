![Volokitin Vision — four cars marked on a highway interchange](https://raw.githubusercontent.com/yvolokitin/volokitin-vision/main/assets/volokitin-vision-1280x640.jpg)

# Volokitin Vision · VV Field v0.2.0

**Volokitin Vision’s object detector for high-resolution photographs.** Find people,
vehicles and other objects in 4K and 8K images at their original resolution.
Export boxes in source pixels, draw an overlay, or fine-tune the detector on
your own classes. Once you have the weights, inference runs offline.

[Download weights · 37.8 MiB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.2.0/VV-Field-v0.2.0.pt) ·
[Standalone ZIP · 14.0 MiB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.2.0/VV-Field-v0.2.0.zip) ·
[GitHub Release](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.2.0) ·
[Hugging Face](https://huggingface.co/yuravolokitin/vv-field-coco80) ·
[Run it](#quick-start) · [Fine-tune](#train-on-your-own-classes)

**Songdo paper** · [Study results and offline verification](papers/paper01/README.md)
with the bundled VV-CarMap weights and saved RF-DETR Small predictions.
The benchmarks below describe VV Field.

| Parameters | Classes | COCO box AP | AP50 | AP75 | RTX 3090 |
|---:|---:|---:|---:|---:|---:|
| **9.84M** | **80** | **35.42** | **54.05** | **38.43** | **44.68 FPS** |

Measured on COCO val2017 at one scale. Box AP averages ten overlap thresholds
from 0.50 to 0.95 across 5,000 photos. Each photo fits in one window.
Speed uses one RTX 3090, batch size one and decoded images. Median latency
was 22.50 ms and p95 was 24.03 ms. Large photos need multiple windows.

**What changed in the v0.2.0 weights**

We continued training with four-image mosaics and kept the same network.
Box AP rose by **1.62 points** over v0.1.0 and improved in 74 of 80 classes.
We chose this checkpoint after comparing four runs on val2017.
[Results by class](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.2.0/VV-Field-v0.2.0-classes.csv) ·
[Version history and evaluation](benchmarks/fieldnext.md#results)

## Quick start

Use Python 3.11–3.13 in a fresh environment. Run these commands from the
repository root, replacing `photo.jpg` with your own image. The downloader
verifies the checksum before extracting the weights.

```bash
python -m pip install -e '.[field]'
python -m tools.fetch_field --version 0.2.0 --output field.pt
volokitin-vision predict photo.jpg \
  --adapter field --checkpoint field.pt --json boxes.json --overlay marked.jpg
```

Open `marked.jpg` to see the detections. Add `--classes person` to keep
only people. Choose new output names for each run. If you already downloaded
the `.pt`, use its path in place of `field.pt` and skip the download step.

```python
from volokitin_vision import load_model

model = load_model("field", checkpoint="field.pt")
result = model.predict("photo.jpg", classes=["person"])
result.save_overlay("people.jpg")
```

## How it handles large images

A 4K UHD photo covers **24 windows** and an 8K UHD photo covers **84**.
Each window covers up to 640 × 640 source pixels, with 64 pixels of context
on each side and padding at the image edges.
This lets the model use context across boundaries while keeping small objects
at their original pixel size.

A dedicated detail path extracts local contrast from each 4 × 4 pixel block.
It feeds the finest detection grid alongside features from a ResNet-50 trunk.
Four grids, spaced 4, 8, 16 and 32 pixels apart, predict classes, boxes and
box quality. Overlapping predictions vote on the final box coordinates.
[Network](src/volokitin_vision/detectors/field/multi.py) · [Windowing and decoding](src/volokitin_vision/detectors/field/decode.py)

## People in 4K and 8K photos

| Sample | Photos | People found / labeled | Unmatched detections | Median time per photo · M4 Max |
|---|---:|---:|---:|---:|
| UAVid · 4K | 32 | 73 / 407 | 92 | 0.42 s |
| SeaDronesSee · 4K | 45 | 76 / 172 | 101 | 0.44 s |
| 8K sample | 4 | 163 / 192 | 50 | 1.49 s |

These tests used a score above 0.25 and a minimum box overlap (IoU) of 0.50.
Timings exclude image decoding. The model often misses tiny people in aerial
views. SeaDronesSee labels swimmers, so other people can count as false
positives. One scene group accounts for 190 of the 192 provisional 8K labels.
[Full results and limits](benchmarks/fieldnext.md#high-resolution-images)

## Train on your own classes

Put full images and a COCO Detection file named `_annotations.coco.json`
in both `my_dataset/train/` and `my_dataset/valid/`. Use the same class IDs
and names in both splits and keep related scenes together.
[Dataset example](docs/backend.md#train-on-your-own-classes)

```bash
volokitin-vision train --adapter field --checkpoint field.pt \
  --dataset my_dataset --epochs 1 --batch-size 2 --output-dir trained
volokitin-vision predict photo.jpg --adapter field \
  --checkpoint trained/model.pt --json custom.json
```

One epoch checks the workflow. Evaluate on separate images before deployment.
See the Python examples for [prediction](examples/people.py) and
[fine-tuning and reloading](examples/train.py).

## Reproducibility and citation

The [Songdo study guide](papers/paper01/README.md) lists the exact source
revisions, protocols, bundled data and limits of reproduction. For VV Field,
use the [COCO results and training recipe](benchmarks/fieldnext.md). When
citing the [software](CITATION.cff), include the Git revision and, if applicable,
the model version.

[Source code · Apache-2.0](LICENSE) · [Training data and weight provenance](DATASETS.md#vv-field-coco-80-model-provenance) ·
[Backend guide](docs/backend.md) · [Benchmarks](benchmarks/README.md) · [Changelog](CHANGELOG.md)
