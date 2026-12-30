![Volokitin Vision — four cars marked on a highway interchange](assets/volokitin-vision-1280x640.jpg)

# Volokitin Vision · VV Field v0.5.0

**COCO-80 Research Preview · 40.93 box AP · 5.90 million parameters · Apache-2.0**

VV Field detects people, vehicles and other objects in photographs. It runs
locally, returns boxes in the original image coordinates and supports
fine-tuning on your own classes.

**[Download v0.5.0 · 22.4 MB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.zip)** ·
[Weights](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.pt) ·
[Release and checksums](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0) ·
[Model card](docs/releases/field-0.5.0/MODEL-CARD.md) ·
[Инструкция на русском](docs/releases/field-0.5.0/README-RU.md)

**Should you switch?** On 5,000 COCO validation images, v0.5.0 improved
box AP by 0.156 points. At the default score cutoff of 0.25 it returned
**5,485 fewer false boxes and 328 fewer true detections**. If missed objects
are costly, compare both checkpoints on your own scenes. The Field
downloader still defaults to v0.4.0.

[Quick start](#quick-start) · [Compare results](#coco-results) ·
[4K and 8K](#people-in-4k-and-8k-images) · [Training](#train-on-your-own-classes) ·
[Research](#research-in-the-current-checkout) · [Songdo paper](papers/paper01/README.md)

## Quick start

Use a fresh Python 3.11–3.13 environment and your own `photo.jpg`. Choose
one installation path. Both give you the same Field checkpoint.

### From the v0.5.0 bundle

Extract the [release ZIP](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.zip)
and open a terminal in the extracted folder. The ZIP contains the wheel,
source distribution, weights, measurements and instructions. Pip installs
dependencies such as PyTorch and torchvision. See the [offline instructions](docs/package/README.md)
if you already have the dependency wheels.

```bash
python -m pip install "./volokitin_vision-0.5.0-py3-none-any.whl[field]"
```

### From the repository

From the root of this checkout, install the package and ask the
[downloader](tools/fetch_field.py) for the new weights. It checks SHA-256
before writing a new file. Repeat the install step after updating an
editable checkout to refresh the package metadata.

```bash
python -m pip install -e ".[field]"
python -m tools.fetch_field --version 0.5.0 --output VV-Field-v0.5.0.pt
```

GitHub's automatic **Source code** downloads for the model tag contain the
base revision. For the tested v0.5.0 package, use the named bundle above or
the [wheel](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/volokitin_vision-0.5.0-py3-none-any.whl)
with the [checkpoint](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.pt).

### Predict

```bash
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.5.0.pt --json result.json --overlay result.jpg
```

Open `result.jpg` to see the detections. Use fresh output filenames.
Keep `--adapter field` because the CLI defaults to RF-DETR Small.
You can also select `--device cuda` or `--device mps` on supported hardware.

### Python API

```python
from volokitin_vision import load_model

model = load_model("field", device="cpu", checkpoint="VV-Field-v0.5.0.pt")
assert model.adapter.version == "0.5.0"
people = model.predict("photo.jpg", classes=["person"])
people.save_overlay("people.jpg")
people.save_coco("people.coco.json", image_id=1)
```

The adapter identifies the published checkpoint by its exact digest.
`volokitin-vision --version` reports the installed Python package version.
For more examples, see the [API guide](docs/backend.md) and
[command reference](docs/commands.md).

The [photo example](examples/people.py) and [training example](examples/train.py)
read `field.pt`. To use the preview in those scripts, run the following
in the repository root with the downloaded file and a fresh output name.

```bash
python -m tools.fetch_field --version 0.5.0 --archive VV-Field-v0.5.0.pt --output field.pt
```

## Which model should I use?

| Model | Choose it for | Availability |
|---|---|---|
| **[VV Field v0.5.0](docs/releases/field-0.5.0/README.md)** | Whole-image detection with better overall COCO ranking. Check recall at your operating threshold. | Explicit `--version 0.5.0` or the release bundle |
| **[VV Field v0.4.0](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.4.0)** | Existing workflows, a reference for migration, or the runnable ZIP | Default Field download |
| [E60](docs/backend.md#local-e60-preview) | Separate B2 research model with 44.82 AP and different speed and recall trade-offs | Local E60 weights required. Its preview identifier is `0.5.0a1`. |
| [VV Origin](docs/research/origin.md) | Experiments on training from scratch | Research only |

### Select the v0.5.0 checkpoint

For a direct comparison, keep the files side by side. From the repository
root, get v0.4.0 with `python -m tools.fetch_field --output VV-Field-v0.4.0.pt`.
Switch the path passed to `--checkpoint`. The [quick start](#quick-start)
uses v0.5.0 explicitly. The [browser demo](https://yuravolokitin-vv-field.static.hf.space/)
is distributed separately.

### Standalone ZIP

The older [v0.4.0 app and weights](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.zip)
run directly from the ZIP with compatible dependencies installed. The
v0.5.0 bundle uses the extract-and-install steps above.

```bash
python -m pip install "torch>=2.6" "torchvision>=0.21" "Pillow>=10.1,<14" "numpy>=1.26,<3"
python -I VV-Field-v0.4.0.zip verify
python -I VV-Field-v0.4.0.zip predict photo.jpg --output result
```

Check the [v0.4.0 file hashes](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/SHA256SUMS)
before running the app. It writes `overlay.jpg`, `predictions.json` and
`summary.json` to a new directory. [v0.4.0 weights](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.pt)
are also available on [Hugging Face](https://huggingface.co/yuravolokitin/vv-field-coco80/tree/f362238c60880c22f2bf9c29e63ff21e7066fb7a).

## COCO results

Both checkpoints ran on the **same 5,000 COCO val2017 images** on an RTX
3090. Each image supplied one 640 × 640 view, with up to 100 detections
across all classes. COCO AP uses the full ranked output and averages
across IoU thresholds 0.50–0.95. Scores use a 0–100 scale.

| VV Field | Parameters | Box AP | AP50 | AP75 | Small | Medium | Large |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **v0.5.0** | 5,903,772 | **40.929** | **59.137** | **43.384** | **20.855** | **44.478** | **57.498** |
| v0.4.0 | 5,903,772 | 40.773 | 58.934 | 43.165 | 20.800 | 44.358 | 57.143 |
| Change in points | — | +0.156 | +0.202 | +0.219 | +0.056 | +0.120 | +0.354 |

Differences use unrounded scores. **11 of the 12 COCO metrics increased.**
Small-object recall fell from 35.680 to 35.502. The 95% paired bootstrap
interval for the AP change was +0.055 to +0.247 points. For small-object
AP it crossed zero (−0.300 to +0.429).

At `score > 0.25` and IoU ≥ 0.50, the trade-off looks different.

| On the same validation images | v0.4.0 | v0.5.0 | Change |
|---|---:|---:|---:|
| True detections | 26,760 | 26,432 | −328 |
| False boxes | 48,018 | 42,533 | −5,485 |
| Images with a false box | 4,138 | 4,027 | −111 |
| Matches with both sides 20–30 px | 514 | 498 | −16 |

AP rose for 53 classes. In 39 of those classes, v0.5.0 still found fewer
objects at 0.25. At a matched budget of 500 false boxes it found 343 more
objects, but errors affected 19 more images. Both models exceeded the
target budgets when applying thresholds calibrated on a different set.

[Full comparison and limitations](docs/releases/field-0.5.0/README.md) ·
[12 metrics](docs/releases/field-0.5.0/VV-Field-v0.5.0-comparison.csv) ·
[80 classes](docs/releases/field-0.5.0/VV-Field-v0.5.0-classes.csv) ·
[Five operating points](docs/releases/field-0.5.0/VV-Field-v0.5.0-points.csv)

<details>
<summary>Earlier comparison · v0.2.0 to v0.4.0</summary>

| VV Field | Parameters | Box AP | AP50 | AP75 | Small | Medium | Large |
|:--|--:|--:|--:|--:|--:|--:|--:|
| v0.4.0 | 5.90M | 40.77 | 58.94 | 43.16 | 20.80 | 44.37 | 57.15 |
| [v0.2.0](benchmarks/fieldnext.md#results) | 9.84M | 35.42 | 54.05 | 38.43 | 19.31 | 39.49 | 46.23 |

The original comparison reported +5.36 AP from unrounded scores, with
a paired 95% image bootstrap interval of +4.87 to +6.01 points. AP rose
for 76 of 80 classes. The architecture, training and preprocessing all
changed. For example, v0.2.0 added a 64-pixel border on each side.
The v0.4.0 measurements in this historical table differ slightly from
the new paired run. Use the baseline within each table.

[Original metrics](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-metrics.json) ·
[Class scores](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-classes.csv) ·
[Original comparison](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-comparison.csv)

</details>

### How the detector works

The two releases share four feature maps at strides of 4, 8, 16 and 32
pixels. A local RGB contrast path feeds the finest map. The
[feature maps](src/volokitin_vision/detectors/field/v04/model.py) exchange
information in both directions. Each detection head predicts class scores
and a distance distribution for each box edge.

The [ImageNet-initialized HGNetv2-B1](https://huggingface.co/timm/hgnetv2_b1.ssld_stage2_ft_in1k/tree/ec7014d7f1d0dd1ea2bf3012bc51dc95c5919fd2)
feature extractor accounts for 2,197,004 of the 5,903,772 parameters.
The v0.4.0 model trained for 100 epochs on 115,753 COCO train2017 images
with a global batch size of 32 across four RTX 3090s. The v0.5.0
update fine-tuned 815,728 parameters in the four detection heads for eight
epochs on 102,415 images. It alternated original and reduced-contrast
inputs with additional supervision from the parent on the original
image. The feature extractor and normalization statistics stayed fixed.
See [model provenance](DATASETS.md#vv-field-v050).

## People in 4K and 8K images

A 24-pixel person in a 3,840-pixel-wide frame shrinks to 4 pixels at
640. In a 7,680-pixel-wide frame the same person shrinks to 2 pixels.
Experimental `--mode tiled` adds overlapping crops at original resolution.
The [resolution study](docs/research/controls.md#a07) varied network
input size. Field's public adapter keeps a 640-pixel canvas when you
change the source crop. [How views affect detection](docs/research/views.md).

```bash
volokitin-vision predict photo.jpg --adapter field --checkpoint VV-Field-v0.5.0.pt --classes person --mode tiled --score 0.65 --overlay tiles.jpg --json tiles.json
```

**Tiled quality for v0.5.0 is unverified.** The 0.65 value illustrates how
to set a cutoff. Validate it on your own images.

In the [earlier 4K and 8K study](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-hires.json),
tiled person AP fell from 19.84 for v0.2.0 to 16.88 for v0.4.0. At 0.25,
v0.4.0 found 434 of 771 labels with 2,162 unmatched detections. At 0.65,
it found 275 with 214 unmatched detections. These 77 development images
at 4K and four at 8K include proxy labels and repeated scenes.
[Dataset limitations](DATASETS.md#additional-evaluation-data).

## Train on your own classes

Put upright photos and a COCO detection file named `_annotations.coco.json`
in each of `my_dataset/train/` and `my_dataset/valid/`. Use the same class IDs
and names in both splits. Keep related scenes in one split.
See the [annotation example](docs/backend.md#train-on-your-own-classes).

```bash
volokitin-vision train --adapter field --checkpoint VV-Field-v0.5.0.pt --dataset my_dataset --epochs 1 --output-dir trained
volokitin-vision predict photo.jpg --adapter field --checkpoint trained/model.pt --json custom.json --overlay custom.jpg
```

This updates the four detection heads on CPU or CUDA. One epoch checks
the workflow. Your new checkpoint needs [its own evaluation](docs/backend.md#evaluate)
on separate images.

## Reproduce the COCO evaluation

Place the original images in `/path/to/coco/val2017/` and the annotations
in `/path/to/coco/annotations/instances_val2017.json`. Install the COCO
extra from this checkout. From the extracted bundle, use
`python -m pip install "./volokitin_vision-0.5.0-py3-none-any.whl[field,coco]"`
instead of the first command.

```bash
python -m pip install -e ".[field,coco]"
volokitin-vision evaluate-coco --checkpoint VV-Field-v0.5.0.pt --root /path/to/coco --batch-size 1 --output evaluation-050
```

The [evaluator](src/volokitin_vision/detectors/field/v04/coco.py) writes
`report.json` and `predictions.jsonl` to a new output directory. To compare
v0.4.0, use its checkpoint and a second directory. Keep the hardware,
precision and batch size fixed. The [release protocol](docs/releases/field-0.5.0/README.md#evaluation-protocol)
explains the separate threshold analysis.

## Research in the current checkout

[Research roadmap](docs/research.md) · [295 questions](docs/research/index.md) ·
[Evaluation protocol](docs/research/protocol.md) ·
[Agent guide](docs/agent-guide.md) · [Обзор на русском](docs/start-ru.md)

| Question | Evidence |
|---|---|
| Why keep the B2 model separate? | [E60](docs/research/preview.md#e01) reached 44.82 AP, with [recall](docs/research/preview.md#e02) and [throughput](docs/research/preview.md#e13) trade-offs. [The compact experiment](docs/research/preview.md#e14) used the B1 model. |
| What did Origin learn from scratch? | [Eight 16-epoch runs](docs/research/origin.md#o18) favored the wider model. L640 averaged 25.759 AP on 768 dev images. [The next comparison](docs/research/origin.md#o31) studies equal pixel budgets. |
| What helps small people in aerial frames? | [K10](docs/research/views.md#v09) found 552 additional people of height 20–30 px on VisDrone B after changing the merger and calibrating thresholds. Background errors rose. [K11](docs/research/views.md#v10) compares larger whole-frame inputs with selective windows. |

The full checkout includes the [Windows CPU lab](docs/ptl-windows.md),
[Panther Lake experiments](experiments/ptl01/README.md) and
[source tools](docs/toolbox.md). The [Songdo study](papers/paper01/README.md)
uses VV-CarMap and saved RF-DETR Small detections.

## License and citation

The code and VV Field v0.4.0 and v0.5.0 weights use [Apache-2.0](LICENSE).
See [NOTICE](NOTICE) and [data sources and terms](DATASETS.md).
Earlier weights retain their [original terms](https://huggingface.co/yuravolokitin/vv-field-coco80/blob/784f196475916919d8131a6404f648b3e171dfcf/README.md).

When [citing the software](CITATION.cff), include the Git revision,
checkpoint version, SHA-256 and evaluation settings.
