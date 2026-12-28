![Volokitin Vision — four cars marked on a highway interchange](https://raw.githubusercontent.com/yvolokitin/volokitin-vision/main/assets/volokitin-vision-1280x640.jpg)

# Volokitin Vision · VV Field v0.4.0

**40.77 box AP on COCO val2017 · 5.90 million parameters · 80 classes**

**[Try VV Field in your browser](https://yuravolokitin-vv-field.static.hf.space/)** · No sign-in required. Your photos stay on your device.

VV Field detects people, vehicles and other objects in photographs. Run it
offline, export boxes in original image coordinates or fine-tune the detector
on your own classes. This research preview accepts 4K and 8K images.
[Read the limits of tiled detection](#people-in-4k-and-8k-images) before using it on aerial photos.

**[Research roadmap and experimental evidence](docs/research.md)** ·
[295 research questions](docs/research/index.md) · [Evaluation protocol](docs/research/protocol.md)

[Command reference](docs/commands.md) · [Start here as a researcher or agent](docs/agent-guide.md) · [Windows 11 and Panther Lake](docs/ptl-windows.md)

[Обзор исследований на русском](docs/start-ru.md) · [Source tools and historical experiments](docs/toolbox.md)

### Research in the current checkout

| Question | Best evidence here | What remains open |
|---|---|---|
| Can the preview replace Field 0.4.0? | [E60 gained 4.05 box AP](docs/research/preview.md#e01) on full COCO val2017. | Fixed thresholds, background errors, runtime and the [compact model](docs/research/preview.md#e14) still require separate decisions. |
| What did Origin learn from scratch? | The wider model led in all four pairings across [eight 16-epoch runs](docs/research/origin.md#o18). L640 averaged 25.759 AP on 768 dev images. | The [equal-pixel schedule comparison](docs/research/origin.md#o31) is a proposal. These dev scores cannot be compared directly to full COCO. |
| What helps small people in aerial frames? | [K10](docs/research/views.md#v09) found 552 additional people of height 20–30 px on VisDrone B after changing the merger and calibrating thresholds. | Background errors rose. [K11](docs/research/views.md#v10) proposes to measure a larger whole-frame input against selective windows. |

For local CPU experiments on Windows 11, use the [NUC instructions](docs/ptl-windows.md)
from a current checkout. The release ZIP below predates these tools.

[Download the app and weights · 23.0 MiB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.zip) ·
[Weights only](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.pt) ·
[Python source](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-source.zip) ·
[Checksums](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/SHA256SUMS) ·
[Release notes](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.4.0) ·
[Hugging Face](https://huggingface.co/yuravolokitin/vv-field-coco80)

**Looking for the Songdo paper?** [Reproduce the study](papers/paper01/README.md)
with the bundled VV-CarMap weights and saved RF-DETR Small detections.
The results below are for VV Field.

## Which model should I use?

| Model | Availability | What it does |
|---|---|---|
| **VV Field v0.4.0** | Public weights, default Field download | Whole images, experimental tiles and fine-tuning on your own classes |
| [E60, v0.5 preview](docs/backend.md#local-e60-preview) | Local checkpoint required | COCO-80 inference and evaluation, one 640 × 640 view |
| [VV Origin](docs/research/origin.md) | Research only | Tests a detector trained from scratch. No selectable adapter or downloadable checkpoint here. |

**Research update · 28 December 2026.** E60 reached **44.82 box AP**
on COCO val2017. On the same benchmark it found fewer 20–30 px objects
at a score of 0.25 than v0.4.0. It also missed the throughput requirement
on CUDA. [What held back v0.5](docs/research/preview.md) explains the
trade-offs. The v1.0 goal is 51 AP in a single 640 × 640 pass.

[Origin 693](docs/research/origin.md#o18) compared eight short training
runs from scratch. The wider model trained at 640 averaged **25.76 AP**
on 768 internal development images at epoch 16. The gain over the smaller
model was 5.50 AP at the same resolution. This score belongs to a different
split from the COCO results above. [Next comparison](docs/research/origin.md#o31).

## Quick start

From the repository root, use a fresh Python 3.11–3.13 environment. Replace
`photo.jpg` with your own image. The [downloader](tools/fetch_field.py) checks
the SHA-256 of the checkpoint. Once installed, the detector runs offline.
The model version is **v0.4.0**. The CLI reports the Python package version
separately. This checkout builds `0.5.0a1`. After updating an editable
checkout, repeat the install command to refresh the package metadata.

```bash
python -m pip install -e '.[field]'
python -m tools.fetch_field --output field.pt
volokitin-vision predict photo.jpg --adapter field --checkpoint field.pt \
  --json result.json --overlay result.jpg
```

Open `result.jpg` to see the detections. Use a fresh filename for each output.
You can select `--device cpu`, `--device cuda` or `--device mps`.
Keep `--adapter field` in the command. The CLI defaults to RF-DETR
Small for compatibility.

### Python API

```python
from volokitin_vision import load_model

model = load_model("field", checkpoint="field.pt")
people = model.predict("photo.jpg", classes=["person"])
people.save_overlay("people.jpg")
people.save_coco("people.coco.json", image_id=1)
```

### Standalone ZIP

The [complete ZIP](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.zip)
includes the same model and COCO weights. With compatible dependencies
installed you can run it directly, without a checkout.

```bash
python -m pip install 'torch>=2.6' 'torchvision>=0.21' 'Pillow>=10.1,<14' 'numpy>=1.26,<3'
echo 'e23298903d953472ba6975fd88ee8a42a83b0b3ef8c50da0bc3f094aa8ab6520  VV-Field-v0.4.0.zip' | shasum -a 256 -c - &&
  python -I VV-Field-v0.4.0.zip verify &&
  python -I VV-Field-v0.4.0.zip predict photo.jpg --output result
```

The ZIP writes `overlay.jpg`, `predictions.json` and `summary.json` in a new
directory. To reuse its weights with the repository CLI, run
`python -m tools.fetch_field --archive VV-Field-v0.4.0.zip --output field.pt`
in place of the download step.

## COCO results

| VV Field | Parameters | Box AP | AP50 | AP75 | Small | Medium | Large |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **v0.4.0** | **5.90M** | **40.77** | **58.94** | **43.16** | **20.80** | **44.37** | **57.15** |
| v0.2.0 | 9.84M | 35.42 | 54.05 | 38.43 | 19.31 | 39.49 | 46.23 |

The new model gains **5.36 AP** over the previous public release with **40% fewer
parameters**. AP improved in 76 of 80 classes. Person AP rose from 51.40 to
54.90. The change uses unrounded scores. A paired bootstrap over images
(1,000 draws) gave a 95% interval of **+4.87 to +6.01 AP**. It measures image
sampling uncertainty only.

Both runs used one view per image on all 5,000 COCO val2017 images on an
RTX 3090. Box AP averages precision over IoU thresholds from 0.50 to 0.95
and all categories. v0.4.0 uses a 640 × 640 input. v0.2.0 added a 64-pixel
border on each side of its 640-pixel window. Architecture, training and
preprocessing all changed between releases.

[All metrics](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-metrics.json) ·
[AP by class](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-classes.csv) ·
[Paired comparison](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-comparison.csv)

### How the detector works

VV Field combines four feature maps at strides of 4, 8, 16 and 32 pixels.
A separate path extracts local RGB contrast and feeds the finest map.
The [feature maps](src/volokitin_vision/detectors/field/v04/model.py) exchange information in both directions. Each detection head
predicts class scores and a distance distribution for each box edge.

Of 5,903,772 parameters, 2,197,004 belong to the HGNetv2-B1 feature extractor.
Training started from an [ImageNet classifier](https://huggingface.co/timm/hgnetv2_b1.ssld_stage2_ft_in1k/tree/ec7014d7f1d0dd1ea2bf3012bc51dc95c5919fd2)
and used 115,753 COCO train2017 images for 100 epochs on four RTX 3090s
(361,800 updates, global batch size 32). The release contains the exponential
moving average of the weights at the end of training.

## People in 4K and 8K images

Start with the default whole-image pass. It fits the photo into a 640-pixel
square, which can hide small objects. The experimental `--mode tiled` option adds
overlapping crops at original resolution.

A 24-pixel person in a 3,840-pixel-wide frame shrinks to 4 pixels at
640. In a 7,680-pixel-wide frame the same person shrinks to 2 pixels.
In a [separate research sweep on COCO](docs/research/controls.md#a07),
increasing the input from 640 to 1,024 raised small-object AP from
20.80 to 27.15 while overall AP fell from 40.77 to 39.07. The public
Field adapter uses a fixed 640 canvas. Its tile size controls the source
crop. See [what changes when a crop keeps the original pixels](docs/research/views.md).

```bash
volokitin-vision predict photo.jpg --adapter field --checkpoint field.pt \
  --classes person --mode tiled --score 0.65 --overlay tiles.jpg --json tiles.json
```

**Tiled person AP fell from 19.84 to 16.88** on 77 development images at 4K
and four at 8K. With a score above 0.25 and IoU of at least 0.50, v0.4.0
found 434 of 771 labels with 2,162 unmatched detections. v0.2.0 found 312
with 243 unmatched detections. A score above 0.65 reduced the v0.4.0 counts
to 275 matches and 214 unmatched detections. Tune this threshold on your own
validation images.

The sample uses swimmer labels as a proxy for people in SeaDronesSee.
One scene group accounts for 190 of 192 preliminary 8K labels.
[High-resolution measurements](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-hires.json) report AP on a 0–1 scale.

## Train on your own classes

Put upright photos and a COCO detection file named `_annotations.coco.json`
in each of `my_dataset/train/` and `my_dataset/valid/`. Use the same class IDs
and names in both splits. Keep related scenes in one split.
See the [annotation example](docs/backend.md#train-on-your-own-classes).

```bash
volokitin-vision train --adapter field --checkpoint field.pt \
  --dataset my_dataset --epochs 1 --output-dir trained
volokitin-vision predict photo.jpg --adapter field \
  --checkpoint trained/model.pt --json custom.json --overlay custom.jpg
```

This updates the four detection heads on CPU or CUDA while keeping the feature
extractor and normalization statistics fixed. One epoch checks the workflow.
You can load `trained/model.pt` in either the CLI or the standalone ZIP.
[Evaluate it](docs/backend.md#evaluate) on separate images before deployment.

## Reproduce the COCO evaluation

Place the original images in `/path/to/coco/val2017/` and the annotations in
`/path/to/coco/annotations/instances_val2017.json`.

```bash
python -m pip install -e '.[field,coco]'
volokitin-vision evaluate-coco --checkpoint field.pt \
  --root /path/to/coco --batch-size 8 --output evaluation
```

The [evaluator](src/volokitin_vision/detectors/field/v04/coco.py) writes
`evaluation/report.json` and `evaluation/predictions.jsonl`, keeping up to
100 detections per image. The reference score was
40.7747 AP on an RTX 3090. A separate run with the packaged weights scored
40.7731 AP on an Apple M4 Max. Device and batch size can affect the last digits.

## License and citation

The **v0.4.0 code and weights** are available under [Apache-2.0](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-LICENSE.txt).
See the [attribution notice](NOTICE) and
[COCO terms](https://cocodataset.org/dataset/termsofuse.htm).
Earlier weights retain their [original terms](https://huggingface.co/yuravolokitin/vv-field-coco80/blob/784f196475916919d8131a6404f648b3e171dfcf/README.md).

When [citing the software](CITATION.cff), include the Git revision and model version.

[Songdo study](papers/paper01/README.md) ·
[Repository CLI](docs/backend.md) ·
[Earlier experiments](benchmarks/README.md) ·
[Repository license](LICENSE)
