![Volokitin Vision cover illustration: four cars marked on a highway interchange](assets/volokitin-vision-1280x640.jpg)

*Cover illustration, not model output.*

# Volokitin Vision · VV Field v0.6.0

**COCO-80 Research Preview · 43.81 box AP · 5.90 million parameters · 20.7 GFLOPs · Apache-2.0**

VV Field detects people, vehicles and other objects in photographs. It runs
locally, returns boxes in the original image coordinates and supports
fine-tuning on your own classes. It is a small research detector, and
[more accurate models exist at its compute cost](#how-vv-field-compares).

**[Download v0.6.0 · 22.5 MB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/VV-Field-v0.6.0.zip)** ·
[Weights](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/VV-Field-v0.6.0.pt) ·
[Release and checksums](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.6.0) ·
[Model card](docs/releases/field-0.6.0/MODEL-CARD.md) ·
[Инструкция на русском](docs/releases/field-0.6.0/README-RU.md)

**Should you switch?** On 5,000 COCO validation images v0.6.0 scored 43.81
box AP against 40.93 for v0.5.0, a gain of 2.88 points (95% paired
bootstrap interval +2.46 to +3.28, one training run). The network, its
size and the post-processing are unchanged. The gain also shows on PASCAL
VOC 2007 and on VisDrone drone images, which took no part in training.
Three things differ in use:

- **Install package 0.6.0.** It gives this file its own default score
  cutoff of 0.283. The 0.5.0 wheel labels the file `0.4.0` and applies
  0.25, which returns 33% more false boxes than v0.5.0.
- **More detections on images without annotations.** On 108 such COCO
  images v0.6.0 returned 174 boxes against 139 for v0.5.0.
- **Part of its training boxes came from another detector,** D-FINE-L.

See the [results and limits](#vv-field-v060-results). The Field downloader
still defaults to v0.4.0.

[Quick start](#quick-start) · [v0.6.0 results](#vv-field-v060-results) ·
[Earlier versions](#coco-results) · [Other detectors](#how-vv-field-compares) ·
[4K and 8K](#people-in-4k-and-8k-images) · [Training](#train-on-your-own-classes) ·
[Research](#research-in-the-current-checkout) · [Songdo paper](papers/paper01/README.md)

## Quick start

Use a fresh Python 3.11–3.14 environment and your own `photo.jpg`. Choose
one installation path. Both give you the same Field checkpoint. The package
is not on PyPI. Install it from the release files or from this checkout.

First open a terminal in the folder you install from: the extracted release
bundle or the root of this checkout. Then create the environment there.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows create the environment with `py -3.12 -m venv .venv` and
activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or
`.venv\Scripts\activate.bat` in the Command Prompt. If PowerShell refuses
to run the script, use the Command Prompt. After activation the `python`
command in the steps below is the one from `.venv`.

### From the v0.6.0 bundle

Extract the [release ZIP](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/VV-Field-v0.6.0.zip)
and create the environment above in the extracted folder. The ZIP contains the wheel,
source distribution, weights, measurements and instructions. Pip installs
dependencies such as PyTorch and torchvision. If you already have the
dependency wheels in `wheels/`, add `--no-index --find-links wheels` to
the pip command. The SHA-256 of the ZIP is listed in the
[checksums of the release](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/SHA256SUMS).

```bash
shasum -a 256 -c SHA256SUMS
python -m pip install "./volokitin_vision-0.6.0-py3-none-any.whl[field]"
```

The first command checks the extracted files on macOS and Linux. In
PowerShell, compare `(Get-FileHash .\VV-Field-v0.6.0.pt -Algorithm SHA256).Hash`
with the checkpoint line of `SHA256SUMS`.

### From the repository

From the root of this checkout, install the package and ask the
[downloader](tools/fetch_field.py) for the new weights. It checks SHA-256
before writing a new file. Repeat the install step after updating an
editable checkout to refresh the package metadata.

```bash
python -m pip install -e ".[field]"
python -m tools.fetch_field --version 0.6.0 --output VV-Field-v0.6.0.pt
```

Package 0.6.0 is the first that recognizes the v0.6.0 file. The
[changelog](CHANGELOG.md) lists what else differs from the 0.5.0 wheel.

### Predict

```bash
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.6.0.pt --json result.json --overlay result.jpg
```

Open `result.jpg` to see the detections. Use fresh output filenames.
Keep `--adapter field` because the CLI defaults to RF-DETR Small.
You can also select `--device cuda` or `--device mps` on supported hardware.
`result.json` lists each box with its class, score and corners in pixels
of the original image. One entry shows the format, with the numbers
rounded here:

```json
{"category_id": 3, "name": "car", "score": 0.315, "xyxy": [1090.4, 19.6, 1162.9, 108.8], "tile_id": 0, "window": [0, 0, 1280, 640]}
```

### Python API

```python
from volokitin_vision import load_model

model = load_model("field", device="cpu", checkpoint="VV-Field-v0.6.0.pt")
assert model.adapter.version == "0.6.0"
people = model.predict("photo.jpg", classes=["person"])
people.save_overlay("people.jpg")
people.save_coco("people.coco.json", image_id=1)
```

The adapter identifies each published checkpoint by the SHA-256 of the
file. They all share one file format, so the name and the contents
cannot tell them apart.

| File | SHA-256 | Reported version |
|---|---|---|
| `VV-Field-v0.6.0.pt` | `e7f576aafe66c36573584e6db442c03fce9556a310557c1a1b180e931a0aec24` | `0.6.0` |
| `VV-Field-v0.5.0.pt` | `86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698` | `0.5.0` |
| `VV-Field-v0.4.0.pt` | `04769bcb49dfffccb0081fcc6a8f95f6abd0e635fd5ff35c2c791886eb8b0ec8` | `0.4.0` |
| Any other file in this format | — | `custom` |

A fine-tuned, re-saved or otherwise altered file reports `custom`, and a
file that carries a release name with other bytes raises a warning. Saved
JSON repeats the check as `stats.verified_release`. The 0.5.0 wheel
labels every such file `0.4.0`, the v0.6.0 file included. Checkpoints are read with PyTorch's
`weights_only=True`, which accepts tensors, numbers, strings and plain
containers and refuses other Python objects. Treat this as a safeguard and
not as a guarantee: load files from sources you trust and compare the
SHA-256 of a release file with the table above.
`volokitin-vision --version` reports the installed Python package version.

Without `--score` or `score=` package 0.6.0 applies the cutoff of the
loaded model: 0.283 for the exact v0.6.0 file and 0.25 for every other
one. `stats.score` records the value used.

For more examples, see the [API guide](docs/backend.md) and
[command reference](docs/commands.md).

The [photo example](examples/people.py) and [training example](examples/train.py)
read `field.pt`. Everywhere else in the documentation the file name carries
the version. To run these two scripts with v0.6.0, make a verified copy
in the repository root under a fresh output name.

```bash
python -m tools.fetch_field --version 0.6.0 --archive VV-Field-v0.6.0.pt --output field.pt
```

## Which model should I use?

| Model | Choose it for | Availability |
|---|---|---|
| **[VV Field v0.6.0](docs/releases/field-0.6.0/README.md)** | The most accurate of the three: 43.81 AP, 2.88 above v0.5.0, with gains on PASCAL VOC 2007 and VisDrone. It needs package 0.6.0, which applies its cutoff of 0.283. It returned more boxes on images without annotations than v0.5.0. | Explicit `--version 0.6.0` or the release bundle. PyTorch checkpoint only, with no exports or quantized variants. |
| **[VV Field v0.5.0](docs/releases/field-0.5.0/README.md)** | Fewer boxes on images without annotations than v0.6.0. Against v0.4.0, slightly better ranking of confident detections: +0.16 AP and 1–4% more matches at 500 to 5,000 false boxes. Near the default cutoff the totals match v0.4.0 within noise on a lower score scale, and the two models find different objects. | Explicit `--version 0.5.0` or the release bundle. PyTorch checkpoint only, with no exports or quantized variants. |
| **[VV Field v0.4.0](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.4.0)** | Existing workflows, a reference for migration, the runnable ZIP, or an exported format | Default Field download. ONNX, Core ML and TFLite exports on [Hugging Face](https://huggingface.co/yuravolokitin/vv-field-coco80). |

Two more models appear in the notes. Neither can be downloaded.

| Model | What it is |
|---|---|
| [E60](docs/backend.md#local-e60-preview) | A separate, larger network on HGNetv2-B2: 9.96 million parameters and 44.82 AP in an internal run, with different speed and recall trade-offs. **It is not VV Field v0.5.0 and not a pre-release of it.** Its adapter reports `e60-research-1`. Before package 0.6.0 the label was `0.5.0a1`. |
| [VV Origin](docs/research/origin.md) | Experiments on training from scratch |

### Compare with earlier checkpoints

For a direct comparison, keep the files side by side. From the repository
root, get v0.5.0 with `python -m tools.fetch_field --version 0.5.0 --output VV-Field-v0.5.0.pt`
and v0.4.0 with `python -m tools.fetch_field --output VV-Field-v0.4.0.pt`.
Switch the path passed to `--checkpoint`. Without `--score` each file runs
at its own default cutoff. The [quick start](#quick-start)
uses v0.6.0 explicitly. The [browser demo](https://yuravolokitin-vv-field.static.hf.space/)
runs the ONNX export `VV-Field-v0.4.0-w8.onnx` of **v0.4.0**. No demo of
v0.5.0 or v0.6.0 exists.

Package 0.6.0 runs all three files. The v0.5.0 bundle carries the 0.5.0
wheel instead. GitHub's automatic **Source code** downloads for the v0.5.0
model tag contain commit `c77f631`. That source predates v0.5.0 support: it
builds package 0.5.0a1 and labels the v0.5.0 file as 0.4.0. The Python
modules of the released 0.5.0 wheel are identical to commit `ead3567`. To
reproduce that release, use its [wheel](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/volokitin_vision-0.5.0-py3-none-any.whl)
with the [checkpoint](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.pt).

### Standalone ZIP

The older [v0.4.0 app and weights](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.zip)
run directly from the ZIP with compatible dependencies installed. The
v0.5.0 and v0.6.0 bundles use the extract-and-install steps above.

```bash
python -m pip install "torch>=2.6" "torchvision>=0.21" "Pillow>=10.1,<14" "numpy>=1.26,<3"
python -I VV-Field-v0.4.0.zip verify
python -I VV-Field-v0.4.0.zip predict photo.jpg --output result
```

Check the [v0.4.0 file hashes](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/SHA256SUMS)
before running the app. It writes `overlay.jpg`, `predictions.json` and
`summary.json` to a new directory. [v0.4.0 weights](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.pt)
are also available on [Hugging Face](https://huggingface.co/yuravolokitin/vv-field-coco80/tree/f362238c60880c22f2bf9c29e63ff21e7066fb7a).

## VV Field v0.6.0 results

The architecture, input size, file format and post-processing are those of
v0.5.0. Only the weights differ.

| Box AP | Images | v0.4.0 | v0.5.0 | v0.6.0 | v0.6.0 minus v0.5.0, 95% interval |
|:--|--:|--:|--:|--:|:--|
| COCO val2017 | 5,000 | 40.773 | 40.930 | **43.810** | +2.881 (+2.464 to +3.278) |
| PASCAL VOC 2007, 20 classes | 9,946 | 62.319 | 62.775 | **66.350** | +3.575 (+3.245 to +3.835) |
| The same at 0.35 contrast | 9,946 | 60.015 | 60.510 | **64.386** | +3.876 (+3.511 to +4.174) |
| VisDrone val, whole image | 548 | 9.647 | 9.670 | **11.171** | +1.501 (+1.167 to +1.899) |
| VisDrone val, 640-pixel tiles | 548 | 17.006 | 17.091 | **19.339** | +2.248 (+1.770 to +2.648) |

| COCO val2017 | AP50 | AP75 | Small | Medium | Large |
|:--|--:|--:|--:|--:|--:|
| v0.6.0 | 62.888 | 46.429 | 24.474 | 47.331 | 60.035 |
| v0.5.0 | 59.137 | 43.384 | 20.856 | 44.479 | 57.498 |

Everything in this section was measured in FP32 on one Windows computer
with an Intel CPU and integrated GPU. There v0.5.0 reads 40.930 instead of
the published 40.929. The intervals are paired image bootstraps with 1,000
resamples on val2017 and 300 elsewhere. They describe the choice of images
and not the spread between trainings. AP rose for 79 of 80 COCO classes.
Hair drier fell by 6.75 points. No intervals were computed per class.

**The default cutoff is 0.283.** Scores of v0.6.0 run higher. The cutoff
was chosen on 1,250 images held out from training to match the false-box
count of v0.5.0 at 0.25 and was then checked on 1,250 others. At 0.25
v0.6.0 returns 56,604 false boxes on val2017, 33% more than v0.5.0.

| True detections and false boxes, IoU ≥ 0.50 | v0.5.0 at 0.25 | v0.6.0 at 0.283 |
|:--|--:|--:|
| COCO val2017 | 26,432 and 42,533 | 27,711 and 43,329 |
| PASCAL VOC 2007 | 22,893 and 42,344 | 23,275 and 42,144 |
| VisDrone val, whole image | 14,942 and 23,317 | 15,750 and 20,398 |
| VisDrone val, tiles | 23,006 and 51,362 | 23,324 and 39,154 |

Limits:

- **More detections on images without annotations.** On 108 COCO images without
  annotated objects v0.6.0 returned 174 boxes and v0.5.0 returned 139, a
  difference of +35 (+9 to +64). On the 48 val2017 images it returned
  93 boxes against 76, above the preset limit of 83. Of the 60 train2017 images, 14 contributed
  to cutoff calibration and two to the subsequent check. v0.4.0 returned 166, which
  is not measurably different. If your camera mostly sees empty scenes,
  choose the cutoff on your own images.
- Cutoffs tuned for v0.4.0 or v0.5.0 do not carry over.
- val2017 was used throughout the development of this project, and VOC 2007
  served as the second check when these weights were selected. Neither was
  used for training. 17 VOC images close to training images were removed.
  VisDrone was first scored after the weights and the cutoff were fixed.
- Open checks include a full macOS evaluation, night scenes, 4K and 8K
  frames, speed and fine-tuning.

The weights are the plain average of nine sets that continue epoch 60 of
the v0.4.0 training: that epoch with recomputed normalization statistics,
three short branches and the ends of five learning-rate cycles. All
parameters were trained. The cycles mixed 110,633 COCO train2017
images with 95,984 images of COCO unlabeled2017 after exclusions. **The boxes on the
unlabeled images were produced by another detector,**
[D-FINE-L](https://github.com/Peterande/D-FINE), and one of the branches
also followed its feature maps. See the
[model card](docs/releases/field-0.6.0/MODEL-CARD.md),
[model provenance](DATASETS.md#vv-field-v060) and the
[training tools](experiments/ptl01/README.md#tools).

[Release files and protocol](docs/releases/field-0.6.0/README.md) ·
[12 metrics](docs/releases/field-0.6.0/VV-Field-v0.6.0-comparison.csv) ·
[80 classes](docs/releases/field-0.6.0/VV-Field-v0.6.0-classes.csv) ·
[Operating points](docs/releases/field-0.6.0/VV-Field-v0.6.0-points.csv)

## COCO results

This section compares v0.5.0 with v0.4.0, as published with v0.5.0. For
v0.6.0 see [its results](#vv-field-v060-results).

**From v0.4.0 to v0.5.0.** On 5,000 COCO validation images v0.5.0 raised box
AP by 0.156 points (95% paired bootstrap interval +0.06 to +0.25, one
training run). Between cutoffs of about 0.1 and 0.6 its scores run
0.01–0.02 lower, so the unchanged default cutoff keeps fewer boxes: at
`score > 0.25` it returned 5,485 fewer false boxes and 328 fewer true
detections. Near the default cutoff the totals of true and false boxes
behave like a shift of the score scale: v0.4.0 at `score > 0.267653`
returns the same number of false boxes and 19 more true detections, a
difference within noise (v0.5.0 minus v0.4.0: −19, interval −66 to +26).
The two models still detect different objects. At these cutoffs v0.5.0
missed 302 objects that v0.4.0 found and found 283 others. The measured
gain is at strict false-box budgets, with the cutoff set separately for
each model: at 500 false boxes v0.5.0 found 343 more objects (interval
+181 to +679). At one common cutoff, checked from 0.01 to 0.99 in steps of
0.01, it kept more true detections from 0.70 to 0.92 and fewer from 0.03
to 0.69 and from 0.93 to 0.99. At 0.01 and 0.02 the small increases
fall within image-sampling noise.

Both checkpoints ran on the **same 5,000 COCO val2017 images** on an RTX
3090. Each image supplied one 640 × 640 view, with up to 100 detections
across all classes. COCO AP uses the full ranked output and averages
across IoU thresholds 0.50–0.95. Scores use a 0–100 scale.

| VV Field | Parameters | Box AP | AP50 | AP75 | Small | Medium | Large |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **v0.5.0** | 5,903,772 | **40.929** | **59.137** | **43.384** | **20.855** | **44.478** | **57.498** |
| v0.4.0 | 5,903,772 | 40.773 | 58.934 | 43.165 | 20.800 | 44.358 | 57.143 |
| Change in points | — | +0.156 | +0.202 | +0.219 | +0.056 | +0.120 | +0.354 |

Differences use unrounded scores. Eleven of the twelve point estimates
rose. The 95% paired bootstrap interval for the AP change was +0.055 to
+0.247 points. It reflects the choice of images for one training run. Seven
changes have a 95% interval that excludes zero: AP, AP50, AP75,
large-object AP, AR10, AR100 and large-object recall. After a Holm
correction for twelve comparisons two remain, AP and large-object recall.
The other changes are within image-sampling noise, including small-object
AP (−0.300 to +0.429) and the one decrease, small-object recall from
35.680 to 35.502 (−0.49 to +0.13). The two AP intervals come from the
1,000 published resamples. The count of seven and the recall interval come
from a later 10,000.

Three fine-tuning seeds of this recipe scored +0.145, +0.134 and +0.152 AP
over v0.4.0 on a 768-image development panel. All three used the same
images. For a panel of this size image sampling alone gives a standard
error of about 0.13 to 0.14 AP for the difference between two models. That
figure is a guide: it comes from drawing 768 val2017 images with
replacement for the v0.4.0 and v0.5.0 pair and was not measured on the
panel itself. The agreement of the three seeds shows a small spread
between trainings and is not a second measurement of the gain. Only the first was scored on val2017, and the
parent model was trained once.

### At a fixed score cutoff

Counts use IoU ≥ 0.50. The same cutoff puts the two models at different
points of their curves, because v0.5.0 scores are lower. Near the default
cutoff the two curves agree within noise.

| Setting | True detections | False boxes | Images with a false box | Matches, 20–30 px |
|---|---:|---:|---:|---:|
| v0.4.0, `score > 0.25` | 26,760 | 48,018 | 4,138 | 514 |
| v0.5.0, `score > 0.25` | 26,432 | 42,533 | 4,027 | 498 |
| v0.4.0, `score > 0.267653`, the false boxes of row two | 26,451 | 42,533 | 4,072 | 501 |
| v0.5.0, `score > 0.232265`, the false boxes of row one | 26,749 | 48,018 | 4,091 | 510 |

At equal false boxes the difference in true detections is −19 (interval
−66 to +26) and −11 (−59 to +37), within noise. The models are not
interchangeable there. In those two rows v0.5.0 missed 302 and 318 objects
that v0.4.0 found and found 283 and 307 others, and its false boxes fell on
45 and 47 fewer images (intervals −66 to −25 and −66 to −28). COCO AP of
only the boxes above 0.25 is 39.684 for v0.4.0 and 39.630 for v0.5.0
(−0.054, interval −0.17 to +0.04, within noise). Keeping 0.25 with v0.5.0
loses 185 matches among the 15,264 small objects by COCO area (9,213 to
9,028). The matched cutoff 0.232265 keeps 9,208.

Both matched cutoffs were found afterwards on these same validation images,
and the counts depend on their last digits: 0.2677 and 0.2323 return 42,522
and 48,013 false boxes. Resampling the images moves the matched cutoffs
within about 0.267 to 0.268 for v0.4.0 and 0.232 to 0.233 for v0.5.0, and
the shift between the two score scales is smaller elsewhere: about 0.012 at
a cutoff of 0.10 and 0.003 at 0.80 to 0.90. Treat 0.267653 and 0.232265 as
a record of this comparison and not as settings. Validate the cutoff on
representative images before migrating.

| Common cutoff | 0.10 | 0.25 | 0.50 | 0.75 | 0.90 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| True detections, v0.5.0 minus v0.4.0 | −169 | −328 | −170 | +78 | +176 | −252 |
| False boxes, v0.5.0 minus v0.4.0 | −20,520 | −5,485 | −940 | −177 | −36 | −60 |

On a grid from 0.01 to 0.99 in steps of 0.01, v0.5.0 keeps more true
detections than v0.4.0 at 0.01, 0.02 and from 0.70 to 0.92, and fewer from
0.03 to 0.69 and from 0.93 to 0.99. Between grid points the sign can
differ. At 0.68928 v0.5.0 keeps 5 more. At 0.01, 0.02, 0.69, 0.70
and 0.93, the differences (+10, +1, −6, +10 and −32 respectively)
fall within image-sampling noise.

### At an equal number of false boxes

| False boxes on 5,000 images | v0.4.0 true | v0.5.0 true | Change | 95% interval |
|---:|---:|---:|---:|---|
| 500 | 8,195 | 8,538 | +343 | +181 to +679 |
| 5,000 | 19,152 | 19,382 | +230 | +161 to +340 |
| 10,000 | 21,872 | 22,001 | +129 | +52 to +172 |
| 20,000 | 24,251 | 24,294 | +43 | −15 to +103 |

The gain shrinks as the cutoff loosens and is within noise from about
20,000 false boxes, four per image. The default cutoff returns 8.5 to 9.6
per image. At 500 false boxes they fell on 19 more images (interval −3 to
+31), at 5,000 on 46 more (+11 to +69). Intervals come from 10,000 paired
image resamples with the cutoff re-fitted in each. The two equal rows of
the previous section keep their cutoffs fixed.

AP point estimates rose for 53 classes and fell for 27. In the later
10,000 resamples the 95% interval of the AP change excludes zero for four
classes, all upward: person, cat, cow and chair. No per-class analysis was
planned in advance and these intervals carry no correction for 80 classes.
The list is not stable: the 1,000 published resamples add bicycle, and a
permutation check gives chair p = 0.15. Read the four as observations.
They do not show that these classes improved or that the other 76 are
unchanged. At the fixed 0.25 cutoff 59 classes lost matches. The share is
close among classes whose AP rose (39 of 53) and fell (20 of 27). This
fits a lower score scale but does not show that the loss is unrelated to
the AP change of a class. With v0.5.0 at the matched cutoff 0.232265, 35
classes lose matches, 35 gain and 10 are unchanged. With v0.4.0 raised to
0.267653 instead, the counts are 29, 35 and 16.

Both models exceeded the target false-box budgets when applying cutoffs
calibrated on 4,096 train2017 images. Those images were part of the v0.4.0
training set. On a second panel of such images the standard cutoffs
returned 0.92 to 0.94 false boxes per image against a target of 1.0, and
on images neither model was trained on 1.76 to 1.84. The cutoffs were
therefore probably optimistic. Calibration on unseen images was not tested.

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

## How VV Field compares

VV Field is a small research detector. It is not the most accurate model
for its compute. At a similar compute cost YOLOv10-S and YOLOv13-S report
46 to 48 AP, and D-FINE-N reports 42.8 AP at about a third of the
compute. By parameter count alone, the 43.81 AP of v0.6.0 is above what
the detectors of up to 6 million parameters in the second table report.
Most of them need about a third of the compute, and v0.6.0 also learned
from unlabeled images with boxes from a larger detector.

Measured in this project on the same val2017 images, with one 640 × 640
view and at most 100 boxes per image. The row for v0.5.0 as released comes
from the comparison on an RTX 3090 and the other rows from the
[Panther Lake computer](experiments/ptl01/README.md):

| Detector | Parameters | GFLOPs | Box AP | Small AP |
|:--|--:|--:|--:|--:|
| **VV Field v0.6.0** | 5.90M | 20.7 | **43.810** | **24.474** |
| VV Field v0.5.0 | 5.90M | 20.7 | 40.929 | 20.855 |
| VV Field v0.4.0 | 5.90M | 20.7 | 40.773 | 20.800 |
| v0.5.0 with coordinate voting, no training | 5.90M | not measured | 41.169 | 21.010 |
| v0.4.0 with coordinate voting, no training | 5.90M | not measured | 41.045 | 21.031 |
| D-FINE-S, COCO only | 10M | 25 | 48.300 | 28.956 |

Coordinate voting is a change to post-processing only. In 1,000 paired
image resamples it added 0.272 AP to v0.4.0 (95% interval 0.197 to 0.346)
and 0.239 AP to v0.5.0 (0.175 to 0.301). Both point estimates are larger
than the +0.156 of the v0.5.0 fine-tuning. It added a median of 0.75 ms
per image on the CPU. The package does not include it. The 20.7 GFLOPs
come from
PyTorch's `FlopCounterMode` at 640 × 640, which counts two operations per
multiply-add and gives 8.2 for ResNet-50 at 224 × 224. The D-FINE-S
parameters and GFLOPs are its authors' figures.

The second table cites what the authors of other detectors report for
COCO val2017 at 640 × 640. Its numbers were not measured in this project,
and each project counts operations and boxes in its own way. D-FINE-S
appears in both tables: 48.300 AP measured here and 48.5 AP reported by
its authors.

| Detector | Parameters | GFLOPs as reported | Box AP | License | Source |
|:--|--:|--:|--:|:--|:--|
| [D-FINE-N](https://github.com/Peterande/D-FINE) | 4M | 7 | 42.8 | Apache-2.0 | README, COCO table |
| [DEIM-D-FINE-N](https://github.com/Intellindust-AI-Lab/DEIM) | 4M | 7 | 43.0 | Apache-2.0 | README |
| [PP-PicoDet-L](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8/configs/picodet/README_en.md) | 5.80M | 16.81 | 42.6 | Apache-2.0 | README |
| [RTMDet-tiny](https://github.com/open-mmlab/mmdetection/blob/main/configs/rtmdet/README.md) | 4.8M | 8.1 | 41.1 | Apache-2.0 | README |
| [YOLOv13-N](https://github.com/iMoonLab/yolov13) | 2.5M | 6.4 | 41.6 | AGPL-3.0 | README |
| [YOLOv12-N](https://github.com/sunsmarterjie/yolov12), v1.0 weights | 2.6M | 6.5 | 40.6 | AGPL-3.0 | README |
| [YOLO11n](https://docs.ultralytics.com/models/yolo11/) | 2.6M | 6.5 | 39.5 | AGPL-3.0 or Enterprise | Documentation |
| [YOLOv10-S](https://github.com/THU-MIG/yolov10) | 7.2M | 21.6 | 46.3 | AGPL-3.0 | README |
| [YOLOv13-S](https://github.com/iMoonLab/yolov13) | 9.0M | 20.8 | 48.0 | AGPL-3.0 | README |
| [D-FINE-S](https://github.com/Peterande/D-FINE) | 10M | 25 | 48.5 | Apache-2.0 | README, COCO table |

Read the table with these differences in mind.

- **Boxes per image.** VV Field's figures use at most 100 boxes per image.
  Ultralytics validation and D-FINE use 300. AP with 300 boxes was not
  measured for VV Field.
- **Operation counts.** The RTMDet figure counts multiply-adds. Double it
  to compare with the counter used for VV Field. The convention behind the
  PicoDet figure was not checked.
- **Pretraining.** VV Field's feature extractor starts from distilled
  ImageNet weights, described below. Check each source for its own
  pretraining.
- **Post-processing.** VV Field is not NMS-free. It keeps 800 candidates,
  applies per-class NMS at IoU 0.55 and returns at most 100 boxes.
- **Speed.** No standard latency figure, such as T4 with TensorRT FP16,
  exists for VV Field. On an Intel Core Ultra 9 386H the v0.4.0 network
  alone took 18.6 ms on the integrated GPU and 17.6 ms on the NPU in FP16.
  D-FINE-S took 8.6 ms and 88 ms. No convolutional YOLO was measured on
  that NPU. v0.5.0 and v0.6.0 use the same network and were not timed
  separately.

What the published versions offer today: Apache-2.0 code and weights,
four runtime dependencies (Pillow, NumPy, PyTorch and torchvision), and
published losses, intervals and limits. Detection training of v0.4.0 and
v0.5.0 used COCO train2017 alone. v0.6.0 also used unlabeled COCO images
with boxes from D-FINE-L.

### How the detector works

The three releases share four feature maps at strides of 4, 8, 16 and 32
pixels. A local RGB contrast path feeds the finest map. The
[feature maps](src/volokitin_vision/detectors/field/v04/model.py) exchange
information in both directions. Each detection head predicts class scores
and a distance distribution for each box edge.

The HGNetv2-B1 feature extractor starts from the public timm weights
[`hgnetv2_b1.ssld_stage2_ft_in1k`](https://huggingface.co/timm/hgnetv2_b1.ssld_stage2_ft_in1k/tree/ec7014d7f1d0dd1ea2bf3012bc51dc95c5919fd2).
Their authors trained them with SSLD distillation on ImageNet-1k and
images mined from ImageNet-22k, then fine-tuned them on ImageNet-1k. The
extractor accounts for 2,197,004 of the 5,903,772 parameters.
The v0.4.0 model trained for 100 epochs on 115,753 COCO train2017 images
with a global batch size of 32 across four RTX 3090s. The v0.5.0
update fine-tuned 815,728 parameters in the four detection heads for eight
epochs on 102,415 images. It alternated original and reduced-contrast
inputs with additional supervision from the parent on the original
image. The feature extractor and normalization statistics stayed fixed.
The fine-tuning trial stopped at its pre-registered primary check, and the
checkpoint was published as an explicitly selected preview by a separate
decision. See [E14](docs/research/preview.md#e14). The training code for
this update and the raw predictions behind the paired analysis are not
published. See [model provenance](DATASETS.md#vv-field-v050).

The v0.6.0 weights continue epoch 60 of the v0.4.0 training with all
parameters trained. They average nine weight sets from learning-rate
cycles on labeled COCO images and on unlabeled COCO images with boxes
from D-FINE-L. The [training tools](experiments/ptl01/README.md#tools)
are published. The intermediate weights and the raw predictions are not.
See [model provenance](DATASETS.md#vv-field-v060).

## People in 4K and 8K images

A 24-pixel person in a 3,840-pixel-wide frame shrinks to 4 pixels at
640. In a 7,680-pixel-wide frame the same person shrinks to 2 pixels.
Experimental `--mode tiled` adds overlapping crops at original resolution.
The [resolution study](docs/research/controls.md#a07) varied network
input size. Field's public adapter keeps a 640-pixel canvas when you
change the source crop. [How views affect detection](docs/research/views.md).

```bash
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.6.0.pt --classes person --mode tiled --score 0.65 --overlay tiles.jpg --json tiles.json
```

**Tiled quality on 4K and 8K frames is unverified for v0.5.0 and v0.6.0.**
The one tiled measurement of v0.6.0 is on VisDrone drone images, which are
at most 2,000 pixels wide: 19.34 AP against 17.09 for v0.5.0 over the
classes shared with COCO. The 0.65 value illustrates how
to set a cutoff. Validate it on your own images. From package 0.6.0 a
view filled with one exact color returns no boxes. A nearly uniform view,
such as a plain gray frame with a single changed pixel, can still return
dozens of boxes, some scored above 0.5. The 0.5.0 wheel does the same for
an exactly uniform gray frame. Gray areas inside a frame are not covered
either. Three validation photos padded to a square with gray bars returned
100 boxes each for v0.4.0 and v0.5.0, 76 to 97 of them inside the bars,
with scores up to 0.77 for v0.5.0 and 0.80 for v0.4.0. Black or white bars
added none. v0.6.0 was not tested this way. Pass the original image
without padding.

In the [earlier 4K and 8K study](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-hires.json),
tiled person AP fell from 19.84 for v0.2.0 to 16.88 for v0.4.0. At 0.25,
v0.4.0 found 434 of 771 labels with 2,162 unmatched detections. At 0.65,
it found 275 with 214 unmatched detections. The 0.65 cutoff was chosen on
these same images. These 77 development images
at 4K and four at 8K include proxy labels and repeated scenes.
[Dataset limitations](DATASETS.md#additional-evaluation-data).

## Train on your own classes

Put upright photos and a COCO detection file named `_annotations.coco.json`
in each of `my_dataset/train/` and `my_dataset/valid/`. Use the same class IDs
and names in both splits. Keep related scenes in one split.
See the [annotation example](docs/backend.md#train-on-your-own-classes).

```bash
volokitin-vision train --adapter field --device cpu --checkpoint VV-Field-v0.6.0.pt --dataset my_dataset --epochs 1 --output-dir trained
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint trained/model.pt --json custom.json --overlay custom.jpg
```

This updates the four detection heads on CPU or CUDA. One epoch checks
the workflow. Your new checkpoint needs [its own evaluation](docs/backend.md#evaluate)
on separate images. The adapter reports the version `custom` and applies
the default cutoff 0.25 again. `config.json` beside the checkpoint records
the version and SHA-256 of the checkpoint it started from.
Fine-tuning has only been smoke-tested. No accuracy benchmark for
fine-tuned models is published for any checkpoint.

## Reproduce the COCO evaluation

Place the original images in `/path/to/coco/val2017/` and the annotations
in `/path/to/coco/annotations/instances_val2017.json`. Install the COCO
extra from this checkout. From the extracted bundle, use
`python -m pip install "./volokitin_vision-0.6.0-py3-none-any.whl[field,coco]"`
instead of the first command.

```bash
python -m pip install -e ".[field,coco]"
volokitin-vision evaluate-coco --checkpoint VV-Field-v0.6.0.pt --root /path/to/coco --batch-size 8 --device cpu --output evaluation-060
```

The [evaluator](src/volokitin_vision/detectors/field/v04/coco.py) writes
`report.json` and `predictions.jsonl` to a new output directory. To compare
an earlier version, use its checkpoint and a second directory. Keep the
hardware, precision and batch size fixed. The release protocols of
[v0.6.0](docs/releases/field-0.6.0/README.md#evaluation-protocol) and
[v0.5.0](docs/releases/field-0.5.0/README.md#evaluation-protocol)
explain the separate threshold analyses.

This command gave 43.810 AP for v0.6.0 on the CPU of an Intel Core Ultra 9
386H. On the same 5,000 images with batch size 8 the evaluator gave
43.810049 AP on that CPU and 43.810047 AP on a GeForce RTX 3090 with
CUDA. Only v0.6.0 was repeated on CUDA in this check.

The published values of v0.4.0 and v0.5.0 used FP32 with TF32 disabled and
batch size one on an RTX 3090. From
package 0.6.0 the evaluator turns off TF32 and automatic mixed precision
itself and records the precision and TF32 settings it read during the run
and the environment in `report.json`. The 0.5.0 wheel leaves PyTorch's defaults,
which allow TF32 in CUDA convolutions. An earlier CUDA run of v0.4.0
scored 40.775 AP against 40.773 here. That run used batch size 8 and did
not record its TF32 state. Neither difference was tested separately. A CPU
run of the 0.5.0 wheel reproduced all 24 published values to within 0.001
points.
Across hardware, treat ±0.01 AP as a rough guide drawn from these few
runs, and compare both checkpoints in the same session.

## Research in the current checkout

[Research roadmap](docs/research.md) · [295 questions](docs/research/index.md) ·
[Evaluation protocol](docs/research/protocol.md) ·
[Agent guide](docs/agent-guide.md) · [Обзор на русском](docs/start-ru.md)

| Question | Evidence |
|---|---|
| Why keep the B2 model separate? | [E60](docs/research/preview.md#e01) reached 44.82 AP, with [recall](docs/research/preview.md#e02) and [throughput](docs/research/preview.md#e13) trade-offs. [The compact experiment](docs/research/preview.md#e14) used the B1 model. |
| What did Origin learn from scratch? | [Eight 16-epoch runs](docs/research/origin.md#o18) favored the wider model. L640 averaged 25.759 AP on 768 dev images. [The next comparison](docs/research/origin.md#o31) studies equal pixel budgets. |
| What helps small people in aerial frames? | [K10](docs/research/views.md#v09) used the internal M68 detector, whose weights are not available. After a new merger and recalibrated thresholds it matched 552 more annotated people of height 20–30 px, out of 18,014 on VisDrone B. Background errors rose from 446 to 547. [K11](docs/research/views.md#v10) compares larger whole-frame inputs with selective windows. |

The full checkout includes the [Windows CPU lab](docs/ptl-windows.md),
[Panther Lake experiments](experiments/ptl01/README.md) and
[source tools](docs/toolbox.md). The [Songdo study](papers/paper01/README.md)
uses VV-CarMap and saved RF-DETR Small detections.

## License and citation

The code and the VV Field v0.4.0, v0.5.0 and v0.6.0 weights use [Apache-2.0](LICENSE).
The license covers the author's rights. It does not clear the terms of
third-party datasets: the feature extractor was pretrained on ImageNet
data, which is provided for non-commercial research and education, and
the detector was trained on COCO. Part of the training boxes of v0.6.0
were predicted by D-FINE-L, which its authors publish under Apache-2.0.
Read [NOTICE](NOTICE) and
[data sources and terms](DATASETS.md) before commercial use.

No separate license was published for the v0.1.0 and v0.2.0 weights.
Their [release note](https://huggingface.co/yuravolokitin/vv-field-coco80/blob/784f196475916919d8131a6404f648b3e171dfcf/README.md)
applies Apache-2.0 to the code and makes no general statement for those
weights. The Hugging Face repository that hosts them carries a repository-level
`apache-2.0` tag, and no statement says whether it extends to these weights.
Their training included VisDrone2019-DET, for which no license
was found at its official source.

When [citing the software](CITATION.cff), include the Git revision,
checkpoint version, SHA-256 and evaluation settings.
