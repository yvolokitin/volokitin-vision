# Volokitin Vision 0.6.0

This page describes package 0.6.0, the wheel of the VV Field v0.6.0
release bundle. The v0.5.0 bundle contains the 0.5.0 wheel, which needs
Python 3.11–3.13 and does not know the v0.6.0 weights.

VV Field detects objects in photographs and returns boxes in the original
image coordinates. The package and the model weights are separate. Installing
this package leaves your existing checkpoints unchanged.

## Run VV Field offline

Use Python 3.11–3.14. Put the wheel in the current directory and compatible
dependency wheels, including PyTorch and torchvision, in `wheels/`. Supply
the trusted checkpoint `VV-Field-v0.6.0.pt` and your own `photo.jpg`.
The package is not on PyPI. Download the checkpoint and its SHA-256 from
https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.6.0
and read the documentation at
https://github.com/yvolokitin/volokitin-vision#readme

```bash
python -m pip install --no-index --find-links wheels "./volokitin_vision-0.6.0-py3-none-any.whl[field]"
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.6.0.pt --json result.json
```

Choose a fresh output filename. The CLI defaults to RF-DETR Small when
you omit `--adapter`. In Python, select the same Field checkpoint explicitly.

```python
from volokitin_vision import load_model

model = load_model("field", checkpoint="VV-Field-v0.6.0.pt", device="cpu")
assert model.adapter.version == "0.6.0"
result = model.predict("photo.jpg")
result.save_json("prediction.json")
```

## Check the model

The adapter identifies each published checkpoint by its SHA-256 digest.
The file name alone cannot select a model. Any other file in this format,
such as a fine-tuned or re-saved one, reports the version `custom`.

| File | SHA-256 |
|---|---|
| `VV-Field-v0.6.0.pt` | `e7f576aafe66c36573584e6db442c03fce9556a310557c1a1b180e931a0aec24` |
| `VV-Field-v0.5.0.pt` | `86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698` |
| `VV-Field-v0.4.0.pt` | `04769bcb49dfffccb0081fcc6a8f95f6abd0e635fd5ff35c2c791886eb8b0ec8` |

When you give no score, the package applies a cutoff of 0.283 to the
exact v0.6.0 file and 0.25 to every other one. Scores of v0.6.0 run
higher than those of the earlier versions, so a cutoff tuned for them
does not carry over. Validate the cutoff on your own images.

The source checkout's Field downloader still defaults to v0.4.0. To use
an earlier model here, pass `VV-Field-v0.5.0.pt` or `VV-Field-v0.4.0.pt`
instead. The three share one checkpoint format. v0.5.0 scores run
slightly lower than v0.4.0 scores. On COCO val2017 a v0.5.0 cutoff of
0.232265 matched the false-box count of v0.4.0 at the default 0.25, while
the two models detected different objects. E60 is a separate research
preview with a different architecture. Its results do not apply to these
weights.

## Limits

Field uses a single 640 × 640 view by default and returns at most 100
boxes per image. A score threshold does not guarantee a false alarm rate.
Check it on representative backgrounds. On 48 COCO val2017 images without
annotated objects v0.6.0 returned 93 boxes and v0.5.0 returned 76. Some
objects may be unannotated. A nearly uniform image can return many boxes.
Tiled detection is experimental. For v0.6.0 it was measured on VisDrone
only. Validate it separately on your own images. Head fine-tuning produces a custom model that needs its own
evaluation.

See the Apache-2.0 license and attribution notice included with the package.
The license covers the author's rights. The feature extractor was
pretrained on ImageNet data and the detector on COCO, and their terms may
affect your use. Part of the training boxes of v0.6.0 were predicted by
D-FINE-L.
