# Volokitin Vision 0.5.1

This page describes package 0.5.1, which is built from the source checkout.
The v0.5.0 release bundle contains the 0.5.0 wheel. For that wheel use
Python 3.11–3.13 and the file name
`volokitin_vision-0.5.0-py3-none-any.whl` in the command below.

VV Field detects objects in photographs and returns boxes in the original
image coordinates. The package and the model weights are separate. Installing
this package leaves your existing checkpoints unchanged.

## Run VV Field offline

Use Python 3.11–3.14. Put the wheel in the current directory and compatible
dependency wheels, including PyTorch and torchvision, in `wheels/`. Supply
the trusted checkpoint `VV-Field-v0.5.0.pt` and your own `photo.jpg`.
The package is not on PyPI. Download the checkpoint and its SHA-256 from
https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0
and read the documentation at
https://github.com/yvolokitin/volokitin-vision#readme

```bash
python -m pip install --no-index --find-links wheels "./volokitin_vision-0.5.1-py3-none-any.whl[field]"
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.5.0.pt --json result.json
```

Choose a fresh output filename. The CLI defaults to RF-DETR Small when
you omit `--adapter`. In Python, select the same Field checkpoint explicitly.

```python
from volokitin_vision import load_model

model = load_model("field", checkpoint="VV-Field-v0.5.0.pt", device="cpu")
assert model.adapter.version == "0.5.0"
result = model.predict("photo.jpg")
result.save_json("prediction.json")
```

## Check the model

The source checkout's Field downloader still defaults to v0.4.0. To use
that model here, pass `VV-Field-v0.4.0.pt` instead. The adapter identifies
each published checkpoint by its SHA-256 digest. The file name alone cannot
select a model. The expected digest for `VV-Field-v0.5.0.pt` is
`86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698`.
For `VV-Field-v0.4.0.pt` it is
`04769bcb49dfffccb0081fcc6a8f95f6abd0e635fd5ff35c2c791886eb8b0ec8`.
Any other file in this format, such as a fine-tuned or re-saved one,
reports the version `custom`.

The v0.5.0 weights use the same checkpoint format as v0.4.0. E60 is a
separate research preview with a different architecture. Its results
do not apply to these weights. v0.5.0 scores run slightly lower than
v0.4.0 scores. On COCO val2017 a v0.5.0 cutoff of 0.232265 matched the
false-box count of v0.4.0 at the default 0.25, while the two models
detected different objects. Validate the cutoff on your own images.

This package also recognizes VV Field v0.6.0, which is not released. It
applies a cutoff of 0.283 to that exact file and 0.25 to every other one
when you give no score. The digest of `VV-Field-v0.6.0.pt` is
`e7f576aafe66c36573584e6db442c03fce9556a310557c1a1b180e931a0aec24`.

## Limits

Field uses a single 640 × 640 view by default and returns at most 100
boxes per image. A score threshold does not guarantee a false alarm rate.
Check it on representative backgrounds. A nearly uniform image can
return many boxes.
Tiled detection is experimental for v0.5.0. Validate it separately on your
own images. Head fine-tuning produces a custom model that needs its own
evaluation.

See the Apache-2.0 license and attribution notice included with the package.
The license covers the author's rights. The feature extractor was
pretrained on ImageNet data and the detector on COCO, and their terms may
affect your use.
