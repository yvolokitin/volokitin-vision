# Volokitin Vision 0.5.0

VV Field detects objects in photographs and returns boxes in the original
image coordinates. The package and the model weights are separate. Installing
this package leaves your existing checkpoints unchanged.

## Run VV Field offline

Use Python 3.11–3.13. Put the wheel in the current directory and compatible
dependency wheels, including PyTorch and torchvision, in `wheels/`. Supply
the trusted checkpoint `VV-Field-v0.5.0.pt` and your own `photo.jpg`.

```bash
python -m pip install --no-index --find-links wheels "./volokitin_vision-0.5.0-py3-none-any.whl[field]"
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
the v0.5.0 checkpoint by its SHA-256 digest. The file name alone cannot
select a model. The expected digest for `VV-Field-v0.5.0.pt` is
`86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698`.

The v0.5.0 weights use the same checkpoint format as v0.4.0. E60 is a
separate research preview with a different architecture. Its results
do not apply to these weights.

## Limits

Field uses a single 640 × 640 view by default. A score threshold does
not guarantee a false alarm rate. Check it on representative backgrounds.
Tiled detection is experimental for v0.5.0. Validate it separately on your
own images. Head fine-tuning produces a custom model that needs its own
evaluation.

See the Apache-2.0 license and attribution notice included with the package.
