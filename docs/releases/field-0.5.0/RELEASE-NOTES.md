# VV Field v0.5.0 · Whole-image research preview

The new checkpoint improves COCO box AP from **40.773 to 40.929** with the same 5.90 million parameters. At the default score cutoff of 0.25 it produces **5,485 fewer false boxes and 328 fewer true detections** on 5,000 validation images. Evaluate the cost of missed objects before switching. The default Field download stays at v0.4.0.

## Quick start

Extract this bundle to an empty directory. Open it in an activated Python 3.11–3.13 virtual environment and add your own photo.jpg. Use fresh output names. The wheel expects compatible dependencies, including PyTorch and torchvision. For an offline install, supply them in wheels/ and add --no-index --find-links wheels to pip install.

~~~sh
python -m pip install "./volokitin_vision-0.5.0-py3-none-any.whl[field]"
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.5.0.pt --json result.json
~~~

Use the explicit Field adapter and checkpoint together. The JSON reports boxes in the original image coordinates. The package identifies the checkpoint by its SHA-256 digest. The Python package version and the selected detector version can differ. The raw .pt file is also suitable for a local checkpoint path. Extract the bundle first.

## Scope of the update

- This optional checkpoint fine-tunes the detection heads of v0.4.0. It keeps the original architecture, 80 classes and checkpoint format.
- Eleven of twelve aggregate COCO metrics increased. Small-object recall fell by 0.178 points. At matched false-positive counts, more objects were found but more images contained a false detection.
- The package reports the version of the selected model and keeps existing Field checkpoints usable. The separate E60 preview uses different weights.
- The evaluation covers a single 640 × 640 view. Tiled inference remains experimental. Validate thresholds on separate, representative data before deployment.

Read the [model card](MODEL-CARD.md), [metrics](VV-Field-v0.5.0-metrics.json), [Russian instructions](README-RU.md), [license](LICENSE) and [attribution](NOTICE). The bundle includes a wheel, a Python source distribution, weights, evaluation tables and SHA256SUMS. It contains no training images or runtime dependency wheels.
