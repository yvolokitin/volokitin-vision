# VV Field v0.5.0 · Whole-image research preview

> Revised on 31 December 2026 after an internal audit of the release with automated checks. The copy attached to the GitHub release and inside the bundle keeps the text of 30 December. See [what changed](README.md#errata-since-publication).

The new checkpoint improves COCO box AP from **40.773 to 40.929** with the same 5.90 million parameters. Its scores run slightly lower, so at the unchanged default cutoff of 0.25 it produces **5,485 fewer false boxes and 328 fewer true detections** on 5,000 validation images. Near the default cutoff the totals of true and false boxes behave like a shift of the score scale: v0.4.0 at a cutoff of 0.267653 returns the same number of false boxes and 19 more true detections, within noise. The two models still find different objects, so validate the cutoff on representative images before migrating. The clearest gain is at an equal number of false boxes in the strict range. At one common cutoff the result depends on the cutoff: at 0.90 v0.5.0 kept 176 more true detections and 36 fewer false boxes, and at 0.25 it kept 328 fewer true detections and 5,485 fewer false boxes. The default Field download stays at v0.4.0.

## Quick start

Extract this bundle to an empty directory. Open a terminal in it, create and activate a Python 3.11–3.13 virtual environment there and add your own photo.jpg. Use fresh output names. The wheel expects compatible dependencies, including PyTorch and torchvision. For an offline install, supply them in wheels/ and add --no-index --find-links wheels to pip install.

~~~sh
shasum -a 256 -c SHA256SUMS
python -m pip install "./volokitin_vision-0.5.0-py3-none-any.whl[field]"
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.5.0.pt --json result.json
~~~

The first command checks the extracted files on macOS and Linux. The SHA-256 of the bundle itself is `8ce358ea4f4338f94f21bc05cf60354e8bea620290d837c68e2f4795b1ba9116`.

Use the explicit Field adapter and checkpoint together. The JSON reports boxes in the original image coordinates. The package identifies the checkpoint by its SHA-256 digest. The Python package version and the selected detector version can differ. The raw .pt file is also suitable for a local checkpoint path. Extract the bundle first.

## Scope of the update

- This optional checkpoint fine-tunes the detection heads of v0.4.0. It keeps the original architecture, 80 classes and checkpoint format.
- Eleven of twelve aggregate COCO metrics increased. After correcting for twelve comparisons two changes remain, AP and large-object recall. The one decrease, 0.178 points of small-object recall, is within image-sampling noise.
- At 500 and 5,000 false boxes v0.5.0 found 343 and 230 more objects. At 5,000 false boxes they fell on 46 more images (interval +11 to +69). At 500 the difference of 19 images is within noise. Near the default cutoff, at an equal number of false boxes, the totals of true detections differ within noise (−19 and −11). About 300 objects are exchanged in each direction, and the false boxes of v0.5.0 fall on 45 and 47 fewer images.
- The package reports the version of the selected model and keeps existing Field checkpoints usable. The separate E60 preview uses different weights.
- The evaluation covers a single 640 × 640 view. Tiled inference remains experimental. Validate thresholds on separate, representative data before deployment.
- The fine-tuning trial stopped at its pre-registered primary check. This preview was published by a separate decision.

Read the [model card](MODEL-CARD.md), [metrics](VV-Field-v0.5.0-metrics.json), [Russian instructions](README-RU.md), [license](LICENSE) and [attribution](NOTICE). The bundle includes a wheel, a Python source distribution, weights, evaluation tables and SHA256SUMS. It contains no training images or runtime dependency wheels. The `README.md` and `CHANGELOG.md` inside the source distribution are drafts from before the release. The automatic source archives of the release tag contain commit `c77f631`, which predates v0.5.0 support. The Python modules of the wheel are identical to commit `ead3567`.
