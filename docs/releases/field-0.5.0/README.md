# VV Field v0.5.0 · COCO-80 Research Preview

[Download bundle](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.zip) ·
[Quick start](../../../README.md#quick-start) ·
[Инструкция на русском](README-RU.md) · [Model card](MODEL-CARD.md) ·
[Release notes](RELEASE-NOTES.md)

**v0.5.0 ranks detections slightly better, but misses more objects at the
default cutoff.** On the same 5,000 COCO validation images, box AP rose from
40.773 to 40.929. At `score > 0.25` the new checkpoint returned 5,485 fewer
false boxes and 328 fewer true detections. If you already use v0.4.0, compare
both models at your production cutoff before switching.

Both checkpoints use the same 5,903,772-parameter detector. The update
fine-tuned the four detection heads for eight epochs. See the
[training data and checkpoint lineage](../../../DATASETS.md#vv-field-v050).
The [E60 experiment](../../research/preview.md#e01) uses a different model.

## Choose a download

| File | When to use it |
|---|---|
| [Bundle · 22.4 MB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.zip) | Start here. Extract it and follow the [installation steps](../../../README.md#from-the-v050-bundle). |
| [Checkpoint · 24.1 MB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.pt) | Use the original `.pt` file with an existing installation. The adapter identifies the release by its exact bytes. |
| [Wheel](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/volokitin_vision-0.5.0-py3-none-any.whl) · [Source distribution](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/volokitin_vision-0.5.0.tar.gz) | Install or inspect the Python package. Download weights separately. |
| [SHA256SUMS](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/SHA256SUMS) | Verify the named files on the [release page](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0). GitHub's automatic source archives contain the base revision. |

The default Field download is v0.4.0. In the source checkout, use
`python -m tools.fetch_field --version 0.5.0 --output VV-Field-v0.5.0.pt`
to request the preview. The expected checkpoint SHA-256 is
`86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698`.

## All 12 COCO metrics

Higher is better. AP measures precision across recall levels. AR measures
average recall. Both use a 0–100 scale here. Changes are v0.5.0 minus
v0.4.0 in points, calculated [before rounding](VV-Field-v0.5.0-comparison.csv).

| COCO bbox | v0.4.0 | v0.5.0 | Change |
|:---|---:|---:|---:|
| **AP** | **40.773** | **40.929** | **+0.156** |
| AP50 | 58.934 | 59.137 | +0.202 |
| AP75 | 43.165 | 43.384 | +0.219 |
| AP small | 20.800 | 20.855 | +0.056 |
| AP medium | 44.358 | 44.478 | +0.120 |
| AP large | 57.143 | 57.498 | +0.354 |
| AR1 | 33.132 | 33.211 | +0.079 |
| AR10 | 52.697 | 52.859 | +0.162 |
| AR100 | 56.396 | 56.538 | +0.142 |
| AR small | 35.680 | 35.502 | −0.178 |
| AR medium | 60.640 | 60.708 | +0.068 |
| AR large | 72.808 | 73.365 | +0.557 |

Eleven metrics rose. The largest gains were for large objects. Small-object
recall fell, and the interval for the change in small-object AP includes zero.

## What changes at the same score?

At `score > 0.25` the new detector retained 26,255 previous matches,
lost 505 and gained 177. Of the 806 objects measuring 20–30 pixels on
**both** sides, it retained 497, lost 17 and gained one.

The [80-class table](VV-Field-v0.5.0-classes.csv) gives per-class AP and
the number of matches at this score. Grouping classes by both changes shows
why an AP gain alone is a poor guide to migration.

| Change in class AP | More matches | Same number | Fewer matches | Classes |
|---|---:|---:|---:|---:|
| Higher | 5 | 9 | **39** | 53 |
| Lower | 3 | 4 | 20 | 27 |
| Total | 8 | 13 | 59 | 80 |

For example, person AP rose from 54.898 to 55.025, while matches fell
from 9,315 to 9,264. Check the classes you depend on. A class with few
annotations can swing considerably with a handful of changed detections.

## What changes at the same number of false boxes?

Each cell shows v0.4.0 → v0.5.0. An affected image contains at least one
false box. A single image can contain many.

| Setting | True detections | False boxes | Affected images | Matches, 20–30 px |
|:---|---:|---:|---:|---:|
| Default | 26,760 → 26,432 | 48,018 → 42,533 | 4,138 → 4,027 | 514 → 498 |
| Standard | 21,587 → 21,623 | 9,176 → 9,037 | 2,732 → 2,710 | 344 → 343 |
| Strict | 11,313 → 11,717 | 953 → 966 | 523 → 546 | 76 → 77 |
| Matched 5,000 false boxes | 19,152 → 19,382 | 5,000 → 5,000 | 1,972 → 2,018 | 259 → 266 |
| Matched 500 false boxes | 8,195 → 8,538 | 500 → 500 | 294 → 313 | 50 → 50 |

**Standard and strict** use separate cutoffs for each checkpoint, fixed on
a calibration panel. The target averages were 1.0 and 0.1 false boxes per
image. Both models exceeded both targets on validation. For v0.5.0, the
observed rates were 1.8074 and 0.1932. The [operating-point CSV](VV-Field-v0.5.0-points.csv)
lists the exact scores, ignored detections and changes in matched objects.

**Matched counts** compare the ranked lists retrospectively. With 500
false boxes, v0.5.0 found 343 more objects, while false boxes appeared on
19 more images. The matched rows provide no deployment cutoff. If an alert
costs time per image, measure affected images as well as total false boxes.

## Evaluation protocol

- **Ranking.** One 640 × 640 view per COCO val2017 image, 80 categories,
  batch size 1, FP32 on an RTX 3090 with TF32 disabled. Each image retained
  up to 100 detections across all classes before `pycocotools` 2.0.11
  bbox evaluation. AP averages IoU thresholds 0.50–0.95. The ranked list
  is evaluated without the 0.25 cutoff.
- **Counts.** Filter scores strictly above the stated threshold. Match
  predictions in descending score order to unmatched same-class objects
  at IoU ≥ 0.50. Ignore unmatched predictions if a same-class crowd
  region covers at least half the predicted box. The 36,335 non-crowd
  objects include 806 with original width and height in [20, 30] pixels.
  This subset differs from COCO's small-object area category.
- **Uncertainty.** With 1,000 paired image bootstrap draws, the central
  95% interval was +0.055 to +0.247 points for AP and −0.300 to +0.429
  for small-object AP. Depending on the draw, 76–80 classes contributed
  to small-object AP. In 4,000 paired draws at the default cutoff, the
  interval for the change in true detections was −382 to −276. These
  intervals describe the image mix with fixed predictions. They do not
  measure variation across training runs or independent sites.

See the [COCO commands](../../../README.md#reproduce-the-coco-evaluation)
for the ranking evaluation. The [metrics JSON](VV-Field-v0.5.0-metrics.json)
records environment versions, annotation and checkpoint hashes, seeds,
scores and intervals. The operating-point tables are separate analyses.

## Limits and terms

COCO val2017 was used in earlier development. The [external checks](MODEL-CARD.md#external-checks-and-limitations)
cover weather changes and a small set of possible empty scenes. They cannot
establish a field false-alarm rate. Tiled, night and native 4K/8K performance
remain unverified for this checkpoint. The timing check supports no package
speedup claim.

The code and checkpoint use [Apache-2.0](LICENSE). See [NOTICE](NOTICE)
and the [dataset sources](../../../DATASETS.md#additional-evaluation-data).
