# VV Field v0.5.0 · COCO-80 Research Preview

[Download bundle](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.zip) ·
[Quick start](../../../README.md#quick-start) ·
[Инструкция на русском](README-RU.md) · [Model card](MODEL-CARD.md) ·
[Release notes](RELEASE-NOTES.md)

A more accurate checkpoint followed on 1 January 2027: [VV Field v0.6.0](../field-0.6.0/README.md).

**v0.5.0 ranks confident detections slightly better. Its score scale is
lower, so an unchanged cutoff of 0.25 keeps fewer boxes, true and false.**
On the same 5,000 COCO validation images, box AP rose from 40.773 to
40.929. At `score > 0.25` the new checkpoint returned 5,485 fewer false
boxes and 328 fewer true detections. v0.4.0 at `score > 0.267653` returns
the same number of false boxes and 19 more true detections, within noise,
so near the default cutoff the totals of true and false boxes behave like a
shift of the score scale. The two models still find different objects. If you already use v0.4.0, compare both models at
your production cutoff on representative images before switching.

Both checkpoints use the same 5,903,772-parameter detector, 20.7 GFLOPs
at 640 × 640. The update fine-tuned the four detection heads for eight
epochs. See the
[training data and checkpoint lineage](../../../DATASETS.md#vv-field-v050).
The [E60 experiment](../../research/preview.md#e01) uses a different model.
[Other detectors of this size](../../../README.md#how-vv-field-compares)
report higher AP.

This page was revised on 31 December 2026 after an internal audit of the
release with automated checks.
See the [errata](#errata-since-publication).

## Choose a download

| File | When to use it |
|---|---|
| [Bundle · 22.4 MB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.zip) | Start here. Extract it and follow the [installation steps](RELEASE-NOTES.md#quick-start). |
| [Checkpoint · 24.1 MB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.pt) | Use the original `.pt` file with an existing installation. The adapter identifies the release by its exact bytes. |
| [Wheel](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/volokitin_vision-0.5.0-py3-none-any.whl) · [Source distribution](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/volokitin_vision-0.5.0.tar.gz) | Install or inspect the Python package. Download weights separately. |
| [SHA256SUMS](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/SHA256SUMS) | Verify the named files on the [release page](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0). A [copy](SHA256SUMS) is kept beside this page. |

GitHub's automatic source archives for the release tag contain commit
`c77f631`. That source predates v0.5.0 support: it builds package 0.5.0a1
and labels the v0.5.0 file as 0.4.0. The Python modules of the wheel are
identical to commit `ead3567`.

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

Eleven of the twelve point estimates rose. The largest gains were for
large objects. Seven changes have a 95% paired bootstrap interval that
excludes zero: AP, AP50, AP75, AP large, AR10, AR100 and AR large. After a
Holm correction for twelve comparisons two remain, AP and AR large. The other
changes are within image-sampling noise, including small-object AP and
the −0.178 for small-object recall (interval −0.49 to +0.13).

## What changes at the same score?

At `score > 0.25` the new detector retained 26,255 previous matches,
lost 505 and gained 177. Of the 806 objects measuring 20–30 pixels on
**both** sides, it retained 497, lost 17 and gained one.

By COCO area, small objects account for 185 of the net decrease of 328
matches: 9,213 fell to 9,028 of 15,264. On a grid of common cutoffs from 0.01 to 0.99 in steps
of 0.01, v0.5.0 found fewer objects than v0.4.0 from 0.03 to 0.69 and from
0.93 to 0.99, and more at 0.01, 0.02 and from 0.70 to 0.92. Between grid
points the sign can differ. At 0.68928 it found 5 more. At 0.01, 0.02,
0.69, 0.70 and 0.93, the differences (+10, +1, −6, +10 and −32
respectively) fall within image-sampling noise.

| Common cutoff | 0.10 | 0.25 | 0.50 | 0.75 | 0.90 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| True detections, v0.5.0 minus v0.4.0 | −169 | −328 | −170 | +78 | +176 | −252 |
| False boxes, v0.5.0 minus v0.4.0 | −20,520 | −5,485 | −940 | −177 | −36 | −60 |

The [80-class table](VV-Field-v0.5.0-classes.csv) gives per-class AP and
the number of matches at this score.

| Change in class AP | More matches | Same number | Fewer matches | Classes |
|---|---:|---:|---:|---:|
| Higher | 5 | 9 | 39 | 53 |
| Lower | 3 | 4 | 20 | 27 |
| Total | 8 | 13 | 59 | 80 |

AP point estimates rose for 53 classes and fell for 27. In the later
10,000 resamples the 95% interval of the AP change excludes zero for four
classes, all upward: person, cat, cow and chair. No per-class analysis was
planned in advance and these intervals carry no correction for 80 classes.
The 1,000 published resamples add bicycle to the list. A later check with
5,000 paired permutations gives unadjusted p-values below 0.05 for cat,
person, cow and handbag, and 0.15 for chair. After a Holm correction for
80 classes only cat remains, with an adjusted p-value of about 0.03 that
rests on a single exceedance in 5,000 permutations. That is too coarse to
name a class as improved, and the intervals do not show that any class is
unchanged. The
share of classes that lost matches is close whether AP rose (39 of 53) or
fell (20 of 27). This fits a lower score scale but does not show that the
loss is unrelated to the AP change of a class. With the v0.5.0 cutoff at
0.232265, which returns the false boxes of v0.4.0 at 0.25, 35 classes lose
matches, 35 gain and 10 are unchanged. With v0.4.0 raised to 0.267653
instead, the counts are 29, 35 and 16.

For example, person AP rose from 54.898 to 55.025, while matches at 0.25
fell from 9,315 to 9,264. Check the classes you depend on. A class with few
annotations can swing considerably with a handful of changed detections.

## What changes at the same number of false boxes?

Each cell shows v0.4.0 → v0.5.0. An affected image contains at least one
false box. A single image can contain many.

| Setting | True detections | False boxes | Affected images | Matches, 20–30 px |
|:---|---:|---:|---:|---:|
| Default | 26,760 → 26,432 | 48,018 → 42,533 | 4,138 → 4,027 | 514 → 498 |
| Equal: v0.4.0 at 0.267653, v0.5.0 at 0.25 | 26,451 → 26,432 | 42,533 → 42,533 | 4,072 → 4,027 | 501 → 498 |
| Equal: v0.4.0 at 0.25, v0.5.0 at 0.232265 | 26,760 → 26,749 | 48,018 → 48,018 | 4,138 → 4,091 | 514 → 510 |
| Standard | 21,587 → 21,623 | 9,176 → 9,037 | 2,732 → 2,710 | 344 → 343 |
| Strict | 11,313 → 11,717 | 953 → 966 | 523 → 546 | 76 → 77 |
| Matched 5,000 false boxes | 19,152 → 19,382 | 5,000 → 5,000 | 1,972 → 2,018 | 259 → 266 |
| Matched 500 false boxes | 8,195 → 8,538 | 500 → 500 | 294 → 313 | 50 → 50 |

**The two equal rows** move one cutoff until both models return the same
number of false boxes near the default. The differences in true
detections, −19 (interval −66 to +26) and −11 (−59 to +37), are within
noise, as are those for the 20–30 px objects (−3 and −4). COCO AP of only
the boxes above 0.25 is 39.684 for v0.4.0 and 39.630 for v0.5.0 (−0.054,
interval −0.17 to +0.04, within noise). The models are not interchangeable
in these rows. v0.5.0 missed 302 and 318 objects that v0.4.0 found and
found 283 and 307 others, and its false boxes fell on 45 and 47 fewer
images (intervals −66 to −25 and −66 to −28). Both cutoffs were found
afterwards on these same images, and the counts depend on their last
digits: 0.2677 and 0.2323 return 42,522 and 48,013 false boxes. Resampling
the images moves the matched cutoffs within about 0.267 to 0.268 for v0.4.0
and 0.232 to 0.233 for v0.5.0. Treat 0.267653 and 0.232265 as a record of
this comparison and not as settings, and validate the cutoff on
representative images before migrating.

**Standard and strict** use separate cutoffs for each checkpoint, fixed on
4,096 train2017 images. These images were excluded from the v0.5.0
fine-tuning but were part of the v0.4.0 training set, which probably made
the cutoffs optimistic. The target averages were 1.0 and 0.1 false boxes
per image. On a second panel of such training images the standard cutoffs
returned 0.92 to 0.94 per image. Both models returned about 1.8 to 1.9
times the targets on validation. Calibration on unseen images was not
tested. For v0.5.0 the observed rates were 1.8074 and 0.1932. Calibrate on
images outside every training set. The
[operating-point CSV](VV-Field-v0.5.0-points.csv)
lists the exact scores, ignored detections and changes in matched objects.

**Matched counts** compare the ranked lists retrospectively. With 500
false boxes v0.5.0 found 343 more objects (interval +181 to +679) and with
5,000 it found 230 more (+161 to +340). At 10,000 the gain is 129 (+52 to
+172). At 20,000, four per image, it is 43 and within noise (−15 to +103).
The false boxes appeared on 19 more images at 500 (−3 to +31) and on 46
more at 5,000 (+11 to +69). The matched rows provide no deployment cutoff.
If an alert costs time per image, measure affected images as well as total
false boxes.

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
- **Later recomputation.** With 10,000 draws the AP interval is +0.057 to
  +0.248 and a paired permutation test gives p = 0.002. The intervals for
  equal and matched false-box counts use 10,000 paired image resamples.
  For the two equal rows the cutoffs stay fixed. For the matched budgets
  each resample finds its own cutoff.
- **Training runs.** Three fine-tuning seeds of this recipe scored +0.145,
  +0.134 and +0.152 AP over v0.4.0 on a 768-image development panel. For a
  panel of this size image sampling alone gives a standard error of about
  0.13 to 0.14 AP for the difference between two models. This is a guide
  from drawing 768 val2017 images with replacement for this model pair and
  was not measured on the panel. Only the first
  seed was scored on val2017. The parent was trained once.

See the [COCO commands](../../../README.md#reproduce-the-coco-evaluation)
for the ranking evaluation. The [metrics JSON](VV-Field-v0.5.0-metrics.json)
records environment versions, annotation and checkpoint hashes, seeds,
scores and intervals. The operating-point tables are separate analyses.

## Limits and terms

COCO val2017 has been scored repeatedly in this project, including the
selection of earlier releases. The v0.5.0 weights and cutoffs were fixed
before their single val2017 run. No untouched test set exists for this
comparison. The fine-tuning trial stopped at its pre-registered primary
check: eight of twelve checks passed, all four false-box ceilings failed
after threshold transfer, and the confirmation runs were not trained.
Publishing the checkpoint as an explicitly selected preview was a separate
decision. See [E14](../../research/preview.md#e14).

The [external checks](MODEL-CARD.md#external-checks-and-limitations)
cover weather changes and a small set of possible empty scenes. They cannot
establish a field false-alarm rate. Tiled, night and native 4K/8K performance
remain unverified for this checkpoint. The timing check supports no package
speedup claim. The training code and the raw predictions are not published.

**Related result.** Coordinate voting, a change to post-processing with no
training, scored 41.045 AP, 43.533 AP75, 21.031 small-object AP and 56.985
AR100 on v0.4.0 in the [Panther Lake series](../../../experiments/ptl01/README.md).
That is +0.272 AP against +0.156 for this fine-tuning. No interval was
computed for it, its cost in time is not reported and it was not combined
with v0.5.0.

The code and checkpoint use [Apache-2.0](LICENSE). The license covers the
author's rights. It does not clear the terms of ImageNet, used to pretrain
the feature extractor, or of COCO. See [NOTICE](NOTICE)
and the [dataset sources](../../../DATASETS.md#vv-field-v050).

## Errata since publication

The files attached to the GitHub release and packed in the bundle are
unchanged. [SHA256SUMS](SHA256SUMS) beside this page is the published list
and describes those attachments. Four documents in this folder were
revised on 31 December 2026 and no longer match it: `MODEL-CARD.md`,
`RELEASE-NOTES.md`, `README-RU.md` and `NOTICE`. The weights, the three
CSV tables and the metrics JSON are untouched. The Published text column
paraphrases the release page, the model card and the repository documents
of 30 December.

| Topic | Published text | Correction |
|---|---|---|
| Default cutoff | Fewer false boxes for fewer true detections, read as a trade-off | The score scale moved. v0.4.0 at 0.267653 returns the same number of false boxes and 19 more true detections, within noise. The models find different objects: about 300 are exchanged in each direction |
| Twelve metrics | Eleven rose, small-object recall fell | Two changes survive a correction for twelve comparisons. The decrease is within noise |
| Class table | An AP gain alone is a poor guide to migration | The table reflects the common cutoff. The share of classes losing matches is close whether AP rose or fell. No per-class analysis was planned, and no class is named as improved or unchanged |
| Calibration panel | A separate calibration panel. Elsewhere: the parent may have seen it | All calibration and transfer images were part of the v0.4.0 training set |
| Matched budgets | More images contained a false detection | True at 5,000 false boxes. Within noise at 500. Reversed near the default cutoff, with 45 and 47 fewer images |
| Pretraining | ImageNet initialization | SSLD-distilled timm weights trained on ImageNet-1k and images mined from ImageNet-22k |
| Trial status | Not stated | The fine-tuning trial stopped at its primary check. See [E14](../../research/preview.md#e14) |
| Model identity | Re-saving can break identification | The 0.5.0 wheel labels any unrecognised file 0.4.0. Package 0.6.0 reports `custom` |
| TF32 | Disabled in the published run | The 0.5.0 wheel's `evaluate-coco` does not disable it. Package 0.6.0 does |
| Source archives | Contain the base revision | They contain commit `c77f631`, which cannot identify v0.5.0. The wheel matches `ead3567` |
| Source distribution | — | Its `README.md` and `CHANGELOG.md` are drafts that describe v0.4.0 |
| Bundle | — | It carries Russian instructions and release notes but no English README. Use this page |
| Strict cutoffs | — | The gain holds at an equal number of false boxes. On a grid of common cutoffs from 0.01 to 0.99 in steps of 0.01, v0.5.0 keeps more true detections at 0.01, 0.02 and from 0.70 to 0.92 and fewer from 0.03 to 0.69 and from 0.93 to 0.99 |
| Advice on recall | Start with v0.4.0 if recall at an unchanged cutoff matters | On val2017 v0.5.0 at 0.232265 returns the false-box count of v0.4.0 at 0.25, with 318 objects lost and 307 others gained. Treat it as a record of this comparison and validate the cutoff on representative images |
| License and dataset terms | Apache-2.0, see NOTICE | The license covers the author's rights. ImageNet and COCO terms may affect your use. See [NOTICE](NOTICE) |
| Benchmark reuse | Used in prior development | val2017 was scored repeatedly, including the selection of earlier releases. No untouched test set exists |
| Uniform frames | Not stated | A plain gray frame can fill the output with boxes, and so can gray padding added by the caller. Package 0.6.0 returns none for a view of one exact color only |
| Other detectors | Not stated | More accurate detectors of this size exist. See [the comparison](../../../README.md#how-vv-field-compares) |
