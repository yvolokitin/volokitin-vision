# VV Field v0.5.0

> Revised on 31 December 2026 after an internal audit of the release with automated checks. The copy attached to the GitHub release and inside the bundle keeps the text of 30 December. The weights and the measurements are unchanged. See [what changed](README.md#errata-since-publication).

**Intended use** • Whole-image object detection for the 80 COCO classes. This is an optional research preview. Its scores run slightly lower than those of v0.4.0. At the unchanged default cutoff it returned 11.4% fewer false boxes and 1.2% fewer true detections on the validation benchmark, including 16 fewer objects with both dimensions from 20 to 30 pixels. Raising the v0.4.0 cutoff to 0.267653 returns the same number of false boxes. The two models then differ by 19 true detections, within noise (v0.5.0 minus v0.4.0: −19, interval −66 to +26), and by 3 of those small objects (−3, interval −9 to +3). They are not interchangeable: v0.5.0 missed 302 objects that v0.4.0 found and found 283 others. On COCO val2017 a v0.5.0 cutoff of 0.232265 matched the false-box count of v0.4.0 at 0.25. Treat this retrospective figure as a record of the comparison and validate the cutoff on representative images before migrating. At strict false-box budgets, v0.5.0 found more objects. At a shared cutoff, the result depends on the cutoff. At 0.90, v0.5.0 returned 176 more true detections and 36 fewer false boxes.

## Checkpoint

| Property | Value |
|---|---|
| Author | Yura Volokitin |
| Released | 30 December 2026 |
| File | VV-Field-v0.5.0.pt |
| SHA-256 | 86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698 |
| Model size | 5,903,772 parameters, 24,067,513 bytes, 20.7 GFLOPs at 640 × 640 |
| Input | One 640 × 640 view, results in original image coordinates |
| Output | At most 100 boxes per image after per-class NMS at IoU 0.55 over 800 candidates |
| Formats | PyTorch checkpoint only. No exports or quantized variants |
| Lineage | VV Field v0.4.0, HGNetv2-B1 feature extractor, four detection heads |
| Training data | COCO train2017 only. The feature extractor starts from timm HGNetv2-B1 weights trained with SSLD distillation on ImageNet-1k and images mined from ImageNet-22k |
| License | Apache-2.0 for the package and these weights. Dataset terms may still apply to your use. See LICENSE, NOTICE and [data sources](../../../DATASETS.md#vv-field-v050). |

The model uses v0.4.0 serialization, so neither the file name nor its contents name the release. The package identifies v0.5.0 by the exact file digest. From package 0.5.1 a re-saved, fine-tuned or otherwise altered file reports the version `custom`. The 0.5.0 wheel labels such a file 0.4.0. The separate E60 architecture is outside this comparison.

Starting with v0.4.0, we fine-tuned 815,728 parameters in the detection heads for eight epochs on 102,415 COCO train2017 images. The feature extractor and normalization statistics stayed fixed. Half-contrast inputs alternated with original images. The parent detector on the original image provided additional supervision for localization and class scores. The checkpoint uses an exponential moving average. Only 88 tensors differ from the parent, all in the heads.

The fine-tuning trial that produced this checkpoint stopped at its pre-registered primary check. Eight of twelve checks passed. All four false-box ceilings failed after threshold transfer, and the planned confirmation runs were not trained. The checkpoint, epoch and cutoffs were fixed before the val2017 run. Publishing it as an explicitly selected preview was a separate decision. See [E14](../../research/preview.md#e14). The training code is not published.

## Validation

Both checkpoints ran on the same 5,000 COCO val2017 images using batch size 1, FP32 with TF32 disabled on an RTX 3090. The output was capped at 100 detections per image across classes before bbox evaluation in pycocotools 2.0.11. The ranking metrics below use the full capped list, without applying the 0.25 cutoff. The benchmark has been scored repeatedly in earlier development, including the selection of earlier releases. This comparison used weights and thresholds fixed before its single val2017 run. No untouched test set exists for it.

| COCO bbox, 0–100 | v0.4.0 | v0.5.0 | Difference in points |
|---|---:|---:|---:|
| AP | 40.773 | 40.929 | +0.156 |
| AP50 | 58.934 | 59.137 | +0.202 |
| AP75 | 43.165 | 43.384 | +0.219 |
| AP small | 20.800 | 20.855 | +0.056 |
| AR small | 35.680 | 35.502 | −0.178 |

Differences are rounded after subtraction. AP increased for 53 classes and fell for 27. For four classes the 95% interval of the AP change excludes zero. No per-class analysis was planned in advance and no correction for 80 classes is applied, so this does not show that these classes improved or that the others are unchanged. See the [complete comparison](VV-Field-v0.5.0-comparison.csv), [class breakdown](VV-Field-v0.5.0-classes.csv) and [machine-readable results](VV-Field-v0.5.0-metrics.json).

A supplementary paired bootstrap used 1,000 resamples of 5,000 images with replacement, seed 540030. The 95% percentile interval for the AP difference was +0.055 to +0.247 points. For AP small it was −0.300 to +0.429. Between 76 and 80 classes contributed to small-object AP in each resample, excluding classes without eligible ground truth. In a later 10,000 resamples seven of the twelve metric changes have a 95% interval that excludes zero. A Holm correction of the p-values from 5,000 paired permutations for twelve comparisons leaves two, AP and large-object recall. The −0.178 for small-object recall is within noise (−0.49 to +0.13). This describes sensitivity to the image mix. It does not account for grouped scenes, model selection, training variability or deployment shifts. Three fine-tuning seeds scored +0.145, +0.134 and +0.152 AP over v0.4.0 on a 768-image development panel. Only the first was scored on val2017.

## What changes at a fixed score

Each cell lists v0.4.0 → v0.5.0. The default is score strictly above 0.25. Standard and strict describe model-specific cutoffs fixed on 4,096 train2017 images. These images were excluded from the v0.5.0 fine-tuning but belonged to the v0.4.0 training set. They are diagnostic settings. The equal and matched rows compare rankings retrospectively at an equal false-box count. They provide no score recommendation.

| Setting | True detections | False boxes | Images with a false box | Matches, 20–30 px |
|---|---:|---:|---:|---:|
| Default | 26,760 → 26,432 | 48,018 → 42,533 | 4,138 → 4,027 | 514 → 498 |
| Equal false boxes: v0.4.0 at 0.267653, v0.5.0 at 0.25 | 26,451 → 26,432 | 42,533 → 42,533 | 4,072 → 4,027 | 501 → 498 |
| Equal false boxes: v0.4.0 at 0.25, v0.5.0 at 0.232265 | 26,760 → 26,749 | 48,018 → 48,018 | 4,138 → 4,091 | 514 → 510 |
| Standard | 21,587 → 21,623 | 9,176 → 9,037 | 2,732 → 2,710 | 344 → 343 |
| Strict | 11,313 → 11,717 | 953 → 966 | 523 → 546 | 76 → 77 |
| Matched 5,000 false boxes | 19,152 → 19,382 | 5,000 → 5,000 | 1,972 → 2,018 | 259 → 266 |
| Matched 500 false boxes | 8,195 → 8,538 | 500 → 500 | 294 → 313 | 50 → 50 |

The operating-point analysis used one-to-one, score-ordered same-class matches at IoU ≥ 0.50. Unmatched predictions covered at least halfway by a same-class crowd region were ignored. Of 36,335 non-crowd objects, 806 had both original sides between 20 and 30 pixels inclusive. This subset differs from COCO's small area category. By COCO area the default change lost 185 matches among 15,264 small objects (9,213 to 9,028). The default change lost 505 previous matches and added 177. The [operating-point table](VV-Field-v0.5.0-points.csv) includes exact cutoffs and changes in matched objects and affected frames.

The gain at matched budgets is +343 true detections at 500 false boxes (interval +181 to +679) and +230 at 5,000 (+161 to +340). It is within noise from about 20,000 false boxes, four per image.

**Neither checkpoint met the target budgets after transfer.** The fixed standard setting targeted one false box per image, strict targeted 0.1. The observed v0.5.0 means were 1.8074 and 0.1932, and both models returned about 1.8 to 1.9 times the targets. The calibration images belonged to the v0.4.0 training set, which probably made the cutoffs optimistic. At 5,000 false boxes they fell on 46 more images with v0.5.0 (interval +11 to +69). At 500 the difference of 19 images is within noise (−3 to +31), and near the default cutoff v0.5.0 had fewer such images. Validate both the number of false boxes and the fraction of affected images on held-out scenes.

## External checks and limitations

- More accurate detectors of this size exist. See [how VV Field compares](../../../README.md#how-vv-field-compares). No standard latency figure exists for this checkpoint.
- On a filtered subset of 530 COCO-O Weather images, annotated matches at 0.25 fell from 1,659 to 1,643 and unmatched predictions from 3,462 to 2,999. This subset had no empty frames and represented only 35 classes in its annotations. Unmatched predictions may include unannotated objects.
- On 23 candidate background images from separate Channel Islands camera-trap locations, v0.4.0 and v0.5.0 returned predictions on 12 and 10 images respectively at 0.25. Screening was automated. Human confirmation of all absent classes is outstanding. This pilot cannot establish an operational false alarm rate.
- A plain gray image can fill the output with boxes, some scored above 0.5. Black and white images returned none. Three Gaussian-noise images returned none and three uniform-noise images returned one to three boxes each. From package 0.5.1 a view of one exact color returns no boxes. A nearly uniform view is not covered, and neither are gray areas inside a frame: three validation photos padded to a square with gray bars returned 100 boxes each, 76 to 97 of them inside the bars, for both checkpoints. Black or white bars added none. Pass the original image without padding.
- A separate paired RTX 3090 test of these checkpoints on 128 images excluded JPEG reading and decoding. Peak PyTorch allocation was 137.478 MiB for both. Timing depended on execution order. No speedup is claimed for the distributed package.
- Scores were measured on one RTX 3090 in FP32. A CPU run of the 0.5.0 wheel reproduced the published values to within 0.001 points. Accuracy by region, lighting, camera type or group of people was not measured. The `person` class locates people and does not identify them.
- Night, tiled, native 4K/8K and fine-tuned performance require separate evaluation. For missed-object-sensitive applications, compare against the original checkpoint at the actual deployment setting. Check thresholds on independent sites, including empty scenes. Do not use the detector alone for safety-critical decisions.

Training images, validation images, raw predictions, private logs and optimizer state are excluded. Without the training code and the raw predictions, the fine-tuning and the paired analysis cannot be repeated from public material alone. The Apache-2.0 license covers the author's rights in the code and checkpoint. It does not convey rights to datasets or dependencies and does not clear the terms of ImageNet or COCO.
