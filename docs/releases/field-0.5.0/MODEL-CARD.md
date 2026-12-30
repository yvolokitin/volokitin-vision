# VV Field v0.5.0

**Intended use** • Whole-image object detection for the 80 COCO classes. This is an optional research preview. Start with v0.4.0 if maintaining current recall at an unchanged score cutoff matters. At the default cutoff, v0.5.0 reduced false boxes by 11.4% and true detections by 1.2% on the validation benchmark. The net loss included 16 objects with both dimensions from 20 to 30 pixels.

## Checkpoint

| Property | Value |
|---|---|
| Author | Yura Volokitin |
| File | VV-Field-v0.5.0.pt |
| SHA-256 | 86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698 |
| Model size | 5,903,772 parameters, 24,067,513 bytes |
| Input | One 640 × 640 view, results in original image coordinates |
| Lineage | VV Field v0.4.0, HGNetv2-B1 feature extractor, four detection heads |
| License | Apache-2.0 for the package and these weights. See LICENSE and NOTICE. |

The model uses v0.4.0 serialization. The package identifies the v0.5.0 release by exact file digest. Resaving the file can break identification. The separate E60 architecture is outside this comparison.

Starting with v0.4.0, we fine-tuned 815,728 parameters in the detection heads for eight epochs on 102,415 COCO train2017 images. The feature extractor and normalization statistics stayed fixed. Half-contrast inputs alternated with original images. The parent detector on the original image provided additional supervision for localization and class scores. The checkpoint uses an exponential moving average. Only 88 tensors differ from the parent, all in the heads.

## Validation

Both checkpoints ran on the same 5,000 COCO val2017 images using batch size 1, FP32 with TF32 disabled on an RTX 3090. The output was capped at 100 detections per image across classes before bbox evaluation in pycocotools 2.0.11. The ranking metrics below use the full capped list, without applying the 0.25 cutoff. The benchmark has been used in prior development. This comparison used fixed weights and thresholds.

| COCO bbox, 0–100 | v0.4.0 | v0.5.0 | Difference in points |
|---|---:|---:|---:|
| AP | 40.773 | 40.929 | +0.156 |
| AP50 | 58.934 | 59.137 | +0.202 |
| AP75 | 43.165 | 43.384 | +0.219 |
| AP small | 20.800 | 20.855 | +0.056 |
| AR small | 35.680 | 35.502 | −0.178 |

Differences are rounded after subtraction. AP increased for 53 classes and fell for 27. See the [complete comparison](VV-Field-v0.5.0-comparison.csv), [class breakdown](VV-Field-v0.5.0-classes.csv) and [machine-readable results](VV-Field-v0.5.0-metrics.json).

A supplementary paired bootstrap used 1,000 resamples of 5,000 images with replacement, seed 540030. The 95% percentile interval for the AP difference was +0.055 to +0.247 points. For AP small it was −0.300 to +0.429. Between 76 and 80 classes contributed to small-object AP in each resample, excluding classes without eligible ground truth. This describes sensitivity to the image mix. It does not account for grouped scenes, model selection, training variability or deployment shifts.

## What changes at a fixed score

Each cell lists v0.4.0 → v0.5.0. The default is score strictly above 0.25. Standard and strict describe model-specific cutoffs fixed on a separate calibration panel. They are diagnostic settings. The last two rows compare rankings retrospectively at a matched false-box count. They provide no score recommendation.

| Setting | True detections | False boxes | Images with a false box | Matches, 20–30 px |
|---|---:|---:|---:|---:|
| Default | 26,760 → 26,432 | 48,018 → 42,533 | 4,138 → 4,027 | 514 → 498 |
| Standard | 21,587 → 21,623 | 9,176 → 9,037 | 2,732 → 2,710 | 344 → 343 |
| Strict | 11,313 → 11,717 | 953 → 966 | 523 → 546 | 76 → 77 |
| Matched 5,000 false boxes | 19,152 → 19,382 | 5,000 → 5,000 | 1,972 → 2,018 | 259 → 266 |
| Matched 500 false boxes | 8,195 → 8,538 | 500 → 500 | 294 → 313 | 50 → 50 |

The operating-point analysis used one-to-one, score-ordered same-class matches at IoU ≥ 0.50. Unmatched predictions covered at least halfway by a same-class crowd region were ignored. Of 36,335 non-crowd objects, 806 had both original sides between 20 and 30 pixels inclusive. This subset differs from COCO's small area category. The default change lost 505 previous matches and added 177. The [operating-point table](VV-Field-v0.5.0-points.csv) includes exact cutoffs and changes in matched objects and affected frames.

**Neither checkpoint met the target budgets after transfer.** The fixed standard setting targeted one false box per image, strict targeted 0.1. The observed v0.5.0 means were 1.8074 and 0.1932. Matched budgets spread errors over more images with v0.5.0. Validate both the number of false boxes and the fraction of affected images on held-out scenes.

## External checks and limitations

- On a filtered subset of 530 COCO-O Weather images, annotated matches at 0.25 fell from 1,659 to 1,643 and unmatched predictions from 3,462 to 2,999. This subset had no empty frames and represented only 35 classes in its annotations. Unmatched predictions may include unannotated objects.
- On 23 candidate background images from separate Channel Islands camera-trap locations, v0.4.0 and v0.5.0 returned predictions on 12 and 10 images respectively at 0.25. Screening was automated. Human confirmation of all absent classes is outstanding. This pilot cannot establish an operational false alarm rate.
- A separate paired RTX 3090 test of these checkpoints on 128 images excluded JPEG reading and decoding. Peak PyTorch allocation was 137.478 MiB for both. Timing depended on execution order. No speedup is claimed for the distributed package.
- Night, tiled, native 4K/8K and fine-tuned performance require separate evaluation. For missed-object-sensitive applications, compare against the original checkpoint at the actual deployment setting. Check thresholds on independent sites, including empty scenes. Do not use the detector alone for safety-critical decisions.

Training images, validation images, raw predictions, private logs and optimizer state are excluded. The code and checkpoint license does not convey rights to datasets or dependencies.
