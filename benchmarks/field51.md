# VV Field · single-pass quality experiment

**Goal** — at least 51.0 COCO box AP for the exported detector, with
roughly ten million parameters, one scale, one forward pass and no mirrors.
The number in the filenames denotes the target. This experiment measured
**25.02 AP** on 15 December 2026 using the original [Wide50](field32.md#longer-local-continuations)
checkpoint and a separately saved quality head.

## Results

All three scores use the same proposals from 5,000 val2017 images,
80 categories, IoU 0.50–0.95 and up to 100 detections per image. The
parent stream matches the previous 500,000 detections byte for byte.
[Full scores and hashes](field51.csv)

| Selection | Box AP | AP50 | AP75 | Small | Medium | Large | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Wide50 | 24.05 | 38.78 | 25.62 | 13.74 | 27.86 | 29.12 | 44.24 |
| Same 100 boxes, new scores | 25.01 | 40.96 | 26.47 | 13.72 | 28.35 | 30.91 | 44.24 |
| New scores, best 100 of 150 | **25.02** | 41.00 | 26.47 | 13.80 | 28.34 | 30.90 | 44.18 |

Reordering the original 100 boxes accounts for +0.96 AP. Letting the
head promote boxes from positions 101–150 adds another 0.009 AP.
Both variants use the same features and weights. The latter gained
+0.06 small AP, +1.79 large AP and lost 0.06 AR100 against Wide50.
These results come from one training seed on a validation split already
used for diagnosis. There is no independent test or 4K/8K result here.

AP rose in 75 classes and fell in five. The [paired bootstrap](field51-intervals.csv)
over 1,000 resampled validation sets gives a 95% interval of +0.81 to
+1.12 AP for the 150-candidate variant versus the original parent.
Small AP has an interval of −0.34 to +0.44. The intervals condition on
the trained weights. They do not measure variation across training runs.

The loaded model on M4 Max took 30.49 ms per image for the parent and
31.84 ms with the head (32.80 and 31.41 FPS, p95 32.46 and 34.16 ms).
Two passes over the first 128 sorted JPEGs reversed the order of the
two methods, with four warm-ups per pass. We timed decoded RGB to 100
boxes with synchronized MPS, including CPU processing. Other CPU work
was running. The [earlier measurements](field32-speed.csv) used a
0.25 cutoff and a different timing protocol.

## What survives suppression

The following values are optimistic upper bounds. Each image, category
and IoU threshold gets a maximum one-to-one matching of boxes to labels.
Aggregate the match counts per category and threshold. Assume perfect
precision up to the maximum recall, sampled on the COCO 101-point grid.
A single score ordering may never attain those independent optima.
The relaxed calculation also allows one box to serve different categories.
It does not describe a deployable detector.

| Candidate set | Fixed categories | Relaxed category reuse |
|---|---:|---:|
| Up to 800 proposals before class-wise NMS | 56.84 | 60.16 |
| After NMS at 0.52, before the 500-box limit | 47.61 | 53.41 |
| After the 500-box limit | 47.56 | 53.38 |
| After box voting and selection of 150 | 45.80 | 52.42 |
| Original final 100 | 44.32 | 51.03 |

The first row already includes per-cell selection and the 800-proposal
limit. NMS removes candidates worth 9.24 points of **upper bound**. The
difference gives no estimate of attainable AP gain. Re-ranking the last
150 boxes alone cannot meet the target on this checkpoint.

**Next test.** Compare quality prediction before suppression, learned
box refinement and the two together against the same parent. Keep the
image split, optimizer budget and single-scale evaluation fixed. Track
AP75 and small-object coverage before and after suppression. Confirm
with a second seed and an independently chosen development split before
changing defaults. Repeat with the separately verified COCO Lab parent.

## How to reproduce

The [cache](field51_cache.py) uses a single 640-pixel core with 64 pixels
of context per side. We sampled 8,192 train2017 images with seed 5101
after excluding 34 demonstration sources. The parent previously trained
on train2017. Only the [5,633-parameter head](field51_head.py) learns
here, bringing the total to 9,843,717 parameters. The 36 input features
include geometry, predicted quality, competing classes and dispersion
of nearby votes. The head adds a correction to the original score logit.

[Targets](field51_targets.py) are the fraction of non-ignored IoU
thresholds at which a box matches a non-crowd label in the parent's
original score order. Out of 1,206,068 eligible train candidates, 49,735
matched at one or more thresholds. Eight epochs of binary cross-entropy
use batches of 2,048 and AdamW with cosine decay from 0.003 to 0.0002.
The last epoch is always exported. Validation labels only enter scoring
and the separate upper-bound calculation.

Use the Field extra, pycocotools 2.0.11 and a new output directory.
ROOT contains annotations and val2017. TRAIN contains the train2017
JPEGs. PARENT is the native FP32 Wide50 checkpoint. Each training,
evaluation and prediction command starts a new process.

```bash
python -m benchmarks.field51_cache --root "$ROOT" --train "$TRAIN" \
  --checkpoint "$PARENT" --output "$RUN" --device mps
python -m benchmarks.field51 fit --root "$ROOT" --cache "$RUN" --output "$RUN/fit"
python -m benchmarks.field51 evaluate --root "$ROOT" --cache "$RUN" \
  --head "$RUN/fit/head.pt" --output "$RUN/eval"
python -m benchmarks.field51_bounds --root "$ROOT" --cache "$RUN" "$RUN/eval/parent"
python -m benchmarks.field32_bootstrap --root "$ROOT" --base "$RUN/eval/parent" \
  --candidate "$RUN/eval/learned" --draws 1000 --seed 20261215 --output "$RUN/intervals"
python -m benchmarks.field51 time --root "$ROOT" --device mps \
  --checkpoint "$PARENT" --head "$RUN/fit/head.pt"
python -m benchmarks.field51 predict --checkpoint "$PARENT" --head "$RUN/fit/head.pt" \
  --image "$ROOT/val2017/000000000139.jpg" --image-id 139 --device mps
```

The [research CLI](field51.py) checks the parent hash and decoder recipe
when loading the head. It outputs COCO detections for one image. The
standard Field adapter and existing checkpoints keep their prior behavior.
