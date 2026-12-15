# VV Field on COCO · what is holding back AP?

The [COCO experiment](field32.md#reproduce-the-coco-training-schedule)
uses a standalone 9,580,431-parameter detector. The initial analysis uses its
**34,000-update COCO checkpoint**, before the last 10,000 updates. It
scored 19.682 box AP on all 5,000 validation images at native scale. We
used validation to diagnose errors, so the follow-ups below are exploratory.
The [RTX search](fieldlab.md) has a different ten-class training objective.

## What the saved boxes show

We checked 36,335 non-crowd labels in COCO val2017. For each label, take the
highest IoU with a retained prediction of the same class. The percentages
below show whether any candidate meets the overlap requirement. A single
box can cover two labels in this diagnostic. COCO evaluation instead matches
one detection to at most one ordinary label. Size bins here use annotation
area below 32², from 32² to below 96² and from 96² up.

| Labels | Count | IoU ≥ 0.50 in top 10 | IoU ≥ 0.50 in top 100 | IoU ≥ 0.75 in top 100 |
|---|---:|---:|---:|---:|
| All | 36,335 | 44.27% | 71.65% | 43.61% |
| Small | 15,264 | 25.89% | 56.60% | 27.59% |
| Medium | 12,392 | 52.93% | 79.92% | 53.88% |
| Large | 8,679 | 64.21% | 86.31% | 57.11% |

Of the 36,335 labels, 8,340 had no box of **any** category at IoU 0.50.
Another 1,960 had a box at that overlap but none of the correct category.
The remaining 26,035 had a same-class candidate. Only 15,845 had one at
0.75. These counts describe the returned list after suppression. They
cannot identify how many boxes were lost before ranking.

The most severe localization issue concerns objects that span the image.
Among 607 boxes longer than 576 px on one side, same-class one-to-one
recall at the 100-box limit was 72.16% at IoU 0.50 and 1.81% at 0.75.
For matches at 0.50, the median predicted long side was 71% of the true
length. The 499,993 predictions included only one longer than 576 px.
Every validation image fits in one 640-pixel core, ruling out tile seams
in this experiment.

Two effects are plausible. The original model's largest prediction level has
stride 16. Tracing the receptive field through [the network](../src/volokitin_vision/detectors/field/multi.py)
gives a maximum spatial support of 491 pixels along one axis for a single
output cell, confirmed with input gradients in evaluation mode. A box can
extend beyond that support, but a cell cannot see both ends. Also, only
0.074% of the assigned training targets after scaling were longer than
576 pixels, versus 1.67% of original validation annotations. In 384-pixel
training crops any such target extends beyond the visible window.

## First intervention · visibility and training scale

The historical recipe is preserved when `--coco-crops` is omitted.
`visible` keeps the same images and transformations, clips each label to
visible content and masks fragments with less than 25% of their original
area or a side under two pixels. `paired` also fits half the batch into
complete images, alternating slots separately in the shuffled and balanced
streams. Neither mode changes deployment or parameter count.

Replaying the first 400 full-stage batches with the original seed gives
the following counts. An object counts once if it received a training
cell at any level. Overhang counts assigned boxes extending outside the
visible image by more than 0.001 pixels. These are exposures, so repeated
training images contribute repeatedly.

| Input and policy | Assigned | Overhang | Short side <12 px | Long side >320 px |
|---|---:|---:|---:|---:|
| 384 original | 27,901 | 3,429 | 6,720 | 1,164 |
| 384 visible | 28,437 | 0 | 6,872 | 1,024 |
| 384 paired | 29,323 | 0 | 7,960 | 689 |
| 640 paired | 29,585 | 0 | 4,325 | 3,050 |

Changing the input also changes which objects fall in each size band.
Of 7,631 original objects assigned to the stride-16 level, 2,474 extended
outside the crop. Clipping fixes ambiguous targets but could teach the
network to accept fragments. That is a reason to compare both variants
against the original and retain the high-resolution tests.

Four crop controls and two Wide variants start from the same FP32 checkpoint. Each
restarts AdamW with seed 91 and a batch of ten. A 640 input consumes 2.78
times the training pixels of 384 at equal update count. The comparison
measures accuracy at a fixed number of updates. Validation does not change
the checkpoint step, score rule or scale. Use a separate output per run.

```bash
for arm in 384-base 640-base 640-visible 640-paired 640-wide-base 640-wide-paired; do
  set --
  case "$arm" in
    *-visible) set -- --coco-crops visible ;;
    *-paired) set -- --coco-crops paired ;;
  esac
  case "$arm" in *-wide-*) set -- "$@" --wide ;; esac
  python -m benchmarks.field32_person --root "$ROOT" --coco "$TRAIN2017" \
    --checkpoint all80/step-22000.pt --plan coco80 --output "$arm" \
    --side "${arm%%-*}" --workers 2 --steps 800 --lr .00015 --seed 91 --save 400 "$@"
  python -m tools.field32_export --mode fast --checkpoint "$arm/step-800.pt" \
    --recipe "$arm/recipe.json" --output "$arm.pt"
  python -m benchmarks.field32_coco --root "$ROOT" --checkpoint "$arm.pt" \
    --output "$arm-val" --per-category
  python -m benchmarks.field32_long --root "$ROOT" "$arm-val"
done
```

## Wide adds a fourth prediction level

[Wide](../src/volokitin_vision/detectors/field/multi.py) pools the refined
stride-16 features, adds a residual convolution with dilation 3 and predicts
at stride 32. The residual starts at zero and the new detector head copies
the stride-16 weights. For a box with geometric mean side length *s*,
stride 16 covers 80 ≤ *s* < 224 and stride 32 covers *s* ≥ 176. The
overlap lets both levels learn the transition. The two finer scales remain
unchanged. This adds 257,653 parameters (+2.69%) for a total of 9,838,084.

All six runs use 800 additional updates and the same inference settings
on all 5,000 validation images. The final column counts correctly localized
boxes out of the 607 long objects. It uses score-ordered, same-class,
one-to-one matches against **all** non-crowd labels before filtering by length.

| Training | Box AP | AP50 | AP75 | Small | Medium | Large | Long TP at 0.75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 384 original | 19.832 | 33.19 | 20.82 | 12.57 | 24.48 | 21.11 | 7 |
| 640 original | 20.145 | 33.39 | 21.24 | **12.73** | 25.43 | 21.13 | 96 |
| 640 visible | 20.115 | 33.43 | 21.10 | 12.68 | 25.39 | 21.30 | 71 |
| 640 paired | 20.192 | 33.63 | 21.18 | 12.58 | 25.23 | 21.46 | 50 |
| 640 Wide original | **21.017** | 34.92 | 22.05 | 12.67 | **25.55** | 23.05 | **192** |
| 640 Wide paired | 21.009 | **35.00** | **22.14** | 12.63 | 25.45 | **23.15** | 147 |

Increasing the training side to 640 gained 0.313 AP. Changing the crop
policy alone moved AP by less than 0.05 in either direction. Wide gained
**0.872 AP** with the original policy and **0.817 AP** with paired crops.
For original crops, long-object recall at IoU 0.75 rose from 15.82% to
31.63%. Small-object AP fell by 0.057. The fourth level improves large
object localization in this experiment. Most of the longest objects still
miss the stricter overlap threshold. Only one training seed was used.

[All metrics and hashes](field32-crops.csv) · [Long-object counts](field32-crops-long.csv)
· [Matching code](field32_long.py) · [Longer CUDA experiment](cocolab.md)

### How sensitive is the gain to the validation images?

With the original crops, Wide improved AP for **67 of 80 categories**.
Person AP rose from 41.30 to 42.22. The largest gain by size was on large
objects. The small and medium intervals include zero.

| Metric | Wide minus original | Paired 95% interval |
|---|---:|---:|
| AP | +0.872 | [+0.764, +1.004] |
| AP50 | +1.524 | [+1.367, +1.731] |
| AP75 | +0.814 | [+0.630, +1.057] |
| Small AP | −0.057 | [−0.131, +0.035] |
| Medium AP | +0.119 | [−0.013, +0.256] |
| Large AP | +1.917 | [+1.630, +2.287] |

We sampled 5,000 image IDs with replacement 2,000 times, using the same
draws for both models (NumPy PCG64, seed 20261215). Each draw reuses
the image-level COCO matches, preserves the original image order for score
ties and recomputes precision and mean AP. Categories with no eligible
labels in a size bin drop out for both models. This occurred in 791 large
object draws. Limiting that analysis to the other 1,209 draws gave
[+1.625, +2.264]. These are percentile intervals conditional on the two
trained models. They do not account for training randomness, development
on this split or multiple comparisons.

[Per-category scores](field32-wide-classes.csv) · [Paired intervals](field32-wide-intervals.csv)

To reproduce the intervals, use the two original evaluation directories.
The [bootstrap tool](field32_bootstrap.py) builds a small [C11 accumulator](field32_bootstrap.c)
in a temporary directory on Linux or macOS. It checks the original and the
first resampled precision arrays against pycocotools for both models.

```bash
python -m benchmarks.field32_bootstrap --root "$ROOT" --base 640-base-val \
  --candidate 640-wide-base-val --draws 2000 --seed 20261215 --output wide-boot
```

## Wide50 candidate coverage

On 15 December 2026 we repeated the coverage check on the three
[Wide50 exports](field32-coco.csv). Each prediction stream contains 100
boxes per image on all 5,000 validation images. Each non-crowd label
belongs to exactly one of the four outcome columns below. The first
two columns of outcomes use IoU ≥ 0.50. The last two use the best IoU
of any correct-class box. Size uses the annotation area bins above.
As in the 34k diagnostic, one detection can cover multiple labels.

| Input and labels | Count | No box of any class | Wrong class only | Correct, 0.50 to <0.75 | Correct, ≥0.75 |
|---|---:|---:|---:|---:|---:|
| 1× · small | 15,264 | 5,532 | 738 | 4,608 | 4,386 |
| 1× · medium | 12,392 | 1,495 | 600 | 3,195 | 7,102 |
| 1× · large | 8,679 | 431 | 391 | 1,894 | 5,963 |
| **1× · all** | **36,335** | **7,458** | **1,729** | **9,697** | **17,451** |
| 0.75× · all | 36,335 | 8,424 | 1,693 | 9,559 | 16,659 |
| Six views · all | 36,335 | 6,500 | 1,569 | 9,352 | 18,914 |

Small objects account for 5,532 of the 7,458 labels without any box
at IoU 0.50 (74.2%). Even six views leave 4,932 small objects uncovered.
At native scale, 4,386 of 15,264 small objects (28.7%) have a correct-class
box at IoU 0.75, compared with 5,963 of 8,679 large objects (68.7%).

These are candidate counts after merging and the 100-box limit. They
cannot distinguish weak raw predictions from suppression or low scores.
They omit false positives and one-to-one matching, so they cannot be
read as COCO recall or translated directly into a potential AP gain.

<details>
<summary>Reproduce the counts from the original prediction directories</summary>

Use the root containing COCO annotations and the three directories
produced by [field32_coco](field32_coco.py). Match each report’s
prediction hash to its Wide50 row in the [results CSV](field32-coco.csv).
The rows printed per run cover small, medium and large objects followed
by all sizes. The numeric columns follow the table above.

```bash
python - "$ROOT" "$NATIVE" "$SCALED" "$SIX_VIEWS" <<'PY'
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from pycocotools.mask import iou

labels = (Path(sys.argv[1]) / "annotations/instances_val2017.json").read_bytes()
data = json.loads(labels)
truth = defaultdict(list)
for a in data["annotations"]:
    if not a["iscrowd"]:
        truth[a["image_id"]].append(a)
ids = sorted(im["id"] for im in data["images"])
for folder in map(Path, sys.argv[2:]):
    report = json.loads((folder / "report.json").read_bytes())
    assert hashlib.sha256(labels).hexdigest() == report["labels_sha256"]
    digest = hashlib.sha256()
    counts = np.zeros((3, 5), dtype=int)
    with (folder / "predictions.jsonl").open("rb") as stream:
        for index, line in zip(ids, stream, strict=True):
            digest.update(line)
            frame = json.loads(line)
            pred, gt = frame["rows"], truth[index]
            assert frame["id"] == index and len(pred) <= 100
            if not gt:
                continue
            sizes = np.searchsorted([32**2, 96**2], [a["area"] for a in gt], side="right")
            best = np.zeros(len(gt))
            any_class = np.zeros(len(gt))
            if pred:
                def boxes(rows):
                    return np.array([a["bbox"] for a in rows], dtype=float)
                def classes(rows):
                    return np.array([a["category_id"] for a in rows])
                overlaps = iou(boxes(pred), boxes(gt), [0] * len(gt))
                any_class = overlaps.max(0)
                best = (overlaps * (classes(pred)[:, None] == classes(gt))).max(0)
            np.add.at(counts, sizes, np.column_stack((
                np.ones(len(gt)), any_class < .50, (any_class >= .50) & (best < .50),
                (best >= .50) & (best < .75), best >= .75
            )).astype(int))
    assert digest.hexdigest() == report["predictions_sha256"]
    assert np.array_equal(counts[:, 0], counts[:, 1:].sum(1))
    print(folder, counts, counts.sum(0), sep="\n")
PY
```

</details>

## Experiments in order of priority

1. **Measure the effect of longer training.** [COCO Lab](cocolab.md)
   compares base, rank, wide and wide-rank with the same 150,000
   additional updates on top of the portable 44k parent. Report all four
   single-view scores after export, with wide-rank as the prespecified
   primary model. Compare wide against base and wide-rank against rank
   to check the fourth level with both weighting policies. Compare rank
   against base and wide-rank against wide to check adaptive weighting.
   Check AP, small AP, AP75, AR100 and same-device latency. A single
   seed leaves the variation across training runs unknown.
2. **Trace where small objects disappear.** For the same images, measure
   coverage on decoded boxes before score filtering, before and after
   suppression, and after the final cap. For a loss late in the pipeline,
   test score calibration and suppression with the weights frozen. For a
   loss already present in the raw boxes, test a higher-resolution detail
   path and [task-aligned assignment](https://arxiv.org/abs/2108.07755)
   separately. Rank changes the weights of existing positives. The new
   test would let the model select additional positive cells.
3. **Improve boundary accuracy.** Test [distributional regression](https://arxiv.org/abs/2006.04388)
   for the four box boundaries against the current geometry head.
   Hold the training data, assignment and inference scale fixed. Track
   AP75, the number of correct-class boxes covering labels at IoU 0.75,
   long-object recall and the extra cost of decoding.
4. **Transfer richer features into the small model.** First use our own
   six-view predictions on training images as targets for a single-view
   model. Separately test a stronger pretrained feature extractor or
   a frozen teacher following the [RT-DETRv4 distillation study](https://arxiv.org/abs/2510.25257).
   Record all pretraining data and weight terms. Strip the teacher at
   inference and verify the exported student on its own. For context,
   [DEIMv2-S](https://github.com/Intellindust-AI-Lab/DEIMv2) reports
   50.9 AP at 9.7M parameters with a different pretrained representation
   and [132-epoch schedule](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/main/configs/deimv2/deimv2_dinov3_s_coco.yml).
5. **Keep the high-resolution use case in the experiment.** Compute a
   coarse feature map once per 4K or 8K image. Sample the region
   corresponding to each detail crop in original coordinates and gate
   these features into the stride-8 and stride-16 paths. Compare full
   coverage before testing selective refinement. Measure localization
   of very long objects, seam errors, tiny recall and time per complete
   image. Check these metrics even when aggregate COCO AP rises.

Use an untouched training subset for selecting future variants, starting
from a checkpoint that excluded it. Keep the official validation pass for
confirmation after freezing choices. Report seed variation separately from
variation between images. None of these research directions guarantees a
particular AP or frame rate.
