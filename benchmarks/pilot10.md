# Pilot 10 · Which proposals are worth keeping?

[Pilot 09](pilot09.md) showed that a small detector could memorize one
training image. On 32 other UAVid frames the detail variant found only 42
of 407 labeled people at score >0.25. We froze that detector (3,000
steps, seed 42) and studied the effect of spatial density, score ordering
and box geometry. All measurements here are local CPU development results.

## Spatial control

A label is covered if at least one candidate has IoU ≥0.5. At intermediate
stages multiple labels may share a candidate. The [control](geometry10.py)
translates each label horizontally by 32 predeclared offsets, ±(120 + 112k)
pixels for k = 0…15. The shifts wrap among valid positions of the whole
box at the same stride-four phase. The dimensions and vertical position
stay unchanged. Some shifted labels can overlap another person. The range
across correlated shifts is descriptive.

| Stage | Original labels | Mean across shifts | Range |
| --- | ---: | ---: | ---: |
| All valid cells | 237 | 140.31 | 120–164 |
| 100 per window | 102 | 2.47 | 0–6 |
| Frame NMS | 93 | 2.34 | 0–6 |
| 500 per frame | 66 | 0.25 | 0–2 |
| Score >0.25 | 42 | 0.06 | 0–2 |

The first cut removed 135 overlaps on real labels. It removed 137.84
on average on shifted labels. The raw drop is poor evidence of a ranking
defect. The shifted count cannot identify individual chance overlaps.

For 170 labels with no qualifying box, the control inspects the 3×3
neighborhood of the labeled center. Replacing only the predicted dimensions
with true dimensions would cover 125. Replacing only the center would cover
85. Both separate substitutions work for 67, and neither works alone for 27.
These substitutions use labels for diagnosis only. Of 127 people under
12 pixels high, 83 lacked a qualifying box. The two locations differ in
scale and annotation certainty.

## Paired ranking experiment

The [runner](pilot10.py) uses the same detector, window grid, limit of 100
per window, NMS at 0.5 and limit of 500 per frame. The first three methods
need one image orientation. The others run both the original and a reflected
patch. The runner shares forward passes, so its elapsed time cannot be
used to compare deployment latency.

- **baseline** uses the original score p. Predictions must reproduce the
  previous JSONL byte for byte.
- **binary** and **quality** use two [ranking heads](rank10.py) with the
  same 11 local features, initialization and batches. Binary targets are
  1 when the best training overlap reaches 0.5. Quality targets equal that
  IoU on the same positives. Both targets are zero elsewhere. The new
  score is the geometric mean of p and the head's estimate.
- **mirror** ranks by the geometric mean of scores at corresponding cells
  of the two views. The horizontal offset changes sign on reflection.
- **agreement** multiplies the mirror score by the IoU of the corresponding
  predicted boxes before clipping at image boundaries.
- **fusion** keeps the agreement score and averages bounded center offsets
  and log sizes. NMS then operates on these new boxes.

Training uses five frames, four translations (0 or 2 pixels on each axis)
and no validation images. In addition to high-scoring cells we sample a
sparse grid and neighborhoods of training centers. Of 296,290 sampled cells,
1,474 reach IoU 0.5. Each of 600 AdamW updates samples 32 positives and 480
other cells with replacement. These scores are uncalibrated. A fixed numeric
threshold can give very different numbers of predictions across variants.

## Results

Small AP is in points out of 100. The cutoff for the last column allows
16 unmatched predictions pooled over 32 frames, with ties preserved. It is
estimated on this development set. Hits at 500 use all retained predictions
and one-to-one matching. Fixed counts use the same matching at score >0.25.

| Method | Small AP | Lakeside | Residential | Hits at 500 | Fixed TP | Fixed unmatched | Small TP at limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.102 | 0.082 | 0.191 | 66 | 42 | 2,212 | 1 |
| binary | 0.116 | 0.053 | 0.259 | 65 | 35 | 1,049 | 0 |
| quality | 0.120 | 0.040 | 0.291 | 61 | 32 | 900 | 1 |
| mirror | 0.177 | 0.108 | 0.402 | 76 | 35 | 977 | 1 |
| agreement | 0.255 | 0.099 | 0.677 | 76 | 29 | 428 | 0 |
| fusion | 0.239 | 0.094 | 0.632 | 81 | 27 | 430 | 0 |

To warrant another experiment a method had to beat both baseline and
binary in small AP at both locations and retain their best small TP count
under the pooled limit. Only mirror passed. It retained the same single
small match as baseline. Its additional view costs a second forward pass.
The learned quality head regressed on Lakeside. Agreement achieved the
highest pooled AP but lost the only small hit at the limit. The earlier
RF-DETR Small grid at 512 reached 2.84 points in [Pilot 08](pilot08.md).
This prototype remains experimental. Incomplete labels, a single training
scene, one seed and two validation locations limit interpretation.

## Repeat from a checkout

Set `P9` to a private Pilot 09 directory with `data/uav/train`,
`data/uav/valid` and `detail/detail-42/{model.pt,predictions.jsonl}`.
Set `OUT` to a fresh directory. The CPU runner needs the installed project
and PyTorch. The spatial control and `--locked` verify hashes pinned to the
original run. For another grouped person-only dataset, omit `--locked` and
supply its own Pilot 09 model and reference from the same training split.

```bash
python -m benchmarks.geometry10 --pilot09 "$P9" --output "$OUT/control"
python -m benchmarks.pilot10 train --dataset "$P9/data/uav" --locked \
  --detector "$P9/detail/detail-42/model.pt" --output "$OUT/quality"
python -m benchmarks.pilot10 evaluate --dataset "$P9/data/uav" --locked \
  --detector "$P9/detail/detail-42/model.pt" --heads "$OUT/quality/model.pt" \
  --reference "$P9/detail/detail-42/predictions.jsonl" --output "$OUT/runs"
```

The second process restores the trained heads and verifies the detector,
training data and schedule. Each method emits a report and predictions.
`changes.json` lists gained and lost (image, annotation) pairs relative to
baseline. Per-location `pooled_threshold` uses the overall cutoff.
`matched` within a location independently recalibrates that cutoff. All
scores in the JSON reports are fractions. Keep private checkpoints,
images, annotations and prediction files outside the repository.
