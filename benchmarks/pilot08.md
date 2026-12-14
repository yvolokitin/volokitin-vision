# Pilot 08 · Small people at different input resolutions

Does more local detail improve detection when false positives are limited?
On the [Pilot 07 development frames](pilot07.md), a larger RF-DETR input
increased recall at score >0.25. It failed the second part of the planned
check on UAVid. Small AP had to improve at both locations and small matches
had to hold or improve at a ceiling of 0.5 unmatched predictions per frame.
Incomplete annotations make this ceiling unreliable. Keep the existing
defaults and review the missing people before selecting a deployment mode.

## Reproduce the comparison

Use an installed checkout with RF-DETR Small 1.13.2, its official COCO
weights, a person-only COCO dataset (category ID 1) and distinct capture
groups for train and valid. Keep images and predictions in private storage.
From the repository root, choose unused output paths.

```bash
python -m benchmarks.collect --dataset "$DATASET" --config configs/pilot08.json \
  --require-groups --device mps --weights "$WEIGHTS" --output "$RUN/valid"
python -m benchmarks.pilot08 --records "$RUN/valid" --output "$RUN/report.json"
```

The optional training split calibrates thresholds independently. A review
CSV must have one row per annotation with columns `ann_id` and `status`.
Statuses are `supported`, `ambiguous` or `reject`. All rows participate in
the original matching. Review flags only partition the small-object counts.

```bash
python -c 'import json,sys; print(json.dumps(dict(json.load(open(sys.argv[1])), split="train")))' \
  configs/pilot08.json > "$RUN/train-config.json"
python -m benchmarks.collect --dataset "$DATASET" --config "$RUN/train-config.json" \
  --require-groups --device mps --weights "$WEIGHTS" --output "$RUN/train"
python -m benchmarks.pilot08 --records "$RUN/valid" --train "$RUN/train" \
  --review "$REVIEW_CSV" --output "$RUN/transfer.json"
```

Multiple paths after `--records` pool disjoint frames from one resolution
and environment. Image IDs and decoded pixels must be unique. For review,
annotation IDs must also be unique. The analyzer verifies the recorded
hashes, full window plan, batch partition, weights, protocol, original
candidates and merged predictions. Avoid pooling different datasets. The
local 8K run used two sets of validation-only frames via the Python collector.

## What was measured

One warmup per shape and method and one shuffled measurement per frame
on M4 Max using MPS. Timings include decode through top-k at score zero.
Other CPU work was in progress. These timings describe this development
run. The [single-GPU latency protocol](decision.md) remains separate.

- `grid-N` uses 1024 px windows with 192 px minimum overlap, batch four,
  resized to N × N. `crop-512` uses 512 px windows with 96 px overlap at
  native scale. This also changes the context and number of windows.
  `whole-N` processes the full image at N × N.
- Each method uses a limit of 300 candidates per input and the top 500
  after merging. Tiled modes use the current seam policy. Small area is
  <1024 source px². AP is reported in points at IoU 0.50…0.95.
- `fixed` matches at IoU ≥0.5 and score >0.25. `envelope` picks the lowest
  exclusive score cutoff allowed by the pooled FP budget for each method,
  retaining score ties together. This retrospective point is optimistic.
  `from_train` applies training cutoffs unchanged and can exceed this budget.
  Per-location results use the cohort's cutoffs. Gains and losses identify
  the exact frame and label relative to `grid-512` at each operating point.

### UAVid with SAR-Tiny annotations

32 development frames at 3840 × 2160 from two location groups. Of 407
labels, 406 were small. The fourth and fifth columns use score >0.25.

| Method | Small AP | Small matches at >0.25 | Gained / lost | Unmatched | Small matches at ≤16 unmatched | Median / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole 960 | 0.29 | 9 | 0 / 60 | 47 | 5 | 54 / 56 |
| Whole 2048 | 1.82 | 25 | 5 / 49 | 56 | 5 | 363 / 378 |
| Grid 512 | 2.84 | 69 | 0 / 0 | 206 | 10 | 204 / 210 |
| Grid 768 | 4.24 | 105 | 42 / 6 | 235 | 8 | 380 / 402 |
| Grid 1024 | 5.11 | 124 | 61 / 6 | 259 | 9 | 701 / 724 |
| Crop 512 | 6.18 | 156 | 96 / 9 | 420 | 7 | 576 / 597 |

Of 406 small labels, 220 received automatic support from segmentation masks
and 38 more from one visual review by a single agent. The reviewer knew
aggregate Pilot 07 results but did not see individual detector outputs.
The three grid inputs matched 68, 103 and 120 of these 258 labels
at >0.25. Crop 512 matched 150. The fixed-score gain survives this check.

A separate, retrospective audit of the segmentation masks found 119
8-connected Human regions of at least 16 pixels fully outside the label
boxes, across 23 frames. In the baseline's 16 highest-scoring unmatched
predictions, 15 reached IoU ≥0.5 with a rectangle enclosing such a region.
Components can split or combine people. No automatic relabeling was used.
This is a reason to suspend conclusions from the FP budget.

### Native 8K and stress controls

The four 7680 × 4320 frames comprise 192 provisional labels. Two views
from the same Griffith Observatory clip contain all 40 small labels.
The remaining frames show the Oregon coast. Review supported 28 of the
40 small labels and found two probable omitted people. No p95 is reported
for fewer than 20 samples.

| Method | Small AP | All matches / unmatched | Small matches | Supported small matches | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole 960 | 0.89 | 25 / 6 | 0 | 0 | 72 |
| Whole 2048 | 9.63 | 38 / 5 | 0 | 0 | 393 |
| Grid 512 | 28.08 | 163 / 51 | 25 | 19 | 669 |
| Grid 768 | 28.08 | 167 / 40 | 30 | 24 | 1254 |
| Grid 1024 | 30.14 | 175 / 45 | 33 | 25 | 2223 |
| Crop 512 | 29.75 | 179 / 90 | 35 | 27 | 2948 |

At most two unmatched predictions across all four frames left 3, 2, 1
and 1 small matches in grid 512, 768, 1024 and crop 512 respectively.
On nine separate Okutama stress frames, the same methods found 3, 3,
4 and 3 of 13 small labels at >0.25. Neither set supports a general claim.

## Ablating the trainable detail path

Use the UAVid development data only. Train once on train-only crops, then
reload the checkpoint in a separate process to vary the fraction of internal
windows receiving deep processing. The cheap local branch, context branch
and shared head are active in every run.

```bash
python -m benchmarks.detail_ablation fit --dataset "$DATASET" --output "$RUN/fit"
python -m benchmarks.detail_ablation evaluate --dataset "$DATASET" \
  --training "$RUN/fit" --output "$RUN/ablation"
```

The 19,622-parameter prototype used 185 CPU optimizer steps from five
training frames, seed 42. The crop sampler skipped class-center collisions.
With the same weights at 0%, 25% and 100% refinement, small AP was zero
on all 32 full validation frames. No candidate in the final top 500 reached
a match, even on the five full training frames in a follow-up check.
The checkpoint was trained at 25% refinement. Forcing 100% also changes
the distribution of inputs to its head.

At 25%, only three of 407 labeled center cells ranked in the first 500,
although 58 cells regressed a box reaching IoU 0.5 at the known center.
With full refinement none reached that overlap. Next isolate ranking and
box regression on full training frames, verify a small overfit control,
then evaluate held-out locations before scaling training. No architecture
or GPU budget was selected by this run.

### Follow-up on the original prototype

On 14 December the CPU fit reproduced the original hash
`50b56fec8f0222503bc7095feee34a7cc28d3e21004130ee358c1d6c7a1927e1`
and zero validation AP at all three budgets. The best 500 predictions on
each of the five training frames still failed to overlap any label at
IoU 0.50. Supplying the annotated centers and log sizes directly to the
decoder recovered all 98 distinct class-cell targets among 102 boxes.
Four targets shared a cell. In an additional diagnostic with seed 42,
repeating the first positive 192-pixel training crop from `crops(train, 42)`
for 185 AdamW steps recovered both boxes. This only tests memorization
of that crop. It does not explain the full-frame failure.

The [next model](pilot09.md) changed the architecture to CenterNet09.
A fresh 500-step CPU repeat and a separate reload recovered 23/23 on one
full training frame with both variants. The new detector still generalizes
poorly. See the [RTX measurements](rtx09.md) for the separate CUDA result.
