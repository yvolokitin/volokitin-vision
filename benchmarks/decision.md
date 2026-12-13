# Small-person routing decision

This is a development check of the remaining gain from better window choices.
It uses labels on validation and cannot certify performance on held-out data.
Use separate runs for native 3840 × 2160 and native 7680 × 4320. Review source
provenance and label completeness before running. Dimensions cannot prove
native capture or distinguish a mosaic. Reserve the official test sets.

## Inputs and commands

Use RF-DETR Small COCO weights, a person-only COCO dataset and a capture
`group_id` on every train and validation frame. Group related cameras and
adjacent frames by capture event. Keep groups disjoint across the two splits.
The [protocol](../configs/research-protocol.json) and
[configuration](../configs/diagnostic.json) are checked by SHA-256 before
collection and replay. Retain the Git revision, reviewed scene list,
source hashes and protocol receipt outside the output directory **before**
running. The code only verifies the declared groups and exact decoded pixels.
Changing the protocol requires a new receipt and fresh data collection.

```bash
shasum -a 256 -c configs/research-protocol.sha256
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.collect --dataset "$DATASET" \
  --config configs/diagnostic.json --weights "$WEIGHTS" --device cuda --output runs/valid
python -m benchmarks.decide --records runs/valid --dataset "$DATASET" --output runs/decision.json
```

Use one otherwise idle RTX 3090 for latency. CPU and MPS runs can exercise the
quality calculation. Their `prospective_limits` field remains null. Export all
run directories privately as they include original annotation coordinates.

## What is compared

The five live methods are whole 512, 960, 1536 and 2048 plus the 1024/192
source grid at 512. All use FP32, scores strictly above zero and up to 500
query/class pairs **per input**. RF-DETR Small has 300 queries, so a single
class can yield at most 300 predictions per input even at this setting.
The shared post-merge cap is 500 per frame. The grid uses plain NMS at
IoU 0.5. AP uses the first measured repeat, 101 recall points, ten IoU
thresholds from 0.50 to 0.95 and original pixel dimensions. Report AP overall,
small, AP50, AP50 small and AP by height. The point recall analysis uses
one-to-one matching against **all** person labels at IoU ≥ 0.5, then restricts
the recall denominator to labels below 1,024 square pixels. Unmatched
predictions of any size consume the FP budget.

At 10, 25 and 50 percent of grid windows, [route](routing.md) merged
predictions from the first measured repeat. Full coverage is the recorded
grid. Rank windows once at score >0.25. For the label-assisted greedy route,
maximize recovered small people first, then all people, then minimize FP and
tile index. Keep each selection fixed throughout the score sweep. For each
method, `envelope` uses the lowest exclusive threshold respecting each
validation FP/frame ceiling without splitting tied scores. It reports the
achieved FP/frame. Different methods may use less than the ceiling. This
retrospective operating point is unsuitable for deployment.

## How to read the decision

For the comparison version `best-route-or-whole-v1`, measure small-person
recall of `gt_greedy@25` against the strongest of **all seven** alternatives.
They are uniform, coarse and local at the same 25% window budget, and each
whole-frame pass (512, 960, 1536, 2048). The set of whole-frame methods is
derived from the SHA-256-checked diagnostic configuration. Missing methods or
inconsistent scene counts invalidate the comparison. The full grid remains a
reported reference outside this budget. Input resolutions have different
costs. This comparison tests potential recall and confers no speed guarantee.

Select winners separately at score >0.25 and at a common ceiling of 0.5
FP/frame. For each operating point, `best_whole`, `best_cheap` and
`best_baseline` identify the winners. Ties follow configuration order within
a family and prefer whole frames between families. The reported `gain`
subtracts best-baseline recall from guided recall. `cheap_minus_whole`
compares the strongest cheap route with the strongest whole frame. The point
rule flags a guided gain below 0.05 at fixed score **or** a nonpositive guided
gain at the common ceiling. Gains are fractions.

Use 10,000 paired bootstrap draws of entire capture groups. In each draw
pool counts, reselect the best whole-frame method and cheap route, and use
the stronger of those two as the baseline. Both contrasts reuse this draw.
Hold per-method validation thresholds fixed as specified by the protocol.
The resampled FP rate can differ from the original ceiling. Intervals are
conditional on the thresholds with no correction for their selection.
Draws without small labels are excluded. Each interval reports the count of
usable draws in `valid_draws`. Per-scene tables and sparse/dense subsets use
the same global thresholds. A scene is dense at a mean of ≥5 people/frame.

This analysis revision follows review of Pilot 05 and its replay. It reuses
the existing collection protocol and adds whole-frame comparators to the
decision. The version and list of comparators are recorded in
`decision.comparison`. Results without that field used a weaker baseline.
Keep those reports intact. Use a new output path and treat retrospective
reanalysis of the same scenes as exploratory.

- `STOP` requires the upper endpoint of either 95% interval to trigger the rule.
- `CONTINUE` requires both lower endpoints to clear it.
- `INCONCLUSIVE` covers other cases, including fewer than 20 groups with
  small objects or fewer than 1,500 small labels. These minima are study
  design choices and do not establish statistical power or independence.

The decision concerns routing potential only. The greedy strategy reads GT
and supplies no exact upper bound. Replayed routes have no measured latency.
The proposed p95 and peak allocated byte limits come from the live method
with highest small AP on validation, breaking ties by lower p95 then method
name. They require a 3090 and ≥20 timed requests per method. Inspect GPU
sharing, retries and representativeness before locking the resulting numbers
for a future held-out comparison.
