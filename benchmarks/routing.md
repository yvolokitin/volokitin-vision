# Offline person routing diagnostic

Run [the collector](README.md) with [the supplied configuration](../configs/hires.json)
on a development split containing `person`. Supply the same COCO dataset and a
new output filename. For a separate training run, copy the configuration, change
`split` to `train`, and collect into another directory. Leave held-out test data
untouched.

```bash
python -m benchmarks.routing --records runs/bench-mac --dataset "$DATASET" \
  --output runs/routing-valid.json
```

The [locked diagnostic](decision.md) uses additional whole-frame baselines, a
zero collection floor and a small-person greedy target. The following
exploratory settings describe the standard and Pilot 05 configurations.

The Python entry point is `benchmarks.routing.diagnose(records, dataset)`. Both
arguments are paths. The returned dictionary is the JSON payload. This replay
reads original pixels for gradients and runs no neural network. It verifies
benchmark completeness, annotation IDs and boxes, decoded pixel SHA-256,
window order and agreement between full-grid replay and saved detections. Check
the recorded weight and configuration hashes against the intended protocol
before comparing runs.

## Fixed choices

Use measured repeat 0 and retain person scores strictly above 0.25 from a cache
collected above 0.01. The coarse pass sees the whole frame at 512, B=1.
The grid pass sees 1024-pixel source tiles with a minimum 192-pixel overlap at
512, B=4. Each route selects `ceil(N × p / 100)` of the N row-major tiles at
10, 25, 50 and 100 percent. Tile indices start at zero.

| Strategy | Selection rule |
| --- | --- |
| `uniform` | With k selections, take index `floor((i + 0.5) × N / k)` for i from 0 to k−1. |
| `coarse` | Rank tiles by summed confidence of merged coarse people with centers inside each tile. A center in the overlap contributes to both tiles. |
| `local` | Add coarse mass and native grayscale gradient after dividing each by its own frame maximum. An all-zero signal contributes zero. Gradient is the mean absolute difference over all horizontal and vertical adjacent pixel pairs inside the tile. |
| `gt_greedy` | Try each remaining tile, recompute merged frame predictions, maximize TP and break ties with fewer FP. At full coverage the order is irrelevant. |

Ranking ties favor smaller indices. All routes replace coarse detections whose
centers lie in any selected half-open window. They add the selected tiles'
pre-merge candidates and rerun class-wise NMS with IoU strictly above 0.5.
Schema 2 applies the same top 500 across categories before person matching.
At full coverage all four routes yield the same grid result.

## Interpreting one frame

Each item in `frames` contains `coarse`, `full` and 16 `routes`. Matching is
one-to-one in decreasing confidence order at IoU ≥ 0.5. Gains and losses refer
to source annotation IDs against the coarse pass. Match each route's unmatched
predictions to coarse false positives by the same spatial rule. The remaining
boxes give `new_fp` and `lost_fp`, including replacements when the net
`delta_fp` is zero. For `outside`, assign globally matched objects and misses by
ground-truth center, and unmatched predictions by predicted center.
`missed_full_hits` lists people outside the chosen windows recovered by the
full grid and missed by this route.

These simple proxies test where detail might help. The diagnostic GT route
requires labels and can miss better combinations of tiles. Its result has no
optimality guarantee. The replay omits execution cost, including the cost of
reading every local tile. Compare latency and memory with live inference before
claiming a deployment advantage.
