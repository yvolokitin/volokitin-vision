# Pilot 04b · Diagnostic protocol and clarification of provenance

[Paper 01](README.md) · [Russian source](../../experiments/protocol04b.md) ·
[Configuration](../../experiments/config04b.json) ·
[Results](../../experiments/pilot04/README.md) ·
[Reproduction instructions](../../experiments/pilot04/checkout.md)

**Translation note.** This is an English translation of the Russian protocol
in the repository. The experiment is frozen. The repository text clarifies
the provenance of the edge rule in the title and opening paragraph. The
measurement instructions below that paragraph are identical in the Russian
repository and run copies. The hashes at the end identify those source
files. The [later interleaved timing check](../../experiments/cross04b.md)
has its own protocol.

## Scope and provenance

This diagnostic control reuses data from the training split of
[Songdo Vision v2](../../DATASETS.md). Its source is the completed Pilot 04
run `20261212T234025Z-m4`. Results for all 175 frames with 6,212 car
observations had already been examined. The 4-pixel edge band was chosen
after inspecting these same frames. The `expected_replay` section of
`config04b.json` contains previously known results of applying the filter
again, including 5,767 true positives (TP) and 2,718 false positives (FP)
for six windows. The purpose is to check the implementation and measure
latency on familiar data. Parameters are fixed for the repeat measurement.
Transfer to an independent sample remains an open question.

Use the original `.venv`, the v2 map on the CPU and RF-DETR Small COCO
at input size 512 on MPS. Verify the SHA-256 digests of the source files,
frames and weights. Only the image, geometry, map and predictions enter
window planning and filtering. Use metadata and ground truth (GT) after
the timer stops.

## First check without timing

Use the full JSON outputs for `pilot04`, `six_support` and `grid_support`
from the first repeat of Pilot 04 at batch size B = 1. After the standard
non-maximum suppression (NMS), seam filter and map support check, examine
exactly those boxes with **0.15 < score ≤ 0.25**.

Remove a box if at least one window actually used meets both conditions.

1. The entire box lies inside the window.
2. At least one corresponding pair of edges (left to left, top to top,
   right to right or bottom to bottom) is separated by 0 to 4 pixels
   inclusive in the original frame. Only interior window edges qualify.
   Exclude edges on the outer image boundary.

This rule uses geometry. The source window of a box after NMS is unknown.
Preserve the original order and recompute all assignments to ground truth.
Check the counts of removed TP and FP before reassignment against the
hypothesis in the run's `config.json`, then check the final metrics.
For discrepancies, test the effect of rounding coordinates to two decimal
places and scores to five, as in the HTML report. Discard timing information
from these records.

[Replay implementation](../../vv/replay04b.py) ·
[Geometric test](../../vv/inference04b.py)

## Live series in execution order

### 1. Main matrix (`main`)

| Window plan | Windows per 4K frame | Side and stride in pixels |
|---|---:|---|
| `grid` | 15 | 1024 / 832 |
| `fixed` | 8 | 1280 / 1040 |
| `six` | 6 | 1408 / 1216 |
| `pilot04` | 6 if the sum of the original map is below 12 | 1408 / 1216 for the fallback, otherwise the [Pilot 04 adaptive plan](../../experiments/protocol04.md) |

Use B = 8 for all plans. Also run `grid` at B = 15. For each plan, test
the strict score rule (> 0.25) and map support separately. With map support,
RF-DETR returns scores above 0.15. After NMS and seam filtering, keep a
box scoring at most 0.25 only if the local maximum of the v2 map in a
3 × 3 neighborhood is at least 0.05.

Strict fixed plans skip map computation. The dynamic plan computes the
map before selecting windows. When map support is active, reuse that
same map within the invocation.

### 2. Edge series (`edge`)

At B = 8, measure all four plans with map support again. Include both
the control and the additional 4-pixel edge filter. The filter leaves
boxes above the strict threshold untouched. For every frame use the
time and output recorded in the corresponding series.

### 3. Thread series (`thread`)

Proceed only after completing the previous checks. Use six static windows
at B = 8 with map support, both with and without the edge band. For each
frame, compare sequential execution with computing the map in a separate
CPU thread. Include the independent RGB copy, thread creation and shutdown,
launch, waiting and merging in the timing. Use `inference_mode` inside the
worker thread. Only the main thread calls RF-DETR.

Compare outputs on the 12 designated validation frames before timing,
then on every measured frame and repeat. Require exact agreement of plans,
batches, boxes, scores and matches. An error or discrepancy disqualifies
the optimization from the recommendations. Retain the sequential version
in that case.

## Measurement and evaluation rules

**Batch selection.** Use seed 42 and the same 126 validation frames.
Warm up each mode on two frames before each series. Select B for the
main series using three repeats on the same 12 validation frames as
Pilot 04. For each grid variant choose the lower mean latency among
B = 8 and B = 15, with ties going to 8. Other modes use B = 8 only.
If B = 15 is unavailable, record the reason and retain B = 8. Record
the selection before the first live measurement on the 175 frames.

This comparison covers a limited set of batch sizes. For the alternative
series, also compare against the strict grid at the batch size chosen on
validation. Measure actual batches from a single frame, including an
unpadded final partial batch. Record the numbers of calls and windows.

**Timing.** Run each frame three times, rotating and reversing the order
according to [`vv.run04.rotate`](../../vv/run04.py). Use `perf_counter`
with `torch.mps.synchronize()` before starting and immediately before
stopping. Measure from decoded RGB to final boxes. Include map computation
when required, planning, cropping, preprocessing, network execution,
result transfer, coordinate restoration, NMS and filtering. Exclude JPEG
decoding, GT processing, logging and comparison. Start each measurement
without reusing results from other measurements. Save individual JSON
records atomically. On resumption warm up again and skip completed records.

**Quality and pairing.** Score the first repeat and check the other two.
In descending score order, match each prediction to the available GT box
with the highest intersection over union (IoU) of at least 0.5. Report
micro-averaged precision (P) and recall (R), TP, FP and false negatives
(FN). Pair lost and gained matches by `(id, gt_index)`.

**Latency summaries.** Average the three measurements for each frame,
then report the mean, median and linearly interpolated 95th percentile
of those frame means. Compute FPS as `1000 / mean_ms`. Compare ratios of
mean latencies on identical frame IDs. Separately count frames whose
individual ratio reaches at least 2.

**Decision rule.** Relative to the standard strict full grid at B = 8,
require all three conditions simultaneously.

- Speedup ≥ 2×.
- Absolute change in precision ≤ 1 percentage point.
- Change in recall ≥ −2 percentage points.

Also report comparisons against the strict grid at B = 15 and at the
selected B, then separately compare methods with identical filters.
For cross-series comparisons use the live baseline in `main`. For the
effects of the band and thread changes use the controls within their
respective series. Recompute the results for each of the four groups
and all four leave-one-group-out subsets.

Record a diagnostic candidate for new scenes, taking account of quality,
latency, consistency across groups and simplicity. This check covers
only the existing scenes.

## Source file identities

The following SHA-256 values refer to the original files. The English
translation has no role in the historical checksums.

| File | SHA-256 |
|---|---|
| [Russian protocol with provenance clarification](../../experiments/protocol04b.md) | `5bf5573111c913ade824921c309fcbdea0901e5433bcae2aa899f0f8d9bc049f` |
| Original run `20261213T095639Z-m4/protocol.md` (external archive) | `6c0f0cb070f98f8bae9177435da8d0c316bb640f844fe87be6bab721f079c997` |
| [Frozen configuration](../../experiments/config04b.json), identical to the run's `config.json` | `adc4a7d1a325bf947d5f736a5023de87de7c27f19dc9590ce96ddff2de6b1574` |
