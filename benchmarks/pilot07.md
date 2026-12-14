# Pilot 07 · Tile boundaries and full-frame evidence

RF-DETR Small 1.13.2, COCO person, Apple MPS. These are development
checks. The CUDA smoke test at `c49e83e9` predates this change. Latency
and accuracy of the new merger on CUDA remain unmeasured.

## One scene at 42 offsets

Crop the top and left of the first UVG-VCM FloorballGame frame in all
combinations of x = 0…360 step 60 and y = 0…250 step 50. All five people
remain in view. Use 1024 px windows with at least 192 px overlap, input
512, batch 4, score > 0.25, class NMS 0.5 and match IoU ≥ 0.5.
The synthetic 8K image repeats the same source in a 2×2 grid.

| Mode | TP / FP / FN across offsets | Offsets without errors | Synthetic 8K TP / FP / FN |
| --- | ---: | ---: | ---: |
| Ordinary NMS | 210 / 128 / 0 | 0 | 20 / 25 / 0 |
| Tiled at `c49e83e9` | 210 / 69 / 0 | 6 | 20 / 8 / 0 |
| Tiled at `f251f145` | 210 / 52 / 0 | 6 | 20 / 5 / 0 |
| Context | 210 / 0 / 0 | 42 | 20 / 0 / 0 |

The previous version uses the review's offset sweep and the earlier
composite check. The other three rows share current candidates. The 42
positions reuse the same five people and informed development. At IoU
0.75 the composite still has 18 TP, 2 FP and 2 FN in context mode.

## Follow-up · 14 December 2026

The original table is historical. The revised merger protects distinct
local observations when one object is nested in another or an overview
box encloses two people. A new MPS run with the same model and thresholds
captured all local and overview candidates, then compared mergers on those
same inputs. The 42 offsets now give 210 / 44 / 0 for tiled (7 clean),
210 / 0 / 0 for context and 210 / 0 / 0 for whole. At IoU 0.75 whole
retains 210 / 0 / 0, context gives 196 / 14 / 14 and tiled gives
195 / 59 / 15. The mosaic at IoU 0.50 gives 20 / 3 / 0 for tiled and
20 / 0 / 0 for context. Repeated offsets still count as one source.

Additional native UVG-VCM 4K checks used CampusView 1 and 262,
VolleyballGame 1, HighwayView 1, JobFair 1 and 500, SpotRobot 100 and
TrafficLights 1. These eight frames have 76 person labels and include
two negative frames. They differ from FloorballGame and were available
in the Pilot 05 development pool. No weights or thresholds were fitted
in this check. Use all frame annotations and the same 1024/192 grid,
512 input, batch four, score >0.25 and NMS 0.50 as above.

| Merger | TP / FP / FN at IoU 0.50 | TP / FP / FN at IoU 0.75 |
|---|---|---|
| Ordinary NMS | 69 / 87 / 7 | 53 / 103 / 23 |
| Tiled, previous | 70 / 45 / 6 | 58 / 57 / 18 |
| Tiled, revised | 70 / 47 / 6 | 58 / 59 / 18 |
| Context, previous | 70 / 36 / 6 | 61 / 45 / 15 |
| Context, revised | 70 / 39 / 6 | 60 / 49 / 16 |
| Whole | 52 / 11 / 24 | 34 / 29 / 42 |

The new safeguards cost two additional unmatched boxes in tiled mode
and three in context mode at IoU 0.50 on these eight frames. Relative to
revised tiled, context removed eight unmatched boxes and retained the
same TP count. On the 81 development frames of Pilot 09, both modes had
identical aggregate counts at both IoUs with these settings. Crowded
groups, ambiguous cuts and nested targets remain open cases. Context is
experimental. For an exact merger comparison, retain raw candidates
and the overview tile ID alongside the final detections.

`context` adds a separate overview batch, preserving local batch shapes.
Two distinct full-frame matches can veto a join. An overview can also
corroborate a clipped fragment. A missed overview object can still be
lost, especially when one person appears inside another box near a seam.
In `tiled` a loose cut within 1% of a tile edge (up to 12 px) can cause this
even if a box falls short of the boundary. Keep `tiled` as the default while
testing more independent crowded scenes.

Run from the repository root with the local smoke kit's `fixtures` directory
containing `floorball.png` and `floorball.json` (`boxes_xyxy` in frame pixels).
Use an unused output path. The probe saves raw views, checks score sweeps
at 0.01, 0.25 and 0.5 against the score-zero run and records the file hash.

```bash
python -m benchmarks.seam_probe --fixtures "$KIT/fixtures" \
  --weights "$WEIGHTS" --device mps --output runs/offsets
```

## Native images

The same operating point on 45 other frames gave the following counts.
Each cell lists matched labels / unmatched predictions / unmatched labels.
Small means source area <1024 px². The last column counts small matches
for both grid modes. Their counts coincide on each subset.

| Development subset | Whole at 2048 | Tiled | Context | Small matched |
| --- | ---: | ---: | ---: | ---: |
| 32 UAVid 4K | 25 / 56 / 382 | 70 / 206 / 337 | 70 / 206 / 337 | 69 / 406 |
| 9 Okutama 4K stress frames | 44 / 13 / 21 | 47 / 17 / 18 | 47 / 17 / 18 | 3 / 13 |
| 3 native 8K frames | 26 / 3 / 49 | 70 / 18 / 5 | 70 / 18 / 5 | 2 / 2 |
| Later 8K frame from the same Griffith clip | 12 / 2 / 105 | 93 / 33 / 24 | 93 / 33 / 24 | 23 / 38 |

- [UAVid](https://uavid.nl/) with [SAR-Tiny boxes](https://github.com/MingshuoXu/SAR-Tiny/tree/3adad0a42999bde360b9b668c6b9f5642361b2a5)
  spans two validation location groups. Of 406 small boxes, 179 lack
  supporting human-mask pixels. Review them before interpreting errors.
- [Okutama-Action](https://github.com/miquelmarti/Okutama-Action/blob/b26c09d08326fde766811d526783d5ed345509e5/index.md)
  includes truncated people. The local sample comes from training clips.
- [8K source](https://huggingface.co/datasets/Overlaiai/8K-Resolution/tree/9acdfe44b5612d4ec137d6b73c2ba58d1d6ebcfb/8K)
  includes Oregon and Griffith Observatory. The 192 preliminary boxes
  may be incomplete. Both Griffith frames share people and the only group
  with small labels. Unmatched predictions need adjudication.

A single measured pass after warmup gave median per-frame times of 201 ms
tiled and 227 ms context on the 32 UAVid frames. On the first three native
8K frames these were 626 and 673 ms. The times include merging at score zero.
After revisions to seam logic, replay of saved candidates reproduced the
stored top 500 detections on all 45 frames. Times refer to the original run.

To compare on a grouped COCO dataset with train and valid splits, use the
following commands. Keep source data and weights outside Git. Native 8K
diagnostics used validation-only frames via the Python collector.

```bash
python -m benchmarks.collect --config configs/context.json --dataset "$DATASET" \
  --weights "$WEIGHTS" --require-groups --device mps --output runs/context
python -m benchmarks.collect --verify runs/context --score 0.25
```

## Choosing a research direction

Replaying the [routing comparison](decision.md) on 45 SeaDronesSee frames
produced 43/59 small matches for whole-2048, 38/59 for the best inexpensive
route and 43/59 for the label-assisted greedy selector at 25% of windows.
At a shared ceiling of 0.5 FP/frame the corresponding counts were 10, 8
and 18. The selector's recall advantage over the best available baseline
was 0 percentage points (paired 95% interval −6.25 to +5.41) at score >0.25
and +13.56 (−4.35 to +26.67) under the FP ceiling. This retrospective
comparison is inconclusive with 10 groups and 59 small labels. The minimum
is 20 groups and 1,500 small labels per resolution.

Review disputed labels first. Then compare a higher local input resolution
and a learned detail branch against both the grid and whole-frame baselines
at matched false-positive and latency budgets. The extra overview alone
showed no small-object gain here.
