# Pilot 30 · Selecting local views for small people

**Decision on 14 December 2026.** Keep the current user-facing defaults.
The primary VV selector, `reserve`, failed the fixed-budget quality rule
in all three domains on both MPS and CUDA. On MPS it cleared the separate
quality comparison against Whole 2048 and Grid 1024 only on four 8K
frames. On the [RTX 3090](cuda30.md) it missed that comparison in every
domain. One changed crop accounts for seven lost matches on 8K.
No new training, independent test set or SOTA claim is involved.

The [frozen plan](protocol30.md) has SHA-256
`336ecea34db09ff1604c3d4d29e53a43a8d91c8e84941238bd7415e8041a4041`.
The development frames are the [same as Pilot 29](cuda29.md). Matching
uses person only, IoU ≥ 0.50 and one-to-one assignment by score.
A false positive means an unmatched person prediction under the available
labels. The four 8K frames contain 192 labels, 40 small, all small labels
from one clip. UAVid has 407 labels, 406 small. SeaDronesSee has 172
labels, 59 small. Repeated images from related locations limit inference
about new sites. The figures below describe these frames.

## A · Original implementations with YOLOv8n

We ran [Tencent YOLO-Master](https://github.com/Tencent/YOLO-Master/tree/bf16b9bb050d8c85e15afcfd01ed4ce9f6e8a0d8)
and [ScaleScout](https://github.com/Yukinodot/ScaleScout/tree/bd0b1973d35712a5230d934eb5675920569fbf3e)
on CPU in separate environments with the same
[YOLOv8n checkpoint](https://github.com/ultralytics/assets/releases/tag/v8.4.0)
(SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`).
The first pass gave identical counts, within 0.00049 px and 0.0000022
score across implementations. A second run reproduced all 810 records
excluding time. This tests single-image sparse inference with YOLOv8n.
Tencent MoE models were outside this study.

- The [Tencent path](https://github.com/Tencent/YOLO-Master/blob/bf16b9bb050d8c85e15afcfd01ed4ce9f6e8a0d8/ultralytics/engine/predictor.py#L568-L671)
  used input and slice size 640, overlap 0.2, confidence 0.25,
  objectness threshold 0.15, fallback enabled and NMS IoU 0.7.
  In 40 frames an empty preview produced zero local calls.
  [Result construction](https://github.com/Tencent/YOLO-Master/blob/bf16b9bb050d8c85e15afcfd01ed4ce9f6e8a0d8/ultralytics/models/yolo/detect/predict.py#L104-L107)
  paired multiple crop results with one source path. Only 41 of 174
  evaluated windows reached fusion. This dropped 72 local person
  candidates on 21 frames before suppression. Repeating the source path
  for each crop during local result construction recovered every window.
  The original and diagnostic versions below have identical preview
  outputs and per-window counts. Both 4K and 8K fixtures with a single
  positive final crop lost that detection in the original implementation
  and recovered it at the correct coordinates with the change.
- [ScaleScout](https://github.com/Yukinodot/ScaleScout/blob/bd0b1973d35712a5230d934eb5675920569fbf3e/src/scalescout/core.py#L52-L129)
  used its pipeline and YOLODetector with ultralytics 8.4.176, input 640,
  proposals at 0.08, output threshold 0.25 and default seed 0.
  It selected three half-width, half-height crops of nine even with an
  empty preview. The final crop test passed at both resolutions.

Additional synthetic checks showed that moving a 4 × 5 hint across an
8-pixel cell boundary changed Tencent's empty mask to an active crop.
An injected response extending into 8K padding could exceed the source
bounds. In a pair separated by two pixels at a cut, ScaleScout removed
one local response with its boundary margin. It kept both when the
neighboring crop supplied a duplicate for the missing person. These are
fixture outcomes, with no frequency estimate on real images.

Values are TP / FP / FN / small TP at score > 0.25. Output score floors
prevent a full comparison of precision-recall curves. Detector scales,
budgets and merge rules differ. No cross-library speed ranking was made.

| YOLOv8n run | Native 8K | UAVid | SeaDronesSee |
|---|---|---|---|
| Global, either implementation | 0 / 0 / 192 / 0 | 0 / 0 / 407 / 0 | 1 / 12 / 171 / 0 |
| Tencent published | 0 / 0 / 192 / 0 | 0 / 0 / 407 / 0 | 2 / 23 / 170 / 1 |
| Tencent with local paths repeated | 9 / 1 / 183 / 0 | 0 / 3 / 407 / 0 | 29 / 49 / 143 / 19 |
| ScaleScout adaptive | 7 / 1 / 185 / 0 | 0 / 3 / 407 / 0 | 10 / 26 / 162 / 0 |
| ScaleScout evidence | 1 / 1 / 191 / 0 | 0 / 2 / 407 / 0 | 11 / 26 / 161 / 0 |
| ScaleScout texture | 7 / 1 / 185 / 0 | 0 / 3 / 407 / 0 | 5 / 23 / 167 / 0 |
| ScaleScout uniform | 6 / 0 / 186 / 0 | 0 / 0 / 407 / 0 | 7 / 24 / 165 / 0 |
| ScaleScout random | 9 / 1 / 183 / 0 | 0 / 3 / 407 / 0 | 13 / 18 / 159 / 0 |
| ScaleScout full | 9 / 2 / 183 / 0 | 0 / 5 / 407 / 0 | 16 / 29 / 156 / 0 |

## B · Controlling detector and budget on MPS

[Selectors](routes30.py) act on RF-DETR Small COCO 1.13.2 outputs.
The seven fixed-budget methods get one global preview and 4 of 15 local
windows on 4K or 12 of 45 on 8K. Each selected 1024 crop is resized to
640 × 640. The `scout` and `sparse` rules are adaptations for this
controlled comparison. Sparse rasterizes with coordinates rounded down
at 1/8 scale, and has a variable budget. Dense takes every local input
plus the preview. Neither belongs to the fixed-budget comparison.

Each cell gives **overall AP / small AP / small TP at ≤0.5 FP per image**.
AP in points uses IoU 0.50…0.95 and up to 500 people per original image.
Small means area strictly below 1,024 original pixels². The FP thresholds
are retrospective per method and domain, unsuitable for deployment.
The last columns sum network inputs and billions of resized input pixels
across the 81 images. The [MPS table](pilot30.csv) and [CUDA table](cuda30.csv)
include score >0.25 counts, both operating points and measured latency.

| RF method | Native 8K | UAVid | SeaDronesSee | Inputs | Gpixels |
|---|---|---|---|---:|---:|
| whole2048 | 28.26 / 9.63 / 0 | 1.69 / 1.82 / 5 | 19.39 / 16.43 / 10 | 81 | 0.340 |
| grid1024 | 55.01 / 30.14 / 1 | 4.91 / 5.11 / 9 | 21.68 / 19.36 / 7 | 1335 | 1.400 |
| priority-4 | 58.45 / 32.90 / 3 | 5.98 / 6.12 / 7 | 21.75 / 17.74 / 8 | 2759 | 1.130 |
| uniform | 14.57 / 8.43 / 4 | 2.97 / 3.17 / 13 | 14.33 / 9.32 / 4 | 437 | 0.179 |
| random | 12.73 / 11.73 / 1 | 1.31 / 1.42 / 9 | 16.59 / 11.78 / 8 | 437 | 0.179 |
| person | 55.95 / 28.82 / 2 | 1.62 / 1.75 / 8 | 19.09 / 14.27 / 7 | 437 | 0.179 |
| evidence | 55.95 / 28.82 / 2 | 3.03 / 3.19 / 7 | 19.07 / 14.72 / 6 | 437 | 0.179 |
| scout | 56.04 / 30.06 / 2 | 2.87 / 3.02 / 7 | 18.62 / 14.35 / 6 | 437 | 0.179 |
| sparse | 48.39 / 11.89 / 0 | 3.31 / 3.47 / 9 | 20.51 / 12.38 / 7 | 544 | 0.223 |
| focus | 55.19 / 29.81 / 1 | 3.10 / 3.26 / 8 | 19.97 / 13.47 / 7 | 437 | 0.179 |
| reserve | 55.17 / 33.41 / 2 | 3.10 / 3.23 / 8 | 19.31 / 14.01 / 7 | 437 | 0.179 |
| dense | 54.63 / 24.48 / 1 | 3.46 / 3.65 / 9 | 20.84 / 13.83 / 7 | 1416 | 0.580 |

On 8K the candidate led the seven equal-budget methods in small AP but
lost two small matches to uniform under the FP ceiling. On UAVid the
reserve lost to focus in small AP and to uniform in small matches. At sea
evidence led in small AP. Reserve lost to Grid 1024 in overall and small
AP in both 4K domains. Different score thresholds change the practical
tradeoff. On 8K at score >0.25 the candidate had 156 TP and 42 FP,
including 22 small TP, versus 175 TP and 45 FP with 33 small TP for Grid.

As an additional control we ran [VV Vote](vote_adapter.py) with
`adaptive=False`, seed 42, five views of every 1024 window and the
current merger. This separate MPS pass used 6,675 inputs. The same
three metrics were 58.29 / 32.77 / 3 on 8K, 6.17 / 6.34 / 5 on UAVid
and 22.25 / 18.18 / 8 at sea. This control is outside the twelve
scheduled methods and has no role in the decision.

## Where the misses occurred

The [replay](replay30.py) fixes the preview and all local proposals. Before
and after refer to labels with at least one person box at IoU ≥0.50,
including arbitrarily low positive scores. One box can cover more than
one label. Center coverage refers only to the local crops. The proposal
counts include the preview. These sets need not be nested.

| Reserve | Small labels | Center in crop | Before merge | After merge and cap | TP >0.25 | TP at FP limit |
|---|---:|---:|---:|---:|---:|---:|
| Native 8K | 40 | 40 | 38 | 37 | 22 | 2 |
| UAVid | 406 | 353 | 123 | 119 | 83 | 8 |
| SeaDronesSee | 59 | 57 | 50 | 47 | 41 | 7 |

Of the 353 UAVid labels with a covered center, 230 had no suitable
proposal even before suppression. Covering all 406 centers with Dense
raised pre-merge support to only 150. A larger crop input and improved
ranking are both worth testing before spending more compute on routing.
An exploratory breakdown found 127 people shorter than 12 pixels, all
on UAVid. At score >0.25, Grid 1024 found six, Priority found three,
and Reserve found none. At the FP ceiling all twelve methods scored
zero on this subset.

### Exploratory resolution check

After the main analysis we reused [Pilot 18](baselines18.md) raw RF
proposals. At 640 they matched the fresh local proposals exactly on all
81 frames. We kept each selected crop and the 640 preview fixed. For
each local network resolution the figures are **pre-merge coverage
count / small AP / small TP at the FP ceiling**. No live timing or change
to the original decision comes from this check.

| Local input | Native 8K | UAVid | SeaDronesSee |
|---|---|---|---|
| 512 | 36 / 32.93 / 3 | 95 / 2.74 / 10 | 51 / 15.75 / 7 |
| 640 | 38 / 33.41 / 2 | 123 / 3.23 / 8 | 50 / 14.01 / 7 |
| 768 | 40 / 37.35 / 4 | 143 / 3.72 / 7 | 51 / 16.57 / 6 |
| 1024 | 40 / 39.08 / 1 | 175 / 4.60 / 8 | 51 / 19.77 / 7 |

Of the 127 UAVid targets shorter than 12 pixels, Reserve covered 109
centers at each scale. The numbers with an IoU ≥ 0.50 proposal before
merging were 1, 4, 7 and 16 in order of increasing resolution. The
preview contributed zero. Only four had a proposal scoring above 0.25
even at 1024.

At 1024 local input small AP improved on each domain
relative to 640. Small TP at the strict FP limit did not increase in any
domain. Future work should separate proposal availability from ranking
quality and evaluate both on new locations.

## Verification and reproduction

[Live requests](pilot30.py) ran with torch 2.15.0 on MPS. One warmup
per method and domain preceded a single shuffled pass, 972 timed requests.
Other work shared the Mac, and the 8K p95 is the maximum of four samples.
Timings are descriptive. No peak CUDA numbers were inferred. All 729
live versus cached route pairs had identical selected windows, joins,
coordinates and scores. Independent pycocotools 2.0.11 recomputation of
the 264 AP metrics from 36 live and 30 replay rows agreed within
1.2 × 10⁻¹⁶ in fractional units.

From a checkout with torch, RF-DETR and local assets, use fresh output
paths. `DATA` is the Pilot 09 data directory. `RF` and `HEAD` point to the
frozen RF-DETR Small COCO checkpoint and VV-Vote-22.vvpt from Pilot 29.

```sh
export PYTHONPATH="$PWD/src:$PWD"
python -m benchmarks.replay30 --root "$DATA" --weights "$RF" --device mps --output "$OUT/cache"
python -m benchmarks.replay30 --root "$DATA" --cache "$OUT/cache" --output "$OUT/replay"
python -m benchmarks.pilot30 --device mps --local-screen --root "$DATA" \
  --weights "$RF" --checkpoint "$HEAD" --output "$OUT/live"
```

The [offline station instructions](station30.md) cover the separate
single-card CUDA measurement and [return verifier](../tools/verify30.py).
The local application is pinned to SHA-256
`c631fd6d384b1382d7eeb9f00898d06e3d51c37f5d0b47f65396967c2effd8f4`.
It carries its protocol and a digest manifest for its code and VV head.
Raw images, third-party packages and original-system experiments remain
outside the application and repository.
