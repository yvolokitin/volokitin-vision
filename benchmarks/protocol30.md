# Pilot 30 · Frozen comparison plan, 14 December 2026

This source-checkout study follows [Pilot 29](cuda29.md). The same development
images are reused. The two experiments answer different questions.

## A · Implementation checks

Check Tencent YOLO-Master at bf16b9bb050d8c85e15afcfd01ed4ce9f6e8a0d8
and ScaleScout at bd0b1973d35712a5230d934eb5675920569fbf3e in isolation.
Test empty previews, more than one selected tile, local-only evidence at
the last tile, returned count and coordinate restoration. Separate published
code from any diagnostic fixes. Record unavailable or incompatible assets.
Their detectors, image scales, score floors and budgets differ from B.

## B · Controlled RF-DETR Small experiment

Freeze the weights and 4 native 8K, 32 UAVid and 45 SeaDronesSee images
from Pilot 29. Compare selectors using only image pixels and predictions.
Use RF-DETR Small COCO 1.13.2 with at most 300 query-class pairs per input,
one whole-image 640 preview and 640 inputs from the standard 1024 grid,
minimum overlap 192. Compute class-aware NMS at 0.50 on the preview.
For routing retain scores above 0.05. Only person results contribute to
evaluation. Batch four local crops in increasing grid order. Apply revised
VV seam NMS to local candidates only, then NMS with the preview. Retain up
to 500 person boxes in source coordinates at score above zero.

Select K = ceil(number of windows / 4) giving 4 of 15 and 12 of 45.
Keep the same grid, input scale, merge and K for seven policies.

- `uniform` spreads centers by maximum distance from the nearest chosen
  center, starting in the top left. `random` samples without replacement
  using a frozen seed and image ID.
- `person` and `evidence` score small uncertain detections by their
  centers, for person only and all COCO classes respectively. Sum
  (1 − p) × max(0, 1 − sqrt(box area / frame area) / 0.15).
  Normalize by the largest window total. Subtract 0.35 × maximum window
  IoU with a selected window at each step.
- `scout` follows the ScaleScout scheduling principle. Spend the first
  ceil(K/4) picks on normalized mean absolute horizontal and vertical
  luminance differences. Then use 70% evidence and 30% texture with
  the same overlap penalty throughout.
- `focus` scores previously uncovered hint centers by p(1−p) divided by
  (1+sqrt(area)/32). Person hints get three times the weight. Apply a
  linear discount at internal crop edges within 96 px of the center,
  with a floor of one quarter. Discount already covered evidence by
  the best previous visibility. Break ties by spatial spread then grid ID.
- `reserve` is the primary VV candidate. Follow focus for K − ceil(K/4)
  picks. Spend the remainder on spatial exploration with utility equal
  to distance from the nearest selected center times (1+normalized texture).
  This tests the effect of exploration against focus.

Also measure `sparse` with a free budget, keeping every grid window with
positive area overlap at 1/8 scale with any preview box over 0.25, and
`dense` using all windows. Empty masks select no local windows. Both
still return the whole preview. Include the three Pilot 29 controls
Whole 2048, Grid 1024 and VV Priority ¼ with the current merger. The RF
transfers of the external routing ideas differ from their original systems.

## Evaluation and resource criteria

Local diagnostic replay uses a single set of cached RF proposals per grid
window. Measure small-center coverage, proposals with IoU ≥ 0.50 before
and after merging, detection metrics and actual inputs. A proposal may
cover several labels. Caching cannot establish speed. Report the 4K and
8K cohorts separately. Match detections at IoU 0.50, score >0.25 and
separately at ≤0.5 unmatched predictions per frame. Fit the latter threshold
retrospectively within each domain and method. AP and small AP use IoU
0.50…0.95 and small area strictly below 1,024 original pixels².

Measure live requests separately. The CUDA protocol uses a single idle
RTX 3090, two warmups per domain and method, three shuffled repeats,
seed 300042, 12 methods, 2,916 timed requests. Time one decoded RGB to
boxes, including the actual policy's preprocessing, cropping, transfers
and merging. Report decode separately. Retain repeat zero and require equal
predictions and chosen windows across repeats. No fallback or missing
tile is allowed. Report p50, nearest-rank p95 and peak allocated and
reserved CUDA memory. MPS timings, if taken, remain descriptive.

For a **selector win**, reserve must beat all six fixed-budget peers in
small AP, retain at least uniform's overall AP and small TP at the FP
ceiling, and use no more p95 or peak allocated memory than Grid 1024.
For a separate **deployment comparison**, reserve must beat both Grid 1024
and Whole 2048 in small AP and retain at least Grid 1024's AP and small
TP at the ceiling under the same resource limits. Each criterion must
pass in all three domains. Missing CUDA peaks leave resource decisions
open. Do not select a different winner after seeing the results.
The observed operating points and limited sites cannot establish SOTA.
