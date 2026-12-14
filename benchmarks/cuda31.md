# Pilot 31 · Native detail on four RTX 3090s

**14 December 2026 · 21 of 21 jobs verified.** Smaller source windows
helped RF-DETR propose boxes around short people. At the primary operating
point every RF run found zero of the 127 UAVid people under 12 pixels tall.
Each VV Lab run found zero or one. Keep the current inference defaults.

The [protocol](protocol31.md) reuses 32 UAVid frames, 45 SeaDronesSee
frames and four native 8K frames. All 40 small 8K labels come from one
scene. These data support development decisions only. The concurrent
jobs do not establish latency or memory rankings.

## What the numbers mean

- [All 63 results](cuda31.csv) use AP points at IoU 0.50–0.95 and up to
  500 boxes per frame. Small means area below 1,024 square source pixels.
  Tiny means height below 12 pixels. Only UAVid has tiny labels here.
- Support counts labels with at least one box at IoU ≥ 0.50, even if a
  box supports several labels. TP requires one-to-one matching.
  Unprefixed TP, FP, precision and recall use score > 0.25.
- Columns prefixed with `budget_` use a separate retrospective threshold
  for each run and dataset, allowing at most 0.5 unmatched boxes per
  frame on average. This allows 16 FP on UAVid, 22 at sea and 2 on 8K.
  Deployment requires calibration on separate scenes.

## VV Lab · learning from original pixels

Each [Lab model](lab31.md) has 64,837 parameters. We trained from scratch
on 6,471 VisDrone images, merging pedestrian and people into one class.
There was no target-domain fine-tuning. The [earlier VV Spatial results](pilot17.md)
used different training and label maps. Keep these studies separate.

Values are means of seeds 42, 17 and 91. The last three columns count
UAVid people under 12 pixels tall. Support uses the returned boxes before
applying a score threshold. Low inputs undergo 2×2 averaging and upsampling.

| Input | Stride | UAVid AP | Sea AP | 8K AP | Tiny support | Tiny TP at 0.25 | Tiny TP at budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 4 | 2.804 | 0.121 | 6.063 | 37.00 | 25.67 | 0.67 |
| Low | 4 | 3.164 | 0.086 | 5.365 | 35.67 | 24.00 | 0.33 |
| Native | 8 | 3.285 | 0.262 | 6.053 | 30.67 | 23.33 | 0.00 |
| Low | 8 | 3.144 | 0.265 | 4.797 | 31.33 | 24.67 | 0.67 |

Paired differences in AP points, computed before rounding the means.

| First minus second | UAVid | Sea | 8K |
|---|---:|---:|---:|
| Native minus low, stride 4 | −0.360 | +0.035 | +0.698 |
| Native minus low, stride 8 | +0.142 | −0.003 | +1.256 |
| Stride 4 minus 8, native | −0.481 | −0.140 | +0.010 |
| Stride 4 minus 8, low | +0.021 | −0.179 | +0.568 |

At stride 4 the native input gained AP on 8K in all three pairs. On
UAVid it lost to low input in two pairs. For native inputs stride 4
supported more tiny labels than stride 8 in every pair (+6, +4, +9),
but lost overall UAVid AP in every pair. Pooled over the three seeds
once per stride, assignment collisions dropped from 21,887 to 4,256
out of 327,277 tiny training observations. These include repeated crops.

**Error analysis.** Native stride 4 averaged 153.3 TP and 4,049 FP on
UAVid at score > 0.25. In a post hoc check, 96.3% of those unmatched
boxes had IoU below 0.10 with every available label. Missing annotations
can contribute. Suppressing duplicates alone cannot address most errors.
At the FP ceiling this model averaged 13 TP across all sizes and
found 1, 0 and 1 tiny person respectively across the three seeds.

## RF-DETR Small · scale and context

The [RF study](rf31.md) used a constant 1024² network input and varied
the source window. Counts below cover all 32 UAVid frames. Raw and
returned support refer to the tiny subset. TP and FP cover all sizes at
score > 0.25. The final column uses the retrospective FP ceiling.

| Source window | Inputs | Raw | Returned | Tiny TP | TP / FP | AP | TP at budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 480 | 21 | 18 | 5 | 122 / 271 | 4.898 | 9 |
| 512 | 1,440 | 56 | 51 | 19 | 177 / 372 | 7.730 | 10 |
| 512 after 1280-wide resize | 1,440 | 30 | 23 | 2 | 68 / 98 | 3.181 | 9 |
| 384 | 2,912 | 63 | 54 | 19 | 178 / 426 | 7.957 | 6 |

On the same labels, 512 gained 39 and lost 4 raw matches in coverage
relative to 1024. Its first tiny TP required admitting 72 FP with a
single score threshold. Across all nine RF configurations the minimum
was 54 FP. A strictly monotone score transform preserves that order.

At 864 inputs each, two-scale Focus improved AP from 6.708 to 7.339
over Uniform. Both returned 11 TP and zero tiny TP at the FP ceiling.
Changing 1024 to 512 raised native 8K small AP from 29.720 to 34.834
but increased fixed-score FP from 44 to 91. Sea AP fell from 21.488
to 18.695. The results favor testing context and box quality together.

## Verification

The [station receipt](pilot31.md#run-the-cuda-experiment) reports four
GPUs, 15:23:11–15:49:15 UTC, Python 3.12.16, CUDA 12.6, torch 2.14.1+cu126
and RF-DETR 1.13.2. The rebuilt kit matched byte for byte.
[Verification](../tools/verify31.py) covered 12 × 12,942 training updates
via progress records and paired hashes, all 12 portable weight sets,
32,469 RF inputs and 1,701 returned frame records. Pre-merge RF counts
come from masks. Reconstructing the original proposals requires the
station caches.

An independent parser and pycocotools 2.0.11 rescored 840,931 boxes.
Maximum absolute discrepancy over AP, AP50 and both small variants was
2.23 × 10⁻¹⁶ or less in fractional units. Two fresh Mac CPU processes
reloaded all weights and reproduced the same CPU predictions on UAVid
frame 732455. All 6,000 corresponding CPU and CUDA boxes had IoU above
0.9999. Fixed-threshold decisions agreed on this one frame.

| Private artifact | SHA-256 |
|---|---|
| VV-Pilot31.zip | `13e9a73b5faa8cee8d1bf401a35eaa3a5ac9fbb6ea35f0942be2795f92ab23ed` |
| VV-Pilot31-results.zip | `888b2f6fbe7d7aae0dbb8df96279092405c1a847651147697086d6e967fe7494` |
