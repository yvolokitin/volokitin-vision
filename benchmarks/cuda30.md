# Pilot 30 · RTX 3090 results

**14 December 2026 · 2,916 of 2,916 requests verified.** VV Reserve
satisfied both resource limits on all three development sets. It failed
both quality comparisons on every set. Keep the existing defaults.

The [frozen protocol](protocol30.md) tests the RF-DETR Small routes in
part B. The [external systems in part A](pilot30.md) ran separately on
CPU. The same 81 images and 771 person labels were used on both machines.
The three repeats measure stability and latency. Each image contributes
once to quality. There is no independent test set here.

## Quality and resources

The [complete table](cuda30.csv) covers all 12 methods. AP and small AP
are in points. Small means area <1,024 original pixels². Small TP uses
a separate retrospective score threshold per method and domain, allowing
at most 0.5 unmatched detections per frame on average. The final column
uses a fixed score >0.25 for people of all sizes. Matching uses IoU ≥0.50.
The peak is allocated tensor memory in MiB. Both times are in milliseconds
from decoded RGB to boxes, including planning, inference and merging.

| Set | Method | p50 | p95 | Peak | AP | Small AP | Small TP | Fixed TP / FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | Whole 2048 | 427.7 | 446.5 | 806.2 | 26.947 | 9.362 | 0 | 37 / 5 |
| 8K | Grid 1024 | 1454.3 | 1622.5 | 806.6 | 54.702 | 29.720 | 1 | 175 / 44 |
| 8K | Priority ¼ | 1258.3 | 1307.1 | 424.6 | 58.518 | 33.119 | 3 | 163 / 41 |
| 8K | Uniform | 297.7 | 317.7 | 653.0 | 14.569 | 8.592 | 4 | 51 / 25 |
| 8K | Focus | 305.9 | 325.0 | 653.0 | 55.229 | 29.634 | 1 | 159 / 48 |
| 8K | Reserve | 413.2 | 562.2 | 653.0 | 52.602 | 33.449 | 2 | 149 / 40 |
| UAVid | Whole 2048 | 322.9 | 324.2 | 824.0 | 1.755 | 1.860 | 5 | 27 / 53 |
| UAVid | Grid 1024 | 475.5 | 478.4 | 824.4 | 4.898 | 5.102 | 9 | 122 / 271 |
| UAVid | Priority ¼ | 386.7 | 401.1 | 442.1 | 6.049 | 6.195 | 8 | 117 / 149 |
| UAVid | Uniform | 89.4 | 92.6 | 441.8 | 2.999 | 3.187 | 14 | 75 / 169 |
| UAVid | Focus | 90.3 | 92.9 | 441.8 | 3.178 | 3.364 | 8 | 89 / 187 |
| UAVid | Reserve | 122.4 | 125.2 | 441.8 | 3.226 | 3.383 | 8 | 87 / 183 |
| Sea | Whole 2048 | 321.9 | 323.3 | 824.0 | 19.688 | 17.105 | 11 | 129 / 159 |
| Sea | Grid 1024 | 477.2 | 489.4 | 824.4 | 21.488 | 19.294 | 7 | 127 / 213 |
| Sea | Priority ¼ | 409.3 | 453.0 | 442.1 | 21.947 | 17.938 | 8 | 122 / 170 |
| Sea | Uniform | 91.3 | 96.5 | 441.8 | 14.487 | 9.405 | 2 | 115 / 211 |
| Sea | Focus | 91.2 | 97.9 | 441.8 | 20.024 | 13.810 | 6 | 135 / 318 |
| Sea | Reserve | 124.3 | 130.0 | 441.8 | 19.145 | 14.163 | 6 | 133 / 309 |

**Fixed budget.** Reserve led in small AP on 8K and UAVid among the
seven equal-budget methods. It lost 2 and 6 small matches respectively
to Uniform under the FP ceiling. At sea it trailed the person-only policy
by 0.318 small AP points. A different winner was not chosen after the run.

**Deployment.** On 8K Reserve exceeded both control small AP values but
lost 2.101 overall AP points to Grid 1024. It missed all three quality
conditions on each 4K set. At the fixed threshold, its 369 TP and 532 FP
across the 81 images compare with 424 TP and 528 FP for Grid 1024.

**Latency.** The Grid / Reserve p95 ratios were 2.89×, 3.82× and 3.76×
in table order, with peak allocated reductions of 19.0%, 46.4% and 46.4%.
These comparisons allow different quality. The 8K p95 is the maximum of
12 observations on four images. The slowest Reserve request took 562 ms
on frame 87001 versus 396 and 395 ms for the other repeats of that frame.
All measurements were kept. The shared allocator reserved the same peaks
for each method, 1,012 MiB on 8K and 1,014 MiB on both 4K sets.
Median separate file decode times were 498.3, 122.2 and 28.2 ms.
The CSV reports input counts and resized input pixels for one pass,
and timing statistics over all three repeats.

## Why the 8K deployment result differed from MPS

Reserve chose different tiles on 8 of 81 images. On native 8K only
Griffith Observatory frame 87020 changed. The same eight windows had
been picked before the ninth choice. The CUDA preview assigned more
remaining evidence to grid index 44 than to 34. The last three
exploration picks were identical. Removing one person hint scoring
0.0598 from the CUDA selector input restored the MPS choice in a
post hoc check. The underlying device and library effects cannot be
separated by this run.

To isolate the crop choice, we replayed the stored MPS preview and
pre-merge MPS proposals using the recorded CUDA window indices. The
only substitution on 8K was 34 → 44. Seven matched people of area
≥1,024 pixels² lost coverage. This is a one-way diagnostic on the
existing data. No new threshold was selected.

| Native 8K | AP | Small AP | TP >0.25 |
|---|---:|---:|---:|
| MPS proposals, MPS windows | 55.174 | 33.410 | 156 |
| MPS proposals, CUDA windows | 52.490 | 33.093 | 149 |
| Live CUDA | 52.602 | 33.449 | 149 |

On UAVid all twelve methods on both systems found zero of the 127
people shorter than 12 pixels at the FP ceiling. At score >0.25 the
CUDA counts were 1 for Reserve and 5 for Grid 1024. The next comparison
should report proposal support for these targets and sensitivity to
changes in the last selected window, alongside final precision and recall.

## Verification

The receipt spans 11:11:24–11:23:07 UTC, 703 seconds. It reports one
RTX 3090, driver 580.126.09, CUDA 12.6, Python 3.12.16, torch 2.14.1+cu126,
torchvision 0.29.1+cu126 and RF-DETR 1.13.2. The receipt cannot establish
the absence of other GPU activity.

The [verifier](../tools/verify30.py) checked the original kit, schedule,
input identities, routes, output geometry, summaries and decisions.
Repeat zero retained 269,925 boxes across 972 requests. The 1,944 later
prediction digests and their routes matched the corresponding first
observations. Independent calculations using pycocotools 2.0.11 and
a separate NumPy implementation matched all 144 AP values to within
1.2 × 10⁻¹⁶ in fractional units and all counts at both operating points.
Use the [station instructions](station30.md) with the archived inputs.

| Private file | SHA-256 |
|---|---|
| VV-Pilot30.zip | `c631fd6d384b1382d7eeb9f00898d06e3d51c37f5d0b47f65396967c2effd8f4` |
| VV-Pilot30-results.zip | `7e847a0c2e41bf698f648a86aadc1d9cb4e9eb9fe97452fdc21e2b0d580a61b2` |
