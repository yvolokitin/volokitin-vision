# Pilot 03 · Adaptive tiling on held-out Songdo frames

[Paper 01](README.md) · [Original report in Russian](../../experiments/songdo-03.md) ·
[Frozen design](../../experiments/pilot03.json) · [M4 results](../../experiments/songdo-03.csv) ·
[Paired controls](../../experiments/songdo-03-controls.csv) · [RTX results](../../experiments/rtx/README.md)

**The adaptive method cut mean latency by just over half on Apple M4 Max.
It missed the precision target on both devices.** On 175 frames with 6,212
car annotations, precision fell by 5.06 percentage points on M4 Max and
5.08 points on NVIDIA RTX 3090. Recall fell by 0.37 points on both. These
are measurements of a frozen RF-DETR Small car detector with a preview map
for tile placement and filtering. The frames come from the training split
of [Songdo Vision v2](https://doi.org/10.5281/zenodo.21728430). Earlier
development had already covered these locations.

## Which speedup does the paper report?

The abstract and Table 1 refer to the **primary** comparison. Its speedups
round to **2.05× on M4 and 1.56× on RTX**. The first paragraph of the
Russian report highlights the **frozen25** control, which gave **2.05× and
1.58×**. Each pair below has its own measured 15-tile grid baseline.
The separate Peaks control happens to round to the same two speedups as
the primary comparison.

| Series | Device | Grid / candidate (ms) | Speedup | ΔP (pp) | ΔR (pp) | Frames ≥2× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Primary | M4 | 321.92 / 156.79 | 2.053× | −5.06 | −0.37 | 112 |
| Primary | RTX | 201.56 / 128.99 | 1.563× | −5.08 | −0.37 | 2 |
| frozen25 | M4 | 314.99 / 153.40 | 2.053× | +0.01 | −0.84 | 112 |
| frozen25 | RTX | 203.04 / 128.86 | 1.576× | −0.01 | −0.97 | 8 |
| validation80 | M4 | 315.60 / 154.32 | 2.045× | +0.47 | −1.01 | 115 |
| validation80 | RTX | 203.34 / 130.57 | 1.557× | +0.40 | −1.00 | 3 |

Speedup is the ratio of mean frame times within a series. ΔP and ΔR are
candidate minus grid in percentage points (pp). The final column counts
individual frames at least twice as fast, out of 175. Calculations use
unrounded measurements. All three series process **one tile per call**.
The [later batched experiments](../../experiments/pilot04/README.md)
have different baselines, policies and repetition counts.

- **Primary.** Choose each method's threshold on validation frames to
  meet 73% precision. Use the resulting thresholds on both devices.
- **frozen25.** Apply the earlier Pilot 02 operating point. Both methods
  use T = 0.25. Only the adaptive method can keep lower-scoring boxes
  with map support.
- **validation80.** Compare the grid and Peaks at thresholds selected
  for 80% validation precision. This was a planned sensitivity target.
  The two additional pairs for live timing were chosen after reviewing
  the primary results. Their thresholds were already fixed.

## Initial comparison

The joint goal was to reach at least 2× speedup, keep precision within
±1 pp of the grid and lose at most 2 pp of recall. The precision band
applies to changes in either direction. The 73% validation target sets
thresholds. It does not guarantee 73% precision on evaluation frames.

| Device | Method | T | TP | FP | FN | P (%) | R (%) | Mean ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 | 15 fixed | 0.225 | 5860 | 3352 | 352 | 63.61 | 94.33 | 321.92 |
| M4 | 8 fixed | 0.190 | 5843 | 3829 | 369 | 60.41 | 94.06 | 175.62 |
| M4 | Adaptive | 0.200 | 5837 | 4132 | 375 | 58.55 | 93.96 | 156.79 |
| RTX | 15 fixed | 0.225 | 5863 | 3343 | 349 | 63.69 | 94.38 | 201.56 |
| RTX | 8 fixed | 0.190 | 5844 | 3834 | 368 | 60.38 | 94.08 | 120.82 |
| RTX | Adaptive | 0.200 | 5840 | 4125 | 372 | 58.61 | 94.01 | 128.99 |

Here M4 means Apple M4 Max using MPS and RTX means one NVIDIA RTX 3090
using CUDA. TP counts matched annotations, FP unmatched detections and FN
unmatched annotations. Labels are incomplete, so an unmatched detection
may represent a real car. Precision and recall pool these counts over all
frames. Repeated views of a car count as separate observations.

The 15-tile grid uses 1024-pixel squares at stride 832. The 8-tile grid
uses 1280-pixel squares at stride 1040. Both use a strict score cutoff.
The adaptive method (`dynamic` in the CSV) used 6.45 tiles on average.
At T = 0.20 it kept scores above 0.20 and used map support for scores in
(0.12, 0.20]. Against the 8-tile grid its speedup was 1.120× on M4 and
0.937× on RTX. The 8-tile grid had higher precision and recall on both.

## Paired controls

| Series | Device | Method | T | TP | FP | FN | P (%) | R (%) | Mean ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen25 | M4 | `grid` | 0.250 | 5815 | 2690 | 397 | 68.37 | 93.61 | 314.99 |
| frozen25 | M4 | `pilot02` | 0.250 | 5763 | 2665 | 449 | 68.38 | 92.77 | 153.40 |
| frozen25 | RTX | `grid` | 0.250 | 5818 | 2685 | 394 | 68.42 | 93.66 | 203.04 |
| frozen25 | RTX | `pilot02` | 0.250 | 5758 | 2658 | 454 | 68.42 | 92.69 | 128.86 |
| validation80 | M4 | `grid` | 0.280 | 5752 | 2138 | 460 | 72.90 | 92.59 | 315.60 |
| validation80 | M4 | `peaks` | 0.365 | 5689 | 2065 | 523 | 73.37 | 91.58 | 154.32 |
| validation80 | RTX | `grid` | 0.280 | 5750 | 2134 | 462 | 72.93 | 92.56 | 203.34 |
| validation80 | RTX | `peaks` | 0.365 | 5688 | 2068 | 524 | 73.34 | 91.56 | 130.57 |

In `frozen25`, the weak-score interval is (0.15, 0.25]. On M4 the adaptive
method found 52 fewer annotations and produced 25 fewer unmatched detections.
Its precision change was +0.01 pp overall, ranging from −1.56 pp in
Park / median to +3.98 pp in Field / crossroads. Recall changes by group
ranged from −1.67 to +0.51 pp and speedups from 2.02× to 2.12×.

In `validation80`, both methods fell below 80% precision on evaluation
frames. Both additional pairs met the relative performance criteria on
M4. None of the three RTX comparisons reached 2×. These controls describe
particular operating points. The primary comparison still failed.

## Data and independence

The [split procedure](../../vv/split03.py) started with the first 1,000
complete JPEGs in training ZIP order. Each had a distinct SHA-256 digest.
The frames were 3840 × 2160 or 2160 × 3840, with 44,853 car annotations in
total. The official test split was unused.

| Subset | Frames | Groups | Car annotations | Use |
|---|---:|---:|---:|---|
| Validation | 126 | 3 | 7,297 | Select thresholds |
| Evaluation | 175 | 4 | 6,212 | Measure quality and latency |
| Excluded | 699 | — | — | Diagnostics only |

The exclusions comprise 154 selector-training frames, 187 previous
evaluation frames, 335 other frames at training locations, 10 with
unconfirmed locations, seven too close to training IDs, four possible
overlaps and two outside the fixed ID ranges. Group assignments were
frozen when extending the index from 619 to 1,000 frames. All methods ran
on excluded frames for diagnostics, with zero weight in threshold selection
and evaluation.

Reliable flight IDs were unavailable. The study compared all 499,500
image pairs with ORB and RootSIFT at one eighth of each image dimension.
RANSAC checked geometric consistency for scales 0.7–1.4. Repeated landmarks
and links with at least 12 inliers formed connected components. Direct
matches with at least eight inliers were also excluded across the selector
training, validation and evaluation boundaries within Pilot 03. The minimum
ID gap between validation and evaluation was 1,629. The minimum gap to
selector training was 120.

Earlier evaluation sets were excluded by ID. The minimum ID gap to prior
evaluation was just one. The table counts how many of the 175 evaluation
frames shared a visual component or a direct link of at least 12 inliers
with each previous set.

| Earlier set | Shared component | Direct link |
|---|---:|---:|
| Pilot 02 development (`pilot26`) | 154 | 120 |
| `replication101` | 175 | 160 |

The Pilot 03 validation and evaluation groups remain separate. This visual
check cannot establish distinct flights. Transfer to new locations remains
untested.

## Methods and threshold selection

The [Pilot 02](../../experiments/songdo-02.md) selector learned its v2
car-center map on 108 images for 20 epochs. Pilot 01 used a separate v1
model trained on 14 images for 40 epochs. Both used seed 42. The split
also accounts for an earlier selector trained on 151 frames. Replaying
the two original methods on 26, 60 and 101 historical frames reproduced all
374 ordered sets of boxes and scores. The earlier 2.06× speedup and
+1.10 pp recall change refer to the 60 + 101 frames at T = 0.25 with
map support only for the adaptive method. With both thresholds strict,
adaptive recall fell by 4.20 pp on those frames.

### Tile placement and filtering

- `grid` and `fixed` are the two fixed grids above. `pilot01` chooses eight
  of the 15 positions with the v1 map. All three use strict thresholds.
- `pilot02` uses the v2 map to place four to eight 1088-pixel tiles on a
  32-pixel lattice with a 64-pixel margin. When map values sum to less
  than 12, it falls back to six 1536-pixel tiles at stride 1152. This
  occurred on 65 evaluation frames. The original T = 0.25 stays fixed.
- `strict` uses those adaptive tiles with a strict cutoff. `dynamic` uses
  the Pilot 02 placement and support rules with a calibrated T. Scores
  above T pass. For 0.6T < score ≤ T the maximum v2 map value in a 3 × 3
  neighborhood of the box center must reach 0.05. `grid_support` applies
  the same rule to the 15-tile grid.
- `uncertain` adds 0.012 × 4p(1 − p) to the weight wherever the map is
  at least 0.003, with p the fourth root of the map value. `overlap` sets
  a 96-pixel margin if fewer than 28% of cells at or above 0.003 reach
  0.05 and 32 pixels otherwise.
- `extra` adds at most one tile if remaining uncertainty near internal
  edges or outside coverage totals at least five and a new tile captures
  at least five. `compact` caps the count at six.
- `peaks` changes the lower score boundary to 0.3T and the map cutoff to
  0.10. `compact_peaks` also limits the plan to six tiles. On the first
  48 validation frames, the lower threshold explained 88 of 130 Adaptive
  misses. Testing four lower-bound factors and five map cutoffs with
  both planners led to Peaks. It matched 2,878 of 2,975 annotations
  versus 2,845 for Adaptive on those frames. These are exploratory results.

The [scorer](../../vv/metrics03.py) applies cross-tile non-maximum
suppression at IoU > 0.5 in descending score order, then the seam filter.
At each threshold, each detection is matched to the remaining ground-truth
box with greatest IoU ≥ 0.5. The [validation sweep](../../vv/study03.py)
tests 401 thresholds from 0 to 1 at intervals of 0.0025. Among thresholds
with at least one match and precision at or above the target, choose the
most TP, breaking ties by fewer FP and then lower T. The M4 thresholds
were locked before final scoring and reused on RTX. Sensitivity targets
were 70%, 75% and 80%. Evaluation curves were for inspection only.

## All 13 methods on M4

The following two tables cover the **main series**. All methods except
`pilot02` use the 73% calibration rule. Its fixed threshold of 0.25 is
compared here with the main grid at 0.225. This explains why its speedup
here differs from the separately timed `frozen25` pair. No row met the
joint target in this series.

| Method | T | Val P (%) | Val R (%) | Eval P (%) | Eval R (%) | ΔP (pp) | ΔR (pp) | Tiles | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grid` | 0.2250 | 73.08 | 91.72 | 63.61 | 94.33 | +0.00 | +0.00 | 15.00 | 1.00× |
| `fixed` | 0.1900 | 73.15 | 91.08 | 60.41 | 94.06 | −3.20 | −0.27 | 8.00 | 1.83× |
| `pilot01` | 0.1925 | 73.28 | 88.31 | 62.78 | 89.49 | −0.83 | −4.85 | 8.00 | 1.71× |
| `pilot02` | 0.2500 | 79.21 | 92.83 | 68.38 | 92.77 | +4.77 | −1.56 | 6.45 | 2.07× |
| `strict` | 0.1700 | 73.31 | 91.82 | 57.93 | 92.88 | −5.69 | −1.45 | 6.45 | 2.07× |
| `grid_support` | 0.2600 | 73.07 | 94.67 | 64.50 | 96.07 | +0.89 | +1.74 | 15.00 | 0.95× |
| `dynamic` | 0.2000 | 73.19 | 94.76 | 58.55 | 93.96 | −5.06 | −0.37 | 6.45 | 2.05× |
| `uncertain` | 0.2075 | 73.22 | 94.55 | 59.53 | 94.40 | −4.09 | +0.06 | 6.83 | 1.95× |
| `overlap` | 0.2000 | 73.12 | 93.61 | 58.43 | 94.11 | −5.18 | −0.23 | 6.41 | 2.07× |
| `extra` | 0.2100 | 73.19 | 94.76 | 59.97 | 94.19 | −3.65 | −0.14 | 7.03 | 1.90× |
| `compact` | 0.1975 | 73.26 | 94.35 | 58.42 | 92.56 | −5.19 | −1.77 | 5.89 | 2.23× |
| `peaks` | 0.2675 | 73.00 | 95.57 | 62.30 | 94.11 | −1.32 | −0.23 | 6.45 | 2.05× |
| `compact_peaks` | 0.2625 | 73.10 | 95.18 | 61.62 | 92.64 | −1.99 | −1.69 | 5.89 | 2.21× |

### Detection counts and timing after warm-up

| Method | TP | FP | FN | Mean ms | Median ms | P95 ms | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grid` | 5860 | 3352 | 352 | 321.92 | 320.49 | 336.74 | 3.11 |
| `fixed` | 5843 | 3829 | 369 | 175.62 | 174.38 | 184.91 | 5.69 |
| `pilot01` | 5559 | 3296 | 653 | 187.86 | 187.02 | 198.10 | 5.32 |
| `pilot02` | 5763 | 2665 | 449 | 155.85 | 148.24 | 192.12 | 6.42 |
| `strict` | 5770 | 4191 | 442 | 155.32 | 148.24 | 190.56 | 6.44 |
| `grid_support` | 5968 | 3284 | 244 | 337.87 | 335.86 | 352.79 | 2.96 |
| `dynamic` | 5837 | 4132 | 375 | 156.79 | 149.69 | 189.85 | 6.38 |
| `uncertain` | 5864 | 3987 | 348 | 165.18 | 163.35 | 194.72 | 6.05 |
| `overlap` | 5846 | 4159 | 366 | 155.45 | 148.76 | 192.29 | 6.43 |
| `extra` | 5851 | 3906 | 361 | 169.08 | 163.31 | 213.54 | 5.91 |
| `compact` | 5750 | 4092 | 462 | 144.31 | 145.71 | 153.95 | 6.93 |
| `peaks` | 5846 | 3538 | 366 | 157.06 | 149.19 | 190.39 | 6.37 |
| `compact_peaks` | 5755 | 3584 | 457 | 145.57 | 146.30 | 154.71 | 6.87 |

With separate calibration, map support added 67 matches and removed 59
unmatched detections relative to `strict`. Adding support to the full grid
gained 108 matches and removed 68 unmatched detections at a cost of
latency. With the same windows as Adaptive, Peaks gained nine matches
and removed 594 unmatched detections. Its precision remained 1.32 pp
below the grid.

### Location dependence

Evaluation averaged 35.5 car annotations per frame against 57.9 during
calibration. Traffic density, visibility and annotation completeness may
all contribute to the precision shift. Park / median accounts for 94 of
175 frames. In that group Adaptive lost seven precision points against
the grid. In Field / crossroads it gained 0.59 points.

| Group | Frames | Cars | Grid P (%) | Adaptive P (%) | Grid R (%) | Adaptive R (%) | ΔR (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| field-crossroads | 30 | 1581 | 69.01 | 69.60 | 95.07 | 95.70 | +0.63 |
| glass-terminal | 21 | 442 | 48.69 | 44.04 | 71.27 | 71.95 | +0.68 |
| park-canopy+tree-median | 94 | 3354 | 63.93 | 56.93 | 97.20 | 96.06 | −1.13 |
| school-field | 30 | 835 | 60.71 | 55.48 | 93.65 | 93.89 | +0.24 |

### Miss attribution

Each missed annotation receives the first applicable cause. `outside`
means that no tile intersects the box. `cut` means some intersection
exists but no tile contains the whole box. For a fully visible annotation,
`detector` means no candidate reached IoU 0.5. `threshold` means all
suitable candidates were at or below the lower cutoff. `filter` covers
remaining cases, including suppression, seams, map checks and one-to-one
matching conflicts. These labels describe the observed pipeline. Moving a
tile may also change detector output.

| Method | Outside | Cut | Detector | Filter | Threshold | All FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `grid` | 0 | 0 | 35 | 21 | 296 | 352 |
| `fixed` | 0 | 0 | 51 | 18 | 300 | 369 |
| `pilot01` | 176 | 119 | 42 | 16 | 300 | 653 |
| `pilot02` | 51 | 18 | 65 | 74 | 241 | 449 |
| `strict` | 51 | 18 | 65 | 18 | 290 | 442 |
| `grid_support` | 0 | 0 | 35 | 50 | 159 | 244 |
| `dynamic` | 51 | 18 | 65 | 68 | 173 | 375 |
| `uncertain` | 34 | 13 | 58 | 59 | 184 | 348 |
| `overlap` | 56 | 16 | 61 | 54 | 179 | 366 |
| `extra` | 41 | 15 | 61 | 69 | 175 | 361 |
| `compact` | 128 | 37 | 65 | 67 | 165 | 462 |
| `peaks` | 51 | 17 | 65 | 165 | 68 | 366 |
| `compact_peaks` | 128 | 37 | 65 | 158 | 69 | 457 |

For Adaptive, the lower cutoff accounted for 173 of 375 misses (46.1%).
Of 68 filter losses, 20 were due to cross-tile suppression, two to seams
and 46 to map support. The uncertainty variant reduced geometric misses
from 69 to 47, with a speedup of 1.95×. The six-tile cap reached 2.23×
but increased geometric misses to 165.

### Upper bound on full-box coverage

The [oracle](../../vv/oracle03.py) uses the annotations to maximize the
number of boxes contained in at least one tile. For fixed budgets it can
choose up to K tiles of side 1088 on a 32-pixel lattice including the
boundary positions. The selector uses K tiles of the same size with its
fallback disabled. The last row uses actual Pilot 02 sizes and budgets
including fallback. This measures geometric coverage. A partially visible
car can still be detected and a fully covered car can still be missed.

| Budget K | Selector | Oracle | Selector (%) | Oracle (%) | Gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 5316 | 5946 | 85.58 | 95.72 | 10.14 |
| 5 | 5701 | 6154 | 91.77 | 99.07 | 7.29 |
| 6 | 5959 | 6207 | 95.93 | 99.92 | 3.99 |
| 7 | 6112 | 6212 | 98.39 | 100.00 | 1.61 |
| 8 | 6178 | 6212 | 99.45 | 100.00 | 0.55 |
| 10 | 6208 | 6212 | 99.94 | 100.00 | 0.06 |
| 12 | 6208 | 6212 | 99.94 | 100.00 | 0.06 |
| Pilot 02 policy | 6129 | 6209 | 98.66 | 99.95 | 1.29 |

Branch and bound with subset removal proved optimality for all 2,408
validation and evaluation problems on that lattice. The largest search
used 1,110 of 20,000 allowed nodes. Continuous placements were outside
the search space. With a fixed budget of six, the oracle fully covered
248 more cars than the forced six-tile selector. The separate `compact`
method in the main series uses a variable count capped at six.

## Timing, verification and source identities

One RF-DETR Small COCO instance processed 512 × 512 inputs. The selector
ran on CPU with four PyTorch threads. MPS allowed CPU fallback. Two
validation frames warmed up each mode. Evaluation frames were shuffled
with seed 42 and method order rotated and reversed by blocks. Each method
ran once from scratch per frame in each series. The main M4 series thus
contains 2,275 timed runs.

The [timer](../../vv/timing03.py) synchronizes the device at both ends.
It includes map computation, tile selection, cropping, preprocessing,
inference, suppression, filtering and final processing. It excludes JPEG
decoding, ground truth, disk output and rendering. FPS equals 1,000 divided
by mean latency in milliseconds. An untimed audit reused shared tiles.
All 2,275 timed outputs agreed with the audit on window counts and
coordinates and on detections within a tolerance of 0.0001.

Use the [Pilot 03 instructions](../../experiments/pilot03/README.md) for
input reconstruction, the [paired control runner](../../vv/controls03.py)
for the two additional comparisons and the [RTX inventory](../../experiments/rtx/provenance.json)
for archived hashes. The measurements and protocol are frozen. The
SHA-256 digests below identify the source files, independent of this
English summary.

| Original file | SHA-256 |
|---|---|
| [Russian report](../../experiments/songdo-03.md) | `24fbaa07021cc1f7df205becc71ce012608edbb3cdd2c63262df12a7bbb08f36` |
| [Pilot 03 configuration](../../experiments/pilot03.json) | `4566815ed96302baaead56c931bf756ca0868485c78595b72f1163ee1cf19f8a` |
| External `VV-RTX03-results.zip` | `d2f536a3af0e8eb4ccacad171a383c9d0af3a161602786c30acbd165fd9dd83a` |

The repository includes aggregate CSV files and code. To examine individual
detections, use the external run's `frames.csv`, `misses.csv`, `reasons.csv`
and `groups.csv`. The two additional pairs have their own `frozen25/` and
`validation80/` subdirectories. See [Paper 01](README.md) for the scope of
the public reproduction materials.
