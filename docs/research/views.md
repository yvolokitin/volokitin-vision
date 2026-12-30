# More pixels or a better view?

[Research](../research.md) · [Register](../hypotheses.md) · [Drone evaluation](protocol.md#drone-detection) · [All questions](index.md#views)

A larger detector input can preserve detail when the original has it.
A second resize of the overview can only change how the detector sees
the same evidence. The distinction matters for a person 24 pixels tall.

| Original image | Height at width 640 | At 1,024 | At 1,536 | At 2,048 |
|---|---:|---:|---:|---:|
| 3,840 × 2,160 | 4 px | 6.4 px | 9.6 px | 12.8 px |
| 7,680 × 4,320 | 2 px | 3.2 px | 4.8 px | 6.4 px |

These are projected heights before rounding, computed as 24 times the
input width divided by the original width for a proportional resize.
The [E60 preview](../backend.md#local-e60-preview) stretches the short
axis, so its vertical projection differs. A crop at native scale keeps
all 24 pixels if the person fits inside it. Deciding where to crop, paying
for the extra passes and removing duplicates are separate problems.

The [v0.4.0 detector](../../README.md#people-in-4k-and-8k-images) uses
a 640 square and offers experimental tiling. The
[v0.5.0 benchmark](../releases/field-0.5.0/README.md) covers a single
whole-image view. Its tiled accuracy remains open. The larger input sizes below
are research comparisons or proposals. Field 573, Transfer21 and K01–K10
use internal reports. Their raw predictions and research weights are
unavailable here.

## What extra pixels buy

<a id="v01"></a>

### V01 A larger raster should recover small targets with frozen E60

**Contradicted.** In Field 573 all sources already fit within the useful
640 raster. E60 saw 11,264 previously studied COCO train2017 images,
including 1,560 boxes with **both sides** between 20 and 30 source pixels.
We counted matches at IoU ≥ 0.75 with one false positive (FP) per image
across classes, then transferred thresholds from 4,096 other images.

| E60 input | Hits at 1 FP/image | Added / lost vs 640 | Hits after transfer | Actual FP/image |
|---|---:|---:|---:|---:|
| 640 | 667 | — | 662 | 0.9821 |
| 960 from the unpadded 640 view | 626 | 97 / 138 | 624 | 0.9901 |
| 960 directly from the source | 627 | 95 / 135 | 627 | 1.0004 |

Transfer21 replayed the stored predictions. Recomputing the operating
point in each of 2,000 paired image resamples gave a 95% interval of
−73 to −11 hits for the enlarged overview versus 640, and −11 to +15
for direct resizing versus the enlarged overview. Both comparisons use
one set of weights. The test addresses sensitivity to scale on familiar
images. A native 4K source can still contain detail that 640 discards.
See the [separate v0.4.0 evaluation](controls.md#a07).

<a id="v02"></a>

### V02 A more accurate 960 prediction should guide box correction better than the label

**Contradicted.** Transfer21 gave the larger view a favorable test.
On 1,775 matched targets the 640 box had IoU ≥ 0.50 but below 0.75 and the
enlarged view reached at least 0.75. Moving the four coordinates a quarter
of the way toward that prediction brought 562 to IoU ≥ 0.75. Moving the
same Euclidean distance toward the annotation took 720. The paired
difference was −158 hits (95% interval −186 to −133). Direct resizing
gave 580 versus 751 on 1,822 pairs.

This diagnostic used labels to choose pairs and held assignments fixed.
It measured neither AP after suppression nor the effect of training.
A future teacher would need to show what it adds over using the labels
on the same mistakes.

<a id="v03"></a>

### V03 Higher crop resolution should buy more hits under a false-positive limit

**Contradicted.** The [Pilot 30 scale replay](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot30.md)
kept the 640 overview and selected windows fixed. It replayed RF-DETR
Small proposals with each selected crop at 640 or 1,024. Small here means
area below 1,024 source pixels². The score cutoff was chosen retrospectively
per method and domain at up to 0.5 FP per image.

| Development sample | Small AP, 640 → 1,024 | Small hits at the limit |
|---|---:|---:|
| UAVid, 32 frames | 3.23 → 4.60 | 8 → 8 |
| SeaDronesSee, 45 frames | 14.01 → 19.77 | 7 → 7 |
| Native 8K, four frames | 33.41 → 39.08 | 2 → 1 |

On UAVid, pre-merge coverage at IoU ≥ 0.50 grew from 123 to 175 of
406 small labels. More proposals survived the first hurdle without
improving the final count at the FP limit. Only one 8K clip had small
targets. This exploratory replay supplied no live timing. A whole-frame
test of Origin at 1,024 remains open.

<a id="v11"></a>

### V11 Is retaining a visible pixel difference enough to create a proposal?

**Contradicted.** Field 513 used thin synthetic rings on 8K backgrounds
with green-channel changes of one or three levels. At 570 of 648
locations, resizing to E60's 8-bit input erased the difference entirely.
Resizing in FP32 kept a difference at all 648. Field 514 selected 72
locations for a frozen-network check. Of the 63 erased cases, the
FP32 path localized the largest change on the fine map in 55, yet
**zero** entered the top 800 as new proposals. Keep the two measurements
separate when testing other input sizes.

## Choosing a view on drone images

<a id="v04"></a>

### V04 Requiring both sides in the size range should capture most short people

**Contradicted.** K01 verified the M68 inference pipeline. K02 screened
three input corrections under blur, JPEG compression and noise. None
advanced from the first split. An annotation audit revealed a separate
problem with the definition of a small person.

Of 23,121 person annotations in 1,536 VisDrone DET training images,
6,604 were 20–30 pixels tall. Only 870 of those also had a width in that
range. Another definition, area between 400 and 900 pixels², selected
4,963 annotations. The groups overlap. The following studies report
**H**, hits on people 20–30 pixels tall in the original frame, alongside
all true positives (TP), which include H. A person seen in several frames
can contribute several annotations.

<a id="v05"></a>

### V05 Smaller source windows should improve recall within the same time budget

**Contradicted.** K03–K08 ran frozen M68 on grids of overlapping crops,
assigning each box to a window by its center. Both 640-pixel crops with
128 pixels of overlap and 448-pixel crops with 96 pixels of overlap
went through a 640 input. A smaller source crop enlarges the person but
requires more windows. The following comparison uses the same 4,116
VisDrone training images in split B and exactly 2,058 FP per row per
method, set retrospectively on B. Matches require IoU ≥ 0.50.

| Condition | H, 640 → 448 | Change in all TP | T4 p95 per frame, ms |
|---|---:|---:|---:|
| Clean | 3,283 → 3,821 | +920 | 386 → 853 |
| Darkened | 3,159 → 3,767 | +1,081 | 458 → 923 |
| Blurred | 2,045 → 2,105 | −243 | 460 → 926 |

Timing included generating each distortion. With thresholds transferred
from the clean calibration split, no alternative improved H while
preserving total TP, FP and p95 on both clean and distorted inputs.
The time limit left some combinations unmeasured. This motivated testing
a small number of windows chosen after an overview.

<a id="v06"></a>

### V06 Reading the source should beat enlarging the same overview region

**Supported.** K09 held the overview and crop coordinates fixed. It chose
one 640-pixel region by brightness variation, then read it either from
a bilinearly enlarged overview or from the original. Each pipeline set
its own threshold on 384 clean VisDrone training frames in A with at most
192 FP. Thresholds stayed fixed on B. The actual FP counts on B differed.

B contains 66,677 person annotations, including 18,014 in the height
range. K09 combined the overview and window outputs, suppressed overlaps
above 0.55 IoU and kept up to 500 people. Matching used IoU ≥ 0.50 and
excluded ignored events from FP. These are person diagnostics outside
the official VisDrone benchmark.

| Clean B, M68 | H | All TP | FP/image | T4 p95, ms |
|---|---:|---:|---:|---:|
| Overview only | 658 | 7,112 | 0.277 | 72.5 |
| One crop from enlarged overview | 840 | 7,656 | 0.245 | 158.5 |
| Same crop from original | 1,301 | 9,014 | 0.278 | 133.1 |
| One central crop from original | 1,767 | 10,022 | 0.307 | 107.4 |
| One crop by overview detection density | 1,729 | 11,255 | 0.312 | 108.1 |
| Up to four by density | 1,940 | 12,816 | 0.337 | 219.3 |
| Up to eight by density | 1,958 | 13,298 | 0.353 | 362.6 |
| Full grid | 1,978 | 13,425 | 0.362 | 505.9 |

The source added 527 H and lost 66 against the enlarged overview,
a recall gain of 2.56 percentage points (95% interval +1.92 to +3.25).
FP rose by 0.033 per frame (+0.014 to +0.054). The central crop outscored
the brightness-based selector. The source advantage and the choice of
region need separate tests.

K09 recall and FP intervals use 10,000 paired resamples of 124 filename prefixes
with fixed calibration thresholds. These groups only approximate scenes.
They do not establish independence across flights. Direct timings include
JPEG reading, window selection, inference and merging. An independent
recount checked clean results from saved events.

<a id="v07"></a>

### V07 Detection density should pick better windows than a regular grid

**Inconclusive.** With up to four windows and the original K09 merger,
density found 1,940 H against 1,936 for regular spacing, a difference of
+0.02 percentage points (95% interval −0.89 to +0.92). Increasing the
density budget from four to eight added 181 H and lost 163, a net gain
of 18 for 143 ms more at p95. Keep the central crop and regular grid as
controls. Compare selectors again after fixing the merger and measuring
their cost on new flights.

<a id="v08"></a>

### V08 Assigning each location to one view and recalibrating should improve recall

**Supported.** A secondary K09 replay kept up to four density-selected
windows. It discarded overview boxes centered inside a crop. Where crops
overlapped, the nearest crop center determined which view supplied the
box. The same suppression followed. The score threshold mattered.

| Clean B | Threshold from A | H | All TP | FP |
|---|---:|---:|---:|---:|
| Original merger | 0.691285 | 1,940 | 12,816 | 1,386 |
| New merger, old threshold | 0.691285 | 1,721 | 11,976 | 789 |
| New merger, recalibrated | 0.631716 | 2,492 | 14,492 | 1,354 |

The combined change gained 635 H and lost 83, raising recall from 10.77%
to 13.83% (+3.06 percentage points, 95% interval +2.62 to +3.57).
On the narrower group with both sides 20–30 pixels, hits rose from 88
to 125 of 1,983. The FP difference per image had an interval of −0.040
to +0.024. Duplicates fell from 77 to 16 while background errors rose
from 446 to 547.

On 297 separate SeaDronesSee 4K frames the same change improved swimmer
hits from 23 to 32 out of 385 in the height range. FP rose from 117 to
125. K09 used 64 synthetic 8K mosaics for timing only. Quality on native
8K flights remains an open question.

<a id="v09"></a>

### V09 Can batching retain the merger gain within 400 ms at p95?

**Supported.** On 4,116 clean VisDrone B images, K10 reproduced the
[K09 replay](#v08) with the original and recalibrated mergers. The
first test changed only the merger and its threshold, sharing detections
across the two branches. The second test changed the number of windows
per batch. The window IDs and matched target IDs stayed the same across
batches of one, two and four on both clean panels.

| Density selection, up to four 640 windows | H | All TP | FP | p95 on T4 |
|---|---:|---:|---:|---:|
| Original merger, batch 4 | 1,940 | 12,816 | 1,386 | 199.82 ms |
| Recalibrated merger, batch 1 | 2,492 | 14,492 | 1,354 | 219.11 ms |
| Recalibrated merger, batch 2 | 2,492 | 14,492 | 1,354 | 203.3 ms |
| Recalibrated merger, batch 4 | 2,492 | 14,492 | 1,354 | 199.33 ms |

The main comparison passed all five screening criteria. H recall gained
3.06 percentage points against a minimum of 2. The paired 95% interval
was +2.62 to +3.57 points. Total TP increased by 1,676, FP per image
was 0.329 against a cap of 0.50, and p95 was below 400 ms. Moving from
batch 1 to 4 saved 19.78 ms at p95 (95% interval 19.45 to 21.21 ms).
Intervals use 10,000 paired resamples of 124 filename groups, with the
thresholds fixed on 384 clean A images. The groups approximate scenes.
They do not identify independent flights.

**Watch the background.** The original merger had 446 background errors
and the recalibrated merger had 547. The paired increase was 0.025 per
image (95% interval +0.011 to +0.037). Fewer duplicates and localization
errors offset that rise. On 297 SeaDronesSee 4K images, swimmer H rose
from 23 to 32, FP rose from 117 to 125 and batch 4 p95 was 280.82 ms.
A separate comparison against four evenly placed windows on B gained
264 H, or 1.47 points. Only the merger comparison cleared the two-point
target in this pair of tests.

[Aggregate results for all 334 completed reports](k10-results.csv)
include 164 settings per full panel plus six overlapping pilots. The
48-hour limit interrupted a further 607-image prefix, excluded here.
The two panels share settings but measure different targets. The
strongest clean B count observed during exploration was 3,259 H with
up to eight 384-pixel crops. This configuration still feeds 640 inputs
to the network. Its ranking needs a new sample.

In the table file, `side` and `overlap` refer to source pixels, `k` is
the maximum number of windows (0 for a full grid), and `batch` is
the maximum processed together. The `base` and `both` columns use the
original and recalibrated rules from V08. `new` and `lost` count matches
by image and target, with `h20` restricting height to 20–30 pixels.
H is part of total TP. Times include loading, any artificial corruption,
detection and the selected postprocessor. They exclude annotation matching.

<a id="v10"></a>

### V10 Will a wider whole-frame input beat selective crops at the same cost?

**Pending.** The K11 pilot started on 28 December 2026 with a 48-hour
limit. A diagnostic pass was still in progress at the 30 December
status check. No verified whole-frame versus crop result was available.

K11 compares a 1,440 square with a 640 overview plus
up to four 640 windows selected by density. The model weights stay
fixed. Enlarging the 640 overview to the same 1,440 input controls for
apparent object size. A regular grid controls for selection. The first
engineering check reuses the K10 panels and reports each separately.
Native 8K footage and unseen flights remain outside this check.

A 1,024 square has 2.56 times as many pixels as a 640 square. A
1,024 × 576 rectangle has 1.44 times as many and the same useful scale
for a 16:9 landscape image as the 1,024 square. These ratios describe
input area. Actual throughput and peak memory require measurement.
Rectangular inference also needs tests for padding, feature grids, box
coordinates and output limits before use.

The two main paths process 2,073,600 and at most 2,048,000 input
pixels, a 1.25% difference when all four windows are used. Report the
actual window counts, output caps and p95. For a replacement, require
at least +2 points of H recall with a positive lower 95% bound, no
decrease in total TP, no increase in background errors, at most
0.50 FP per frame and p95 at most 400 ms. A claim of equal or lower
cost also requires p95 no higher than the window control. Additional
sizes and stress conditions are exploratory.

Compare the best fixed whole-frame setting with regular tiling and
adaptive windows at matched measured latency. Freeze settings on separate
calibration flights. On unseen flights, report coverage before merging,
AP, recall by target ID at fixed FP budgets, actual FP after threshold
transfer, p50 and p95 latency per original frame, throughput and peak
memory. Keep this scorecard separate from single-pass 640 COCO AP.
