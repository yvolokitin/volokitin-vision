# How VV Field reached the public detector

[Research](../research.md) · [Register](../hypotheses.md) · [Early pilots](pilots.md) · [Beyond v0.4.0](foundations.md) · [All questions](index.md#releases)

COCO made it possible to test what carried over from aerial scenes.
A larger object could extend beyond the field of a head that worked
well for people seen from above. Improving its box might lift the
average even if the detector lost small people.

Unless marked otherwise, results here use all 5,000 COCO val2017
images, 80 classes, bbox AP on the 0–100 scale and 100 outputs.
Intervals are paired 95% resamples of images conditional on the fitted
models. Read the [release history](../../CHANGELOG.md#model-releases)
alongside [model provenance](../../DATASETS.md#vv-field-coco-80-model-provenance).
Earlier research links use the archived code revision. [Field 1 and Field 2](pilots.md#p15)
were early VisDrone fits. The record does not establish a correspondence
with the first two public COCO versions. Study numbers and release
versions are separate throughout.

The [v0.5.0 research preview](../releases/field-0.5.0/README.md)
continues the v0.4.0 architecture in [C14](#c14). See
[E14](preview.md#e14) for the head training and [E02](preview.md#e02)
for the effect on detections at a fixed score. The tiled results
in [C15](#c15) end at v0.4.0.

## Which scale was missing?

<a id="c01"></a>

### C01 A coarser fourth level should help large objects

**Supported.** At [12,000 updates](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field32.md), original-scale
COCO AP was 13.089. Large objects scored 12.59 against 16.37 for medium
ones. A wider range of representable boxes was a plausible remedy.
The [first six continuations](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field32-coco.md)
each added 800 steps to the same 34,000-update COCO checkpoint.
With the original targets and 640 training, Wide added stride 32 to
4, 8 and 16. AP gained 0.872 [0.764, 1.004]. Matches at IoU 0.75 for objects
with a side over 576 px doubled from 96 to 192 of 607. Small AP changed by −0.057
[−0.131, 0.035]. Changing crop visibility alone gave 20.115 versus
20.145 for the original rule. Validation had already informed the design.

In the [longer local comparisons](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field32.md), Rank50 gained
1.26 AP over the 44,000-step parent at original scale but matched only
eight of the long objects versus 20. Wide50 gained 3.07 and matched 278.
Shrinking Wide50 to 0.75× changed AP from 24.05 to 24.04 while small AP
fell from 13.74 to 10.81. Its 27.76 across six views used a separate budget.

The [v0.1.0 factorial](../../benchmarks/cocolab.md#what-the-experiment-can-establish)
started from the 44,000-update parent. Each of four variants took
150,000 updates with 640 crops, 118,253 training images, seed 91 and
final moving-average weights. Wide pooled stride-16 features and added
a residual filter and a new head. The [four rows](../../benchmarks/cocolab.csv)
give +2.61 AP without Rank and +2.50 with it. Adopt four levels. Repeat
with matched seeds and a capacity control to isolate spatial scale.

<a id="c02"></a>

### C02 Giving good cells more weight should also help small objects

**Contradicted.** In that same factorial, Rank redistributed 65% of
each object's positive weight using detached overlap and class probability.
It kept the set of positive locations. [Rank minus Base and Wide-Rank minus Wide](../../benchmarks/cocolab.csv)
gave +0.42 and +0.31 overall but **−0.36 and −0.38 small AP**. The combined
model improved [73 of 80 classes](../../benchmarks/cocolab-classes.csv)
over Base. All four prediction streams were rescored. One fit per arm
leaves seed variance unknown. Keep Wide-Rank for overall AP and Wide as
a small-object control. Test whether some small instances need more
eligible cells before redistributing their weights.

## Can we improve boxes we already have?

<a id="c03"></a>

### C03 Reordering can buy AP even at fixed recall

**Supported.** The [Wide50 quality experiment](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field51.md)
trained a 5,633-parameter head on 8,192 train2017 images using a 640
core with 64 pixels of context per side. Scoring the same 100 boxes moved
AP from 24.05 to 25.01 with AR100 unchanged at 44.24. Choosing 100 from
150 reached 25.02 with AR100 of 44.18. The name “51” referred to the
target. A separate [Wide-Rank test](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field-next-local.md) reached
34.26 versus 33.80 at the original scale. Keep a fixed-box control.
Compare corrections before suppression against those after it on new images.

<a id="c04"></a>

### C04 Removing empty borders should preserve quality

**Supported.** In the [same Wide-Rank study](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field-next-local.md),
stretching to a square scored 30.91 versus 33.80. Preserving aspect ratio
and scoring with the quality head gave 34.34 with a 768 input and 34.33
with a compact 640 input. A hook counted 5,000 calls per export.
On 128 images in two interleaved passes on M4 Max MPS, Compact100
processed 36.42 images/s, 8.4% above Wide-Rank at 33.58. Letterbox100
reached 31.92. Treat this as a practical choice for that
backend. A formal equivalence claim needs a margin and repeated devices.

<a id="c05"></a>

### C05 Moving selected edges should improve localization at fixed scores

**Supported.** On frozen Wide-Rank, [early proposal corrections](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field-next-local.md)
trained on 8,192 images for eight epochs. Joint Vote v2 reached 34.07
while both contour fits gave 33.70. An earlier run left the tail on a
different score scale and was excluded. On 512 development images, dense
scalar and distribution heads also missed the +0.20 AP requirement.

The [Context and Edge comparison](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field-decoder.md) used 16,384
training images, 512 for development and 1,654 in reserve. The parent
had seen train2017. At 640, Context retained the score correction and
Edge moved the four sides of selected boxes. All 500,000 classes, scores
and ranks matched. This isolated **+0.332 AP [0.264, 0.411]** for the
coordinate change, only +0.004 at IoU 0.50 but +1.088 at 0.90.
Independent scoring reproduced both outputs. The earlier attempts used
different budgets. Keep the correction and compare dense versus sparse
training at equal compute before claiming placement explains the gain.

<a id="c16"></a>

### C16 Recovering proposals before suppression should improve small AP

**Contradicted.** On the same 512 dev images, a repeated
[Edge trace](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field-decoder.md) found 341 of 1,602 small objects
without a correct-class box at IoU 0.50 in the first 800. Of these, 131
lacked geometry, 181 lost to ranking and 29 survived only under another
class. Raising the cut to 2,400 with a 1,600 per-level cap recovered 104
before suppression. Final small AP fell from 28.66 to 28.35.

A stride-four confidence correction fit on 8,192 images at blend 0.35
raised small AP from 28.662 to 28.959 while overall AP fell from 42.378
to 42.261. None of three blends improved overall AP and gained at least
0.20 small AP together. Stop before validation. Follow each recovered box
through suppression, scoring and the final cap in the next detector.

<a id="c06"></a>

### C06 Teacher features should help a short continuation

**Contradicted.** [Wide-Rank distillation](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field-next-local.md)
matched stride-16 features to DINOv2-S/14 on aligned 336 views. Both arms
saw the same 8,000 augmented 384 inputs over 2,000 steps, one seed.
AP fell from 33.80 to 32.26 even without the teacher. The extra loss
cost 0.15 AP [−0.20, −0.10] versus matched continuation. Stop this
schedule. Test selected object regions and a control that preserves
the parent's training scale.

<a id="c17"></a>

### C17 Fresh normalization statistics should repair the short fits

**Contradicted.** On [512 train-derived dev images](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field-next-local.md),
refreshing BatchNorm on 256 other images with fixed learned weights
dropped Wide-Rank from 41.04 to 28.62 AP. The two short fits in C06
fell from 39.02 to 27.38 and 38.80 to 27.33. Keep the stored buffers.
These were familiar data and one calibration procedure. Retest the
estimator and calibration distribution separately when changing input
geometry. [The later detector](foundations.md#f11) used a different recipe.

<a id="c07"></a>

### C07 An extra decoder head earns its cost at equal depth

**Contradicted.** [Relay](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/relay.md) was a separate study on a
frozen external detector, with 12,288 train images, 512 development and
1,654 confirmation images. Equal-depth controls were added after seeing
validation. At 640 the three-block variant lost 0.374 AP. The four-block
one gained only 0.018 [−0.002, 0.088]. Both added parameters and latency.
The underlying detector could already cross the target. Stop this branch.
A new test would have to beat a native head at fixed depth and latency.
Neither score counts toward VV Field.

## What did another round of training buy?

[Field Next](../../benchmarks/fieldnext.md#experimental-design) ran eight
18,000-step screens on 115,753 images with 2,500 train2017 images set
aside. The parent had seen that pool. Base and the three best alternatives
restarted from Wide-Rank for 120,000 updates on 118,253 images including
the screen set. One seed, batch ten, 640 training, 640 core plus a 64-pixel
border on each side at inference. The [job table](../../benchmarks/fieldnext-results.csv)
and [class table](../../benchmarks/fieldnext-classes.csv) include screens.
Only finalists have [replayed predictions](../../benchmarks/fieldnext.md#verification).

<a id="c08"></a>

### C08 More positive support should help the screen

**Contradicted.** On those 2,500 images, expanding support, equalizing
per-object mass and upweighting small objects scored 38.85, 39.09 and
39.02 AP against 39.19 for Base. Combining multiple changes in Fusion
gave 38.77. All four lost small AP too. Drop these settings. Recheck
individual interventions with more seeds before rejecting assignment
as a direction.

<a id="c09"></a>

### C09 Continuing the parent should be a strong control

**Supported.** [Final-base versus v0.1.0](../../benchmarks/fieldnext-intervals.csv)
gained 1.23 AP [0.97, 1.45] from the original recipe alone.
Dynamic assignment reached 35.17 and overlap-weighted classification
with dynamic assignment (VFL) 35.28 versus 35.03 for Base. Both reduced
small AP relative to Base. Keep continuation in every comparison. Repeat
with independent seeds to estimate variation in the gain.

<a id="c10"></a>

### C10 Mosaics should improve on continuation alone

**Supported.** Four-image mosaics occupied four of ten slots in the
first 75% of updates. [Scale minus Base](../../benchmarks/fieldnext-intervals.csv)
gave +0.385 AP [0.188, 0.553] with the same deployed architecture.
Small AP went from 19.43 to 19.31. Each mosaic consumed three additional
source images. Compare equal source counts as well as equal updates,
then isolate [clipping and assignment](targets.md).

<a id="c11"></a>

### C11 The released recipe should beat the prespecified winner

**Inconclusive.** Development chose VFL at 39.33 AP. **We selected
Scale for v0.2.0 after viewing all four validation scores.** Its
[35.42 versus 35.28](../../benchmarks/fieldnext.md#results) was a
+0.14 difference [−0.11, +0.34]. A fresh weight load reproduced the
level of performance. The bootstrap omits model selection and training
variation. Keep both recipes for a locked comparison on new data.

## Why change the architecture?

C12 and C13 summarize **unreleased studies**. In C14 the short pilot
and the comparison against the local v0.3.0 candidate are also internal. These are
transcribed measurements with the controls used at the time.
Their raw predictions and checkpoints are unavailable here.

<a id="c12"></a>

### C12 Further ranking and side losses should beat a longer baseline

**Inconclusive.** Field 03 continued v0.2.0 in a two-by-two comparison.
A 64-update check on just 256 source images hurt every arm. In the full
test each of two seeds received 120,000 updates per arm. Mean AP was
36.282 for continuation, 36.239 for side refinement, 36.294 for ranking
and 36.306 for both. The continuation itself gained 0.864 [0.684, 1.036]
versus the original on the same backend. Both additions together gave
+0.061 and −0.013 against continuation, well short of the required +0.50,
with −0.098 small AP and 8.1% higher mean latency. Four million outputs
were rescored. Stop the combined change. Test the choice of representative
among overlapping boxes with the same initial proposals.

<a id="c13"></a>

### C13 Add refinement without running four networks per image

**Supported.** Field 04 combined a compact input, feature exchange,
context, boundaries and voting, training new heads on 16,384 images.
It reached 36.590 AP versus 35.422 for the local v0.2.0 baseline.
A second load matched 500,000 detections. See the [later gradient
audit](foundations.md#f13) for a limitation on the training path.
Field 06 averaged the compatible continuation and ranking weights
from both Field 03 seeds **before** inference and added learned refinement.
The local v0.3.0 candidate scored 37.823 AP with 9,999,684 parameters
and a single 640 view. Two full replays agreed. Validation informed
selection. Averaging alone has no isolated gain here. Compare individual
parents and their average under identical heads on an untouched split.

<a id="c14"></a>

### C14 A smaller, jointly trained detector can beat that stack

**Supported.** Field 05 started from ImageNet classification features.
Its short, multi-resolution 65,536-step pilot reached only 30.179 AP.
The [full training run](../../README.md#how-the-detector-works) used
100 epochs, 361,800 updates and 115,753 images. Four dense levels,
a contrast path, scene context, bidirectional fusion and edge distributions
fit in 5,903,772 parameters. This became **v0.4.0**. Relative to the
internal v0.3.0 candidate, the receipt recorded +2.951 AP but −0.558
small AP [−1.926, +0.956], across different backends. Versus the
[previous public release](../../README.md#coco-results) the gain was
**+5.36 [4.87, 6.01]**. Input geometry, initialization, architecture
and training changed together. The original prediction stream was
rescored and the packaged weights evaluated again. Keep the new base,
then ablate each path against equal continuation.

<a id="c15"></a>

### C15 Overall COCO gains should transfer to tiled people

**Contradicted.** On the same [81 development frames](../../DATASETS.md#additional-evaluation-data)
the [early native tables](../../benchmarks/cocolab-native.csv) and
[paired follow-up](../../benchmarks/fieldnext-native.csv) show pooled
person AP of 19.64 for Wide-Rank and 19.84 for v0.2.0. The latter gained
11 hits and 15 unmatched predictions at score > 0.25, yet lost 1.13
AP on the four 8K frames. [Tiled v0.4.0](../../README.md#people-in-4k-and-8k-images)
fell to **16.88** pooled. At that threshold it matched 434 of 771 versus
312 but produced 2,162 unmatched detections versus 243. Raising the
threshold to 0.65 left 275 and 214. Threshold tuning changes the operating
point. This comparison varies the version under tiling. To measure
tiling itself, hold weights fixed and add a whole-frame arm on independent
flights under the [source-frame protocol](protocol.md#drone-detection).
