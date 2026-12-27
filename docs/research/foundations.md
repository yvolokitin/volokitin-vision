# How VV Field reached M68

[Hypothesis register](../hypotheses.md) · [Research overview](../research.md) · [All questions](index.md#foundations)

The turning point was a failed attempt to train longer. A checkpoint saved 40 epochs
before the end of training beat the final weights. That made it worth asking whether the
two points on the same trajectory could complement each other. In parallel, a control
with **no additional gradient updates** beat several attempts to adapt the model to a
different input shape. Both observations shaped M68.

## Reading the evidence

These are **unpublished research summaries**. Field numbers identify source studies,
including controls and failed attempts. The original prediction files, experimental
weights and checks are unavailable in this repository. Independent checks below refer to
work inside the project. Except where specified, the evidence is one reported
experiment. A second calculation of AP checks the measurements for those weights. A
separate training run is needed to test another initialization or data order.

Unless stated otherwise, detection comparisons use one 640 × 640 input, one detector
pass, 80 COCO classes and up to 100 detections per image across classes. AP is bbox AP
in points. Small AP uses COCO area. **Dev** and **confirm** contain 768 and 1,732 images
from train2017. **Val** means all 5,000 val2017 images. The v0.4.0 line reserved both
development sets, with 115,753 training images after excluding 34 demo images too. Field
85 compared IDs and existing file and decoded-pixel hashes across splits. This cannot
exclude similar scenes. The earlier Field 03 backbone had already seen dev and confirm.
The [gradient issue](#f13) also limits interpretation of early whole-network pilots.

Brackets give paired 95% image intervals for fixed models. Repeated use of the same
images and training variability are outside those intervals. A typical later decision
required at least +0.15 AP and losses no worse than 0.15 points on AP75 and small AP.
Earlier tests had their own rules. A failed requirement stopped promotion even when a
point estimate was positive.

## From frozen proposals to a different base model

<a id="f01"></a>

### F01 Can local refinement still help a nearly full model?

**Supported.** In Field 06, four compatible Field 03 checkpoints contributed equally to
a single frozen model. New heads learned context, side offsets and voting on 16,384
training images for 8, 12 and 10 epochs. They read five points at four scales for up to
150 queries from 800 candidates. Full reached 37.76 AP on val, +0.936 [0.797, 1.128]
over the averaged model alone and +1.171 [0.942, 1.352] over Field 04 Vote. The second
comparison also changes the base weights. A ranking extension reached 37.82 at 9,999,684
parameters. A flipped second pass on Full reached 38.90 under a different budget.

Fresh inference reproduced both single-pass output files byte for byte. Training
variability remains unknown. This justified carrying the idea of refinement over to the
much smaller v0.4.0 base. A repeat with independently trained bases would separate the
recipe from the particular average.

<a id="f02"></a>

### F02 Can rescoring the final boxes recover most misses?

**Contradicted.** Field 07 revisited the frozen Field 06 model. At IoU 0.75 the maximum
one-to-one match count on confirm fell from 9,930 in the first 800 candidates to 8,121
after suppression. Refinement brought it to 8,378. Even allowing any class on the final
boxes gave only 8,655. At IoU 0.50, 942 of the 1,051 misses already present at 800 were
small. Score changes alone cannot recover absent boxes.

Refitting confidence on refined boxes using 16,384 training images gave +0.075 AP
[−0.002, 0.147] over Full on confirm, below the +0.10 requirement and behind Rank.
Pairwise training lost 0.008 AP against the refit on dev. All three whole-box
substitution rules fell below Full there. The corrected batched control reproduced the
original scores. Keep candidate generation and suppression in the next comparison and
measure which recovered boxes reach the output.

<a id="f03"></a>

### F03 Does exposing more positives rescue a short training run?

**Inconclusive.** Field 07 also used a separate early Field 05 checkpoint at step
65,536. With frozen features on 4,096 training images, weighting by quality relative to
the best position gained +0.081 dev AP [−0.023, 0.202] over ordinary classifier
refitting. Reassigning once did worse. Four whole-model variants then shared 384 updates
of four images. Combining position weights and mosaic gained +0.203 [−0.362, 0.549] over
continued training but only +0.052 over the starting model. The mosaic arms saw 3,045
source images counting repeats, against 1,536 in the controls.

An isolated source-boundary filter removed 1,348 of 235,000 assignments without losing
more objects. It was absent from those runs. Stop the short recipe. Retest identical
mosaics with and without corrected targets, and count exposure as well as updates. See
F13 for the original training limitation.

<a id="f04"></a>

### F04 Will sixteen more epochs beat the last checkpoint?

**Contradicted.** Field 08 continued the Field 05 run from epoch 100 in four ways, each
for 57,888 updates at batch 32. The direct duration control kept a low learning rate and
clean images. The other arms restarted the schedule, restored augmentation and then
added targeted zoom. The duration control reached 39.47952 AP on val, **−1.29522**
against the original 40.77474 on the same backend. The earlier epoch 60 checkpoint
reached 41.01712, **+0.24238**. The zoom arm led the new continuations on dev but did
not receive a val score. Epoch 85 was diagnostic.

Fields 27 and 47 prepared intake and recorded preliminary figures. Field 70
independently rescored the two returned prediction streams. This was one training
trajectory. Its reversal motivated weight averaging. A longer schedule designed from the
start remains a separate test.

## What each step added to v0.4.0

All rows below use the same local FP32 evaluation platform on val. Changes are computed
before rounding. Each row describes the resulting system. Only comparisons holding other
changes fixed isolate a component.

| Configuration | Parameters | AP | Change from previous row |
|---|---:|---:|---:|
| v0.4.0 evaluated again | 5,903,772 | 40.77305 | — |
| Field 09 coordinate vote | 5,903,772 | 41.04491 | +0.27186 |
| Field 09 vote and quality score | 5,908,678 | 41.52167 | +0.47676 |
| Field 10 vote, Strip and Match | 5,960,575 | 41.67137 | +0.14969 |
| Field 65 partial stretch and recalibration | 5,960,575 | 42.02433 | +0.35296 |
| Field 68 heads refitted for that geometry | 5,960,575 | 42.15705 | +0.13273 |
| M68 midpoint weights and new statistics, Field 85 | 5,960,575 | 43.89867 | +1.74162 |

<a id="f05"></a>

### F05 Can suppressed neighbors improve the winners?

**Supported.** On confirm, maximum correct-class matches at IoU 0.75 fell from 9,460 to
7,693 at non-maximum suppression (NMS) and to 7,584 after the output cap. Field 09 let
each same-class neighbor from the first 800 vote for its closest surviving box by IoU,
requiring at least 0.55 overlap. The weight was score cubed times exp(−8 × (1 − IoU)²).
A vote changed coordinates while keeping the classes, order and scores.

A 38-feature network then learned to predict quality from neighboring proposals on 3,072
training images over 12 epochs. The combined val gain was +0.749 [0.602, 0.849] against
the local v0.4.0 run. Initially only voting was scheduled for val. The quality test was
added after dev and confirm. Independent fitting and reconstruction from the first 800
candidates reproduced all 499,416 detections. Keep the vote. The next comparison matched
the quality head's training volume.

<a id="f06"></a>

### F06 Can a narrow strip along each side improve both box and score?

**Supported.** Field 10 sampled features and predicted distance distributions along the
voted sides. Strip adjusts coordinates across all classes. Match learns the quality of
the resulting boxes. Both use the same detector pass. At 6,144 training images, twice
the previous sample, the gain against Field 09 was +0.14969 val AP [0.080, 0.205]. AP50
fell 0.02455. In a separate batch-one FP32 test with alternating order on 144 dev
images, median time from decoded RGB to boxes rose from 40.64 ms for the base to 47.90
ms with refinement.

An independent implementation reproduced the head training and output. Only the original
seed passed every dev and confirm check. Two later retrainings improved AP on both
splits, but one lost too much small AP on confirm and one lost AP75 on dev. Neither was
taken to val. Keep the original heads as a baseline.

Field 10's follow-up matched training volume. At 1,800 updates, doubling the quality
head's fit set alone gave +0.0140 confirm AP [−0.0128, +0.0469] in one seed. On the same
6,144 images across three pairs, sparse refinement beat the quality head by 0.1296 AP on
dev and 0.1249 [0.0493, 0.2294] on confirm but lost 0.1159 small AP on confirm. The
original weights and predictions were reproduced. No additional val test followed. Match
the features, regression stage and supervision separately to isolate Strip.

<a id="f07"></a>

### F07 Will moving the quality signal before selection help more?

**Inconclusive.** The whole-network experiments called Fields 09–11 were separate from the
frozen heads above. In local pilots, each variant received 256 updates of four images
from v0.4.0. On dev, broader 7 × 7 assignment and side refinement together lost 0.252 AP
against ordinary continuation in Field 09. In Field 10 early quality gained 0.116,
rising to 0.122 with cross-scale exchange. Transplanting quality alone into the earlier
detector gained only 0.039. In Field 11 the quality arm gained 0.107 and 0.033 over two
paired controls. Adding neighboring distance alignment lost to quality alone both times.

Those short runs have the F13 limitation. The longer tests used 16 epochs per arm, four
initial variants and paired repeats for a control and selected variant.
The first account on 19 December had only partial results. The completed
return on 20 December compared the selected D1 with **its own A1** in
each study on all 5,000 val2017 images.

| Study | D1 AP | D1 minus A1 | Paired 95% image interval |
|---|---:|---:|---:|
| 09 | 41.2479 | +0.2900 | [+0.1581, +0.4946] |
| 10 | 41.5752 | +0.6743 | [+0.5207, +0.8016] |
| 11 | 41.5852 | +0.6124 | [+0.4890, +0.7373] |

All three configurations beat their own controls. The direct comparison of
D1 in 11 and 10 gave **+0.0100 AP** [−0.1005, +0.1370] in 1,000 paired
image resamples. This leaves the extra benefit of the later design open.
Isolate the position of the quality signal with matching losses, heads
and training streams before crediting that change.

<a id="f08"></a>

### F08 Is the apparent benefit of ending augmentation really a change in weights?

**Contradicted.** Field 13 branched after 192 shared steps and changed only the last 64,
in two data orders. Keeping ordinary augmentation to the end cost 0.561 dev AP against a
clean finish. With targeted zoom it cost 0.921. Swapping the 254 BatchNorm (BN) buffers
between trained pairs attributed 94% and 99% of those gaps to the stored means and
variances. Weight contributions had intervals spanning zero. This describes the saved
models under F13.

Field 14 recalibrated v0.4.0 on 1,024 training images, leaving parameters fixed. Confirm
gained +0.439 AP [0.291, 0.586]. Field 29 then found that 250 of 254 vectors differed on
repeating the old procedure. Explicit per-batch normalization and averaging in double
precision reproduced all vectors twice. Use this method for new comparisons. Repeat the
schedule branches from initialization with the corrected training path before inferring
an augmentation effect.

<a id="f09"></a>

### F09 Can the model use space that would otherwise be padding?

**Inconclusive.** Field 40 stretched the short side to fill the whole square and changed
dev AP by −1.798 [−2.815, −0.657] with Field 10. A gentler transform, H, fits the long
side to 640 and multiplies the short-side scale by the smaller of 1.5 and the square
root of the aspect ratio (long divided by short). Box coordinates are mapped back
separately on each axis. H alone changed AP by −0.019 and small AP by +1.166. Both
intervals crossed zero.

Fields 41 and 52 compared two training orders of 512 updates, before and after the
gradient correction. The corrected H training and inference gained 0.457 AP over
ordinary continuation but lost 0.025 against the recalibrated untouched parent. Fields
59 and 63 tried freezing BN during training. The result changed the next experiment. The
trained model scored 44.005 dev AP against **44.032 with H and matched recalibration
alone**. Field 65 carried this cheaper control forward with Field 10 heads. Its val gain
over Field 10 was +0.353 [−0.011, 0.693]. Independent scoring and a 24-image portability
check in Field 67 support the measurements. Keep H for testing matched heads. Separate
the transform from recalibration in a full factorial repeat.

<a id="f10"></a>

### F10 Should the heads learn under the geometry they will see?

**Supported.** On ordinary letterboxed inputs, recalibrating before the existing heads
in Field 15 gained only 0.058 dev AP. Relearning them in Field 17 gained 0.119 over the
original Field 10, below the +0.15 rule. Under H, Field 68 refitted Strip for 16 epochs
and Match for 12 on the same 6,144 images with Field 65 features. Dev gained 0.275 AP
and confirm gained 0.191. The val difference was smaller, +0.133 [0.057, 0.238]. The
+0.15 requirement was used for entry into val.

Independent rescoring confirmed the val result. Field 71 exchanged coordinates and
scores on the same 76,715 dev detections. Averaging the two orders of substitution
attributed +0.191 AP to scores and +0.084 to coordinates. Only the score interval
excluded zero. Field 75 cross-checked the decomposition. Keep both heads together, then
repeat separate fits to test the attribution across seeds.

<a id="f11"></a>

### F11 Can an early and a late checkpoint make one better detector?

**Supported.** Field 50 specified the midpoint idea and tested it on synthetic inputs.
Field 70 evaluated it with H and the Field 68 heads. E68 uses the epoch 60 exponential
moving average (EMA). Field 68 uses epoch 100. M68 averages all 484 parameter tensors
from those two EMAs in double precision, casts once to FP32 and recomputes BN on 1,024
training images. The two checkpoints come from **one training run**. Inference uses one
set of weights.

Both candidates passed the dev and confirm checks against Field 68. E68 had the larger
dev gain (+2.002 versus +1.877), but the rule maximized the smaller gain across splits.
M68 won on that criterion (+1.441 versus +1.350). Only M68 advanced among the two. A
recovery after a buffer-loading failure reused the computed statistics. The failure said
nothing about the hypothesis.

Field 85 ran fresh inference locally and independently rescored all 499,419 boxes. M68
gained +1.742 [1.430, 2.032] over Field 68 and **+3.126 [2.717, 3.449] over v0.4.0**.
The separate Mac calibration in Field 85 gave 43.89867 AP. Field 70 on CUDA gave 43.89863. The
original remote outputs were unavailable for that audit. Field 100 checked a portable
build on 24 dev images. The gains include recalibration and, against the release,
changes to input and decoding. Keep M68 as the research control. Repeat the endpoint and
midpoint comparison on another training trajectory.

<a id="f12"></a>

### F12 Should the midpoint itself be learned?

**Inconclusive.** Field 92 learned 13 separate mixing coefficients on 512 training
images over 64 steps. After identical BN calibration, dev AP changed by −0.045 [−0.193,
0.130] against the equal mixture. AP75 rose 0.358 and small AP fell 0.048, both with
uncertain signs. Field 87 instead refitted both heads on 6,144 images using M68
features. Its dev gain was +0.010 [−0.248, 0.242]. The mixing calculation was
independently rescored and the head experiment replayed. Keep equal weights and the
existing heads. A repeated comparison on disjoint fitting data could justify learning
either component.

## What the training controls changed

<a id="f13"></a>

### F13 Did the early local training path compute the intended gradients?

**Contradicted.** Fields 44 and 48 found a reproducible error in the channels-last MPS
backward pass for average pooling in the Exchange module. A gradient slice after
concatenation was read with the wrong stride. In an indexed example, values from other
spatial positions and even other images in the batch reached the wrong channels. Making
that gradient contiguous corrected the isolated operator. On the first real B2 batch the
global gradient norm moved from 93.36 to 104.37, near the CPU reference of 104.37. The
stricter end-to-end comparison still missed tolerance on two maps. Equal norms alone
cannot certify gradients.

Field 04's frozen-input control needed no gradient through this pooling operation. Its
full-network run had a similar risk, without an exact reproduction of that earlier
error. The audit also limits causal interpretations of **local whole-model training** in
Fields 05, 07, 09–14, 16, 19–22, 24, 30, 32, 41, 44 and 46, and analyses inheriting
those weights. Saved predictions still describe those models. The released CUDA
training, frozen-feature fits on that release and inference do not traverse the faulty
backward path. A shared error can affect two arms differently. Fields 49 and 52
restarted paired tests. Other affected comparisons need fresh starts with corrected
gradients before they guide architecture choices.

<a id="f14"></a>

### F14 Is extra capacity useful immediately?

**Inconclusive.** Field 19 transferred a detection pyramid to classification-pretrained
HGNetV2 B1 and B2. With 512 updates on 2,048 images each, B2 gained 3.747 dev AP [2.345,
5.338] over B1 after BN calibration. It still trailed the trained v0.4.0 detector by
6.951. The B2 model had 9,902,866 parameters against 5,903,772.

Field 21 instead widened the trained network by splitting weights to preserve its
function. Initial AP agreed within 0.00002, but after 256 steps on each of two orders
the mean difference against ordinary continuation was −0.0004 [−0.051, 0.061]. Initial
behavior was checked separately from training. Both training comparisons predate F13. A
full schedule with matched initialization policy is needed to choose a backbone.

<a id="f15"></a>

### F15 Can a smaller trained detector accelerate B2 adaptation?

**Supported.** Field 20 aligned four projected maps and four maps before the heads with
frozen v0.4.0 features. Two 512-step pairs on separate sets of 2,048 training images
gained 2.632 and 1.931 dev AP over the same student without that loss. Field 49
restarted one pair with corrected gradients. After the same calibration on 1,024 images
the gain was **+2.774 [1.507, 3.792]**. The student still trailed the teacher by 4.939
AP. The teacher runs only during training. Independent checks covered the loss, scores
and the corrected comparison.

The advantage concerns early adaptation. In the original branch Field 22 reached 43.060
dev AP after 4,096 more updates. Field 26 added its own heads, gaining 0.990 [0.644,
1.285] over that checkpoint but remaining behind Field 10. Another 4,096 updates in
Field 30 gained 0.342 [−0.552, 1.019] over the **uncalibrated** Field 22 start in that
mode. With the corrected start, Field 55 instead trained 8,192 steps on 32,768 images,
reaching 43.859 after explicit calibration against 43.868 for v0.4.0. Repeat the longer
schedule with and without teaching to test whether the acceleration lasts.

<a id="f16"></a>

### F16 Do object-preserving crop positions improve B2?

**Inconclusive.** The Field 55 input audit found 11.32% fewer assigned small boxes
during augmentation than with ordinary fitting. Field 58 considered three alternative
offsets at fixed scale and recovered 3,090 assigned objects without losing an existing
target. Field 60 changed 1,542 crops over the same 8,192 updates as Field 55. After
calibration, dev AP rose 0.207 [−0.162, 0.679] but small AP fell 0.580. The latter
missed its safeguard.

Field 88 applied the same H calibration and fixed Field 68 heads to both checkpoints.
The difference became +0.265 [−0.263, 0.881] overall and +0.819 [−0.536, 1.625] on small
objects. Both B2 models remained behind M68. The checks cover inputs and saved
comparisons. One training order and a change of evaluation pipeline leave the size
effect unsettled. Keep the original crop policy and repeat the pair under fixed
evaluation.

<a id="f17"></a>

### F17 Will the midpoint recipe transfer to a fully trained B2?

**Inconclusive.** Field 20 trained ImageNet-initialized HGNetv2-B2 on
115,753 images per epoch, 30 epochs at 512 and 70 at 640, for 361,800
updates. Its original 9,902,866-parameter endpoint scored **43.1608 AP**
on 1,732 confirm images against **45.1682** for M68. It has no val2017
score. The original dev log fell to 10.933 AP at epoch 60 and recovered
to 43.459 at epoch 100. The cause of the drop remains unknown.

The comparison planned in Field 94 was completed in Field 502. It used
the H resize, recalculated normalization statistics and the Strip and
Match heads, for 9,959,669 parameters. All variants came from one
training trajectory. Selection maximized the smaller improvement over
M68 on dev and confirm among the variants that passed both stages.

| EMA source epochs | Dev AP | Confirm AP | Smaller gain over M68 |
|---|---:|---:|---:|
| 60 only, E60 | 48.19395 | 47.03228 | +1.23859 |
| 60 and 100 | 48.17455 | 46.83954 | +1.21919 |
| 60, 85 and 100 | 47.56680 | 46.71494 | +0.61144 |
| 100 only | 45.52366 | Did not advance | — |

The midpoint improved on M68 but finished only 0.01940 AP behind E60
on the selection criterion. A second training trajectory could change
the order. Only [E60 reached val2017](preview.md#e01). Its recalibrated
evaluation differs from the original epoch log and from the unrelated
Field 08 checkpoint named E060.

<a id="f18"></a>

### F18 Would a compact transformer adapt faster?

**Inconclusive.** Fields 43–46 connected four stages of a classification-pretrained
TinyViT-5M to the VV pyramid. In one 512-step transfer comparison the recalibrated
detector trailed B2 by 10.591 dev AP. Fitting projections on 1,024 images and checking
on 256 others showed that a 3 × 3 neighborhood could raise feature reconstruction R²
from 0.098 to 0.202. The corresponding low-rank projection and new initialization
recovered 2.149 AP [0.773, 3.385] but still trailed B2 by 8.442.

The projection test bypassed the faulty gradient. Both trained detectors used the older
path. Independent score checks establish the short-run gap only. Stop that adaptation
recipe. Reconsider with a corrected, longer comparison that holds pretraining and
optimization budgets as close as possible.

## What teachers know and what a student can use

<a id="f19"></a>

### F19 Can external features distinguish similarly scored boxes?

**Supported.** Field 28 fitted linear probes on 21,934 labeled regions from 3,072
training images. On 5,382 known dev boxes, DINOv2 B/14 at 560 reached 81.83% top-one
accuracy against 69.14% from v0.4.0 at 640. In 468 of the 683 additional correct cases
the detector already had the right leading answer. Field 33 therefore compared actual
detections. In 115,479 close-score same-class pairs from Field 10 at IoU 0.50, DINOv2
improved correct ordering by 9.421 percentage points [6.493, 12.196]. Most evidence
concerned pairs across images.

Field 39 applied the external score to 76,730 fixed dev detections. Compared with
monotone calibration, AP gained 0.283 [0.221, 0.359] without new boxes. Independent
checks covered probes and matching. This diagnostic requires additional external
features at inference and exceeds the compact budget. It justified a student test, with
separate accounting for within-image order.

<a id="f20"></a>

### F20 Can the compact model retain the teacher's advantage?

**Inconclusive.** Field 32 used a training-only cosine loss on known regions. Across two
orders of 256 updates, the change against ordinary training was −0.178 dev AP [−0.480,
0.142]. Field 37 found that similarity increased even more on displaced regions. On
5,177 matched objects the true-minus-shifted similarity gap shrank by 0.00132. Both
involve the early training path in F13.

The frozen-feature tests avoid that problem. Field 35 combined detection labels with
teacher targets for two eight-epoch fits on 306,893 detections from 3,072 images. The
change was +0.134 AP against the same head without teaching, only +0.043 against
unchanged Field 10. Field 42 directly regressed the teacher correction over ten epochs
and two starts. With or without 80 auxiliary scores, the gains were about +0.073 AP,
roughly a quarter of direct teacher use. Independent replay confirmed a gain below the
+0.15 criterion. Keep the compact model unchanged. Test a loss that distinguishes a
well-placed box from a shifted one on new images.

<a id="f21"></a>

### F21 Can B2 teach M68 what it missed?

**Inconclusive.** Field 101 imposed a diagnostic ten-detection limit at IoU 0.75. Field
55 B2 recovered 272 of M68's 2,806 dev misses, versus 150 recovered by Field 68. Of
those 272, M68 already had a correct box for 149 in the first 100. This independently
checked overlap suggested a ranking problem for part of the gap.

Field 102 used B2 to weight training errors at assigned cells. Two orders of 256 updates
at batch four gave +0.051 and −0.017 AP against ordinary continuation under the usual
cap. The average was +0.017 [−0.085, 0.226] and the gap to unchanged M68 was −0.163. The
teacher has no inference cost. Stop this weighting rule. Separate targets missing
entirely from those ranked below ten before trying a longer transfer.

## Before the first 800 candidates

<a id="f22"></a>

### F22 Is competition for training cells the main source of localization loss?

**Contradicted.** Field 54 repeated the assignment diagnostic with exact per-axis
limits. An earlier Field 09 window included 1,667 extra candidate pairs, confounding
window size with competition. Removing competition while keeping predictions fixed
recovered only eight of 5,382 dev objects at IoU 0.75 under unique-cell matching. In the
top 800 correct-class assigned pairs, choosing the best position on the same level with
ground truth could recover 727 matches and crossing levels another 172. This diagnostic
changes the information available to the selector.

Field 24 tried within-object ranking and geometry weights over two orders of 256
updates. The geometry main effect was +0.033 AP [−0.004, 0.072] with opposite AP75 signs
across runs and the F13 limitation. Field 83 found substantial negative training signal
even on accurate boxes among the first 800. Field 84 reduced the background penalty for
matching unassigned positions in two 512-step runs. The mean gain over matched training
was +0.0003 AP [−0.117, 0.130]. Assignment and saved-score checks support retaining the
original loss. Test whether a revised rule can improve the winning position **within** a
level.

<a id="f23"></a>

### F23 Will twice the grid density recover the smallest objects?

**Inconclusive.** At known assignments, Field 16 saw 470 of 1,617 tiny objects reach IoU
0.75 at 640 and 638 at 1280. The trend reversed in the next size band. Two 256-step
attempts per training rule to weight four subcell regions at 640 changed dev AP by
−0.007 and +0.008 against continuation, subject to F13.

Fields 61, 62 and 64 then tested access to a stride-two head. A learned selector with
256 parent cells reached 67.86% of 336 eligible misses at IoU 0.50. A simple
local-maximum rule with 1,024 parents reached 300 of 336. Field 66 trained two child
heads on 8,192 images. Although 185 and 182 misses had usable child geometry, only 35
and 36 reached the first 800 with the right class and just eight each survived NMS and
the cap. The AP change was −0.030 [−0.059, 0.001]. Field 69 held the original winners
fixed and blended in child coordinates. The change was −0.089 AP [−0.128, −0.052].
Independent checks covered selection and output. Revisit only with a matched test of
child classification and survival through suppression.

<a id="f24"></a>

### F24 Should detection heads exchange more information across scales?

**Inconclusive.** The Field 12 study within Field 11 mixed four scales on a stride-16
grid. In a single short run mixing versus isolated groups gave −0.010 dev AP [−0.167,
0.145] with the early gradient limitation. Field 56 instead added 172,032 parameters to
send aligned features directly from the three other heads before the class and
coordinate paths diverge. Over two orders of 512 updates it changed AP by −0.066
[−0.215, 0.095] against ordinary training.

Field 106 redistributed features among four child cells while preserving their mean.
With 4,678 added parameters, AP changed by −0.027 [−0.163, 0.201] against the two
256-step Field 102 controls and −0.208 against M68. Gradient and replay checks confirmed
the setup. Neither short result justified adoption. Field 108 specifies four eight-epoch
arms to isolate redistribution, mosaic and their interaction. Setup tests alone give no
AP estimate.

<a id="f25"></a>

### F25 Can unused padding provide a second training scale?

**Inconclusive.** Fields 13–14 inserted magnified details into unused canvas space while
keeping the main view. Many extra assignments repeated objects already in the input. On
the original short paired runs the calibrated change was +0.022 dev AP [−0.056, 0.115]
with the F13 limitation. In Field 53 two corrected 512-step runs added 7,873 object
assignments across 4,096 canvases. Small AP rose 0.721 [0.076, 2.125] over ordinary
continuation, but total AP changed by −0.071 [−0.604, 0.498] and AP75 fell 0.475.
Rescoring all five outputs confirmed the stop. Match the number of unique small objects
as well as updates in the next test.

## What remains after selection

<a id="f26"></a>

### F26 Can more measurements along a side improve localization?

**Inconclusive.** With Field 10 labels, scores and order fixed, Field 23 jointly modeled
opposite sides over three fits on 6,144 images. Dev AP changed by +0.010 [−0.025,
0.052]. In two fits each, distance distributions from up to 12 neighbors (Field 31) and
pixel contrast across their edges (Field 57) gained 0.042 and 0.056 AP over matched
controls on 3,072 training images. Adding silhouette supervision on 6,144 images in
Field 38 gained 0.083 against separate feature rows. All three intervals included zero.

In Field 76, shifting a second strip read reduced feature error in a three-image check
but gave −0.033 AP against Field 68 across two fits. With M68, Field 109 preserved
individual samples instead of averaging them, allowing up to 5% coordinate adjustment.
Across two starts on 6,144 images, the gain against the averaged control was +0.001
[−0.087, 0.105]. Independent checks reproduced the six Field 76 fits and Field 109
decisions. Keep the simpler representation. Check whether any new samples predict the
direction of error on unseen objects before expanding the head.

<a id="f27"></a>

### F27 Can a detector learn to select an entire box from a voting group?

**Inconclusive.** Fields 72 and 77 traced the 1,888 dev objects with no final Field 68
box of any class reaching IoU 0.75. Of those, 947 lacked such a box even in the dense
grid. Another 603 had one among the first 800 pairs, 562 with the correct class. These
are box availability counts. A single box may cover multiple labels.

Field 78 tried weighting each side by uncertainty above the minimum variance implied by
discretization. The change was −0.004 AP [−0.056, 0.046] against Field 68. Letting
**ground truth** choose an entire box inside each group instead produced a diagnostic
+6.924 dev AP. Fields 80–81 found that 86.3% of this gain came from detections already
credited under the decomposition. A limit of 32 alternatives saved only 0.20% of
comparison rows.

Field 79 learned to choose replacement boxes from 6,144 images with two starts. The
actual change was **−0.083 AP** [−0.171, +0.0003]. Many individually useful changes
duplicated a stronger detection. Independent replay checked group selection. Keep the
original boxes. Reward a gain only if earlier predictions have yet to cover the object.

<a id="f28"></a>

### F28 Should confidence be trained as a conditional or pairwise decision?

**Inconclusive.** Field 73 split the chance of any match from accuracy conditional on
matching. Among 43,519 training detections correct at some threshold, 2,303 had no valid
positive match at IoU 0.50. Greedy assignment changes across thresholds. A model
assuming nested labels would misrepresent them. Using the union instead, two fits on
6,144 images gave −0.013 dev AP [−0.131, 0.064] against an equal-size direct head.

Field 74 trained on 309,650 similar-score pairs across images. Just 100 errors received
26.56% of the weight. The pair objective changed AP by −0.073 [−0.208, 0.094] against
Field 68 and trailed ordinary training on both starts. Independent checks reconstructed
labels and predictions. Stop the tested losses. Cap reuse of each negative and match
exposure in the control before testing pairwise ordering again.

<a id="f29"></a>

### F29 Do nearby boxes and other classes improve confidence?

**Inconclusive.** In a two-seed factorial check of 1,529,747 examples in Field 11, even
a simple scorer gained 0.625 confirm AP over voting alone. The extra feature map
contributed only 0.017 and relative comparison 0.004, with intervals crossing zero. On
6,144 training images, Field 15 passed messages between nearby Field 10 boxes, losing
0.031 and 0.072 dev AP against equally sized self-only heads. On the same training
budget in images, Field 51 expanded consistency measurements beyond the first 800
candidates. Two fits gained 0.016 AP over using only the shortlist, with opposite signs.
Field 82 added the distribution of competing classes in Field 68 voting groups. It lost
0.042 AP against a paired control.

With fixed M68 geometry, Field 89 rescored all final winners using their competitors.
When a neighbor was missing, the first implementation could borrow data from the wrong
group. After correction and retraining, the eight-epoch fit gave −0.019 AP [−0.189,
0.187]. Field 118 used class co-occurrence from a separate 109,609 training images and
distances between detections. In two eight-epoch fits on 6,144 images it gave −0.027
[−0.091, 0.119] against zeroed context. The latter features and scores were
independently checked. Retain the simpler scorer. Test duplicate suppression separately
from distinguishing adjacent objects of the same class.

<a id="f30"></a>

### F30 Can the scorer use evidence hidden in localization and classification channels?

**Inconclusive.** Field 23 fed 128 localization features to the Field 10 score head. The
changes were −0.015 and −0.024 dev AP against zeroed inputs with the same capacity. With
M68, Field 105 supplied 144 strip-contrast features. Field 119 sampled a 3 × 3 grid at
four levels and split the classifier response into positive and negative channel
contributions and their norm. Each comparison kept classes and coordinates fixed, with
two eight-epoch fits per arm on 6,144 images.

Against matched controls the M68 changes were −0.098 AP [−0.195, 0.014] and +0.039
[−0.100, 0.158]. The latter reversed sign between runs and met seven of twelve criteria.
Independent checks covered feature extraction and scoring. Keep the original inputs.
Compare new features against a matched refit and against the untouched detector on
separate images.

<a id="f31"></a>

### F31 Does a one-pixel shift matter more than a much larger one?

**Supported.** Field 111 moved 714 dev images within the 640 canvas without resizing or
cropping. The other 54 stayed fixed. Among 3,395 interior objects, the top-ten hit
status at IoU 0.75 changed for 9.76% of objects hit in either view of a one-pixel pair,
averaged across pairs. A shift of 32 pixels preserves alignment with all four strides
and changed 1.24%. The difference was +8.52 percentage points [7.21, 9.82]. Both gains
and losses count. The predetermined 32-pixel inference variant itself gave −0.053 AP
[−0.325, 0.148]. No alternative offset was selected after inspection.

Field 114 independently matched ranks. Of 263 small-object changes for one-pixel shifts,
126 still had an accurate answer below the first ten and 123 lacked accurate geometry
among the first 100. Field 115 then taught coordinates from a more accurate shifted
prediction. Two 256-step pairs changed AP by −0.001 [−0.054, 0.053] against ordinary
continuation. Preserve the inference origin. Test ranking stability and coordinate
consistency separately.

<a id="f32"></a>

### F32 Does zooming in on a known small target make it a reliable teacher?

**Inconclusive.** Field 95 used a half-width, half-height crop containing one labeled
small object in each of 1,024 training images. With M68 at score ≥0.20 and IoU ≥0.75,
zoom gained 117 hits and lost 103 against the whole image. The net +1.37 percentage
points [−1.47, 4.20] missed the +5 requirement. At IoU 0.50 the count fell from 688 to
686. An initial run had loaded the wrong heads. Only the corrected run with
independently checked matches counts here. Stop the proposed teacher. Repeat on a
separate scale distribution after controlling for the fill artifact in F33.

<a id="f33"></a>

### F33 Can constant fill compete with real objects?

**Supported.** In the Field 95 control the scale stayed fixed and pixels outside the
crop were replaced with gray. Of 58,496 detections at score ≥0.20, **49,458 lay entirely
outside the content**. Field 96 fed M68 a uniform 640 square at value 114. All 800
shortlisted pairs cleared 0.20 and 59 final boxes still did. Of those, 57 were centered
within 64 pixels of an edge. Slight noise reduced responses in this synthetic test.

Field 97 required at least two distinct RGB values in a visible neighborhood covering 9
× 9 cells before selection. Outside-content responses dropped to 2,751. Independent
checks covered every dev position and 11 uniform inputs, all of which then gave empty
output. Ordinary dev AP changed by +0.00019. Keep the case as a regression test. Check
low-contrast real objects and the cost of the filter before deploying it.

## What carried over to large images

<a id="f34"></a>

### F34 Does the COCO refinement help aerial categories broadly?

**Contradicted.** Field 18 compared Field 10 with v0.4.0 on all 548 VisDrone2019-DET
validation images, one whole-frame pass at 640. Four direct label matches yielded +0.385
AP. Removing cars left −0.011 AP averaged over bicycles, trucks and buses. After
identical BN calibration, those changes were +0.395 and −0.005. Independent integration
reproduced per-class scores. A four-class transfer test cannot establish broad aerial
improvement. Use every native class and the [VisDrone ignore and matching
rules](../../benchmarks/vismetric17.md) for a dedicated model.

<a id="f35"></a>

### F35 Does higher COCO AP predict better tiled person detection?

**Contradicted.** Fields 09–11, 75 and 99 reused 77 labeled 4K images and four partially
labeled 8K images. The tiled protocol used 4,811 views including overviews, 640 tiles
with 256 overlap, merging and an all-class limit of 500 before evaluating people. AP
uses the full retained list. Counts use score >0.25 and IoU ≥0.50. The 8K annotations
cannot establish false-positive rates.

Field 10 gained slightly over Field 09 on the pooled set while **both resolution groups
declined**. Ranking across groups affects pooled AP. Field 75 found +0.285 pooled AP for
Field 68 against Field 10 but −0.356 on 4K. Exchanging only the overview helped on 4K
while exchanging only the detailed views hurt. Field 99 compared M68 with the Field 11
scorer under the same overview correction. On 4K, person AP fell from 6.523 to 6.083.
There were 53 fewer false alarms and four fewer true detections. Independent merging and
rescoring confirmed the result. Keep the prior control. Compare resolutions and scenes
separately at matched false alarms per source frame.

<a id="f36"></a>

### F36 Can fewer views retain the dense grid's recall?

**Inconclusive.** On the same 77 4K images, Field 25 reduced 51 views to 29 per frame.
Person AP fell from 6.523 to 5.894. Of 37 lost hits, 32 still had suitable geometry at
or below the score threshold. Field 34 let first-pass detections choose nine extra
views. At 38 views it recovered 25 of the 37, reaching 201 true detections against 191
with the dense grid, but false alarms rose from 441 to 489. Geometry-only allocation
gave 184 and 404.

Field 36 used agreement between windows to penalize unsupported responses. It left 192
true detections and 449 false alarms, still above the allowed 441. Field 107 also lost
true detections when applying a support rule to dense views from Field 11 and M68.
Independent replay verified the latter outputs. Stop these policies. Compare adaptive
and regular grids at equal view count, then at equal measured frame latency on unseen
scenes.

<a id="f37"></a>

### F37 Does better memorization of tiled examples predict transfer?

**Inconclusive.** A separate small-domain pilot tested whether cropping, stronger
background penalties and overlapping views would improve generalization. Fields 86,
90–91, 93, 98 and 103–104 showed that repeated training windows could meet precision and
recall thresholds after a longer warmup and a change to the loss. Penalizing confident
errors before the sigmoid reduced unmatched responses but could also suppress valid
detections. False responses often repeated across windows, weakening the argument that
agreement establishes correctness.

Fields 110, 112–113 and 116–117 reversed train and evaluation sources and checked
complete stitched outputs. Small crop shifts traded fewer unmatched responses for more
misses. Combining shifts with additional interior detections failed the false-alarm
constraint on one of two new seeds. Checks covered assignments and matching. Only two
source images were available, labels were approximate and the images and measurements
remain private. There is no independent AP estimate. Require complete annotations and
new source scenes before drawing a deployment conclusion.
