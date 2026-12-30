# VV Origin · Learning a detector from scratch

[Research](../research.md) · [Register](../hypotheses.md) · [Methods](protocol.md) · [All questions](index.md#origin)

**22–30 December 2026.** Origin asks how much a detector can learn
from RGB and box labels with random initialization. It has no released
weights or public inference adapter. Its first network was small enough
to check the same design under several training schedules. The
[width and resolution pilot](#o18) takes the resulting control closer
to the parameter budget for 1.0. It supports training the wider model
at 640. Changing the input **at inference** has a separate
[accuracy trade-off](#o26) and [runtime cost](#o21). The ongoing
[schedule comparison](#o31) holds the total input pixel count fixed.

These are internal measurements. COCO experiments here use subsets of
**train2017**. The 768-image dev split in 626 and 693 differs from the
small pilot panels. None of these AP values belongs in the full
val2017 table. TP50 and FP75 denote matches at IoU 0.50 and false
positives at IoU 0.75 respectively. When we set a budget on the scored
images, we read a point on a curve. A threshold learned on other images
can overspend that budget. Letter names describe variants within each study.

<a id="o01"></a>

### O01 Can one prediction head serve four scales?

**Supported.** In Origin 624 the head shared its BatchNorm running
statistics across feature levels. After 160 updates on four photos,
both variants still missed two of 12 training objects and returned three
false positives at IoU 0.75 and score 0.25. Origin 625 kept the learned
parameters shared and stored separate means and variances per level.
Both variants recovered all 12 with zero false positives. Restoring the
old statistics restored the failure. A CPU replay reproduced the effect.
This checks memorization. Generalization required [626](#o02).

<a id="o02"></a>

### O02 Does direct access to fine detail improve detection?

**Inconclusive.** Origin 626 used a four-scale pyramid with a shared
head for 80 classes and four distances. The stride-4 level reads an
earlier stride-2 feature map. D reads that map directly. C first applies
2 × 2 average pooling and bilinear upsampling to this side branch.
Both models use 907,524 parameters, the same RGB input and matched initial
weights and training streams within a seed. Each trained from scratch on
110,607 images with batches of 12. Evaluation used one 640 × 640 pass,
at most 100 answers per image and 768 dev images.

| Seed | 32 epochs, C AP | D AP | D − C | 64 epochs, C AP | D AP | D − C |
|---|---:|---:|---:|---:|---:|---:|
| 62601 | 17.369 | 16.984 | −0.385 | 19.530 | 19.541 | +0.011 |
| 62602 | 16.739 | 17.154 | +0.415 | 18.797 | 19.689 | +0.892 |
| 62603 | 17.838 | 17.694 | −0.144 | — | — | — |
| 62604 | 16.933 | 17.182 | +0.250 | — | — | — |

The mean gain was +0.0339 AP over four short pairs. The two
prespecified long pairs started over with a longer schedule. On those
same seeds the gap grew from +0.0148 to +0.4514 AP. One pair accounts
for 98.76% of the long-run sum. The audit used saved evaluation metrics
and training hashes. Raw predictions were unavailable for rescoring.

Removing the branch from trained D cost 2.302 AP on average. Smoothing
it **added 0.00028 AP**. Dependence on a branch tells us little about
which spatial detail matters. Both the +0.50 AP minimum and the required
advantage over smoothing failed. Follow-up 683 stopped before training.
Keep C as the control. A future test could replace the map with its
per-image channel means. Studies 684–685 used different early weights
and tested a fixed average or smoothing. Smoothing gained 0.071 AP on
4,592 images but one transferred threshold spent 4,625 FP75 against a
limit of 4,592.

<a id="o03"></a>

### O03 Can a learned window selector beat a density heuristic?

**Inconclusive.** Origin 627–629 used frozen M68 for an aerial test.
The detector stayed fixed while the selector changed. Five folds held
out groups of file prefixes on 384 VisDrone DET training images with
2,569 people **20–30 pixels tall**. At 192 FP50, an overview found 205.
Adding one selected crop enlarged from the overview yielded 253.
Reading the original pixels for those windows yielded 330. Among
178 new hits relative to the overview, 19 lacked an adequate box at
every recorded overview stage. The crop also lost 53 earlier hits.

Selecting by density found 311. The later selector changed both early features and the learning target. It found
338, a gain of 1.05 percentage points (95% interval −0.76 to +2.25) in recall for
short people. It lost 123 matches across all heights. Stop this selector.
A comparison on unseen flights should count both added and lost people.

<a id="o04"></a>

### O04 Can exact candidate selection cut batch latency?

**Supported.** Origin 630–633 separated network timing from JPEG-to-list
timing. A location's best score bounds its other scores. The optimized
path expands only locations that can reach the top 800 and preserves
ties at the boundary. The first batch pilot missed a p95 requirement in
one block. One planned repeat on 2,048 new photos kept all 204,800
returned detections in identical order. Batch-eight median latency fell
from 66.15 to 47.00 ms and p95 from 70.59 to 50.54 ms, from JPEG bytes
in memory through CPU results. This used FP32 on an M4 Max with the
four-photo checkpoint from 625. Retest on trained weights before
forecasting throughput or single-request latency.

<a id="o05"></a>

### O05 Does jitter by one pixel prevent misses after a shift?

**Inconclusive.** In 634–636 and 641 the D prototype trained for 12
epochs on 18,432 images per fit at 640. Two seeds compared even training
offsets with an added random one-pixel shift. On a separate 768-image
panel the fraction of previously matched interior objects lost after
a one-pixel shift rose by 0.346 and 0.125 percentage points. Both
paired image intervals included zero. On unshifted images the mean
changes were +0.068 AP and −0.121 small AP. The required one-point
reduction in misses did not materialize.

<a id="o06"></a>

### O06 Should more locations compete for the same 800 slots?

**Contradicted.** In 637–640 the first even-offset model often returned
several classes per location. Limiting each location to two classes
raised the median number of different locations from 330 to 532.5.
At IoU 0.50 the final 100 covered 3,136 objects instead of 3,004 if
we ignored class. Actual matches fell from 2,344 to 2,290. All 141 lost
objects retained an adequate box with the wrong class only. Separate
thresholds for people and other classes also traded away 36 people for
35 other hits. Keep class competition in the test. A geometry-only
upper bound overstates what a new selection rule can recover.

**30 December, Origin 771.** A separate diagnostic used eight short
fits from 750 and 751. It let an oracle bypass the top 800, suppression
and output cap on the 92 dev images containing 126 objects with both
sides 20–30 px. The oracle could give a matching box the best score
of any class at that location and remove all errors on these images.
Predictions on the other 676 images stayed fixed. With a single cutoff
and 768 false positives allowed across dev, even this rule could recover
at most 3–6 of 105–115 misses per fit at IoU 0.50. Many suitable boxes
already scored too low. This bound applies only to these short fits.

<a id="o07"></a>

### O07 Can extra class supervision protect accurate boxes?

**Contradicted.** In 643–648 two matched training pairs used the
12-epoch scheme from 634. Adding cross-entropy over 80 classes at
assigned locations gained 0.676 AP but lost 0.129 AP75 on 1,536 held-out
images. At one FP50 per image, mean matches rose by 206 for other
classes and fell by 92.5 for people. The largest net losses of precise
person boxes occurred during suppression. Some already lacked suitable
coordinates before selection.

On a different 1,536-image panel, weighting this extra term by box
quality gained 0.092 AP over the uniform term but lost AP75 in both
pairs. Restricting the extra signal to the final layer (656–658) or
freezing geometry during continuation (668) failed to rescue the trade.
Check per-class recall at matched error rates before scaling an AP gain.

<a id="o08"></a>

### O08 Can suppressed neighbors repair the winning box?

**Inconclusive.** In 642, averaging neighbors gained 0.09693 AP on
768 images, short of the 0.10 minimum, and lost three TP50. In 649,
291 of 293 selected losses of precise person boxes had a suppressing
winner matching the same person at IoU 0.50. Recovering a more precise
box still required choosing it without labels. In 650–651 geometric and
learned choices missed their tests. In 661 a learned offset correction
lost 0.121 AP and 0.284 AP75 on average across two fits on the reused
2,048-image panel. Keep the original decoder.

<a id="o09"></a>

### O09 Can more training positions cover both competing boxes?

**Contradicted.** Studies 652–655 asked whether the winner and a more
accurate alternative could both receive supervision for the same
person. Adding free, uncontested positions among the first 16 choices
raised coverage from 204/564 to 346/564 and from 221/612 to 371/612
on the two runs. Both fell short of two thirds. All 480 exclusions
attributed to masking across roles and runs came from crowd rectangles.
Those exclusions can overlap on one object. Extending assignments
without resolving ambiguous regions would leave a large gap.

<a id="o10"></a>

### O10 Does separating classification and localization protect people?

**Contradicted.** Origin 659 compared four combinations of separate
coordinate processing and extra classification loss across two seeds.
The combination gained 1.139 AP, 0.305 AP75 and 0.456 small AP over
the base on 1,536 held-out images. At a shared budget of 1,536 FP50
it lost 86.5 precise person detections and added 103 FP75 on average.
Studies 660 and 662–665 found that moving thresholds or reordering
people also helped the control. In 666 even ideal one-to-one matching
before class selection left a deficit of 79 and 90 people at IoU 0.75.
In 667 substituting control coordinates added 30.5 precise person hits
on average. That diagnostic needs two models. The loss begins upstream
of the final score.

<a id="o11"></a>

### O11 Should both losses update the shared features?

**Supported.** Studies 669–673 compared continuation on familiar or
fresh photos, with 3,840 updates on 15,360 photos per run. Both heads
could learn. The experiment varied which gradients reached the shared
network. At one FP75 per image on a 4,608-image panel, joint training
beat either signal alone in both seeds and both data regimes. It also
beat frozen shared features by 69 to 146 TP75. Thresholds transferred
from 1,536 calibration images sometimes exceeded the intended budget.
Replacing the training photos while holding steps fixed produced mixed
AP changes. Keep joint updates and test threshold transfer separately.

<a id="o12"></a>

### O12 Does a weaker regression gradient generalize?

**Inconclusive.** The small-AP condition in 674 failed, so 675 stopped
before fitting individual levels. In 676 halving the regression gradient
into shared features improved AP and TP75 in all four comparisons.
Study 677 found that changing which block calibrated the thresholds
changed the number of overspending models from eight to zero. On
4,608 other images in 679 the mean AP gains survived at +0.135 and
+0.106 for familiar and fresh training photos. At equal FP75 the
corresponding mean TP75 changes were −4 and −24.5. Stop this setting
under the original criteria. Models sharing a calibration set can fail
together.

<a id="o13"></a>

### O13 Can training recover the benefit of perfect within-object ordering?

**Inconclusive.** In 678 a label-assisted reorder gave the best
existing class score to the most accurate assigned box per object.
Full decoding gained 0.815 and 0.856 AP for the two continuation
regimes on 1,536 reused images. In 680, training with quality-weighted
positive focal terms for 3,840 updates per variant gained 0.024 AP
and lost 0.018 small AP against ordinary continuation across two
parents on 4,608 images. A shuffled-weight control tested whether the
location of the weight mattered. At fixed geometry in 681, pairwise
accuracy gained 0.266–0.328 percentage points against a one-point
minimum. Box-branch features in 682 failed to beat class-branch
features under equal access to geometry. Stop this weighting scheme.
The label-assisted order is unavailable at inference.

<a id="o14"></a>

### O14 Does sharing convolutions across cycles beat a narrow control?

**Inconclusive.** After local response and gradient checks in 687–689,
study 690 inserted six residual blocks into each of two frozen models.
Five blocks shared convolution weights and kept separate normalization.
The insert used 36,992 parameters and 651 million convolution MACs,
versus 36,972 and 224 million for independent narrow blocks. Each fit
used 160 updates on 1,280 photos. On 384 other images the changes
against the narrow control were +0.023 and −0.047 AP. Both shared
variants fell below the unchanged parent. Stop this insertion.

**30 December, Origin 751.** A separate test shared convolutions
within each level from the start of training. The control began with
identical copies and trained them independently. Both kept separate
normalization. In two pairs trained for 32,768 steps at 512, sharing
cut unique parameters from 2,997,964 to 2,005,732. At 640 on 768 dev
images AP75 fell 0.555 and 0.613 points, exceeding the allowed drop
of 0.30 in both pairs. At 768 false positives, hits on 20–30 px objects
fell from 19 to 17 and from 21 to 19. Independent rescoring of the
saved boxes confirmed the results. Stop this variant. The different
control leaves the original narrow-block comparison unresolved.

<a id="o15"></a>

### O15 Can we reproduce training and resume on a new split?

**Supported.** The third split revision partitions 110,607 train2017
images into **104,337 train22**, **5,000 dev22** and **1,270 excluded**
images. The revision excluded 113 additional training images while
keeping dev22 fixed. All 80 classes remain. Image IDs are disjoint.
Related scenes may still escape detection. Older models trained from
the larger pool, including 626, cannot use dev22 for independent
validation.

Origin 686 first checked the training adapter with two initializations
and synthetic inputs on CPU. The F0.1 engineering run then used a
fresh 626 C on one RTX 3090 at 640. Two runs from scratch and one
interrupted after step 160 reached step 320 on the same 3,840 train22
photos. Data, network, moving-average and optimizer hashes matched
at steps 80, 160, 240 and 320. The audit reconstructed the data order
and checked recorded hashes. It did not receive the tensors.

For this **debug network** the batch-one median and p95 were 8.835
and 10.884 ms across 200 calls after 30 warm-ups, including preparation
and decoding of detections, excluding JPEG decoding. No accuracy score
was computed. Recheck replay and cost on each larger graph.

<a id="o16"></a>

### O16 Can finer labels recover objects without a denser prediction grid?

**Supported.** This is an assignment result with ground-truth masks.
Origin 691 projected 751,930 non-crowd objects from train22 into
640 × 640 inputs. At stride 8, 26,141 of 26,910 missed masks contained
no sampled center. A second slot per node recovered only 22 objects
under the original assignment. Most misses occurred before competition
for slots.

Origin 692 restricted each object to two eligible scales and kept two
slots per node. It sampled four subcenters to fill only empty cells.
The 80 × 80 grid retained all 725,020 original assignments and gained
19,588, reaching 744,608 versus 747,701 on a stride-4 grid. A four-bit
shape code recovered 73.70% of the gap in hits at IoU 0.75, below the
75% criterion. Keep the labels for geometry checks. Predicting ownership
from pixels, decoding box edges and measuring speed remain open.

<a id="o17"></a>

### O17 Can reduced precision alone spoil an ideal small box?

**Supported.** Of 16,720 objects with **both original sides 20–30
pixels**, the filled grid assigned 16,687. Origin 694 perturbed each
side of their exact boxes by ±d at input size 640. For at least 95%
of assigned boxes to reach IoU 0.90 under every sign combination,
d could reach only about 0.55 input pixels.

Origin 695 rounded the four absolute corners once and clipped them
to the image region. At 640, BF16 alone pushed **2,384 of 16,687**
boxes below IoU 0.90. FP16 retained all 16,687 even at IoU 0.95.
Use FP32 for decoded coordinates and overlap calculations in the next
test. These geometry checks measured neither model AP nor the effect
of lower precision inside the feature extractor.

<a id="o18"></a>

### O18 How much do width and training resolution each contribute?

**Supported.** Increasing width improved both training sizes. Raising
the training input from 512 to 640 also passed the screen for the
wider model L. Origin 693 trained eight detectors from scratch using
the smoothed control from [626](#o02). S has 2,997,964 parameters
and L has 9,866,644. Each cell below shows seeds 69301 and 69302
in that order. The suffix gives the **training** side in pixels.

| Model | AP | AP75 | Small AP | Minutes per epoch | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|
| S512 | 19.245 / 18.819 | 18.866 / 18.780 | 10.427 / 12.252 | 23.95 / 23.86 | 4,189 |
| S640 | 20.511 / 20.008 | 20.676 / 20.100 | 11.961 / 12.074 | 36.60 / 36.28 | 6,526 |
| L512 | 24.555 / 24.663 | 25.573 / 25.725 | 15.754 / 16.906 | 42.43 / 43.16 | 7,077 |
| L640 | 25.861 / 25.658 | 27.213 / 27.016 | 16.583 / 17.287 | 66.03 / 66.01 | 10,987 |

Each fit used 16 epochs on the same 104,337 [train22](#o15) images,
giving 1,669,392 presentations in 139,120 updates with batches of
12 and a final batch of nine per epoch. Each seed shared image order
and augmentation draws across all four fits. All evaluations used one
640² pass on the same 768 dev images, 80 classes, top 800, per-class
NMS at 0.55 and a global limit of 100. The eight trainers used 90.22
GPU hours in total. Studies 715 and 720 checked the analysis and
the eight final reports. The reports lacked the raw
detections and weights needed for independent rescoring. Dev22
remained unused for scoring.

The screen required at least +0.50 AP with no drop in AP75 or small
AP **on both seeds**. At 640, L gained 5.50 AP and 4.92 small AP
over S on average. L640 reached **25.759 AP**, up 1.15 AP and 0.60
small AP over L512 for 54.3% more time per epoch. S640 lost 0.178
small AP against S512 on the second seed. The two seeds disagree
on the sign of the width-by-resolution interaction. Increasing the
input also raised grid positions from 21,760 to 34,000 and changed
[assignment across feature levels](#o28).

At score 0.25, L640 averaged 1,120 fewer FP50 and 64.5 fewer TP50
than L512. At one FP50 per image on the dev curve, hits among the
126 objects with **both original sides 20–30 pixels** went from 36
to 39 and from 40 to 39. This narrower group differs from the COCO
small category, which uses annotated area.

<a id="o19"></a>

### O19 Can local box coordinates survive BF16 rounding?

**Supported.** Origin 696 used the box assignment rule of 693, which
covered all 16,720 targets with both sides 20–30 pixels on 11,582
train22 images. The [filled grid](#o17) covered a different subset.
At 640, rounding ideal local logits once to BF16 and decoding in FP32
retained IoU ≥ 0.95 for every target. Rounding local distances gave
the same count. Rounding absolute corners retained only 5,427 targets
at 640 and 5,439 at 512. Keep decoding and overlap arithmetic in
FP32. Mixed-precision training accuracy remains unknown.

<a id="o20"></a>

### O20 Can shifting crops reliably rescue a quarter of rarely seen targets?

**Contradicted.** Origin 697 replayed 13 augmented epochs per seed.
On the two plans, 219 and 209 targets had at most six positive appearances
at 640. Of the 46 rare in both plans, 38 lay within two pixels of an
image edge. Every included target got all four assigned cells.

Shifts preserving complete additional boxes in 698 rescued 47 targets
on each new plan against a minimum of 54. Allowing 75% visible area
for newly recovered boxes in 699 reduced the rare counts from 217 to
149 and 195 to 143, preserving each earlier positive's assigned cell
count. One earlier plan missed the criterion. Extending the rule to
small objects generally in 700 rescued 52 of 207 and 53 of 215 on
two more plans. The latter required 54. These are counts of training
opportunities. The effect on detection remains unmeasured.

<a id="o21"></a>

### O21 Does S at 1024 match the latency of L at 640?

**Contradicted.** Studies 701–702 used random weights on an Apple
M4 Max with MPS, FP32 and batch size one. Moving from 640 to 1024
multiplied convolution work and output volume by 2.56. Median paired
forward latency rose by factors of 1.58 for S and 1.85 for L. Both
S1024 and L640 took about 14 ms for the network alone.

From a synthetic 3840 × 2160 RGB frame already in memory to boxes,
the medians were **36.43 ms for S1024 and 30.06 ms for L640**.
The paired ratios of 1.215 and 1.216 in two runs exceeded the 10%
tolerance. Within each width, 640 to 1024 cost 1.459× for S and
1.606× for L on the full path. Video decoding, CUDA performance and
trained accuracy require separate measurements.

<a id="o22"></a>

### O22 Can skipping padding during candidate selection save time?

**Supported.** Restricting selection to eligible image positions
before taking the top 800 in 703 preserved their exact order and the
final detections on the tested inputs. On the [same setup](#o21),
paired RGB-to-box latency for S1024 on synthetic 4K fell by 6.58%
and 6.65% in a repeat. L640 saved 2.97%. Square images without
padding saw little change.

Skipping a second RGB conversion in 704 saved 1.93% on synthetic
4K, falling to 0.34% in the repeat, and about 3% on synthetic 8K.
It failed the adoption criteria. Keep the existing preprocessing.

<a id="o23"></a>

### O23 Does a 1024 input make tiny 8K objects consistently assignable?

**Contradicted.** Origin 705 varied position within a grid cell for
121 integer box shapes with both sides 20–30 pixels. A 20 × 20 box
in a 7680 × 4320 frame projects to 1.67 pixels at 640 and 2.67 at
1024. The fraction of positions allowing an ideal box at IoU ≥ 0.75
rose from 31.90% to 88.70%. For 4K it went from 99.88% to 100%.
The training rule could assign the 8K square at 1024 in only 37.11%
of positions. None of the 121 shapes reached 95% assignment coverage.

Center offsets and log sizes in 706 allowed all 6,969,600 simulated
single-target cases at 1024 versus 4,223,104 previously. With output
errors of ±0.03 on each component, the alternative lost robustness at
IoU 0.90 on the shared positions for the 20 × 20 square. In 707 the
apparent advantage of rescaling center offsets disappeared at equal
pixel error. These calculations bound geometry alone.

<a id="o24"></a>

### O24 Could same-class NMS conflicts involve 1% of the narrow group?

**Contradicted.** In 708, exact same-class boxes with mutual IoU
above 0.55 involved 63 of the [16,720 targets](#o19). Moving centers
by ±0.45 original pixels and multiplying sides by exp(±0.03) raised
this to 135. Each pair had 256 perturbations, counting conflicts only
if each box kept IoU ≥ 0.90 with its own label. Both counts fell below
168. Actual losses depend on candidate scores and competing detections.

<a id="o25"></a>

### O25 Does 1024 preserve a usable local cue at simulated 8K scale?

**Supported.** Studies 709–710 paired 1,024 small objects with nearby
regions free of annotated boxes in the same photos. They resampled
32 × 32 windows at 4K and 8K scale ratios. At simulated 8K, median
retained texture energy rose from 4.63% at 640 to 12.32% at 1024.
Background texture recovered too. Selecting by energy alone
gained 0.98 percentage points at 8K and 1.27 at 4K.

A linear classifier trained on paired differences used eight photo
folds, fitting on 896 pairs and testing on 128 each time. At 8K with
centered windows, accuracy rose from 79.05% to 84.05% (paired 95%
interval for the gain +3.79 to +6.27 points). The gain was 4.68 points
with six pixels of centering error. The 4K gain of 1.978 points missed
the two-point criterion. This task supplies two locations in advance.
Full-frame recall on native high-resolution scenes remains open.

<a id="o26"></a>

### O26 Does 1024 improve overall detection at one FP50 per image?

**Contradicted.** Origin 711 used two frozen [early controls](#o13)
from 680, both predating train22 revision 3. It compared saved 640
outputs with 1024 inference using the same top 800, NMS at 0.55 and
100 final detections. The reused test panel contained 4,606 images
and 32,852 objects, including 13,551 COCO small and 727 with both
sides 20–30 pixels. Counts use exactly 4,606 FP50 per row on the
test curve. AP uses the full output before applying this cutoff.

| Weights | Input | Small TP50 | All TP50 | 20–30 TP50 | AP |
|---|---:|---:|---:|---:|---:|
| C1 | 640 | 1,240 | 5,193 | 61 | 3.717 |
| C1 | 1024 | 1,580 | 4,896 | 53 | 2.729 |
| C2 | 640 | 1,221 | 5,155 | 60 | 3.568 |
| C2 | 1024 | 1,571 | 4,888 | 48 | 2.685 |

On average 1024 gained 345 small hits and lost 627 others. Origin
712 traced 2,437 gross losses of medium and large targets across
the two models. In 2,069 cases (84.90%) a correct-class box at IoU
≥ 0.50 survived in the top 100 but fell below the cutoff. Even a
label-assisted choice of one resolution per image preserving prior
hits would forgo 560 of the 1,281 new small hits. This diagnostic
does not establish the best input for [L](#o18) or native 4K video.

<a id="o27"></a>

### O27 Can a size correction to scores recover the losses at 1024?

**Contradicted.** Origin 713 added a multiple of log predicted box
size to each score logit on the [same outputs](#o26). Logistic
regression used 767 calibration images. Another 767 set thresholds
for a separate transfer test. At one FP50 per image on the test
curve the correction recovered 74.5 TP50 on average at 1024 but
cost 80 small hits. Relative to ordinary 640, corrected 1024 gained
265 small hits while losing 207.5 overall, 14 on the 20–30 group
and 0.912 AP.

Small AP rose with correction in all four model and input combinations.
Origin 714 held the original box-to-object matches fixed. The same
507 small hits fell below the common cutoff across combinations and
the same 441 under transferred thresholds. Reranking can improve AP
within a size group while moving detections out of the global budget.

<a id="o28"></a>

### O28 Does training resolution also change which levels learn each box?

**Supported.** In 716 a pass over 751,928 unaugmented train22 objects
found 179,821 whose distribution of positive cells across feature
levels differed between 512 and 640. The rule selects the first
level using the longer side at input scale. P512 kept the 512 raster
and scaled the thresholds from 56, 112 and 224 pixels to 44.8, 89.6
and 179.2. This changed levels for 145,570 objects while preserving
every object's positive count.

Relative to ordinary 640, the number of objects with different level
allocations fell to 35,328. Counting individual assignment slots,
mismatches fell from 641,504 to 63,082 (−90.17%). Only 16 of the
16,720 narrow targets changed levels at fixed 512. The effect on
trained accuracy remains open.

<a id="o29"></a>

### O29 Does weighting negatives by pixel count align the first update?

**Contradicted.** Origin 718 reset two L initializations before each
of 16 batches of 12 real images. Negative examples contributed about
55% more to classification bias gradients at L640 than at
[P512](#o28). Multiplying their weight at 640 by (512/640)² = 0.64
reduced the gradient difference by 94–97%.

Origin 719 measured the actual first FP32 AdamW update on the first
batch of each seed. Across all 9,866,644 parameters the distance to
the P512 update changed by −0.00075% and +0.00054%, far from the
required 10% reduction in both. With initially empty moments, the
adaptive term scales as `g / (abs(g) + epsilon)`. These two steps
give no evidence about later training or AP.

<a id="o30"></a>

### O30 Does matching level thresholds close the gap after 64 epochs?

**Inconclusive.** Origin 717 specified L512, P512 and L640 for each
of two seeds, plus S640 for one seed. Only the initial probe was
confirmed. No completed comparison or trained weights are available
for this record. The [16-epoch results](#o18) cannot answer this
question.

Study 722 tested export and reload on CPU with synthetic weights
and two synthetic images per configuration. All 1,400 output rows
matched bit for bit. With recomputed file hashes the loader accepted
altered category mappings and a changed tensor type. Checking the
embedded configuration caught swapped variants. Verify all three
when accepting an export. The fixture supplies no AP measurement.

<a id="o31"></a>

### O31 Can more 512 training followed by 640 beat 640 at equal pixel count?

**Pending.** Planned on 28 December, Origin 721 was training by
30 December. No final comparison had been verified by the cutoff.
Two paired seeds for L on train22 compare 32 epochs at 640 with
25 at 512 followed by 16 at 640.
Since 25 × 512² = 16 × 640², both process the same input pixel
count. The mixed schedule adds 939,033 presentations of existing
images and 28.125% more updates (356,495 versus 278,240). Learning
rate exposure and cumulative AdamW decay also differ. This compares
two complete schedules.

Using [693 timings](#o18), the estimates are 35.2 hours per fixed
fit and 35.3–35.6 hours per mixed fit on an RTX 3090. A three-step
CPU test reproduced batches, loss and model, optimizer and moving
average states across the switch after reload. It did not simulate
25 epochs of accumulated moments. The screen requires at
least +0.50 AP and no loss in AP75 or small AP on both pairs at
640 inference on the 768-image dev panel. No AP result is available.

<a id="o32"></a>

### O32 Can 1024 retain more source samples on unaugmented train22?

**Contradicted.** In 723 none of the 104,337 source images had a
recorded longer side above 640. For a source of size w × h resized
to u × v before cropping, `min(w,u) × min(h,v) / (w × h)` bounds
the fraction of independent source samples under separable linear
resizing. For the 16,720 narrow targets this bound increased in zero
cases when moving from 640 to 1024 on clean inputs.

Augmentation sometimes shrinks the view. Over 13 epochs, restricting
to uncut presentations assigned at both 512 and 640 gave 197,422
and 197,579 examples on the two plans. The mean bound rose by 14.64
and 14.74 percentage points from 512 to 640, then by 5.10 and 5.03
from 640 to 1024. The bound measures neither sharpness nor accuracy.
A test of extra detail in native high-resolution scenes needs source
images that contain it.
