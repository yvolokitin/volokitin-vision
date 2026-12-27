# VV Origin · Learning a detector from scratch

[Research](../research.md) · [Register](../hypotheses.md) · [Methods](protocol.md) · [All questions](index.md#origin)

**22–27 December 2026.** Origin asks how much a detector can learn
from RGB and box labels with random initialization. It has no released
weights or public inference adapter. Its first network was small enough
to check the same design under several training schedules. The
[width and resolution pilot](#o18) takes the resulting control closer
to the parameter budget for 1.0.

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
variants fell below the unchanged parent. Stop this insertion. Testing
weight sharing throughout training remains a different question.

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

**Pending.** Origin 693 scales the smoothed control from [626](#o02).
The first four fits entered training. No final comparison was available
at the cutoff.

| Model | Parameters | Training inputs | Evaluation input |
|---|---:|---|---|
| S | 2,997,964 | 512² and 640² | 640² |
| L | 9,866,644 | 512² and 640² | 640² |

Each fit starts from scratch on train22. Sixteen epochs give
1,669,392 image presentations in 139,120 updates with batches of 12
and a final batch of nine per epoch. Each seed shares image order and
augmentation parameters across the four fits. A second seed depends
on the remaining time in the 48-hour budget. Compare width within each
training resolution and resolution within each width. Equal epochs
leave compute unequal, so report time and memory as well.

The screen uses one pass on the usual **768 dev images**. A gain of at
least 0.50 AP with no drop in AP75 or small AP in the same comparison
on both seeds would justify an independent check. One seed gives a
descriptive result only. This pilot leaves dev22 untouched for scoring.
A 1024-pixel inference comparison on native high-resolution scenes
would answer a different question.
