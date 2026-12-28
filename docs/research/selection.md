# Which box survives?

[Research](../research.md) · [Register](../hypotheses.md) · [Earlier ranking experiments](ranking.md) · [All questions](index.md#selection)

**20–28 December 2026.** A detector can have a good box and still miss
the object. The location may lose its place among the top 800, lose
to a neighbor in non-maximum suppression (NMS), fall outside the final
100 or score below the user's threshold. This chapter follows those
decisions from M68 to E60 and a separate query decoder.

These are internal experiments. Unless specified, the models use one
640 × 640 image. Dev means 768 COCO train2017 images. A result on a
reused training panel measures a mechanism on familiar photographs.
Label-assisted choices are upper bounds for the specified operation.
An interval over images measures sampling variability with fixed fits.
[Data and selection](protocol.md#data-and-selection) explains the limits.

## What the features know

<a id="d01"></a>

### D01 Can a better local feature loss predict better final detections?

**Contradicted.** Fields 472–476 tested transfer from a higher-resolution
view, the identity of the source object and how adjacent coarse features
reach the fine grid. Instance and context controls failed their transfer
criteria. Field 474 added 588 coefficients per variant. The corrected
count is **5,904,360** for the dense network and **5,961,163** including
Strip and Match. Counting four alternatives together overstated the
dense size by 1,764.

Field 475 compared separate classification and box filters to a shared
one. The shared filter reduced training loss. With the full M68 decoder
on dev in 476 it gained 0.124 AP75 but lost 0.038 overall AP. The
overall interval included zero. Require a detection-level improvement
before expanding the filter.

<a id="d02"></a>

### D02 Can the most confident neighbor replace the winning box?

**Contradicted.** Fields 477–479 related confidence to visible coverage.
Removing the coverage contribution hurt selection. In 480, among
label-matched pairs on the two finest levels, the winner after voting
and Strip averaged 0.01124 less IoU than the suppressed candidate.
The fraction reaching IoU 0.75 differed by −3.10 percentage points.
The labeling rule selects unusual pairs.

Downweighting the winner in 481 gained just 0.01745 AP on 2,048
familiar images. In 482 a label-assisted choice among four options,
including keeping the original, gained 1.834 AP on average. Choosing
the most confident eligible neighbor lost 0.384. A learned choice
after Strip in 483 lost 0.045 [−0.088, −0.008] on two train2017
panels. Keep the original unless a label-free choice succeeds.

<a id="d03"></a>

### D03 Can a detector use context sensitivity to identify false alarms?

**Inconclusive.** Field 484 kept 170 isolated objects with both source
sides 20–30 px in place. Replacing a surrounding ring reduced M68 hits
from 155 to 132 at IoU 0.50 and score 0.25. Tests 485–487 changed
context, reflection and translation. Some differences were already
visible in class scores before the top 800, but they failed to separate
hits from background consistently. A single-pass proxy in 488 changed
AP by −0.00269 across two training panels. A future test must generalize
to unseen backgrounds while keeping the same objects.

<a id="d04"></a>

### D04 Does preserving local contrast beat matched continuation?

**Inconclusive.** After fixed smoothing failed in 489, Field 490 added
a projection at stride four. H used absolute horizontal, vertical and
diagonal Haar differences. L used signed differences at identical
parameter cost. C continued M68. All shared inputs within each of two
seeds. The 2,048-step check allowed continuation. After 8,192 steps
per fit, batch four, the six runs passed only five of 15 criteria.

| Dev comparison | Mean AP change | Paired 95% image interval | Small AP change |
|---|---:|---:|---:|
| H − frozen M68 | +0.5062 | [+0.0552, +1.0244] | +0.5366 |
| H − C | −0.0118 | [−0.2188, +0.1860] | −0.1197 |
| H − L | −0.0584 | [−0.2445, +0.0854] | −0.3437 |

The final Field 501 audit tracked the same 5,382 labels at IoU 0.75
and one FP per image. H gained 16 and 33 IDs over C in the two fits,
losing 18 and 22. Just one new ID repeated. Field 503 revisited how
context competes with detail. Stop this intervention. A future design
should recover the same difficult objects across fits.

<a id="d05"></a>

### D05 Does a cross-category direction solve object versus background ranking?

**Inconclusive.** In 495 weighting attention by the visible area of
each key changed dev AP by −0.1002 [−0.2284, +0.0328]. Field 496
found that an ordinary gradient step beat a projected update. Field
497 then estimated a feature direction using other categories. On
493 difficult pairs from 56 categories the mean category accuracy
was 85.22%. The harder test was changing the actual classifier.

In 498, modifying the P2 and P3 classifiers with no extra parameters
gained **0.0442 AP** [+0.0047, +0.0911], the mean of two changes on
1,024 training images each. Even the upper bound missed +0.10.
Fields 499–500 estimated the contribution from scores alone at
+0.0021 AP with exact coordinate matches and +0.0179 allowing unique
matches at IoU ≥ 0.95. Both intervals crossed zero. Do not assign
the entire change to confidence.

## Scoring and supervision in E60

<a id="d06"></a>

### D06 Do new classifier targets beat ordinary continuation consistently?

**Inconclusive.** In Fields 509–510, two matched seeds per comparison
received five epochs, 138,260 updates per arm. Dev AP changes are
relative to continuation on the same stream. The IoU classification
target gained 0.313 AP, but its second small-AP change was −0.381,
below the −0.35 limit. Phase transfer gained 0.232, both together
0.150. Hard-background training lost 0.146, ranking lost 0.239
and combining those two lost 0.128.

Fields 537–538 ran four new paired seeds per comparison for five epochs
on 110,607 eligible training images. The late heads stayed frozen.

| Study | Change to dense training | Mean dev Δ AP |
|---|---|---:|
| 537 | IoU target | +0.0578 |
| 537 | Reweight positions inside the object | +0.0389 |
| 537 | Both | +0.1178 |
| 538 | Nine fixed samples | +0.0419 |
| 538 | Sample inside the predicted box | +0.1105 |
| 538 | Sample the boundary | +0.0348 |

None cleared all paired and quality checks. In particular the combined
537 variant failed AP75 on the first seed. No confirm or val result
followed. A redesigned score would also have to test how its scale
interacts with voting and Match.

<a id="d07"></a>

### D07 Can E60 absorb the extra information in M68 scores?

**Contradicted.** Fields 514–517 separated image geometry, score and
agreement with M68. Reweighting fixed E60 boxes using a second model
gained 0.6548 dev AP [+0.3575, +0.8994] over E60 in 516. It requires
both sets of predictions. Field 518 trained a single-model substitute.
Mean dev AP fell from 48.1940 to 48.0267. The change was −0.1673
[−0.2958, −0.0398]. Field 519 identified 9,386 candidate pairs across
600 dev images but the paired transfer in 520 scored 47.9368.
Stop these two approximations. The two-model number stays outside
the single-pass comparison.

<a id="d08"></a>

### D08 Would a higher score solve most strict localization failures?

**Contradicted.** Fields 515 and 521 found 36 of 126 dev objects with
both sides 20–30 px at IoU 0.75 and one FP per image. Another 38 had
a correct-class box in the final list below the cutoff. The other
misses require more than increasing a final score.

Among 768 false positives across sizes at strict IoU, 357 were hits
at IoU 0.50 in Field 522. Correcting just their size with the true
dimensions moved 126 past 0.75 in 525. Correcting only their center
moved 88. The 10.64 percentage-point gap had an image interval of
[+4.18, +17.05]. Fields 523–531 tested hidden features, profiles along
edges and alternative geometries. One RGB comparison stopped for lack
of pairs. A useful proxy must improve recall after matching while
preserving the predictions that were already correct.

<a id="d09"></a>

### D09 Does separate calibration rescue a new scoring head?

**Inconclusive.** In 532, recalibrating three size ranges recovered 15
and 52 small matches across two runs at IoU 0.75 and one FP per image.
It passed only five of 15 continuation checks. Fields 533–536 located
changed pairs below the threshold and compared training near the
cutoff with uniform training. In 535 separate thresholds fitted on
7,168 other images passed eight point-estimate checks but none of six
interval checks. Fields 549–551 varied how shared features were updated.
Keep a separate transfer experiment, as in [Field49](preview.md#e07).

## Where a larger candidate pool helps

<a id="d10"></a>

### D10 Can suppression losses be repaired by moving boxes alone?

**Contradicted.** With access to labels, Fields 558–560 asked what
the retained slots could represent. Of 342 suppression misses, 124
could be recovered at the original scores. Allowing a score adjustment
raised that number to 205. The first count falls short of half, the
second exceeds it. Neither is an inference rule.

In 561–565, exposing suppressed neighbors and changing ranking recovered
some strict matches. Duplicate penalties then grew. In 565 duplicates
cost 0.5190 AP50 for E60 and 0.7720 and 0.7688 in two runs of the
modified head. Mean AP50 fell 0.2083. Fields 566–568 assigned a unique
positive to reduce duplicates. This recovered part of the AP50 loss
without reaching the original E60. Compare both IoU levels in future
ranking tests.

<a id="d11"></a>

### D11 Do edge features recover the precision available with true labels?

**Contradicted.** Field 569 tested contrast at the sides. After the
geometry upper bound in 570, Field 571 trained a directional correction.
On 11,264 reused train2017 images it lost 0.0639 AP and 0.2180 small
AP on average. Of 1,560 objects with both sides 20–30 px, the two runs
found 656 and 664 at IoU 0.75 and one FP per image, against 667.
A separate ID audit in 572 held the score cutoff fixed. The two
runs gained 10 and 12 objects but lost 21 and 15. False positives
totaled 11,267 and 11,271, compared with 11,264 for E60.

Fields 587–590 revisited choosing coordinates within a group of
suppressed candidates. The rule in 589 gained 76 strict hits overall
but only three on the 20–30 px subset [−2, +9]. A more conservative
rule also rejected beneficial edits. Test any new selector against
leaving the original coordinates intact.

<a id="d12"></a>

### D12 Does choosing the final 100 after Match improve the operating point?

**Inconclusive.** Rank21 first saw +0.10878 diagnostic AP in a
post-hoc comparison on 160 train images. Fields 585–586 also found
usable proposals beyond the first 100. In 586 a JPEG test went from
17 to 26 hits while false detections rose from 309 to 345. Fields
613–616 found an upper bound even when labels could choose the ranking.
In 616 nine classes could not reach the v0.4.0 hit count from the
available final boxes.

Field 617 replayed the same top 800 on 1,536 familiar train2017
images, using the usual COCO limits of 1, 10 and 100. Each variant
**emitted 100 at most**. B and L both recomputed voting, Strip and
Match for up to 300 survivors. B retained the original first 100,
L selected the highest Match scores.

| Path | Diagnostic AP | Hits at 0.25 | FP at 0.25 | Hits at 0.50 | FP at 0.50 |
|---|---:|---:|---:|---:|---:|
| C, process 100 | 63.9466 | 9,069 | 3,189 | 7,775 | 745 |
| B, process 300 and keep NMS order for selection | 63.9216 | 9,061 | 3,185 | 7,775 | 743 |
| L, process 300 and choose after Match | 64.0588 | 9,071 | 3,205 | 7,778 | 739 |

At IoU 0.50 and score 0.25, L added 13 IDs and lost 11, including one
previously detected 20–30 px target. It gained 0.11222 AP over C and
0.13717 over B, yet passed only three of six checks. This panel was
already used to choose the direction. No separate dev test or p95
measurement supports adopting the change.

<a id="d13"></a>

### D13 Would retaining the higher of the raw and refined scores restore recall?

**Contradicted.** Field 620 examined 1,038 IDs lost to v0.4.0 on the
same 1,536 photographs at score 0.25. Of 932 with a suitable proposal
in the first 800, 774 ultimately failed the cutoff. Taking the maximum
of the raw and Match scores recovered 546 previously lost IDs but added
8,389 false positives. At the same 3,189 false positives it gave
8,978 hits versus 9,069 for E60. Stop that replacement. Keep separate
counts for old IDs recovered and net change across all IDs.

## Architecture and teacher tests

<a id="d14"></a>

### D14 Does reading the predicted region beat a fixed window before selection?

**Contradicted.** Field 618 found 434 M68 targets with suitable
geometry at IoU 0.75 but no correct pair among the top 800. Of those,
304 were accessible to a proposed score change. Field 619 compared
reading quadrants of a predicted box with reading a fixed 6 × 6 region
using identical layers, 9,999,919 parameters each. These are feature
regions within a single view. [Original-image crops](views.md#v06)
are a separate intervention.

Four paired seeds ran one epoch each, 27,652 updates at batch four
over 110,607 eligible images. On 768 dev images the predicted region
scored 47.5124 AP against 47.5940 for the fixed region, 47.5438 for
continued M68 and 48.0543 for continued E60. It lost three of four
pairs to the fixed control. The mean changes were −0.0815 AP against
that control and −0.5418 against continued E60. Stop the short recipe.
A longer schedule would need a new matched control.

<a id="d15"></a>

### D15 Does an external teacher add local ranking information?

**Inconclusive.** D280-E0 used a 12-fold linear probe on 5,873
previously seen training images. In 662 within-image pairs from 480
scenes and 55 categories, M68 features reached 61.63% ordering accuracy
against 56.65% from the raw score. Adding DINOv2-B/14 features at
280 gave 60.73%, a paired change of −0.91 percentage points
[−3.23, +1.39]. Even the upper bound missed the required +2.0.
The probe rejected this transfer pilot before detector training.

At 560 the exploratory change was +1.21 points [−1.67, +4.08]
on the native feature grid. Opposite results at two feature levels
leave a resolution hypothesis open. Pair ordering cannot establish a
COCO AP gain. A larger teacher trained on COCO and an E60 teacher
labeling extra images are separate proposals. A valid test must
name the added data, compare an equally trained student and keep
teacher and student outside the evaluation scenes.

<a id="d16"></a>

### D16 Does communication among 300 queries improve the decoder?

**Supported.** The Q300 study froze M68, masked padding before choosing
300 centers and trained a decoder with attention between queries (Q)
or without it (C). Both emitted a global top 100 without NMS. Of
7,650,651 parameters, 1,746,879 were trainable. Both arms trained on
the 110,607-image pool. On 768 dev images the seven matched ten-epoch
fits gave **44.678 → 45.655 AP**, a gain of 0.977. AP75 gained 0.973.
Both improved in all seven pairs. Small AP gained 0.089 in the mean
but small AR lost 0.367. On 72 technical backgrounds at 0.25 the mean
false detection count rose from 633 to 705.

At epochs one, three and ten the AP gap narrowed from +2.666 to +1.648
to +0.977. A separate 30-epoch schedule used seven new matched pairs.
The early comparison at epoch ten covered only the first three pairs
(+0.941 AP and −0.383 small AR). The final comparison includes all
seven pairs at epoch 30, with 829,560 updates per model.

| At epoch 30, mean over seven seeds | C | Q | Q − C | Pairs with Q higher |
|---|---:|---:|---:|---:|
| Dev AP | 44.845 | 45.760 | +0.915 | 7 |
| AP75 | 48.387 | 49.285 | +0.898 | 7 |
| Small AP | 27.251 | 27.130 | −0.121 | 5 |
| Small AR | 39.590 | 38.954 | −0.636 | 0 |
| AR100 | 60.338 | 59.560 | −0.778 | 1 |
| FP on 72 technical backgrounds at 0.50 | 29.71 | 66.57 | +36.86 | 7 |

Interaction improved AP in every pair at both horizons. At 30 epochs
it also reduced small-object recall and raised false alarms at 0.50
in every pair. A separate 60-epoch trial produced three matched pairs
at epoch ten (+1.060 AP) and no complete final pair. The reported AP
comes from saved evaluation summaries. The comparison with the
[complete parent detector](#d18) answers a different question.

<a id="d17"></a>

### D17 Can a larger in-house teacher improve a compact student trained from scratch?

**Planned.** The architecture review proposed a small pilot with a
roughly 3M-parameter student at 512 for 72 epochs, followed by a
separate test of a model up to 10M at 640 for 100 epochs. The first
would test whether a teacher trained on the same permitted COCO images
can add a useful learning signal. It cannot certify the larger student's
quality. Measure the variation and cost of plain training first.

Pair data order, augmentation, initialization and the number of student
updates. Report teacher training and inference costs separately.
Adding unlabeled photographs changes the training data and needs a
separate control. The proposal has no measured AP gain. [Origin
693](origin.md#o18) varies width and training resolution without a teacher.

<a id="d18"></a>

### D18 Does the Q300 decoder beat the full M68 detector?

**Contradicted.** The control in [D16](#d16) also replaced M68's
decoder. To judge whether the replacement itself helped, we compared
the final Q models with complete M68, including its original voting
and refinement heads. Two M68 evaluations agreed on the same 768 dev
images. The comparison checked the annotation and parent checkpoint
hashes. It used every finished Q fit.

| Detector | AP | AP75 | Small AR | AR100 |
|---|---:|---:|---:|---:|
| Full M68 | 46.941 | 49.899 | 43.227 | 62.617 |
| Q, ten epochs, seven-fit mean | 45.655 | 49.299 | 39.297 | 60.061 |
| Q, 30 epochs, seven-fit mean | 45.760 | 49.285 | 38.954 | 59.560 |

All 14 Q fits trailed full M68 on all four metrics. The mean gap
after 30 epochs was −1.181 AP and −4.273 small AR. The runs used
different devices and TF32 settings. Comparing the stored scores
cannot determine the effect of those differences or establish a
latency advantage.

Defer further training of this decoder. A useful next test would
compare all seven frozen 30-epoch Q fits with both plain M68 plus
NMS and full M68 on one device, with identical FP32 settings and
input order. Record AP, small AR and batch-one p50 and p95 from
decoded RGB to final boxes.
