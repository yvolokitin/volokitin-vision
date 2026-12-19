# Which box survives?

[Research](../research.md) · [Register](../hypotheses.md) · [Protocols](protocol.md) · [All questions](index.md#localization)

A detector can improve the average proposal and make the final detection worse. That
happened twice in this series. It changed what we measured. We started following the
highest-scoring box for each object, tracing its suppression, its votes and its final
coordinates. The distinction also explains why a gain at one overlap threshold can
vanish in COCO AP.

## Reading the evidence

These are **unpublished experiments**. Field numbers identify the internal studies
behind each summary. The underlying outputs and experimental models are unavailable for
external reproduction. Checks describe the original work on saved outputs or training
states unless a separate training repeat is specified.

- **Default test.** One M68 model, a single 640×640 input, 768 repeatedly used development images from COCO train2017, 5,382 non-crowd objects, 2,341 COCO small. M68 scored 46.95536 bbox AP on this split. Its 76,715 final detections form the reference for fixed-output studies. The decisions below use development or diagnostic samples.
- **How a box gets here.** The top 800 are cell and class pairs. Non-maximum suppression (NMS) removes overlapping competitors. At most 100 leaders remain across classes. Neighbors can still vote on coordinates. Strip refines sides and Match estimates confidence. Coverage asks whether any box reaches the specified intersection over union (IoU) for an object. One box can cover several objects. COCO matching assigns a detection once.
- **Comparisons.** AP differences use unrounded source values and are points on the 0–100 scale. Changes in rates use percentage points (pp). Brackets give paired 95% resampling intervals, usually from 1,000 draws of images at fixed weights. When two training runs are reported, their differences are averaged within each draw. These intervals omit variation across future training runs and repeated choices on dev.
- **Training budgets.** Steps are per model. The short continuation uses two orders of 1,024 images each, 256 updates at batch four and the matched plain continuation from Field 102. The longer continuation uses two lists of 2,048 images each and 512 updates at batch four with Field 195 controls. A replacement head usually trains on a fixed detector. Training sets of 6,144 frames recur across studies and may already be familiar to the backbone.
- **Decisions.** A positive contrast can answer a narrow question even when the variant fails the full criteria for advancement. The common minimum gain of 0.15 AP was one requirement among several, including comparisons with trained controls. Follow-up tests below describe what would change an interpretation.

## How much is geometry worth?

<a id="l01"></a>

### L01 Most strict misses have a localization component

**Supported.** In Field 120, 1,069 of 1,931 missed assignments at IoU 0.75 already had
the right class at 0.50 but lacked a precise box of any class. Only two had a suitable
same-class box assigned elsewhere. Fields 157 and 169 independently checked coverage and
assignment. Although 5,375 objects received training assignments, the dense predictions
had suitable geometry for only 4,504. This shifted attention to the coordinates produced
by assigned cells. Recheck the breakdown after changing the dense head.

| First loss among final misses at IoU 0.75 | All | Small |
|---|---:|---:|
| No accurate dense geometry | 871 | 691 |
| Correct pair outside top 800 | 371 | 235 |
| NMS | 532 | 311 |
| Output limit | 49 | 25 |
| Voting | 61 | 38 |
| Strip | 45 | 28 |
| **Total** | **1,929** | **1,328** |

The 1,929 independent misses differ from 1,931 unmatched objects because coverage allows
reuse. NMS initially lost 758 hits. Some returned after refinement, which explains the
smaller count of final misses attributed to NMS.

<a id="l02"></a>

### L02 A systematic size error should admit a simple correction

**Inconclusive.** Field 126 moved the 4,589 original matches at IoU 0.50 halfway toward
their labels in both center and size. Repeating COCO matching yielded +9.172 AP, 3.550
beyond the sum of the separate gains. This intervention requires ground truth. Small
matched boxes were 5.97% too wide on average, with 14.29% mean absolute width error.

Field 128 fitted a 24-group correction table to 40,793 matches from 6,144 training
frames. Against unmodified M68 the joint adjustment gave −0.00517 AP [−0.04181,
+0.07968]. Only 937 dev matches received a correction. The check rebuilt all 29,400 grid
values. Drop the table. Test image-conditioned corrections on both precise boxes and
near misses.

<a id="l03"></a>

### L03 More data should improve the two final heads

**Inconclusive.** Fields 125 and 130 kept the detector body fixed and retrained Strip
and Match. Each row represents a fitted model. The longer 24,576-image run is called
**L** and the full training-pool run **R** throughout this page.

| Training images | Strip steps | Match steps | Dev AP |
|---|---:|---:|---:|
| 6,144 | 1,280 | 3,600 | 46.96577 |
| 24,576 | 1,268 | 3,597 | 46.97059 |
| 24,576 (L) | 5,072 | 14,388 | 47.09465 |
| 115,753 (R) | 23,904 | 67,740 | 47.20545 |

At similar step counts the gain was +0.00482 AP. More steps on the larger set added
+0.12405. R exceeded M68 by +0.25009 [−0.02269, +0.48005], yet trailed L by 0.27801
AP75. Fields 129 and 138 crossed scores and boxes at fixed candidate identities.
Coordinates accounted for about −0.246 of that AP75 change, with intervals spanning
zero. The controls reproduced the saved detections. Keep R as a research reference. A
factorial repeat must separate data volume, steps, initialization and example order.

<a id="l04"></a>

### L04 Generalization losses should be concentrated in rare classes

**Inconclusive.** Field 133 compared eight familiar blocks of 768 images excluded from
M68 head training with dev. Mean AP was 60.86 versus 46.96. At scores above 0.25, the
mean confidence differed much less than the hit rate. Field 229 grouped categories by
frequency across 115,753 images. At IoU 0.50 the recall gap for the rarest 20 classes
was 0.81 pp *smaller* than for the commonest 20 [−6.55, +3.52]. Independent checks
reproduced both comparisons. Avoid frequency weighting on this evidence. Repeat on new
images matched for class, size and scene.

<a id="l05"></a>

### L05 The source of the recall gap depends on the IoU threshold

**Supported.** Field 239 standardized class and area across 6,144 familiar and 768 dev
images. At score above 0.25, missing geometry in the final list explained 7.89 of the
11.74 pp recall gap at IoU 0.75. Field 240 traced small objects without requiring the
right class. At IoU 0.50, selecting 800 pairs contributed 5.320 pp [3.700, 7.008] to a
9.126 pp coverage gap. At 0.75, dense geometry already accounted for 8.214 of 9.690 pp.
Checks reproduced the stage counts. Test ranking for loose matches and coordinate
quality for strict ones on a fresh split. This comparison cannot isolate exposure to
training from differences in scenes.

<a id="l06"></a>

### L06 Harder or unseen examples should calibrate Match

**Inconclusive.** Field 134 alternated original training views with views reduced to 60%
and restored. Relative to originals alone, Match gained +0.00859 AP [−0.06178,
+0.07987]. Field 135 used the Field 05 checkpoint at step 24,576 to separate familiar
images from images the backbone had yet to train on. The unseen group beat the seen
group by +0.03378 [−0.13837, +0.16788]. Both studies used 6,144 images per group, two
paired starts and 3,600 steps. The latter check repeated all four fits. Keep the
existing split. Repeat with a mature detector and a genuine holdout for training the
heads.

<a id="l07"></a>

### L07 The larger B2 model only needs its own heads

**Contradicted.** Field 218 fitted Strip and Match to each of two frozen B2 variants on
6,144 images using the Field 87 recipe, one seed and 1,216 Strip plus 3,600 Match steps.
Against transplanted M68 heads the mean change was +0.10977 AP [−0.13819, +0.49754]. The
stronger adapted variant from Field 60 still trailed M68 by 1.59205 AP [−2.72204,
−0.20291] despite +0.24688 small AP. A separate fitting pass reproduced the weights and
predictions. Keep M68. A full matched training schedule could change the result for B2.

## Learning to move a box

<a id="l08"></a>

### L08 Optimizing the voted box should beat losses on its members

**Contradicted.** Field 121 approximated voting with assigned positives during short
continuation. It gave −0.02352 AP [−0.16754, +0.10195] versus ordinary training. Field
155 then fixed M68 ranks and used up to eight actual voters in 40,821 training groups.
With two paired starts and 3,190 steps, a single loss on the combined correction lost
0.11969 AP [−0.23260, −0.01063] versus averaging member losses. Gradient and prediction
checks supported stopping this version. Test the complete groups with a loss that
protects accurate leaders.

<a id="l09"></a>

### L09 Opposite sides should constrain the center

**Inconclusive.** Field 123 exchanged side features after Strip on 40,793 pairs over 16
epochs. Against repeating the same side, the two runs gave +0.0331 AP [−0.0872,
+0.1204]. Repetition reduced effective capacity. Field 141 then held R sizes and scores
fixed and conditioned the center on the opposite edge. Across two runs of 4,488 steps on
764,540 pairs, the gain was +0.03035 [−0.00115, +0.06471]. Field 145 trained for the
minimum shift needed for containment. It beat 141 by +0.05092 but R by only +0.00644
[−0.02145, +0.02816]. The check reproduced all 141 fits. Keep R and test a
matched-capacity joint size and center model.

<a id="l10"></a>

### L10 Category and error direction should predict side bias

**Inconclusive.** With scores fixed, Field 127 added a category embedding to the L
correction. One paired fit over 162,126 matches and 5,072 steps gave +0.00074 AP
[−0.07656, +0.06804]. Field 140 replaced absolute error events with signed ones at fixed
R ranks. Two paired runs over 764,540 matches and 23,904 steps gave −0.00997 [−0.07229,
+0.04483]. The positive fraction changed from 70.62% to 17.29% along with the
thresholds. Output checks passed. Test direction again at matched event prevalence
before adding either input.

<a id="l11"></a>

### L11 Training on displaced crops should make corrections robust

**Contradicted.** Field 132 found no clear benefit from a spatial P2/P3 grid over
channel averages, −0.06959 AP [−0.16146, +0.00759]. Field 136 shifted half the training
examples by one grid cell. This taught a partial response to movement but cost 2.25449
AP [−2.53489, −1.96655] on normal centered inputs. For about 93% of shifted targets, at
least one edge exceeded the allowed movement. Field 139 replayed the corrections.
Thresholds 0.85–0.95 accounted for 83.5% of the loss.

Field 142 moved shift prediction to an auxiliary task, gaining +0.037 AP over its
control but losing 0.046 to M68. Both intervals crossed zero. These paired tests used
two starts, 40,793 training matches and 1,920 steps. Independent coordinate checks
support dropping direct displacement. Retry only with reachable shifts and explicit
tests for damage to precise boxes.

<a id="l12"></a>

### L12 Padding and interpolation need different normalization

**Inconclusive.** Field 143 conditioned 127 normalization layers on image fill. The gain
against M68 was +0.03457 AP [−0.20567, +0.35942]. Even +1.31673 on the 63 least-filled
examples had a negative lower bound. Field 147 replaced bilinear resizing with Lanczos.
Recalibration recovered the initial decline, leaving +0.02298 AP with an interval
spanning zero and −0.19335 small AP. Each used frozen weights and 1,024 calibration
frames. Checks replayed normalization or input tensors and scores. Keep bilinear
resizing and test a larger aspect-ratio-stratified sample.

<a id="l13"></a>

### L13 Local edge evidence should help before decoding

**Contradicted.** Field 137 added boundary evidence to 17 distance logits on P2–P5. With
short continuation the mean was −0.05973 AP [−0.15611, +0.02428]. Field 168 used local
edge maps on P2 and P3 and lost 0.14297 AP [−0.32831, −0.01295] and 0.35521 AP75 against
plain continuation. Checks covered gradients and final outputs. Stop this short
adaptation. A longer matched training schedule is needed to test learning the edge maps
from initialization.

<a id="l14"></a>

### L14 A better average proposal should produce a better winner

**Contradicted.** Field 150 verified the frozen pyramid cache. Field 151 fitted an 11×11
grid head before NMS on 806,264 proposal matches, two paired starts of 4,608 steps. Mask
supervision added +0.05609 AP [−0.04722, +0.18932] to the new head but the resulting
model lost 0.27764 to M68 [−0.49855, −0.05699].

Fields 152–154 explained the reversal. Relative to M68, mean IoU rose 0.03331 across
87,381 fixed pairs but fell 0.00492 [−0.00591, −0.00388] on the 4,803 original leaders.
Removing the final Strip coordinate correction still left a 0.24497 AP deficit. Separate
checks identified 180 rounding-sensitive labels among 97,557,944 mask samples. Their AP
effect is unknown. Require leader-level results alongside proposal means and retest with
exact boundary indexing.

<a id="l15"></a>

### L15 Silhouette supervision should improve dense geometry

**Inconclusive.** Fields 195–196 moved the auxiliary signal into longer continuation of
the shared pyramid. Silhouettes gave +0.11856 AP [−0.03962, +0.28969] versus ordinary
training and +0.04688 [−0.04901, +0.20141] versus filled rectangles. Across 5,382 dev
objects the two dense coverage differences at IoU 0.75 were −7 and +7 objects.
Independent counts reproduced the cancellation. Hold the change. Compare shape targets
over a full training schedule with the same rectangle control.

## Which candidate deserves priority?

<a id="l16"></a>

### L16 More spatial detail should improve confidence at fixed boxes

**Inconclusive.** Field 156 used the frozen mask predictions from 151 for scoring. At
3,600 steps it lost 0.11227 AP [−0.21385, +0.03094] versus providing offsets alone.
Fields 193–194 used feature similarity across edges after R. The gain over hiding the
profile was +0.00524 [−0.05638, +0.08602] after 3,000 steps. Fields 216–217 kept spatial
layout across four levels instead of averaging. After 3,600 steps the difference was
+0.02698, again spanning zero. These paired tests used two starts and 6,144 training
images. Checks replayed scoring. In 217, roughly 60,000 boxes changed rank per run but
only 20 images changed their first detection. Look for useful changes near the operating
threshold before expanding this scorer.

<a id="l17"></a>

### L17 Raw distance distributions should identify better voters

**Inconclusive.** In Field 144 almost half of 163,284 training sides had a neighbor at
least one pixel closer to the label. Field 158 let labels choose among up to 24
participants per R group. Selecting sides independently recovered 823 strict misses
versus 558 by selecting whole boxes at IoU 0.75. Enumeration checked 140 cases. Real
voters have to infer which side is better.

In Field 146 the full 17-bin distance distribution beat two neighboring bins with the
same mean by +0.0252 AP [−0.0039, +0.0520]. Fields 191–192 removed the voter limit.
Adding visual vectors to geometry and vote features gave −0.04003 [−0.08974, +0.00729].
Both tests used 40,821 training groups, two starts and 16 epochs. Checks restored the
votes. Keep the existing weights until a side-specific predictor can improve actual
leaders.

<a id="l18"></a>

### L18 Neighboring cell distributions should repair a weak center

**Inconclusive.** Fields 197–198 aligned distances from a 3×3 neighborhood on 459,518
assignments from 6,144 images. Against the center alone, adding 41 neighbor features
over two starts and 2,700 steps gave −0.06914 AP [−0.16809, +0.03136]. Field 200
reproduced the same reversal seen with masks. Across 87,381 fixed proposals, IoU gained
0.010440. Across 4,803 leaders it lost 0.000700 [−0.000991, −0.000413]. Checks rebuilt
all nonempty corrections. Drop this version and train on the leaders that will actually
survive.

<a id="l19"></a>

### L19 Better within-object ordering should help before NMS

**Inconclusive.** Two approaches used the short continuation to test different ways to
improve priority. Field 159 favored higher-IoU cells assigned to the same target, giving
−0.05566 AP [−0.17376, +0.01425]. Field 170 used agreement between classification and
regression features to shift all class logits in a cell. It gave −0.0533 AP [−0.1993,
+0.2649] and −0.2213 small AP. Checks covered the initial gradients and paired runs.
Keep ordinary training. Test whether a new loss actually changes order among close
same-object competitors before extending the schedule.

<a id="l20"></a>

### L20 Reordering detections within a class should capture ranking headroom

**Inconclusive.** Field 157 used the labels to reassign existing scores within each
image and class, gaining 5.907 AP in that diagnostic. Fields 160–161 trained on 64,253
groups from 24,576 images, two paired runs of 2,008 updates. Permuting scores among at
most eight same-class outputs with neighbor comparisons yielded +0.02202 AP [−0.03790,
+0.08011] over individual features and −0.04561 versus M68. A second fit reproduced all
four trajectories. Keep original scores. Evaluate where pairwise decisions can change
cross-image ranks as well as local order.

<a id="l21"></a>

### L21 Comparing a proposal with its strongest neighbor should select better boxes

**Contradicted.** Field 148 used 4.91 million proposals from 6,144 images to learn NMS
priority. Two 12,000-step fits with neighbor information improved on isolated inputs by
+0.04598 AP, yet trailed R by 0.04370. Field 184 then supplied true relative quality on
the top 800 M68 proposals. Changing priority alone gave +0.200 AP, vote weights +1.817
and both together +2.275. These are separate label-assisted interventions.

Fields 185–187 learned the joint change in two runs of 3,960 steps on the same training
pool. The paired scorer beat an individual scorer by +0.03825 [−0.01493, +0.11645] but
lost 0.15525 to M68 [−0.30243, −0.01871]. Only 274 and 270 of 4,091 important pairs
reversed as intended. A neighbor could itself defer to another box. Field 190 disabled
changes on those chains and recovered +0.1537 AP, leaving −0.0016 versus M68.
Independent matching reproduced the recovery. Compare each candidate directly with its
actual group leader next.

<a id="l22"></a>

### L22 NMS mainly loses neighboring objects

**Contradicted.** In the fixed M68 trace from Field 199, only 9 of 111 coverage losses
at IoU 0.50 fit the pattern of a winner covering another object while missing this one.
At 0.75, in 712 of 758 losses every accurate candidate was suppressed by a less accurate
box for the same object. Field 233 examined accurate unassigned neighbors for 202 final
misses with the right pair among 800. Suppression removed all such alternatives in 198
cases. A scalar NMS replay and independent counts support focusing on same-object
competition here. Test crowded scenes separately before ruling out softer suppression
there.

<a id="l23"></a>

### L23 Relieving background penalties should rescue good neighbors

**Inconclusive.** On 512 training images, Field 228 found that free nearby cells
reaching IoU 0.50 carried 21.98% of the absolute negative logit gradient. Field 231 used
longer continuation to reduce their penalty selectively. Against a general reduction the
gain was +0.09873 AP [−0.01930, +0.25610]. Against plain continuation it was +0.05694,
with 21 more true and 95 more false positives across both runs at scores above 0.25.
Count and training-state checks passed. Do not infer recall gains from gradient mass.
Test the selective loss at matched false positives per image.

<a id="l24"></a>

### L24 Match targets should decrease monotonically as IoU increases

**Contradicted.** Fields 235–236 examined 11,559,472 R outputs on 115,753 training
images. Among 811,404 detections with a counted hit, 41,612 had a valid zero followed by
a one. At a loose threshold another prediction can take an object. At a stricter
threshold it can fail, allowing a lower-ranked detection to match. Enforcing a prefix of
ones would force at least 72,921 incorrect bits. An independent count found only 94
errors if one interval of ones could start anywhere. Skip strict monotone training.
There is no AP result for that skipped model. Test geometry and competition separately.

<a id="l25"></a>

### L25 Predicting competition separately should recover the missing rank signal

**Inconclusive.** On the same R outputs, Field 237 multiplied the estimated
probabilities of a geometric hit and winning the match. Two fits of 67,740 steps per arm
changed AP by +0.01237 [−0.04140, +0.05982] against direct prediction. The sign differed
by seed. Field 238 replayed matching after changing from pre-Match order to R
confidence. Only 10,866 rows changed any target or ignore bit, for 12 net additional
hits across ten thresholds. Independent checks reproduced the training states and
assignments. Avoid a full relabeling cycle. Test independently generated ranks on cases
where the winning detection changes.

## How early must ranking change?

<a id="l26"></a>

### L26 Expanding the first shortlist should recover many small objects as final leaders

**Contradicted.** Field 244 increased the candidate pool from 800 to 2,048 on 6,144
training images. Small-object coverage before NMS rose by 747 of 18,538 targets at IoU
0.50. But Fields 241–242 showed why adding lower-ranked candidates alone rarely gives
new leaders. Of 250 small dev objects lost at the 800 cutoff by geometry alone, just six
were in images with space among the final 100. At 0.75 the count was 11 of 197. This
argument assumes unchanged priorities and coordinates. New votes could still move a box.

Field 246 required the right class. At IoU 0.75, 695 of 931 missed small objects lacked
accurate geometry anywhere in the dense output. Expanding to 2,048 recovered 113 before
NMS. The audited counts describe coverage. Test a new priority rule with the same final
limit and a separate control for voting.

<a id="l27"></a>

### L27 A confident class margin or neighbor agreement should guide early selection

**Inconclusive.** Field 242 found that for 148 of 244 small misses at IoU 0.50 on full
lists, a suitable cell lay within ln(4) logits of the last leader. Field 243 boosted
priority using the gap between the top two class logits. Applying it before the top 800
gave −0.01197 AP [−0.08271, +0.04509] versus introducing it at NMS and −0.05518 versus
M68.

Field 245 learned neighbor agreement on 2,048 pairs per training image, keeping 800 for
NMS. Two paired runs of 9,216 steps on 6,144 images gave +0.16835 AP [−0.01176,
+0.31028] versus hiding neighbor geometry, but −0.12889 versus M68. At scores above
0.25, 595 fewer false positives came with 149 fewer true positives on average. Field 247
kept the selected indices and restored M68 scores downstream, yielding +0.01098 AP
[−0.20337, +0.15995] versus M68. Checks reproduced the indices and votes. Keep selection
and score calibration separate in future tests.

## What does an edge look like?

<a id="l28"></a>

### L28 Color contrast should identify the best edge in a vote

**Inconclusive.** Fields 162–163 added 15 RGB measurements to the voter model of 146.
With 40,821 training groups, two starts and 2,560 steps, the gain over masking those
channels was +0.31094 AP75 but the change at IoU 0.85 was −0.218. Overall AP changed by
+0.00125 [−0.05955, +0.07987]. Simultaneous bands across ten thresholds covered zero
everywhere. Field 167 attenuated corrections by predicted size and gained only +0.00568
AP. The checks reproduced outputs and threshold effects. Keep the full IoU sweep and try
a distribution over locations instead.

<a id="l29"></a>

### L29 A color profile can improve a distribution over side locations

**Supported.** Field 164 scored 17 possible locations per side instead of weighting
whole votes. On 6,144 images and two starts of 16 epochs, color gave +0.06942 AP
[−0.02310, +0.14986] over masked channels. Fields 165–166 used a changed head on 764,540
matches from 115,753 images. In two paired 8,964-step fits, color added +0.09563
[+0.01940, +0.17356] to this control, but only +0.06711 [−0.02528, +0.15641] to R.
Independent checks covered the profiles and output files. Keep the signal for research.
Vary data volume at fixed architecture before attributing the difference to scale.

<a id="l30"></a>

### L30 Raw subcell detail should improve small-box geometry

**Inconclusive.** Field 149 restored nine RGB contrast features between quadrants in
short continuation. This gave −0.01163 AP [−0.05046, +0.03125] versus plain training.
Fields 182–183 read 40×40 RGB patches at 95,776 P2 training positions from 6,144 images.
In two paired 3,008-step runs, full pixels versus 4×4 block means gave −0.01529
[−0.09189, +0.03535]. Checks reproduced the crops. No assigned patch contained the
entire object for 2,745 of 12,971 objects. Test a learned early feature map with matched
coverage before adding raw pixels.

<a id="l31"></a>

### L31 Fine features survive suppression on the original P2 leaders

**Supported.** Fields 210–212 used stride-two features to move edges by up to 1.5 input
pixels before NMS. Compared with 2×2 pooling, two 3,008-step runs on 95,776 assignments
gave +0.04569 AP [−0.00866, +0.11894] and +0.17100 AP75. Mean IoU on 995 fixed P2
leaders rose 0.003987. On the 806 common to all variants it remained +0.003522
[+0.002198, +0.004939] after Strip. Replayed detections confirmed the effect in this
selected group. Test refinement after choosing leaders to see whether more objects
benefit.

<a id="l32"></a>

### L32 Early features can refine the final small boxes

**Supported.** Fields 213–215 used 100 locations per R box and changed only coordinates.
Two 8,964-step runs on 764,540 assignments compared stride two against pooled stride
four. The gain was +0.08428 AP [+0.01094, +0.17088]. Against R alone the gain was
+0.07856 [−0.01626, +0.18095], with +0.38418 small AP [+0.04929, +0.64161]. Among 1,731
already matched small objects, the fraction reaching 0.75 rose 1.878 pp versus R. Checks
reproduced the model states and fixed matches. Retain the fine features for a joint
test. The overall gain missed the threshold for advancing alone.

<a id="l33"></a>

### L33 Color and early features carry complementary edge information

**Supported.** Field 219 held R outputs fixed apart from coordinates. Each of three
heads used two initializations and 8,964 steps on 764,540 matches. The combined head
gained +0.07516 AP over color alone and +0.09000 over early features alone. Both lower
interval limits were positive. Its gain versus R was +0.14500 [+0.04025, +0.24688]. The
larger +0.39509 versus M68 includes R. All six fits passed state and output checks. Only
30 of 33 progression conditions passed. Keep the comparison intact and test
repeatability on new training orders without rounding up to the 0.15 threshold.

<a id="l34"></a>

### L34 Coupling opposite sides should improve boxes and estimate their quality

**Inconclusive.** Field 230 trained joint and additive logits on the same inputs as 219,
two starts of 8,964 steps. The joint version exceeded M68 by +0.43598 AP but its gain
over additive logits was +0.01274 [−0.04125, +0.06800]. The two parameterizations also
differ in effective capacity. Field 234 checked whether predicted spread could rank
3,567 matched detections. Agreement with the actual ordering improved by 2.11 pp [−0.20,
+4.33] over R confidence. About 94% of pairs concerned people. Independent enumeration
confirmed the calculation. Test a class-balanced sample and controls of equal rank
before using spread to set scores.

<a id="l35"></a>

### L35 Edge orientation should matter before suppression

**Supported.** Fields 248–249 sampled P2 from inside to outside each proposal. Against
symmetric averaging, preserving direction added +0.11174 AP [+0.02590, +0.21302] across
two 6,304-step fits on 806,264 matches. Against M68 the gain was +0.07667 [−0.11419,
+0.22960]. Symmetry also restricts effective capacity. Field 250 checked what an ideal
correction could reach. With labels, moving each side up to 10% of its dimension could
restore only 395 of 931 missed small objects in the top 800 at IoU 0.75. A separate
calculation checked 113,022 maxima. Test different proposals as well as direction before
increasing the correction range.

## What is transferable across scales?

<a id="l36"></a>

### L36 Tiny objects benefit only from extra source pixels

**Contradicted.** Fields 171 and 173 selected cells using known classes on 2,048
training images. For 1,613 assigned targets with square root of box area below 16 input
pixels, 439 reached IoU 0.75 at 640. Using child cells at 1280 brought the count to 624
whether the input came from the original photo or from enlarging the 640 view. The
latter gained 11.47 pp [9.33, 13.71]. The sets of hits could still differ. Independent
checks reproduced the cell choices. Test sampling density and receptive field
separately. In Field 172, distilling the 1280 distance distributions during short
continuation changed AP by −0.0260 [−0.1042, +0.0424] versus ordinary training.

<a id="l37"></a>

### L37 A high-resolution feature target should teach a more accurate P2 correction

**Inconclusive.** Fields 174–176 paired P2 at 640 with P3 at 1280 for 95,776 assignments
from 6,144 images. Two paired 3,008-step fits used the 640 view at inference. The
feature target beat direct regression by +0.09862 AP [+0.02772, +0.15448], but remained
0.08571 below M68. A separate probe on 2,048 images could already recover much of the
teacher information linearly from the input features.

Fields 179–180 replayed smaller corrections. Matching the scale of the direct
regressor's movements to the teacher-trained model reproduced 81.34% of their mean AP
difference. Only +0.0184 [−0.0515, +0.0672] remained. Independent scoring checks
confirmed the reduction. Use a matched displacement budget to distinguish information
transfer from a regularization effect.

<a id="l38"></a>

### L38 Shared weights make a second dense feature path inexpensive

**Contradicted.** Fields 177–178 reused the early layers at higher density on the same
640 input. A transformed first convolution matched explicit enlargement in numerical
checks. Just 4,608 new weights were needed. Yet across 24 alternating pairs with a
resident batch of four, median network time rose from 54.87 to 143.71 ms on the same MPS
backend. This timing excludes image loading, decoding, suppression and both final heads.
Short continuation changed AP by −0.02564 [−0.10372, +0.05163] versus plain training.
Independent evaluation reproduced the metrics. Drop the dense route. Test selective
reads at equal measured cost.

<a id="l39"></a>

### L39 Orientation or grid phase should explain a substantial share of error

**Inconclusive.** Fields 181 and 204 used 14,653 assigned leaders on 2,048 training
images, with known class and location. Averaging original and reflected distances raised
coverage at IoU 0.75 by 0.498 pp [0.265, 0.711] versus the mean of the views. On 2,971
interior P2 leaders, the difference between benefits of averaging over shifts of 4 and
32 pixels was +0.135 pp [−0.284, +0.568]. Checked assignments and counts fell short of
the 1 pp criteria. Keep these probes diagnostic. Test phase consistency across several
offsets with new data before adding an alignment layer.

<a id="l40"></a>

### L40 Small pasted objects should improve short adaptation

**Contradicted.** Fields 188–189 added 3,245 instances with short sides of 14, 20 or 26
input pixels during short continuation. Controls used no pastes or the same donors at
twice the linear size in the same locations. Small pastes lost 0.680 AP [−1.338, −0.123]
against no pastes. The difference versus large pastes was −0.268 [−0.741, +0.216]. Scale
also changed the number of positive cells. Independent checks covered assignments,
gradients and seven output streams. Stop this recipe. Test a lower paste rate with
matched positive counts before drawing conclusions about scale.

## Which learning signal is missing?

<a id="l41"></a>

### L41 Conflicting regression gradients are a major bottleneck

**Inconclusive.** Field 202 inspected 1,838,072 sides on 6,144 training frames. On a
weighted squared-gradient basis the opposing component of distribution focal loss (DFL)
removed only 0.1333% of the generalized IoU gradient projection. The net DFL
contribution was positive. Field 203 removed just the opposing component in the backward
pass. The longer continuation gave opposite signs across runs and +0.01491 AP [−0.09458,
+0.10375] on average. Derivative and metric checks supported stopping. Trace conflicts
earlier in training before changing the loss.

<a id="l42"></a>

### L42 Local features should predict how far to look

**Inconclusive.** Field 220 varied the spatial sampling step on P2–P4 according to
predicted box geometry. Against the same filter with a fixed one-cell step, longer
continuation gave +0.00219 AP [−0.14357, +0.10418]. Field 223 tested a different local
rule in two Exchange layers. Across 128 training images, alignment with the negative
gradient was 0.003740 lower than for a frame-average predictor [−0.012010, +0.004620] in
cosine units, resampling batches. Gradient checks covered eight images. Hold both rules.
Test object-conditioned context against an equally sized global predictor over more
batches.

<a id="l43"></a>

### L43 Perturbing the mix of pyramid levels should improve robustness

**Inconclusive.** Field 225 perturbed the two inputs of each of three top-down joins in
opposite directions during longer continuation. The control changed both in the same
direction with the same individual amplitudes. The difference was +0.09159 AP [−0.11208,
+0.33867]. Against unchanged M68 it was +0.03694 with −0.19600 small AP. Checks covered
the perturbations and training states. Do not adopt this schedule. Retest with balanced
small-object counts and more training orders.

<a id="l44"></a>

### L44 Cross-scale instance pairing should improve recognition at known positions

**Contradicted.** Fields 221–222 compared linear projections of P2 at 640 and P3 at 1280
on 12,971 assigned training objects. Five folds, two seeds and 24 epochs per fit gave 40
paired-view fits, all independently repeated. Matching the same instance trailed pairing
different objects of the same class by 0.173 pp [−0.303, −0.046] in top-1 at 640.
Against separate classifiers the change was +0.019 pp [−0.170, +0.204]. The separate
classifier fell from 89.746% on familiar images to 80.956% on 1,695 dev objects.

In Field 224, adding neighbors and parent features to a replacement classifier over
three seeds and 24 epochs still left a 2.242 pp deficit versus the original M68 head.
Keep that head. Test background discrimination and ranking before extrapolating from
known locations to AP.

<a id="l45"></a>

### L45 Features lost at the lateral projection should improve final classification

**Inconclusive.** Field 227 fitted linear probes on 2,048 images. On 5,958 known object
and level pairs, all backbone channels beat the subspace available to the lateral
projections by 4.330 pp [3.621, 5.072] in top-1 accuracy. Field 232 then added the
full-feature prediction to the *complete* detector head. Just one more pair became
correct, +0.01678 pp [0.00000, 0.05300].

Field 226 trained parallel branches for two runs of 512 updates on 2,048 images each.
Full versus restricted inputs yielded +0.00384 AP [−0.11662, +0.17502]. Independent
checks verified the probes and frozen backbone. Drop this bypass. Measure information
conditional on the other levels and the existing head before widening projections.

## Do local improvements transfer to full frames?

<a id="l46"></a>

### L46 Another window can validate a detection outside its assigned region

**Inconclusive.** Fields 122 and 124 used two repeatedly examined images with
approximate labels. The M68-based head used eight training windows, 320 updates and both
transfer directions. At evaluation, 35 windows of 1,024 pixels were resized to 640.
Additional boxes needed a second window with IoU at least 0.50 and score at least 0.05.
Against fixed training crops and center ownership, shifted training plus corroboration
met the target of two extra hits without more false positives at scores above 0.25 on
both initial seeds. Against shifted training alone, three extra hits cost 19 and 17
false positives. Neither new seed met the complete criterion. The matching checks cover
the same images. Require new scenes and comparable false alarm budgets.

<a id="l47"></a>

### L47 Overlapping tiles should improve final coordinates

**Inconclusive.** Field 201 let one candidate per neighboring tile vote on each retained
box without changing scores. On 77 reused 4K frames with 579 person targets, checks
replayed two saved Field 99 models with up to 500 merged detections. Person AP went from
6.52269 to 6.48218 on the earlier model and from 6.08337 to 6.08219 on M68. Four
partially annotated 8K frames cannot resolve the question. Keep the original merge. Test
independently labeled crowded scenes with more than one reliable observation per target.

<a id="l48"></a>

### L48 Narrower tiles can raise person AP on 4K

**Supported.** Fields 205–206 changed source tiles from 640 to 448 at the same 640
network input on those 77 frames. Overlap and box-size limits changed too. M68 gained
+1.274 person AP [+0.058, +2.706] in 1,000 clip resamples. At score above 0.25 and IoU
0.50 it gained 30 hits and 95 false positives. Calls per frame rose from 51 to 121. The
time ratio was unmeasured. Geometry and scoring checks passed. Reject deployment at this
cost. Compare against adaptive windows with equal calls and measured latency on new
flights.

<a id="l49"></a>

### L49 A single threshold should contain the extra false alarms

**Contradicted.** Field 207 calibrated on other sites. Across three held-out sites,
smaller tiles added 15 hits and removed four false alarms in total, yet false alarms
increased at two sites. Field 208 calibrated separately on 64 frames, matching 407 false
alarms. On the 77 evaluation frames, this left +20 hits and +55 false alarms. Field 209
independently traced the increase. At the original 0.25 threshold, boxes with IoU below
0.10 rose by 100, duplicates by only two. Avoid tuning suppression to this result. Test
hard background examples with per-site false alarm limits fixed before evaluation.
