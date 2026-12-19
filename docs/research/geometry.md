# Can the detector find more accurate boxes?

[Research](../research.md) · [Register](../hypotheses.md) · [How M68 was built](foundations.md) · [Selection and scoring](ranking.md) · [All questions](index.md#geometry)

**Internal evidence, 19 December 2026.** The tables and contrasts below
summarize the named study reports and their recorded checks. Raw caches,
training jobs and prototype weights are unavailable externally.
[Reading the measurements](protocol.md) explains the limits.

Unless specified, M is M68, one H640 input. P2 through P5 have strides
4 through 32. Small means COCO area. A phase is a location within a
stride. For a fixed box the fraction of thresholds passed is the fraction
of the ten COCO overlaps it reaches. That fraction ignores confidence
ordering and false positives. A train result uses train2017 images the
base may have seen, even when held out from the new component.
Probes below generally reuse saved features. A comparison without a
reported repeat or interval leaves that uncertainty unresolved.

## Choosing the right neighbors

<a id="g01"></a>

### G01 Can precise neighbors identify the same object?

**Inconclusive.** Field 377 routed messages through predicted box centers
instead of cell centers. In two train samples the share from the same
small target rose by 28.37 and 28.90 percentage points (pp), yet its
cross-level share fell by 6.67 and 6.62 pp among multilevel targets.
Field 383 changed normalization and scale selection. Across four slices
of 2,840–3,296 small objects, same-target cross-level share rose about
9.4 pp but overall same-target share dropped about two. These are message
fractions. Require a detection gain with matched routing controls.

<a id="g02"></a>

### G02 Can the model learn to average the right boxes?

**Inconclusive.** With true P2 assignments and category, Field 378
improved strict small-object hits by about 11 pp on each of 4,096 and
2,048 train images, conditional on multiple assignments. The assignment
itself reveals the center. In Field 379 the predicted-center version
lost 0.0601 AP [−0.1541, +0.0197] to M on 768 dev images despite beating
cell-centered selection by 0.0766. Substituting true centers in Field 380
recovered 971 strict hits among 11,197 small targets. In Field 381 a
learned membership map with per-side weights over up to 25 neighbors
lost 0.0881 AP versus M and 0.00454 versus the self-centered training
control on dev. Stop direct averaging. Require predicted groups to retain
the advantage without a known center.

<a id="g03"></a>

### G03 Does better mean center error imply more strict matches?

**Contradicted.** Fields 382 and 384 used 115,228 fit queries and 4,766
small control targets with known associations. Reading opposite regions
for 3,608 updates reduced mean center error by 0.148 input pixels versus
M but only 0.014 [−0.006, +0.035] versus the paired control. Strict hits
fell by 2.53 pp versus M. Changing the training criterion cleared seven
of thirteen conditions on the reused controls. Stop this version.
Measure overlap losses near thresholds together with average distance.

<a id="g04"></a>

### G04 Can a learned selector replace the leader of a group?

**Inconclusive.** Field 385 used labels to choose representatives on
6,144 train images. With suppression and a 100 limit before refinement
it gained 1,840 and lost 21 strict small matches among 18,538 targets.
Counters were independently replayed and the first 64 frames reconstructed.
Field 386 tested two ways of choosing competitors on 768 dev images.
The mean change was −0.00117 AP versus M and +0.00181 versus its control.
In Field 387 eight boundary alternatives trained on 6,105 leaders and
tested on 3,022 lowered the fraction of thresholds passed on small
targets by 0.144 pp [−0.282, −0.016] versus the original leader.
Leave leaders intact. Test separate boundary evidence before replacing
an entire proposal.

## What should each side predict?

<a id="g05"></a>

### G05 Are corners or coupled sides worth modeling jointly?

**Inconclusive.** Field 376 compared two joint 5 × 5 corner searches
with separable axes. Two starts, six epochs on 63,908 assignments and
31,868 check cells gave strict rates of 45.034% and 45.079% versus
45.078% and 44.940%. Field 388 used the other three sides to vote for
one edge. On 14,612 check queries after 29,660 fit queries it trailed
the control in both fits on the small-object threshold average.
Field 390 then matched the marginal distributions of individual sides.
Two sets of three heads at 1,392 updates gained only 0.0212 pp for joint
movement over the factorized control, with an interval spanning zero.
Retain the simpler prediction until a benefit survives real assignments.

<a id="g06"></a>

### G06 Can box corrections be ranked by their expected benefit?

**Inconclusive.** Field 374 bounded motion by two H640 pixels and 10%
of side length, then trained a second head on separate examples to
predict changes in matches. Across two starts and two 1,024-image train
checks, coordinates alone gained 0.060 and 0.067 AP. Adding the score
predictor changed these by −0.005 and +0.002. All four intervals crossed
zero. Over 97% of training responses had zero change. Independent scoring
and a constant-zero predictor check supported stopping the rank head.
Test geometry alone and explicitly sample events that can change a match.

<a id="g07"></a>

### G07 Does the position within the stride explain the residual?

**Contradicted.** Field 393 added sine and cosine terms with a four-pixel
period derived from predictions. In two fits the 888 targets with both
sides 20–30 px lost 0.6081 pp [−0.8667, −0.3436] in threshold pass rate
versus unchanged boxes. Even a label-based phase check was uncertain.
Stop this direct periodic correction. Test whether phase information
survives in the image features themselves.

<a id="g08"></a>

### G08 Does the shape of an edge distribution carry usable information?

**Supported.** Field 394 aligned neighboring edge distributions across
strides. Two matched triples trained 1,284 steps on 27,354 pairs and
tested 13,467 more, including 5,194 small. Full distributions beat the
minimum-width distribution with the same mean by 0.1454 pp
[0.0383, 0.2587] on small targets. Against symmetric spread the change
was only +0.0289 [−0.0450, +0.1066]. Independent refits confirmed a
signal below the required 0.15 pp against the first control. Stop this
variant. Require an end-to-end benefit over the spread-only control.

<a id="g09"></a>

### G09 Fixed pairs should capture the entire gain from refining boxes

**Contradicted.** Field 395 held classes and scores fixed and compared
voting alone to the Strip boundary refiner with Match disabled. On
204,548 outputs from 2,048 train images the small-target gain was 0.223 pp
on fixed pairs versus 0.532 with fresh matching. The 0.309 pp difference
[0.230, 0.390] survived an independent matching implementation.
In Field 396, penalizing redundant corrections for already covered targets
did not reliably improve AP. Across two triples trained 1,320 steps on
4,096 images, AP was 60.972 and 61.011 against 60.982 for M on 2,048
other train images, behind the first-match control both times.
Keep rematching for evaluation. Test the loss on new groups with high
competition before revisiting it.

<a id="g10"></a>

### G10 Is width and height the main source of localization error?

**Inconclusive.** Fields 397–398 started with a known grid location
and four background alternatives. Two starts at 304 updates used 4,096
fit and 2,048 check images. Adding aligned P3 to local P2 gave opposite
signs across starts on misses. Restoring excluded targets left 6,130
interior small objects. On 1,761 misses, inserting true dimensions helped
42.50–44.09 pp more than inserting the true center. But the location
already gave away the center to within half a stride.

Field 399 returned to actual M outputs on the same images. Of 2,147
small matches between 0.50 and 0.75 IoU, 544 were rescued only by fixing
size, 491 only by fixing center, 144 by either, and **968 by neither
alone**. Keep the two tasks coupled. Compare a learned joint correction
with independent axes on actual outputs.

<a id="g11"></a>

### G11 Can a head select a useful joint action?

**Inconclusive.** Fields 400–401 offered 81 combinations of shift and
scale. With labels, 1,082 of those 2,147 pairs could reach 0.75,
345 requiring both center and size changes. On 2,048 train images two
fits of the joint predictor gained 0.0127 AP [−0.0678, +0.1065] over M
and lost 0.0129 versus independent predictions. The oracle can choose
after seeing the answer. Stop this head. Test a learned option to keep
the original box when evidence is weak.

## Why adding a candidate could hurt

<a id="g12"></a>

### G12 Can one cell supply the horizontal sides and another the vertical ones?

**Supported.** For geometric availability only. Field 403 tested all
34,000 cells on 6,144 train images. Of 3,916 small targets with no
individual box at IoU 0.75, a label-guided combination covered 1,257.
It beat two constrained controls by 6.563 and 3.703 pp. No class or
ranking requirement entered this test. Move to predicted selection and
protect existing answers.

<a id="g13"></a>

### G13 Can a duplicate safely donate its slot?

**Inconclusive.** Fields 404–407 tested two fits on 2,048 train images.
The first eligible box improved but coverage fell 0.904 pp. Every checked
first-box gain was on a target already covered elsewhere. Preserving the
anchor reversed the coverage change to +0.234 pp [0.043, 0.415] versus
M. Of 1,277 targets without strict geometry, binding a replacement to the
original anchor lost 316 opportunities. Reassigning slots at a fixed 800
gave +0.301 pp versus M, +0.067 [−0.100, +0.234] versus a local control
and −0.209 versus another allocation. Require survival through voting.

<a id="g14"></a>

### G14 Do better proposals remain better after suppression?

**Contradicted.** Fields 408–411 replayed the same 2,048 images.
Of 33 and 30 new small targets before suppression, only 11 and seven
survived suppression and the 100 cap. Equal scores changed who won.
Resolving ties still left a 0.845 pp deficit after voting for the tested
transfer rule. Crossing original and changed winners with original and
changed voters showed that restoring the original voters erased most
of the loss. Independent checks reconstructed subsets and all aggregate
decisions. Even with label-assisted preservation, 83 of 85 distinct
additions already had coarse localization. Stop rearranging the list.
Test better geometry before the cut and preserve the original vote pool.

## From visible contours to learned corrections

<a id="g15"></a>

### G15 Should sampling follow the predicted object scale?

**Supported.** For encountering a silhouette. Fields 413–415 compared
three lines at fixed offsets, offsets tied to box position and offsets
at three eighths of predicted side length from the cell. On 4,096
additional train images, scale alone put mask support near all four true
edges for 5,235 of 8,270 P2 assignments versus 4,618 for the fixed rule,
+7.46 pp [6.22, 8.69]. In a separate group defined by eligible P2 proposals,
the fixed eight-pixel alternative led 284 to 266 among 573 targets with
both sides 20–30 px. Require pixels alone to
predict a correction without the true boundary band.

<a id="g16"></a>

### G16 Does that silhouette result predict RGB regression?

**Contradicted.** Field 416 trained seven variants twice with 8,709 fit
and 4,247 check pairs. Scale-based RGB sampling lost 0.789 pp
[−1.433, −0.186] at IoU 0.75 to geometry alone. Fields 417–418 then
processed 191,192 P2 candidates before suppression on 768 dev images.
The geometry control gained 0.200 AP75 but lost 0.0607 points on average
at the other nine thresholds. Both fits lost overall AP. Stop the
correction. Check the full IoU curve and fixed-error counts in the next
boundary experiment.

<a id="g17"></a>

### G17 Can a one-pixel student keep the extra-pass gain?

**Inconclusive.** Field 445 retained the M68 order and scores on 1,024
train images. Restricting the S313 teacher to P2/P3 and one pixel of
motion kept +0.31268 of +0.41482 AP on average. Field 446 trained a
16,320-parameter single-pass head on 512 images and checked 256 others.
Five variants, two starts and 168 steps each separated raw versus smoothed
RGB, teacher labels and the correction multiplier. The proposed student
gained 0.0330 AP and 0.2173 small AP versus M but lost 0.0740 AP75,
declining on both starts. Counts for 55 targets in the 20–30 group
were unchanged at 256 false positives. Stop the long run. Test an
explicit option to decline a harmful shift on a new sample.

[Next, ranking and the top 800](ranking.md) · [Training controls](controls.md)
