# Which detections get through?

[Research](../research.md) · [Register](../hypotheses.md) · [Geometry](geometry.md) · [Training controls](controls.md) · [All questions](index.md#ranking)

**Internal evidence, 19 December 2026.** The measurements below are
extracts from the named studies. Their underlying detector outputs are
unreleased. Unless specified, the reference M is M68 on one H640 input.
Train means diagnostics on COCO train2017, often familiar to M68. Dev
means the 768-image development split. See [protocols](protocol.md).

Think of a box whose correct class ranks first at its location. It still
has to outrank enough other location–class pairs across the entire image
to enter the first 800. Another box may suppress it, or receive its vote
and move. The selected box may move again under Strip, and Match may
change its final score. To find the failure we need the identity of the
box and object at each step. A count alone can hide substitutions.

## Where is the gap?

<a id="r01"></a>

### R01 Is the final scorer alone responsible for the train-to-dev gap?

**Contradicted.** Field 402 compared 2,048 train and 768 dev images,
weighting 126 shared groups by class, short side and object count. This
retained 5,294 and 2,136 small objects. The table gives the train advantage
in correct-class coverage in percentage points (pp), with additional
diagnostics inside the first 2,048 ranked pairs.

| Stage | IoU ≥ 0.50 | IoU ≥ 0.75 |
|---|---:|---:|
| Geometry irrespective of class within 2,048 | +5.585 | +9.179 |
| With class and the cut to 800 | +8.597 | +10.693 |
| After the final 100 and score filter 0.25 | +14.158 | +10.550 |

The strict gap already existed at 800 [6.809, 14.463]. Coverage can reuse
a box. This comparison does not locate a cause or measure AP. Contrast
the [one-to-one analysis](transfer.md) in Fields 346–352. Repeat on new
images with full dense outputs to separate missing geometry from the
earlier 2,048 cut.

<a id="r02"></a>

### R02 Is there more scope in background rejection than box refinement?

**Inconclusive.** An independent development analysis reprocessed
76,715 saved M68 detections. Removing distant background by ground truth
added 2.865 AP [2.358, 3.597]. Moving each edge of already matched small
objects toward truth by up to one input pixel added 2.789 [2.441, 3.250].
The small subset here used annotation area strictly below 1,024.
These are different label-assisted transformations with overlapping
intervals. Neither gives a deployable gain and they cannot be added.
Keep both tests. Compare learned counterparts against continuation.

<a id="r03"></a>

### R03 Is the global limit of 100 hiding several points of AP?

**Contradicted.** Field 451 went back to the stored first 800 pairs on
dev. The usual stream had already been cut before voting. With class-wise
NMS at 0.55 the same frozen weights yielded the following measurements.

| Winners refined | Global outputs | AP | AR100 | Small TP75 at 768 FP | Both sides 20–30 px TP75 |
|---:|---:|---:|---:|---:|---:|
| 100 | 100 | 46.9554 | 62.6546 | 499 | 33 |
| 300 | 100 | 47.0003 | 63.0985 | 500 | 33 |
| 300 | 300 | 47.0276 | 63.7246 | 500 | 33 |

Processing more winners with the same final limit added **0.0449 AP**
[0.0086, 0.0844]. Emitting 300 from the same expanded pool added only
**0.0273** [0.0062, 0.0574]. Changing both gave +0.0722 [0.0375, 0.1249].
COCOeval retained its category-wise maximum of 100 in every case.
Two scoring implementations checked 13 streams. Some half-precision
features differed on reconstruction, while reference metrics and
resamples agreed. Keep the global limit. A different NMS threshold or
a crowded domain needs its own comparison. No correction to val2017
can be inferred.

## What should become a query?

<a id="r04"></a>

### R04 Can 300 distinct queries replace 800 pairs?

**Inconclusive.** Fields 420–421 took 2,048 train images with 6,151
small targets. With one-to-one position and size eligibility, the 800
pairs reached 5,649 targets. The first 300 distinct cells reached 5,063.
Suppressing across classes and refilling to 300 reached 5,765, falling to
5,486 when category mattered. In a separate label-assisted comparison
at IoU 0.50, permitting alternative classes at a cell returned 1.496 pp
[1.186, 1.820] over its first class. Six of seven screening conditions
passed. Keep the larger list and test multiple class scores per query
before committing to a smaller budget.

<a id="r05"></a>

### R05 Should neighboring queries compete for local evidence?

**Contradicted.** Fields 422 and 425 first tested gradients on 44
assignments in eight images. Field 426 trained four versions twice,
one pass over 1,024 images followed by 512 others. The frozen dense
control before voting and the two late heads scored 61.189 AP.
Sharing local evidence with a full classification gradient gave 58.279.
Reducing that gradient to 1% recovered 60.394 but raised false positives
per frame from 9.17 to 27.74. The independent-read control with full
gradient scored 58.517. Field 427 lost 0.700 AP by changing logits alone.
Stop the joint head. Test where its training targets land.

<a id="r06"></a>

### R06 Will matching targets to eventual detections repair refinement?

**Contradicted.** In Field 428 just 841 of 10,134 correct IoU 0.50
responses on 1,536 train frames had direct regression supervision for
that object at that cell under the original rule. Choosing a confident
same-class slot increased agreement to 95.92% but lowered mean pair
IoU by 0.0673. Fields 429–430 tested a mixture of targets with a linear
correction on two 1,024-frame slices. Mean AP fell 0.319 versus no
correction, and 0.331 with the original list held fixed. Stop that
mixture. Condition on initial accuracy as well as target agreement.

## When a background error disappears

<a id="r07"></a>

### R07 Will good object–background discrimination lift AP?

**Inconclusive.** Fields 433–434 fitted a correction using 2,048 train
images and two other sets of 1,024. It ranked about 88% of selected
similar-score pairs correctly but cost 0.096 AP after integration.
Applying it only to known distant background gave +0.404. That mask
needs labels. In Field 437 a logistic gate with 77 Match features and
the logit beat a logit-only gate by 0.00770 AP, yet trailed unmodified
M68 by 0.00164. Repeated use of the same negatives reduces effective
sample diversity. Stop late linear calibration. Test disjoint pairs
earlier in the pipeline.

<a id="r08"></a>

### R08 Does a hard-pair loss improve the order before selection?

**Inconclusive.** Fields 435–436 found that choosing the strongest
correct match left only about 5% of pairs within one logit at batch
four. Disjoint matching yielded 669 and 666 close pairs versus 231
and 245. Fields 438–439 used P5 scene context to change dense scores.
Two starts, eight updates on 32 images and 32 check images compared
matched random negatives, hard errors and an additional pair loss.
No improvement on the 20 control pairs came from the pair term.
Hard errors raised false positives from 76 to 79 on the second start.
Independent calculations checked assignments and losses. Stop before
a long run. Require a signal conditional on the original score.

<a id="r09"></a>

### R09 Should the loss penalize an entire cluster?

**Inconclusive.** In Field 444 a label-guided penalty displaced 702
confident background boxes on dev. Same-class neighbors replaced 696,
with 615 replacements again above 0.25. But Field 447 compared penalizing
29,087 neighbors against the same number of matched background controls.
The advantage was 0.0156 AP [−0.0304, +0.0438]. Many strong neighbors
lacked a control. On 512 other train images Field 448 found that
neighbors recovered 33–44% of an isolated penalty but only 1.56% and
2.23% of the actual learned decreases. Check whether the branch can
separate foreground at all before training a cluster penalty.

<a id="r10"></a>

### R10 Is the context branch learning image-specific distinctions?

**Contradicted.** Fields 449–450 examined the early fits from 439.
On 1,477 pairs from 70 categories with similar confidence, correct
preferences ranged from 49.29% to 50.64%. On 3,072 held-out train
images a table of 320 category and level means explained 99.41% and
99.70% of correction variance. Field 452 subtracted a spatial mean before
projection. After eight steps its two fits gave 49.09% and 51.52%,
passing one of eight conditions. Stop this initialization and objective.
Require separation beyond a table on new, balanced pairs.

<a id="r11"></a>

### R11 Does reading the center suffice to distinguish pairs?

**Supported.** In Field 453 boundary samples, interior samples and the
P2 center correctly ordered 62.36%, 63.91% and 63.98% of 1,477 pairs.
On 984 pairs from 2,048 other training images, Field 454 added the P2
center to geometry and scores. There were 133 wins and 99 losses versus
the control, +3.46 pp [0.33, 7.13]. Independent checks reread features
and reconstructed pairings. These were M68 winners. Test the center
before selection, where the population can change.

<a id="r12"></a>

### R12 Can a bounded correction avoid a full second scoring pass?

**Supported.** Field 455 limited the score change to ±0.25 logits.
Far enough below the cutoff, even the best permitted change cannot
catch a candidate suffering the worst change above it. On eight train
images, rescoring 9,151 of 228,460 visible cells preserved the exact
top-800 order and final outputs of the same bounded dense correction.
The backbone still ran everywhere. Verify ties and measure latency
on a larger sample before claiming a speed advantage.

<a id="r13"></a>

### R13 Does the center advantage survive full decoding?

**Inconclusive.** In Field 456 bounding the change reduced the 34-pair
advantage to 12. On 256 train images the complete path gave +0.0447
AP versus M, short of +0.10, with +0.2141 AP75 and −0.0355 small AP.
At 256 false positives it lost one strict match. Both models found
16 of 32 objects in the 20–30 group. Fields 457–459 separated candidate
changes, coordinates and scores on saved outputs. The score contribution
was +0.03183 AP. Relative class order cost 2.25 strict hits at that
budget but gained 0.46 averaged across budgets. Removing just the remote
control category with four small targets changed the small-AP score
contribution from −0.06494 to +0.00286. Independent matching and
score replays agreed. Do not select weights or categories from this
slice. Require a larger, disjoint test.

## Why saving a slot was not enough

<a id="r14"></a>

### R14 Should a background penalty return missing small objects?

**Contradicted.** In Fields 460–461 a label-assisted −0.25 logit penalty
targeted either background (IoU below 0.10 with every ordinary target)
or candidates lacking a precise same-class match. Both rules exempted
boxes with at least half their area in a crowd region. After removing
44 images with invalid cached locations, 2,004 train images remained
with 6,136 small targets. Each number counts targets
with a correct-class box at IoU ≥ 0.75. Coverage permits box reuse.

| Intervention | In first 800 | After NMS and cap | After voting | New targets present at both later stages |
|---|---:|---:|---:|---:|
| Original | 4,368 | 3,117 | 3,208 | — |
| Penalize background | 4,396 | 3,132 | 3,236 | 0 of 28 |
| Penalize imprecision, original 800 | 4,368 | 3,482 | 3,421 | — |
| Penalize imprecision, repeat selection | 4,424 | 3,493 | 3,438 | 7 of 56 |

One background-case target reappeared after voting. None stayed through
both stages. For imprecision, changing scores within the old list added
213 after voting and changing membership added another 17. Independent
counter replay included separate suppression and voting on 31 frames.
Test quality on the existing list first.

<a id="r15"></a>

### R15 Is one quality value per location sufficient with perfect information?

**Supported.** Field 462 held the 800 pairs fixed on the same 2,004
training images as R14. Labels provided
the fraction of ten thresholds reached against any object or only the
predicted class. The category-independent value gained 0.856 pp
[0.713, 1.013] in mean small-object coverage after voting versus M.
It trailed the category-specific correction by 0.046 pp [−0.079, −0.016],
within the 0.15 pp tolerance. Counter and order checks agreed. This
supports trying one additional channel. The original 80 class scores
are still needed.

<a id="r16"></a>

### R16 Can a small head learn that quality value?

**Inconclusive.** Field 463 trained four heads of 3,329 parameters,
2,000 steps each. The 2,048 fit and 2,048 evaluation images were separate
from each other and from R15. G added edge distributions, offsets and
neighbor features to the score, size and stride inputs of S. Both used
the same architecture. At the two seeds, mean small-object coverage
changed by +0.053 and −0.028 pp versus M. G beat S by 0.091 pp
[0.011, 0.163] but beat M by only **0.013 pp [−0.063, +0.085]**.

Field 464 changed either suppression priority or voting weights alone.
G gained 0.002 and 0.012 pp over M respectively, both intervals spanning
zero. Much of the apparent win came from a worse control. Independent
checks reproduced all counters and sampled 64 frames for reconstruction.
Stop both paths. These are coverage tests before Strip and Match.
Require repeatable improvement over the untouched model before measuring
AP in a larger trial.
