# What survives an ordinary training control?

[Research](../research.md) · [Register](../hypotheses.md) · [Target preparation](targets.md) · [All questions](index.md#controls)

**Unreleased M68 studies, 19 December 2026.** A common misreading of
these runs would have promoted all three modifications. Every one
improved mean development AP over the frozen starting point. Ordinary
fine-tuning beat two of them. The third looked much less convincing
when tested against training for the same number of steps.

## Matched development results

These are aggregate extracts from the final Field 375, 412 and 440
evaluations. M is frozen M68. C is plain continuation from 375. Each
pair shares its ordered data stream. The new runs reuse C by identity,
so these are correlated comparisons. All used H640, batch four, AdamW,
fixed normalization statistics, moving-average weights and 8,192
updates per fit. Each seed used 32,768 train2017 images from the
115,753-image pool, excluding dev, confirm and demo sources. The
evaluation used 768 dev images. No configuration advanced to confirm.

| Study and intervention | Seed 37501 AP | Seed 37502 AP | Mean Δ vs M | Mean Δ vs C [95%] | Criteria met |
|---|---:|---:|---:|---:|---:|
| M, frozen | 46.95536 | 46.95536 | — | — | — |
| C, continued | 47.16733 | 47.23181 | +0.2442 | — | — |
| 375, center messages | 47.00890 | 47.23142 | +0.1648 | −0.0794 [−0.2278, +0.0788] | 6/18 |
| 412, directed edge reads | 47.22455 | 47.29270 | +0.3033 | +0.0590 [−0.0543, +0.1767] | 11/18 |
| 440, content attention | 46.95684 | 47.38104 | +0.2136 | −0.0306 [−0.2008, +0.1498] | 8/22 |

Subtract C within each column and average the two differences before
rounding. The intervals use 1,000 paired image resamples, averaging
both seed differences inside each draw. They do not measure variability
across future fits. Historical checks compared training-stream hashes
and rescored saved predictions. The streams themselves are unavailable
in this checkout.

<a id="a01"></a>

### A01 Should nearby cells communicate through their predicted center?

**Inconclusive.** Field 375 allowed all four levels to exchange
class and geometry information before the cut to 800 pairs. Addressing
the predicted center instead of the cell lost 0.0829 AP
[−0.2191, +0.0421] versus the equal-size cell control. Versus C it lost
0.1640 small AP despite a gain of 0.5038 AP75 against M.
At 2,048 steps Field 389 transferred a threshold and found only half an
additional small target on average for three extra false positives.
Field 391 separated the message paths on the two intermediate fits
without qualifying either for expansion. Stop this version. Test
[which neighbors belong together](geometry.md) before training a larger exchange.

<a id="a02"></a>

### A02 Should each distance bin look at the corresponding image location?

**Inconclusive.** Field 412 added a query and key comparison at each
of 17 edge distances on P2 and P3. A matched head swapped the axes.
At the fixed endpoint the correctly oriented head beat this control by
0.0592 AP [−0.1508, +0.2095] and C by 0.0572 and 0.0609 in the two fits.
Field 419 switched paths on the first trained model. Turning both on
versus off changed AP by −0.0040 [−0.0093, +0.0005]. Averaged over
the other path, coordinates contributed −0.0031 and scores −0.0009.
Field 442 independently checked the contrasts. This intervention
cannot tell us what training without the branch would have done.

Field 443 found **zero newly recovered small objects common to both
fits** against their own continued controls at IoU 0.75 and 768 false
positives. Stop before confirmation. Test joint image and distribution
evidence with a predeclared requirement for repeated object-level gains.

<a id="a03"></a>

### A03 Should P4 request scene context by content?

**Inconclusive.** In Fields 431–432 each of 1,600 stride-16 locations
could query 400 shared scene positions. The branch preserved the initial
output and produced different gradients, yet effectively used about
383 keys at initialization. This motivated two equal-capacity controls
in Field 440, a simple mean and a half-map displacement of the queries.

All four safety criteria at 2,048 steps passed, permitting more training.
After six fits and 49,152 new updates, the AP differences versus C
were **−0.2105 and +0.1492**. The means versus the simple and displaced
controls were −0.0888 and −0.0828. All three image intervals spanned
zero. At 768 false positives, 5.5 more strict small matches on average
coexisted with −0.1776 small AP versus C. Independent COCO scoring
checked nine streams, 108 metrics and all 22 conditions. Stop here.
Reopen if a new mechanism can beat pooling consistently across seeds
and improve the precision–recall curve.

## Scale and feature transfer

<a id="a04"></a>

### A04 Does a higher-resolution teacher always supply a useful direction?

**Inconclusive.** Field 373 compared M68 at 960 from original pixels
and from an enlarged 640 input on two groups of 32 train images.
Among 353 eligible objects the counts were 281 and 278, with 271 shared.
Field 441 measured alignment with the detection-loss gradient on 32
train images. At P3–P5 the cosine advantage over displaced features
was +0.06804 [0.02121, 0.11796] while the aligned cosine itself was
+0.00758 [−0.05846, +0.07470]. None of three transfer sites qualified.
Independent checks reproduced the comparisons. A bad spatial control
can make a weak signal look useful. Test only objects where the teacher
has a measured advantage, with a no-transfer arm.

<a id="a05"></a>

### A05 Can fine detail and quality-aware heads reinforce each other?

**Pending.** Field 370 tests M68 continuation, a residual pyramid
transferring high-frequency detail, a head reading changes in edge
distributions, and both together. The head includes an auxiliary
regression loss. Field 371 ran two 16-step engineering probes on the
joint branch. On eight held-out training frames enabling both paths
raised loss by 0.00592 and 0.00772. This is warm-up behavior.

The full screen schedules 140,000 updates per arm and seed at 640,
batch eight, four seeds. Compare AP, small AP and AP75 against each
matched continuation, then estimate joint minus pyramid minus head
plus control. Only partial progress was reported at the cut. Require
all pairs, confirmation and the prespecified 37001 finalist for a
full validation claim.

<a id="a06"></a>

### A06 Can a larger training view help at a fixed 640 input?

**Pending.** Field 372 compares continuation, varying training size,
a 960 teacher, and both. The screen schedules 135,500 updates per arm,
batch four, three seeds. Keep M68 inference at H640. A separate
resolution sweep holds v0.4.0 weights fixed at 640, 768, 960, 1,024
and 1,280. Only the first resolution qualifies for the main target.
Require the paired effects and the prespecified 37201 finalist after
dev and confirmation. No completed report for either comparison was
available at the cut.

Both screens specify the 115,753-image fit pool and the 768/1,732 split.
Fields 392, 423 and 424 concern an image-format failure and recovery.
They contain no evidence against either idea. The two screens differ
in batch size and schedule. Test surviving changes together with
fresh controls before predicting a combined effect.
