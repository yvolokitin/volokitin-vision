# What survives an ordinary training control?

[Research](../research.md) · [Register](../hypotheses.md) · [Target preparation](targets.md) · [All questions](index.md#controls)

**Internal M68 comparisons, 19–21 December 2026.** A common misreading of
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

**Inconclusive.** Field 370 tested ordinary M68 continuation C, a
pyramid for high-frequency detail P, a head with an auxiliary loss H
and their combination J. The two 16-step engineering checks in Field
371 established that the code ran. The completed comparison supersedes
the partial report from 19 December.

Four seeds used 140,000 updates per arm at 640 and batch eight. On the
768-image dev set P, H and J changed AP by −0.0833, −0.0174 and −0.0755
relative to C. The interaction J − P − H + C was +0.0252 AP, with
−0.1173 small AP. Only H and C continued for another 205,000 updates.
H scored 46.397 against 46.432 for C and 46.941 for frozen M68. It won
two pairs against C, losing 0.273 small AP on average. Stop before
confirmation. Isolate the head from its training loss in any follow-up.

<a id="a06"></a>

### A06 Can a larger training view help at a fixed 640 input?

**Inconclusive.** Field 372 varied training size R (640, 768, 960,
1,024 and 1,280), transferred geometry from a 960 teacher K or combined
both J. The control C continued M68 training at 640. Each matched set
used batch four, the same sample order and a final phase at 640. All
predictions used a single 640 view. Three seeds ran 135,500 updates
per branch. J and C continued for 159,500 more.

| Comparison | Evaluation | Mean Δ AP | Mean Δ small AP | Pairs with higher AP |
|---|---|---:|---:|---:|
| R − C | Dev | +0.271 | +0.279 | 3/3 |
| K − C | Dev | −0.124 | −0.060 | 1/3 |
| J − C | Dev | +0.321 | +0.042 | 3/3 |
| J − C, extended | Dev | +0.528 | +0.043 | 3/3 |
| J − C, extended | Confirm | −0.002 | +0.105 | 1/3 |

On the 1,732 confirm images J scored 45.606 against 45.608 for C.
The rule required +0.15 AP and two wins. No trained variant proceeded
to val2017. A repetition would need a separate confirmation of R alone.
Both 370 and 372 used the 115,753-image fit pool. The return checks
recomputed selection using the reported metrics. Fields 392, 423 and
424 addressed an image reader fault.

<a id="a07"></a>

### A07 Does a larger inference input help all object sizes?

**Contradicted.** A separate Field 372 experiment froze **v0.4.0** and
varied the square input in a research runner. All five settings were
specified before evaluating the 5,000 COCO val2017 images. No training
or choice of a new shipping default followed from this sweep.

| Side | AP | Small AP | Large AP | AP, both 20–30 | AP, shorter 20–30 | Hits / 806 | FP/image | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 40.775 | 20.804 | 57.151 | 23.815 | 28.165 | 513 | 9.60 | 66.9 |
| 768 | 41.090 | 22.787 | 54.651 | 27.223 | 30.120 | 540 | 9.70 | 55.5 |
| 960 | 39.522 | 25.509 | 47.812 | 30.740 | 32.728 | 556 | 10.49 | 39.3 |
| 1,024 | 39.067 | 27.151 | 45.466 | 31.816 | 33.757 | 564 | 10.78 | 36.2 |
| 1,280 | 34.736 | 28.101 | 35.216 | 29.848 | 33.803 | 559 | 12.87 | 25.3 |

The two custom ranges refer to source pixels, inclusive. There were
806 objects with both sides in range and 4,557 with the shorter side
in range. Size-specific AP rematches with other sizes ignored. Hits
come from all-size matching at IoU ≥ 0.50 and score **> 0.25**. The FP
column covers all sizes. [Field 580](preview.md#e02) used another backend
and an inclusive score cut, so its baseline count differs by one.

**From 640 to 1,024**, AP gained 8.00 points on boxes with both sides
20–30 px and 6.35 on COCO small. Large AP lost 11.69 and total AP lost
1.71. The same GPU handled 640, 960 and 1,024. From 640 to 1,024 its
profile recorded 14.45 → 27.27 ms median latency and 113.66 → 243.28
MiB peak memory. A second GPU with a history of clock limits handled
768 and 1,280. These timings describe this particular runner.

The public [Field adapter](../backend.md#detect-without-training) fixes
the input at 640. A native 4K or 8K frame can supply new information
when resized less aggressively. The [proposed comparison](views.md#v10)
would measure that effect separately from enlarging a low-resolution
source and from training a model at multiple sizes.
