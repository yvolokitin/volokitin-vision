# Tests outside the numbered series

[Research](../research.md) · [Register](../hypotheses.md) · [Measurement rules](protocol.md) · [All questions](index.md#other-tests)

The 19 December reviews disagreed on where to start. A large response to
[removing background with labels](ranking.md#r02) favored work on scores.
The [gap on familiar images](targets.md#m01) pointed to training and scale.
A third proposal was to read detail at the boundaries of a small number
of boxes. Each needs its own control. The evidence below comes from
unreleased reports. No proposed architecture has a measured validation
gain here.

<a id="x01"></a>

### X01 Does a smoother distance measure help tiny boxes?

**Inconclusive.** A separate v0.4.0 continuation used 115,753 train2017
images, batch eight, four epochs of 14,469 complete batches, 640 input
and frozen normalization statistics. The intervention mixed normalized
Wasserstein distance at 50% into either the positive quality and assignment
weight or the geometry loss for transformed boxes below 1,024 px².
The original regression distribution loss was retained.

| Full val2017, first seed | AP | Small AP | ΔAP vs continuation |
|---|---:|---:|---:|
| Unchanged release | 40.77474 | 20.80428 | — |
| Plain continuation | 41.77999 | 21.77616 | — |
| Change quality and weights | 41.68904 | 21.51795 | −0.09095 |
| Change regression | 41.72409 | 21.57573 | −0.05590 |

Plain continuation gained 1.00525 AP. Both alternatives lagged it.
Only one of two planned seeds had a complete scored comparison.
The archived metric summaries support subtraction, without an independent
replay of the predictions. Do not rank the objectives from a partial
return. Repeat on a locked development split with the same schedule
before using validation again.

<a id="x02"></a>

### X02 Can a new query bank preserve the old detector at initialization?

**Contradicted.** A proposed 240-query decoder started from M68's first
800 on 768 dev images. Class-independent suppression at IoU 0.75 lost
28,841 of 76,715 existing location–class pairs on 765 images. Of those,
28,832 were gone before applying the 240 cap. Reserving all old winners
and filling the remaining places preserved every pair. An independent
selection implementation agreed. Missing slots do not translate directly
into missed objects. Verify identical final scores, coordinates and order
with the branch disabled before training.

<a id="x03"></a>

### X03 Do box boundaries offer more than an equal-cost grid?

**Planned.** Compare P2 readings along predicted sides against a grid
with the same number of samples on the same M68 winners. Keep attention
depth and training fixed, with an identity start and a nonzero gradient
path. The center comparison in Field 453 concerned classification.
This test should measure regression, small AP and AP75. No final fit
budget or result. Advance only after repeated gains over the grid.

<a id="x04"></a>

### X04 Is a floor on the positive target hiding an assignment effect?

**Planned.** Compare the existing assignment and a dynamic one with
target floors of 0.20 and zero in a two-by-two M68 experiment. Match
candidate locations, normalization, losses and training examples
where possible. Report any coupling explicitly. Require dev AP and
recall at fixed false positives to improve over continuation before
confirmation. No trained result or fixed duration in the reviewed proposal.

<a id="x05"></a>

### X05 Can a deeper context branch generalize better?

**Planned.** The Field-T prototype adds attention at strides 16 and
32, feeding all four levels before scene exchange. Initial identity,
gradients and compute estimates are engineering checks. Compare at 640
with equal training of M68, then separately test teacher supervision
against the same branch without it. A more extensive replacement of the
trunk, Field-V, would need its own initialization and pretraining control.
No paired accuracy result or final training allocation. Require a gain
on images excluded from both the base and the continuation.

<a id="x06"></a>

### X06 Is the merger the main constraint on 4K recall?

**Inconclusive.** A separate replay of Field 99 used saved M68 outputs
on 77 4K images with 579 person labels. The tiles measured 640 with
256 pixels of overlap. Matches required IoU 0.50. At five unmatched detections
per image, recall was 29.5% for simple tile NMS, 31.8% with the v0.4.0
merge rule and 31.8% with an extra size filter and second suppression.
The last difference had an interval of −1.4 to +1.8 pp. The single
640 overview reached 8.1% under the same error budget but used much
less work. Only 25 of the 76 people with **short side** 20–30 px had
both sides in range.

On four real 8K frames the corresponding recall figures were 58.9%,
71.9%, 72.4% and 8.9%. Of 192 labels, 101 met the short-side rule and
only one met the both-sides rule. One scene dominated. This independent
replay used stored detections and retrospective thresholds. Keep the
existing merge as control. Time all alternatives at matched
source-frame budgets on independent flights.

<a id="x07"></a>

### X07 Can native crops use scene context without giving up detail?

**Planned.** Field-N would let each 640 crop read a shared overview.
Hold tiling and merging fixed, compare with no memory and with memory
from another frame. Include a large whole-frame baseline. An earlier
2,560-wide comparison stopped after 21 of 81 inputs, including 8K.
That partial run cannot settle the comparison. Engineering tests do
not establish recall or latency. Use separate real 4K and 8K cohorts
and the [drone protocol](protocol.md#drone-detection).

<a id="x08"></a>

### X08 Can a cheap overview safely skip windows?

**Inconclusive.** A separate high-resolution feasibility study used a
640 detector input and 128 source pixels of minimum overlap. For a
7,680 × 4,320 source, windows of 640, 800 and 1,024 require 135, 84 and
45 calls before any overview. The grid count on each axis is one plus
the ceiling of (source length − window size) / (window size − overlap).
An 800-wide window leaves a 20–30 px target 16–24 input pixels wide.
The geometry is checkable. There is no independent full-scene accuracy
result for the proposed industrial application. A weak overview can miss
a target entirely. Compare a complete grid to a conservative region mask
and an adaptive policy at equal measured cost, counting every skipped miss.

<a id="x09"></a>

### X09 Removing boxes cut by internal seams should help small targets

**Supported.** A synthetic test packed 16 unscaled COCO dev images into
each of 48 canvases measuring 2,560 × 2,560. M68 weights with the v0.4.0
output path processed 25 windows of 640 with 128 pixels of overlap per
canvas. Detections returned to the original images with a 100-box limit.
Removing cut boxes before suppression raised AP from 36.75 to 39.47.
At IoU 0.50 and ten false positives per canvas, recall gained 12.7 pp
[6.4, 22.0] for 126 targets with both sides 20–30 px and 21.0 pp
[17.3, 24.6] for 651 with the short side in range.

The rule also discarded large objects. Among 348 that could not fit
inside a window, recall fell from 62.4% to 30.7%. A second suppression
with large boxes from a 1,280 overview brought recall to 63.8%.
A separate scoring check covered these rules. The release already
filters seams. The synthetic neighbors are unrelated images. Test the
overview contribution against the released merger on continuous scenes.

<a id="x10"></a>

### X10 Handcrafted trust in each edge should improve small-object recall

**Contradicted.** On the same stored canvas detections, weighting sides
separately instead of dropping cut boxes gained 0.39 AP [0.04, 1.29].
At ten false positives per canvas, recall for the both-sides group fell
from 28.6% to 23.0%, a change of −5.6 pp [−9.9, −1.8]. Intervals resampled
whole canvases with fixed predictions. This comparison has no separate
training repeat. Drop the handcrafted rule. A learned rule like
[the earlier VisDrone head](pilots.md#p13) would need matched proposals
and the same low-error test on held-out flights.
