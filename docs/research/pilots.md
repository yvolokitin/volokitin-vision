# From choosing windows to learning a detector

[Research](../research.md) · [Hypothesis register](../hypotheses.md) · [Next, COCO](releases.md) · [All questions](index.md#pilots)

The first question was where to spend a second look. An early car study
([Songdo Pilots 01–04b](../legacy.md#songdo)) chose a few windows instead of processing the entire grid.
Its speed advantage depended on batch size and the selected operating
point missed its precision target even on held-out frames from familiar
locations. [Pilot 03](../../experiments/pilot03/README.md) used 126
validation frames and 175 evaluation frames. Changing the fallback
in [Pilot 04](../../experiments/pilot04/README.md) added 17 matches
[−16, +58]. Against 15 windows, the speedup fell from 2.061× at batch
one to 1.851× at batch eight. These were separate routing
experiments with an existing detector. They supplied a control for what
followed. Could we recover a small person when a first pass saw nothing?
See the [routing diagnostic](../../benchmarks/routing.md) and
[decision rules](../../benchmarks/decision.md). Those early car runs are
background here and carry no VV Field score.

Links below point to dated reports in the
[historical source snapshot](../../CHANGELOG.md#source-checkout).
The reports expose summaries and methods. Many original frames, fitted
heads and predictions are unavailable in this checkout. Except where
specified, contrasts are observations on reused development data without
independent test scenes or training intervals.

## What should a window buy?

For native people experiments, a hit generally requires IoU ≥ 0.50.
Fixed-score counts use score > 0.25. A ceiling of 0.5 unmatched predictions
per image uses a separate threshold, often chosen retrospectively.
Small means source area below 1,024 px². Short means height below 12 px.
See [label limitations](../../DATASETS.md#additional-evaluation-data).
Swimmers are a proxy. Some apparent false positives may be unlabeled people.

<a id="p01"></a>

### P01 The full grid should beat a resized overview

**Contradicted.** In [Pilots 05–06](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot05.md), RF-DETR Small at
512 per 1,024-pixel window recovered 39 of 59 small swimmers on 45 frames,
versus 34 for a whole frame at 960. Yet small AP fell from 15.60 to 14.67
and unmatched predictions rose from 157 to 233. With thresholds learned
on train, the grid recovered three versus six. A label-guided choice of
a quarter of the windows was promising but unavailable at inference.
Keep the overview and test routing against it on exhaustively labeled flights.

<a id="p02"></a>

### P02 Overview context should resolve cut objects

**Supported.** [Pilot 07](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot07.md) reused the same five people
in 42 shifted crops. With 1,024 windows, 192 minimum overlap and 512 input,
the revised tile merger gave 210 hits and 44 unmatched boxes. Adding
overview evidence kept the hits and eliminated all 44 at IoU 0.50.
At 0.75 the overview alone still beat context, 210 versus 196 hits.
On 81 subsequent frames both mergers gave identical pooled counts.
Retain the seam test, then check crowded scenes with nested objects before
enabling context by default.

<a id="p03"></a>

### P03 More input pixels should help at a fixed false-positive budget

**Inconclusive.** [Pilot 08](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot08.md) ran the same grid on
32 UAVid frames at two locations. Raising detector input from 512 to 1,024
raised small AP from 2.84 to 5.11 and fixed-score matches from 69 to 124.
With at most 16 unmatched predictions, matches fell from ten to nine.
Fifteen of the 16 strongest unmatched baseline predictions overlapped
rectangles around human-mask regions outside the labels. That observation
questions the ceiling itself. Audit labels blind to model scores and repeat
with thresholds calibrated elsewhere.

<a id="p04"></a>

### P04 Prioritize uncertain windows for extra views

**Inconclusive.** [Pilots 27–28](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot24.md) first used one
640 view per window, then spent four more on the highest-priority quarter
or half. At a quarter, the small-hit retention rule passed for two of
three seeds. The third kept 18 of 21. The priority came from confidence
and area, so a completely silent window had little chance. On the same
81 frames, [Pilot 29 replay](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/cuda29.md) confirmed lower p95
than Grid 1024 across all three domains, alongside fewer fixed-score hits.
The 8K p95 was the maximum of just 12 requests. Require a latency-matched
comparison with random exploration on new scenes.

<a id="p05"></a>

### P05 Reserving views should make selection reliable

**Contradicted.** [Pilot 30](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot30.md) compared a frozen
[budgeted selector](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/protocol30.md) with equal-cost controls
on 32 UAVid, 45 maritime and four 8K frames. It failed the fixed-budget
quality rule in every domain on both backends. On 8K a single different
crop cost seven matches. [Pilot 31](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot31.md) gave another
warning. One overview followed by a batch of two density-selected views
with voting took 83.89 ms p95 against 90.07 for five batched views on 548
VisDrone frames, with lower AP. One timing per method and frame.
Keep the full grid control. Test actual end-to-end scheduling including
the cost of deciding where to look.

## Why the first small detectors failed

The early stride-four center detector used six 160-pixel crops per update
and full images covered in 384-pixel cores with context. The recurring
UAVid test used five fit frames and 32 development frames with 407 labels.
The tiny training pool and repeated use of two validation locations limit
all conclusions below.

<a id="p06"></a>

### P06 Local RGB residuals should preserve evidence lost by pooling

**Supported.** The previous prototype failed even on its own full frames.
In [Pilot 09](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot09.md) both models memorized all 23 people
on one frame in 500 steps. After 3,000 steps the detail path reached 42
versus 19 hits on validation, with 2,212 versus 2,827 unmatched predictions.
It also had more parameters. In the [larger check](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/rtx09.md),
fine-tuning an existing detector improved swimmers and hurt street scenes
across seeds. Keep the detail idea, require equal parameter counts and a different
dataset for a causal comparison. See P11.

<a id="p07"></a>

### P07 Most overlaps lost to pruning should be recoverable

**Contradicted.** [Pilot 10](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot10.md) froze the seed-42
detail model. The cut to 100 per window reduced covered labels from
237 to 102. With 32 horizontal shifts of the labels preserving grid phase,
mean chance coverage fell from 140.31 to 2.47. The raw loss looked just
as large under the negative control. Mirror agreement improved small AP
from 0.102 to 0.255 but left zero small hits at the pooled error limit
versus one. Count distinct matches above a spatial control before
investing in a more expensive ranker.

<a id="p08"></a>

### P08 Predicting a height group should improve box size

**Contradicted.** [Pilot 11](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot11.md) compared baseline,
auxiliary height classification and a height-conditioned size correction
for three matched seeds. The last beat baseline on median log-size error
in only one seed at each location among 127 short people. Mean small AP
was 0.0804, 0.0575 and 0.0724 respectively. Both additions lost every
small match under the pooled error ceiling. Keep the baseline. Revisit
with independent size labels, since only 41 short labels had prior support.

<a id="p09"></a>

### P09 Grid phase causes misses that paired shifts can prevent

**Inconclusive.** [Pilot 12](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot12.md) recovered all 2,240
ideal test boxes to within a millionth of a pixel. Yet across 16 offsets
only two of 127 short people were always matched and 97 never were.
[Paired training](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot13.md) used three seeds and 3,000
updates, matching crop pairs with and without a consistency loss.
Small AP rose from 0.0583 to 0.0818 while mean short matches fell from
12.23 to 10.65. Stop this loss. Test whether more samples per object
improve both localization and recall before enforcing agreement.

<a id="p10"></a>

### P10 Denser centers or more context should improve small AP without losing short hits

**Contradicted.** [Pilots 14–16](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot14.md) held three seeds
and 3,000 steps fixed. Four distinct centers raised mean short hits from
12.67 to 15.00, but small AP fell from 0.0804 to 0.0651. At most 16 unmatched
predictions were allowed in the low-error test. Mean small hits there
fell from 0.67 to zero. Pooled predictions controlled for capacity. Pyramid context reached 0.0943 AP with 9.33 hits.
A separate learned window policy reduced p95 but lost AP at both sites.
Keep the original head. Follow each new proposal through the frame cap
and evaluate the routing decision separately.

## What survived a larger test?

VisDrone DET uses its own ten categories and ignore rules on 548 validation
frames. See the [toolkit cross-check](../../benchmarks/vismetric17.md).
P11 and P12 used a 65,134-parameter detector trained from scratch with
a 500-detection limit. Training and validation shared 24 filename prefixes,
so they may include related scenes. P13 and P14 refined proposals from
external detectors. Their gains belong to the combined systems.

<a id="p11"></a>

### P11 Detail should still help at the same parameter count

**Supported.** [Pilots 17–20](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot17.md) paired the VV Spatial
RGB residual branch with a branch repeating local averages. Three matched
seeds used 6,471 updates of eight 192-pixel crops, identical target hashes
and fresh checkpoint loads. Mean DET AP improved from 2.050 to 2.623,
winning all pairs. Transfer to 45 swimmer frames depended on the number
of training images. With 50, VisDrone initialization gave 3.33 small AP
with a sample SD of 1.77. Retain the detail path as a candidate and repeat
the ablation inside the pretrained detector.

<a id="p12"></a>

### P12 A geometry exception to local peak filtering should save neighbors

**Contradicted.** [Pilot 23](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/peaks23.md) replayed those three
detail models with standard peaks, a rule admitting separated small boxes
and no peak filter. The rule changed six of 1,644 lists and recovered no
extra neighbor hits among 2,111 neighboring labels. In the preview, all
five extra eligible candidates missed the next cut. Keep peak filtering.
Test joint admission and ranking with a fixed final list length.

<a id="p13"></a>

### P13 Other views can tell us which side of a box to trust

**Supported.** [Pilots 21–22](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot21.md) used five frozen
640 views. A correction before suppression trained on 256 frames for
2,000 steps lost 0.172 AP on average versus NMS, with a 95% interval
of −0.610 to +0.206. The successor fixed the surviving anchors and learned
per-edge trust and scores using 1,024 frames and 3,000 steps.
Across three fits it gained 0.935 AP [0.827, 1.044] over NMS and 0.597
[0.521, 0.681] over masked neighbor inputs. An [independent rescore](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/uncertainty22.md)
checked the group resampling. Several changes separate the two pilots.
Preserve the masked control and test whether a single feature pyramid
can replace the additional views.

<a id="p14"></a>

### P14 A learned voting rule should transfer between domains

**Inconclusive.** [Pilots 24–26](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/pilot24.md) compared fixed
proposals, masked votes and full votes. Reading 24-pixel patches for
3,000 updates hurt maritime small AP despite gains elsewhere. Voting
beat matched five-view controls on the three native samples, yet a
single view could still win. On [COCO person](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/coco26.md)
the frozen seed-42 head raised small AP from 41.65 to 45.29 versus
one view while overall person AP fell from 62.83 to 49.07, below even
the masked five-view control at 50.79. Stop automatic transfer. Compare
per-size calibration and errors on a new domain before refitting.

## From the last window tests to VV Field

<a id="p17"></a>

### P17 Smaller source windows should recover short people at low error

**Contradicted.** In [Pilot 31's scale test](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/cuda31.md)
RF-DETR Small received 1,024-square inputs. Reducing the source window
from 1,024 to 512 tripled the number of views from 480 to 1,440 on 32
UAVid frames. Raw coverage of 127 short people rose from 21 to 56.
The first short match in the denser run required accepting 72 unmatched
detections. No configuration found one within the budget of 16. The
21-job check included other models and domains. Keep raw coverage and
low-error recall separate. Test whether local rescoring can bridge them.

<a id="p18"></a>

### P18 A local RGB head can improve AP on frozen proposals

**Supported.** [Rank 32](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/rank32.md) held the VV Lab proposals,
suppression and 500-box limit fixed. The head trained for 18,000 updates
at batch 128, seed 42. AP improved in 36 dependent comparisons across
12 sources and the same four 8K, 32 UAVid and 45 maritime images.
On the primary UAVid comparison, AP rose from 2.66 to 4.09 and unmatched
detections fell from 3,794 to 679 at the fixed threshold. Short matches
fell from 28 to 15. Only 40 short targets had a suitable corrected box
before thresholding. Test the proposal generator itself and follow the
short targets through both stages.

## The switch to VV Field

<a id="p15"></a>

### P15 A trained pyramid can supply its own proposals

**Supported.** [Pilot 32](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field32.md) replaced dependence on
an external detector with ImageNet features, learned multiscale heads,
subpixel detail and localization quality. The early records call the
VisDrone fits Field 1 (R18) and Field 2 (R50). Both used 384 crops,
batch ten and seed 42. Training used 5,973 images with 498 reserved
within train, including 70 for checkpoint selection. R18 ran for 14,000 steps with step 12,000 selected.
R50 used step 32,000. Of 520 images without shared training prefixes,
one duplicate was removed. On 519 images R50 gained 9.91 AP [9.20, 10.49]
over R18 at native scale. Three scales added 4.20 [3.75, 4.72] to R50
and consensus a further 0.19 [0.12, 0.28]. These paired intervals use
2,000 draws over 52 prefixes.

Zeroing the detail input in the frozen R50 changed AP by −0.037
[−0.099, +0.018]. Removing feedback gave −1.782 [−2.012, −1.526]
and removing coarse context gave −1.580 [−1.948, −1.241].
P11 measured a different network and retrained the control. Adopt R50
as a parent. Match updates and retrain each ablation to isolate depth
and the value of detail.

<a id="p16"></a>

### P16 Training alone can improve the same deployed R50

**Supported.** [Field Lab](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/fieldlab.md) searched recipes in
208 training jobs. Averaging the weights of four final fits with 98,304
extra steps each produced one network. With the decoder, transport and
500 limit fixed, AP rose 3.89 [3.56, 4.19] at native scale and 4.10
[3.80, 4.42] at three scales on 548 frames. The 520-frame sensitivity
check agreed. These intervals resample sequence prefixes. Keep the
one-network comparison and repeat the entire selection on new scenes.
The [COCO parent](releases.md) followed its own continuation schedule.

<a id="p19"></a>

### P19 Longer training on wider crops should transfer to native people

**Contradicted.** The [Context R50 continuation](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field32.md)
used 8,000 more updates with 512 crops at batch eight, seed 91.
The unchanged three-view decoder gained 0.480 AP [0.347, 0.576] on
the 519-image VisDrone check. With one view on the original person sets,
8K fell from 47.33 to 46.75, UAVid from 6.84 to 6.66 and maritime from
6.74 to 6.50. Crop size and duration changed together. Keep the parent
for transfer and compare equal continuations with 384 and 512 crops.

<a id="p20"></a>

### P20 Can more views replace training on the target domain?

**Contradicted.** In the [R50 person transfers](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/benchmarks/field32.md),
General learned from VisDrone and COCO. Mixed added 3,000 updates with
aerial training crops including UAVid and SeaDronesSee. On the same
45 maritime frames General scored 8.85 AP with one view and 10.16 with
five. Mixed reached 16.27 with one. Adding four views to Mixed raised
AP to 16.59 but added 625 unmatched detections for 22 extra hits above
0.25. At a shared threshold of 0.29 chosen on 43 VisDrone images, Mixed
single-view had 16 unmatched detections on four 8K frames and 162 on
32 UAVid frames. The domains, labels and densities differ. Keep one view
and test equal-duration transfers with thresholds locked per domain.
