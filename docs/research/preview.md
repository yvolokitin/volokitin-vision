<a id="why-e60-is-still-a-preview"></a>

# Field v0.5.0 and the separate E60 experiments

[Research](../research.md) · [All questions](index.md#preview) · [Local API](../backend.md#local-e60-preview) · [Scoring](protocol.md#coco-scoring-and-uncertainty)

**30 December 2026.** The [public v0.5.0 research preview](../releases/field-0.5.0/README.md)
uses the [compact model from Field51](#e14). It keeps the v0.4.0
architecture and changes the four prediction heads. Its scores run
slightly lower, so at the unchanged default cutoff it returned fewer
boxes, true and false. v0.4.0 at a cutoff of 0.267653 returns the same
number of false boxes and 19 more true detections, within noise. The Field
downloader still selects v0.4.0 by default.

[E60](#e01) is a larger B2 model. Its adapter reports **e60-research-1**.
Before package 0.5.1 the label was 0.5.0a1, which never denoted an alpha
of the published v0.5.0. Its
[implementation](../../src/volokitin_vision/detectors/field/v05/__init__.py)
is public. Its weights remain internal. Its AP and [speed measurements](#e13)
apply only to E60. The numbered release trials below are distinct
from the early Field series. Letters identify controls within each trial.
The studies are internal except where public files are linked.

## Benchmark versus operating point

<a id="e01"></a>

### E01 Does the selected B2 checkpoint improve full-set AP?

**Supported.** [Field 502](foundations.md#f17) selected the epoch-60
exponential moving average on dev and confirm. E60 combines HGNetv2-B2,
new normalization statistics, partial short-side stretch, coordinate
voting and the Strip and Match heads. It keeps 800 location–class pairs
before suppression at IoU 0.55 and returns at most 100 results per image.
This comparison changes the entire configuration.

| One 640 pass, CUDA | Parameters | AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|
| Public v0.4.0 | 5,903,772 | 40.77474 | 58.94065 | 43.15686 | 20.80428 | 44.37475 | 57.15146 |
| M68 | 5,960,575 | 43.89863 | 62.08861 | 46.73896 | 23.99344 | 48.01073 | 60.02718 |
| E60 | 9,959,669 | 44.82169 | 63.60417 | 47.90382 | 25.62823 | 48.87021 | 60.66786 |

E60 gained 4.04696 AP over v0.4.0 and 0.92306 over M68 on all 5,000
val2017 images. Large-object AR fell 0.15440 points relative to M68.
The 502 audit rescored saved predictions. Field 506 ran the frozen
detector again on a second RTX 3090. All 12 metrics and the digest of
499,300 detections matched. An installed alpha then ran through the CLI
on Apple MPS, scoring 44.82168 AP. These checks cover inference and
scoring for one set of weights. Training variability remains unknown.

<a id="e02"></a>

### E02 Does higher AP preserve the objects found at the old score threshold?

**Contradicted.** In [Field54](../releases/field-0.5.0/README.md) on
30 December, v0.5.0 gained 0.156 AP over v0.4.0 on all 5,000 val2017
images. Both ran one 640 × 640 view, batch one, FP32 with TF32 disabled
on an RTX 3090. The comparison used fixed weights and thresholds.
Earlier work had used this benchmark. Separate automated checks rescored
the predictions with COCOeval and checked matched object IDs separately.

| Field54 | v0.4.0 | v0.5.0 |
|---|---:|---:|
| Box AP, full ranked list | 40.773 | 40.929 |
| Hits at score > 0.25 | 26,760 | 26,432 |
| False boxes at score > 0.25 | 48,018 | 42,533 |
| Hits among 806 objects with both sides 20–30 px | 514 | 498 |

At score > 0.25 and IoU ≥ 0.50 the new model lost 505 previous
matches and added 177. Matching used one box per target in descending
score order within each image and class, with same-class crowd handling.
Among the 806 narrow targets it lost 17 and added one. At matched
budgets of 500 and 5,000 false boxes it gained 343 and 230 matches
(intervals +181 to +679 and +161 to +340), while 19 and 46 more images
contained a false detection. Only the 46 exceed image-sampling noise.
Near the default cutoff the totals differ within noise: v0.4.0 at
score > 0.267653 returns the same 42,533 false boxes with 26,451 matches
against 26,432. The models still find different objects: 302 lost and 283
gained, with false boxes on 45 fewer images (interval −66 to −25).
These are retrospective comparisons. Both models exceeded both budgets when
using the [frozen calibration thresholds](#e14). At the strict and
standard settings v0.5.0 produced 966 and 9,037 false boxes respectively,
versus 953 and 9,176 for v0.4.0. See the
[five operating points](../releases/field-0.5.0/VV-Field-v0.5.0-points.csv).

**Earlier E60 comparison.** Field 580 rescored the saved MPS predictions
for E60 and v0.4.0, batch eight and one 640 pass. AP improved in 75
classes. The exceptions were hair drier, toilet, airplane, TV and
parking meter. Hair drier had
only 11 ordinary instances. These are point estimates for each category.

| MPS, val2017 | AP | AP50 | AP75 | Small AP | Medium AP | Large AP |
|---|---:|---:|---:|---:|---:|---:|
| v0.4.0 | 40.7731 | 58.9343 | 43.1653 | 20.7996 | 44.3577 | 57.1434 |
| E60 | 44.8217 | 63.6042 | 47.9038 | 25.6282 | 48.8702 | 60.6679 |

| Same predictions | AR1 | AR10 | AR100 | Small AR | Medium AR | Large AR |
|---|---:|---:|---:|---:|---:|---:|
| v0.4.0 | 33.1316 | 52.6968 | 56.3959 | 35.6799 | 60.6401 | 72.8079 |
| E60 | 35.1209 | 56.3678 | 60.0751 | 39.7262 | 64.5716 | 76.5344 |

For the next table, match in descending score order within image and
class at IoU ≥ 0.50. Count each ordinary target once. Ignore otherwise
unmatched predictions covered at least halfway by a crowd region.
Precision and recall pool 36,335 ordinary targets. The last column
counts objects with **both original sides 20–30 px**, inclusive.

| Score | Detector | Precision | Recall | FP/image | Hits / 806 |
|---|---|---:|---:|---:|---:|
| ≥0.25 | v0.4.0 | 35.79% | 73.65% | 9.604 | 514 |
| ≥0.25 | E60 | 62.35% | 68.54% | 3.008 | 455 |
| ≥0.50 | v0.4.0 | 64.09% | 62.51% | 2.545 | 392 |
| ≥0.50 | E60 | 80.82% | 57.27% | 0.988 | 328 |

At 0.25 the models shared 406 hits. E60 lost 108 and added 49.
Retrospectively allowing one false positive per image changed the
comparison to **259 → 330** hits. At 0.1 it was **50 → 51**. These
are positions on two curves. To choose a deployment threshold we
must [carry a fixed setting to other images](#e07).

## Why a blank image can still trigger an alarm

<a id="e03"></a>

### E03 Is checking uniform pixels enough to suppress background errors?

**Contradicted.** Field 470 exposed false detections on flat inputs.
On 72 synthetic images Field 491 rejected M68 boxes whose surrounding
eight-pixel band and interior were uniform on nearly flat scenes.
After JPEG encoding 102 of 222 detections at 0.25 remained, including
all 87 on the JPEG 640 subset. Fields 492–494 linked part of the effect
to padding. Changing it also removed correct detections. Tests 504–505,
508 and 511–513 showed why checking a resized or averaged raster can
discard weak detail present in the source.

The E60 API checks exact uniformity in **original RGB** before resizing.
On the 72 technical backgrounds of Field 579, the API still returned
965 false detections at 0.25 versus 807 for v0.4.0, and 140 versus 97
at 0.50. At 0.25 the number of images with any alarm actually fell from
44 to 39. Counting boxes and counting affected frames answer different
questions. The research decoder without the guard returned 1,305 and
199 on the corresponding panel. Keep that baseline separate.

Field 582 tested a single score mapping across inputs. At a score of
at least 0.25 it recovered recall on 768 dev photos (76.57% versus
74.40% for v0.4.0 at IoU 0.50) with fewer false positives (6,021
versus 7,205). On the 72 backgrounds the same mapping produced 2,428
false positives versus 807. At 0.50 it produced 463 versus 97.
Lowering the cutoff can recover missed objects, but it keeps every
background detection that was already above the cutoff.

<a id="e04"></a>

### E04 Can a second pass or a simple contrast rule remove the remaining errors?

**Contradicted.** Fields 575–576 compared padding and position-dependent
corrections. A second pass on an image filled with the mean color
reduced the 30-background counts to 44 and 2 at 0.25 and 0.50. On
another 256 backgrounds it still returned 516 and 49. The intervention
passed seven of ten checks and doubled the number of detector views.

Fields 577–578 varied the sign of a local contrast. On 128 noisy gray
backgrounds with 32 point locations, changing each point by −120 versus
+120 RGB levels gave **3,539 versus 293 bird detections** at 0.25.
Tests 539–548, 583–584 and 603–612 varied texture, support, compression,
placement and contrast. Rules that suppressed the artificial pattern
also risked losing genuine local structure. Require both known empty
images and weak positive controls. No camera error rate follows from
these synthetic counts.

<a id="e05"></a>

### E05 Can direct penalties for empty scenes preserve weak targets?

**Contradicted.** Field 507 compared two seeds on 768 dev images,
30 technical backgrounds and 126 insertions. The global rule removed
all 891 and 135 false detections at the two cutoffs, but lost every
one of E60's 19 detected insertions. Training with an empty-background
penalty kept 17 of the 19 and added eight, losing 0.2272 dev AP against
ordinary continuation. Higher totals can hide repeated misses.

Field 552 tested two seeds for 55,304 updates each per arm. Restricting
the added gradient to semantic heads, with or without inserted positives,
failed on fills. The broader penalty lost weak targets. Fields 553–557
also varied running means, variances, stages and calibration images.
Restoring AP could bring the background errors back. Hold normalization
fixed when testing the next intervention.

## Two release trials

<a id="e06"></a>

### E06 Do paired empty and weak images improve general detection?

**Inconclusive.** Field48 completed six matched groups at epoch eight
on the 110,607-image fit pool. C and P updated the dense network.
H and Q updated only heads. P and Q added an empty background and a
weakened insertion every fourth step. Normalization statistics, Strip
and Match stayed fixed. All four variants started from E60. AP came
from the evaluation reports on 768 dev images. The return lacked raw
boxes for a fresh AP calculation.

| Mean over six seeds | AP | Small AP | Technical FP at 0.25 | Photo TP at 0.25 | Photo FP at 0.25 | Photo TP at 76 FP | Photo TP at 768 FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| C, dense | 48.158 | 31.166 | 26.0 | 3,633.5 | 1,955.2 | 1,723.5 | 3,171.5 |
| P, dense with pairs | 48.049 | 31.060 | 0.0 | 3,642.7 | 1,940.0 | 1,717.8 | 3,165.0 |
| H, heads | 48.414 | 31.657 | 1,102.0 | 3,657.5 | 1,937.8 | 1,823.7 | 3,174.2 |
| Q, heads with pairs | 48.423 | 31.851 | 175.3 | 3,665.3 | 1,945.3 | 1,804.2 | 3,173.5 |

The comparison that isolates pairs for the heads is **Q minus H**.
It saved 926.7 detections on 72 technical backgrounds but added 7.5
false detections on dev photographs. At 76 FP it lost 19.5 hits on
average and lost in every seed. At 768 FP the mean change was −0.67.
The AP gain was just 0.009. All six Q fits lost a previously detected
clean target at 0.25 and the same insertion at 0.50. None passed.

A separate Field48 replay weakened Match scoring on 49,152 training
photographs at half contrast. At 0.25 this gained 4,464 hits for
19,478 extra false positives and lost 122 previous target IDs. Stop
that scoring rule. Test natural empty scenes separately from fills.

<a id="e07"></a>

### E07 Can protecting positive scores preserve recall after calibration?

**Contradicted.** Field49 repeated Q on new seeds. R penalized drops
in positive logits relative to frozen E60, S halved the learning rate
and T combined both changes. The primary comparison used all eight
complete groups at epoch eight. A ninth seed had only early reports.

| Mean on dev | Q | R |
|---|---:|---:|
| AP | 48.407 | 48.405 |
| Small AP | 31.697 | 31.716 |
| TP at 76 FP on the measured curve | 1,800.25 | 1,787.50 |
| TP at 768 FP on the measured curve | 3,173.25 | 3,165.13 |
| FP on 72 technical backgrounds at 0.25 | 174.88 | 204.00 |

R passed all four checks together in **one of eight** groups. The rule
required every complete group. The weakest condition was preservation
of clean targets. An accurate inserted box with IoU 0.911–0.914 fell
below score 0.50 in six of eight repeats.

The deployment test fixed thresholds on 4,096 training photographs
before measuring dev. All 45 evaluated configurations, including controls
and blends, exceeded both limits. They produced **217–233 FP for a budget
of 76** and **1,143–1,180 for 768**. The earlier H fits were absent.
A separate API check on 512 photographs also exceeded both budgets.
Develop a calibration rule on separate scenes before evaluating a new
candidate. End this training series without selecting a favorable seed.

## Cost and implementation checks

<a id="e08"></a>

### E08 Does E60 retain at least 75% of release throughput?

**Contradicted.** Field49 timed decoded RGB to output on an RTX 3090.
Both models were resident. After eight warm-ups per setup the three
comparisons used 128, 64 and 64 calls respectively. Latency is per
call in ms, including all eight images in a batch. Throughput is in
images per second. Values run from v0.4.0 to E60.

| Call | FPS | p50 ms | p95 ms | Additional allocated MiB | FPS loss |
|---|---:|---:|---:|---:|---:|
| COCO, one image | 62.02 → 41.77 | 13.69 → 23.28 | 25.70 → 25.63 | 83.35 → 91.16 | 32.64% |
| COCO, eight images | 106.00 → 58.79 | 74.90 → 135.50 | 79.37 → 139.35 | 665.05 → 734.80 | 44.54% |
| Predict, one image | 60.48 → 41.56 | 14.17 → 23.74 | 27.64 → 25.56 | 83.35 → 91.16 | 31.28% |

Call order influenced the single-image comparison. In the batch-eight
test E60 lost all 64 pairs. Memory is the increment above resident
allocations. An isolated peak requires a separate run. This test
covered the stock E60 preview. None of the four Field49 training
variants has a throughput result here.

The MPS series 581 and 591–602 examined convolution fusion, reduced
precision, candidate selection and reuse of intermediate results.
Field 601 isolated each model in a separate process on an M4 Max.
Median warm latency over three runs at batch one was 28.836 ms for
v0.4.0, 37.354 for E60 and 24.355 for an optimized E60 prototype.
The prototype's physical peak exceeded v0.4.0 by 26.52 MiB. The smaller
weight representation in 602 changed predictions. Neither optimization
is part of this checkout's standard path.

<a id="e09"></a>

### E09 Does class-wise suppression preserve every thin box?

**Contradicted.** A synthetic CPU test produced identical, extremely
narrow boxes. Class-wise NMS shifts the coordinates by class in FP32.
For class 79 and a maximum coordinate of 640, adding 50,639 to both
639.9990234375 and 640 rounds them to the same value. A side collapses,
both copies can survive, and [the E60 decoder](../../src/volokitin_vision/detectors/field/v05/decode.py)
can raise a box ownership error for the batch. The [v0.4.0 path](../../src/volokitin_vision/detectors/field/v04/__init__.py)
can return duplicates. The full synthetic example returned nine.

All 18 stock CPU checks passed but two of eight added boundary tests
failed. Dropping every side shorter than 1/64 px also removed legitimate
single boxes. A separate prototype repeated suppression in original
coordinates for affected classes, passing all 26 checks. On 256 training
photos per model, no side collapsed and output hashes matched the
originals. The fallback was never exercised on those photos. It remains
outside the package. A [follow-up test](#e12) found a new error at the
100-box limit.

## Decision for v0.5

On 30 December we [published v0.5.0](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0)
as an **explicit whole-frame research preview**. The 24 December plan
allowed a separate choice alongside v0.4.0. It called for higher AP
and small AP, review of all 12 metrics and class losses, threshold
transfer, background checks and API compatibility. The resource limits
were 10 million parameters, 45 MB of weights and at least 75% of
v0.4.0 throughput, with any memory increase explained.

The [compact checkpoint](#e14) improved 11 of 12 point estimates. Two
changes survive a correction for twelve comparisons. Small-object AR fell
0.178 points, within noise, and AP fell in 27 classes. In 1,000 paired image
resamples the 95% intervals for the gains were +0.055 to +0.247 for
overall AP and −0.300 to +0.429 for small AP. The latter remains
uncertain. These intervals omit variation across training runs and
dependence between images of one scene.

| Criterion from the 24 December plan | Outcome |
|---|---|
| Higher box AP | Met. +0.156, interval +0.055 to +0.247 from image resampling of one training run |
| Higher small-object AP | Not established. +0.056, interval −0.300 to +0.429 |
| Review of 12 metrics and class losses | Eleven point estimates rose. Small-object AR fell 0.178, within noise. AP fell in 27 classes |
| Threshold transfer | Not met in Field51, on the dev panel in Field52 or on val2017 in Field54 |
| Background checks | Incomplete. 23 automatically screened images, no human confirmation |
| API compatibility | Met. Same checkpoint format, adapter, flags and defaults as v0.4.0 |
| Throughput and memory | Met on an RTX 3090 in Field53. Not measured for the packaged wheel |
| Outside the plan: tiles and fine-tuning | Not evaluated |

[Field51](#e14) stopped at its primary check on 29 December. Publishing
the checkpoint as an explicitly selected preview was a separate decision
on 30 December.

The [model card](../releases/field-0.5.0/MODEL-CARD.md) reports two
additional checks at 0.25. On 530 Weather images the new model lost
16 matches and returned 463 fewer unmatched predictions. The subset
had no empty frames. On 23 candidate backgrounds, images with any
prediction fell from 12 to 10. The labels still need human verification.
Keep v0.4.0 as the default. Check missed objects and false alarms
on independent scenes with verified backgrounds and weak targets
before switching. Evaluate tiles and fine-tuned models separately.

E60 fits the parameter and file limits at 9,959,669 parameters and
40,438,714 bytes versus 24,067,513 bytes for v0.4.0. Calibration and
background behavior remain unresolved. Both the [stock](#e08) and
[modified](#e13) CUDA paths missed the throughput requirement. The
old release forecast was withdrawn.

<a id="e10"></a>

### E10 Does E60 guidance improve M68 with the v0.4.0 decoder?

**Inconclusive.** The M50 pilot took M68 weights and used the v0.4.0
resize and decoder, dropping voting, Strip and Match. Frozen E60
identified objects where its localization was stronger. These objects
received more training weight. The ground truth still supplied the
classes and coordinates. Only the four prediction heads were trained,
for 32 updates at batch four on 128 COCO train2017 photos. Half the
inputs had their contrast halved.

On 107 other training-set photos, AP for this simplified M68 went from
58.675 to 58.532. Older weights may have seen these images. The sample
was small and the decoder differed from the one behind M68's internal
benchmark comparison in [E01](#e01). Stop this pilot.

<a id="e11"></a>

### E11 Does the improvement from a v0.4.0 start survive on dev?

**Contradicted.** A second pilot used v0.4.0 weights and kept the
5,903,772-parameter graph intact. The guided variant, M50-A, gained
0.138 AP on the 107 photos, only 0.009 over weighting the extra loss
uniformly. The same frozen heads then ran on 768 familiar dev images
at 640, CPU FP32. We counted true positives at IoU 0.50 at two points
on each model's curve. The last column requires both source sides to
measure 20–30 px.

| Start from v0.4.0 | Dev AP | Small AP | Hits at 76 / 768 FP | Of those, 20–30 px |
|---|---:|---:|---:|---:|
| Unchanged | 43.6196 | 24.7073 | 1,501 / 2,889 | 17 / 42 |
| Ordinary continuation | 43.4831 | 24.7008 | 1,526 / 2,892 | 16 / 39 |
| Uniform extra loss | 43.4950 | 24.7710 | 1,539 / 2,893 | 16 / 39 |
| Guided extra loss | 43.4821 | 24.7926 | 1,535 / 2,892 | 16 / 39 |

At 76 FP the guided model found 52 new targets and lost 18. At 768
FP it gained 21 and lost 18. All changes in the narrow size group
were losses. Carrying each model's two thresholds from the 107 photos
to dev gave 149 / 967 FP for M50-A and 146 / 1,018 for v0.4.0. Both
exceeded both budgets. The guided version lost 0.13754 AP to v0.4.0
and 0.01289 to the uniform control. This failed the criteria for
scaling up. A single short fit cannot establish the effect across
training seeds. CUDA throughput for M50-A was not measured.

## Follow-up checks

<a id="e12"></a>

### E12 Does recomputing NMS for collapsed boxes preserve the top 100?

**Contradicted.** The [E09 prototype](#e09) recomputed suppression
without coordinate offsets for each class with a collapsed box. Other
classes can still have rounding errors around IoU 0.55. A CPU check
compared the surviving proposal IDs against a reference that uses exact
fractions, compares boxes within each class and suppresses only above
11/20 IoU.

In a constructed case with 101 proposals, the reference removed only
row 4, counting from zero. The original implementation lost row 1 and
kept row 4. The prototype recovered row 1 in class 79 but still retained
row 4 in class 78. That left 101 survivors. The final cap then removed
row 100, a correct answer that the original code had kept.

Across 200 synthetic E60 inputs, the prototype retained 16,156 of
16,171 reference rows after the cap. The original retained 16,072 and
the minimum-width filter retained 15,305. The separate 101-row test
shows why the total alone can hide a regression. The frequency on
ordinary images is unknown. Check the exact survivor IDs both before
and after truncation for any replacement.

<a id="e13"></a>

### E13 Can faster preprocessing and box handling bring E60 within the speed limit?

**Contradicted.** Field51 kept E60 weights fixed. The prototype prepared
RGB images in parallel, reused one overlap matrix and processed results
for different images in a thread pool. On an RTX 3090, paired FP32 calls
ran from decoded RGB to API output with CUDA synchronization. The
512 training photographs came from the [Field49 timing panel](#e08).
After eight warm-up calls, each input ran in both model orders. E60
needed at least 75% of v0.4.0 throughput in each order and overall.

| Call | Inputs per order | v0.4.0 FPS | Stock E60 FPS | Modified E60 FPS | Required FPS | Modified / v0.4.0 |
|---|---:|---:|---:|---:|---:|---:|
| COCO, one image | 128 | 67.34 | 42.34 | 44.05 | 50.50 | 65.41% |
| COCO, eight images | 64 batches | 104.61 | 58.95 | 58.59 | 78.46 | 56.01% |
| Predict, one image | 64 | 64.75 | 41.92 | 43.11 | 48.56 | 66.57% |

The table gives pooled throughput in images per second. The stock
measurement used a separate timing run. Required FPS and percentages
use the paired v0.4.0 calls from the modified run. The change passed
**zero of nine checks**. At batch eight all 64 inputs fell short after
averaging both orders. Meeting even the pooled requirement would have
required cutting 34.57 ms from a 136.53 ms batch. In a separate profile
of stock E60, NMS and post-NMS feature computation together took 27.02 ms.
This leaves little reason to concentrate further work on those two
stages alone.

Output hashes matched between stock and modified E60 for all 256
mode/input pairs in both orders. The speed failure stopped the study
before the 768-image dev comparison. No new AP, AR or isolated peak
memory measurement for the modified path is available. Keep the
optimization out of the release.

<a id="e14"></a>

### E14 Can supervision from clean images protect a compact detector at low contrast?

**Inconclusive.** Pending on 28 December, the compact Field51 trial
finished on 29 December. Clean-image guidance improved low-contrast
matches at the larger false-positive budget and reduced them at the
stricter one in all three pairs. The trial stopped at its primary check.

All four arms kept the v0.4.0 graph and decoder. They trained only
815,728 of 5,903,772 parameters with fixed BatchNorm statistics.
A frozen v0.4.0 on clean images guided proposal order, confidence
and localization in C and D.

| Input during training | Labels alone | Labels and clean-image guidance |
|---|---|---|
| Original | A | C |
| Half the examples at half contrast | B | D |

The trial reserved 102,415 train2017 images for fitting and two sets
of 4,096 for calibration and transfer. The original weights were
trained on these photographs. In B and D each training image appeared four
times clean and four times at half contrast. The first-epoch screen
passed across three seeds. All twelve runs reached epoch eight.

| Mean on 768 dev images at epoch eight | v0.4.0 | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| Clean AP | 43.620 | 43.563 | 43.694 | 43.630 | 43.763 |
| Clean small AP | 24.707 | 24.828 | 24.920 | 24.790 | 25.023 |
| Half-contrast hits at 76 FP | 1,451 | 1,484.3 | 1,550 | 1,489.3 | 1,534 |
| Half-contrast hits at 768 FP | 2,855 | 2,887.7 | 2,883 | 2,887.3 | 2,895.3 |

These hit counts use each model's curve on the scored panel at
IoU ≥ 0.50. At 768 FP, D gained 15, 12 and 10 hits over B on the
weakened dev images. At 76 FP it lost 24, 17 and 7. Among targets with both sides
20–30 px, the changes at 768 FP were +1, −1 and −1. On clean dev,
guidance added nearly as much AP to A as to B. These repeated fits
share the same images.

**Why Field51 stopped.** D passed eight of twelve checks. It cleared
the minimum mean gain of 0.10 dev AP over v0.4.0 and preserved small
AP and clean hits at both budgets. For 768 images the standard error of a
paired AP difference is about 0.13 to 0.14, estimated by resampling 768 val2017
images for the v0.4.0 and v0.5.0 pair and not on the dev panel, so the
0.10 gate alone was weak evidence. On weakened dev images at 768 FP,
it had to beat v0.4.0 and B on average and B in at least two pairs.
It also beat these two controls on weakened transfer images at the
standard cutoff. Each model took two fixed cutoffs from 4,096 clean
calibration images to the second 4,096. The following counts show
all four failures. The same images supplied the original and
half-contrast versions.

| False boxes after transfer | Limit | v0.4.0 | D, three-seed mean |
|---|---:|---:|---:|
| Clean, strict | 409 | 408 | 428 |
| Half contrast, strict | 409 | 485 | 509 |
| Clean, standard | 4,096 | 4,518 | 4,438 |
| Half contrast, standard | 4,096 | 4,560 | 4,428.3 |

Every fitted model exceeded all four limits. The four conditional
confirmation pairs never ran. The plan designated only D from the
first seed (510501) at epoch eight for further review.

**Field52, 29 December.** A separate replay of saved detections used
the highest cutoff from the full calibration set and its eight groups
of 512, separately per model and budget. On the same transfer panel,
D met all four limits and matched more objects than v0.4.0 under the
new rule. On clean images raising D's strict cutoff from 0.813141
to 0.895801 reduced false boxes from 428 to 100 and matches from 17,184
to 12,527. On 768 dev images the same two cutoffs produced
106 and 1,355 false boxes on clean inputs, 91 and 1,304 at half
contrast, against limits of 76 and 768. This replay left the original
Field51 stop in place.

**Field53, 29 December.** The designated D checkpoint passed all nine
throughput checks on an RTX 3090 at batch one. For each of three modes
(full COCO list, standard and strict), we timed 128 decoded images
in both model orders and checked each order and the pooled result.
The lowest throughput ratio was 99.91% of v0.4.0. Peak PyTorch
allocation was 137.478 MiB for each model.
Order affected timing. This test excludes JPEG decoding and provides
no speed guarantee for the distributed package.

**30 December.** [Field54](#e02) evaluated the same fixed file for
the [public comparison](../releases/field-0.5.0/README.md).
Field55 stopped during a technical check and supplied no verified
measurement. Performance on night scenes remains open.
