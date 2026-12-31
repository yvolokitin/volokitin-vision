# How to read and reproduce a result

[Research roadmap](../research.md) · [Hypotheses](../hypotheses.md) · [All questions](index.md)

Start by checking the model, images and denominator. For example,
[46.95536 on dev](localization.md#reading-the-evidence) and
[43.89867 on val2017](foundations.md#f11) describe the same M68.
Subtracting those scores tells us nothing about an intervention.

## What can be reproduced today?

1. **Public whole-image comparison.** Use the [v0.4.0 checkpoint and checksum](../../DATASETS.md#vv-field-v040)
   and the [v0.5.0 research preview](../releases/field-0.5.0/README.md).
   Run the [COCO evaluation command](../../README.md#reproduce-the-coco-evaluation)
   once per checkpoint with the same original val2017 images and instance
   annotations. Keep preprocessing, category mapping and output cap fixed.
   Record device, software versions, numerical precision and batch size. The
   [evaluator](../../src/volokitin_vision/detectors/field/v04/coco.py)
   saves `predictions.jsonl` and `report.json`. Check image IDs, counts,
   per-class scores and the aggregate metrics. [Field54](preview.md#e02)
   used FP32, TF32 disabled, batch one and one 640 × 640 view on an
   RTX 3090. From package 0.5.1 the evaluator turns off TF32 and automatic
   mixed precision itself and stores the precision settings it read and the
   environment in `report.json`. Its paired AP values were 40.7730 and 40.9294. Earlier
   v0.4.0 runs varied slightly by backend. Use the complete capped list
   for AP. For the default operating point apply score > 0.25 separately.
2. **Earlier releases.** Inspect the [COCO Lab design](../../benchmarks/cocolab.md#what-the-experiment-can-establish),
   [four configurations](../../benchmarks/cocolab.csv),
   [class results](../../benchmarks/cocolab-classes.csv) and
   [limits on reproduction](../../benchmarks/cocolab.md#reproduction-limits).
   For the next release, compare [training arms](../../benchmarks/fieldnext-results.csv)
   and [paired intervals](../../benchmarks/fieldnext-intervals.csv)
   using the [original procedure](../../benchmarks/fieldnext.md#build-and-run).
   Use the historical decoder for historical measurements. The
   [changelog](../../CHANGELOG.md#source-checkout) records changes in
   tiled merging and links the earlier source snapshot.
3. **Local E60 preview (`e60-research-1`, formerly `0.5.0a1`).** With the exact checkpoint, follow the
   [preview instructions](../backend.md#local-e60-preview) and compare
   the results with [E01 and E02](preview.md#e01) on the same backend.
   The package checks the checkpoint digest. The public downloader
   supplies v0.4.0 by default. It cannot fetch E60. Record the weight
   identifier alongside the Python package version.
4. **Pilots and prototypes.** The [pilots](pilots.md) link archived
   methods and measurements. Original imagery and fitted models are
   only partly available. The [local v0.3.0 candidate](releases.md#c13),
   [M68](foundations.md#f11), [S313](transfer.md#t18) and later
   studies have internal evidence. Tables here transcribe aggregate
   measurements. Readers can check the displayed arithmetic to rounding
   precision. They cannot reconstruct missing outputs, repeat the original
   audits or reproduce the training from this checkout.

For unpublished work the study number, comparison and split identify
the source report. When a chapter gives a common protocol it applies
unless an entry specifies a different one. Treat unreported seed counts,
sample sizes, costs, resolutions, intervals and verification steps as
unknown. Never infer a repeat from a second score file.
Some studies used labels to choose proposals or move edges. These
**oracle** comparisons ask what was available under privileged information.
A trained system must earn its own score without access to the labels.

## The released model

The v0.4.0 and v0.5.0 checkpoints share the architecture below.
The [v0.5.0 fine-tuning run](preview.md#e14) updated only the prediction
heads. The library recognizes the exact file digest in the
[model card](../releases/field-0.5.0/MODEL-CARD.md). Preserve the original
bytes when comparing releases.

The [backbone](../../src/volokitin_vision/detectors/field/v04/backbone.py)
adapts the timm implementation of PP-HGNetV2. Initialization comes from
a classifier with the classification head removed. Its weights were
distilled on ImageNet-1k and images mined from ImageNet-22k, which matters
when comparing with detectors trained from scratch. See the
[attribution](../../NOTICE) and [training sources](../../DATASETS.md#vv-field-coco-80-model-provenance).
The extractor contains [2,197,004 of 5,903,772 parameters](../../README.md#how-the-detector-works).
The remaining 3,706,768 implement the project's detection network.
Earlier public models used a ResNet-50 with a different training history.

1. [Prepare the image](../../src/volokitin_vision/detectors/field/v04/__init__.py).
   Resize proportionally to a 640-pixel long side and pad right and bottom.
   The 640 square may contain substantial padding.
2. [Build the pyramid](../../src/volokitin_vision/detectors/field/v04/model.py).
   P2, P3, P4 and P5 sample at strides 4, 8, 16 and 32. Subtract the
   local 2 × 2 RGB mean and rearrange each 4 × 4 residual patch into
   channels. Project these to 16 extra channels on P2. This retains
   within-cell contrasts that averaging would lose.
3. **Exchange context.** Blend average and peak responses on a 20 × 20
   grid with the coarsest features. Attention produces position-dependent
   gains and biases for each level. A top-down path carries context to
   the fine grid. A bottom-up path sends the updated features back.
4. **Predict locally, compete globally.** Each head predicts 80 class
   logits and four 17-bin distance distributions. The square contains
   160² + 80² + 40² + 20² = 34,000 cells. The
   [decoder](../../src/volokitin_vision/detectors/field/v04/learn.py)
   masks centers in padding and selects the top 800 location–class pairs
   from up to 2,720,000. Several pairs can share a location. It converts
   the selected distances to corners, clips boxes and rejects empty ones.
   [Class-wise non-maximum suppression](../../src/volokitin_vision/detectors/field/v04/__init__.py)
   at IoU 0.55 removes overlapping competitors before the global limit.

**Prototype terminology.** H640 uses the [partial short-side stretch](foundations.md#f09)
on a 640 canvas. In the denser-path studies, H also names the intermediate
detector with that geometry before the two late heads. M68 uses a single
[average of two weight snapshots](foundations.md#f11), recalibrated
BatchNorm statistics, coordinate votes from neighbors, Strip for side
refinement and Match for quality scoring. S313 [repeats early layers](transfer.md#t19).
Its extra arithmetic remains even when parameter tensors are shared.

## Data and selection

| Stage | Role | What a score can establish |
|---|---|---|
| Fit and calibration | Update weights, heads and stored statistics. Train diagnostics may use familiar images. | Learnability and debugging. A split unseen by a new head can still be familiar to the backbone. |
| Dev | Explore and select. The later COCO series used 768 train2017 images. | A decision to continue under the stated criteria. Repeated searches can reward chance differences. |
| Confirm | Check a fixed candidate on 1,732 other train2017 images in that series. | Evidence beyond dev. Earlier experiments have used these images too. |
| Full val2017 | Evaluate the frozen choice on 5,000 original images with 80 categories. | A common benchmark. Prior use and any selection on it must be disclosed. |
| Independent test | Keep images, nearby duplicates, decisions and feedback out of the entire development cycle. | An external check of generalization under the declared protocol. |

**Earlier models.** The [first public recipes](../../DATASETS.md#vv-field-v010-and-v020)
used 118,253 train2017 images after excluding 34 examples. The
[Field Next screen](../../benchmarks/fieldnext.md#experimental-design)
had its own exclusions. Earlier parents could already have seen those
images. VFL won the development comparison. Scale became v0.2.0
[after inspection of validation](releases.md#c11). The 640 core in
that release had an additional 64-pixel border on each side.

**v0.4.0 and descendants.** From 118,287 train2017 images, removing
34 demo images, 768 dev and 1,732 confirm leaves **115,753**. The
[Field 85 split check](foundations.md#reading-the-evidence) examined
IDs and file and decoded-pixel hashes. The 6,144-image head fit and
1,024-image normalization sample shared 57 training images. That overlap
is within fit. [Field 316](transfer.md#t18) checked the confirmation
boundary again. The [matched continuations](controls.md#matched-development-results)
used draws from the fit pool. Hashes do not detect all related scenes.

### Which 5,000 images?

Three collections have that size. The original **val2017** benchmark
is separate from the following two partitions of **train2017**.
The exclusions apply to future fits. They cannot erase what an older
backbone, teacher or normalization pass may already have seen.

| Step | Images removed from fitting at this step | Fit pool left |
|---|---:|---:|
| train2017 | — | 118,287 |
| Demo, ordinary dev and confirm | 34 + 768 + 1,732 | 115,753 |
| DR19-H reserve and identified neighbors | 5,000 + 146 | 110,607 |
| dev22 revision 3 and additional exclusions | 5,000 + 1,270 | 104,337 |

**DR19-H** is a closed reserve. The later 110,607-image pool still
contains dev22. Models descending from the original Field weights cannot
claim an independent DR19-H evaluation. This also applies when a new
head alone was fitted on a smaller list.

**Field v0.5.0** split those 110,607 images into 102,415 for fitting,
4,096 for calibration and 4,096 for threshold transfer. The ordinary
768-image dev panel stayed separate. A weakened copy and its original
share the same scene. [Field52](preview.md#e14) reused the transfer
panel after Field51. [Field54](preview.md#e02) used val2017 with
the candidate and the operating points fixed in advance.

**dev22** is a development panel for new training runs. Revision 3
supersedes the provisional boundaries. The training list is called
**train22**. Exclusions cover identified relatives of evaluation images.
Zero shared IDs cannot prove the absence of all related scenes. Earlier
diagnostics and older weights may have used these photographs. Check
the ancestry of teachers, normalization, cached features, crops and
resume checkpoints as well as the current image loader.

The [replay check](origin.md#o15) used the accepted lists without
scoring dev22. [Origin 693](origin.md#o18) trained eight models on train22 and
used the original 768 dev images for screening after 16 epochs at a
common inference size of 640. The returned metrics allow paired
subtraction. Recomputing AP requires the original predictions.
Neither study provides a dev22 accuracy result. Keep flight or scene groups together in the
[separate aerial evaluation](#drone-detection).

## COCO scoring and uncertainty

The 1.0 target requires one model and one 640 × 640 pass. Limit the
**detector** to 100 results per image across all classes. The
[COCO evaluation path](../../src/volokitin_vision/detectors/field/v04/coco.py)
uses category-aware bounding-box evaluation. Its default `maxDets`
settings of 1, 10 and 100 apply within image and category. Report
standard AP at 100 over IoU 0.50 through 0.95 in steps of 0.05, with
101 recall samples. Include AP50, AP75, size breakdowns and AR.
An output file with 300 predictions per image can change AP even when
the evaluator settings are identical. [Field 451](ranking.md#r03)
separates the pool processed from the number emitted.

- AP and average recall (AR) are points out of 100. Multiply fractions
  by 100 once. Subtract original scores before rounding. Changes in a
  fraction expressed as a percent are percentage points (pp).
- Intersection over union (IoU) divides overlap area by union area.
  Coverage can allow one proposal to explain several labels. Maximum
  one-to-one matching uses each box once. Reoptimizing at each step
  can change the matched identities. COCO AP also depends on confidence
  order, false detections and category-specific matching.
- Pair image resamples across variants and specify the confidence level,
  draw count and sampling unit. For correlated observations use entire
  clips, scenes or flights. A paired image interval conditions on the
  trained models. Report seed-level differences, data orders and
  independent training repeats separately.
- A mean improvement versus frozen weights can reflect additional updates.
  Use an unchanged continuation with the same samples and compute.
  Compare a new branch to an equal-capacity control as well. Report
  all coupled changes, reused controls and failed criteria. Never add
  gains from separate edits to forecast a combined detector.

## Drone detection

Split flights and scenes **before making crops**. Keep neighboring frames,
near duplicates and alternate crops together. Use calibration flights to
fix thresholds and routing policies. Score held-out flights once. Report
real 4K and real 8K separately, with camera, altitude or scene strata
where available. Simulated resizing is a separate sensitivity test.
The [original development panels](../../DATASETS.md#additional-evaluation-data)
used 32 UAVid frames, 45 maritime frames with swimmer proxies and four
8K frames. One scene supplied 190 of 192 preliminary 8K labels. Check
unmatched detections for incomplete annotations before inferring precision.

| Size slice | Definition in original coordinates |
|---|---|
| Both sides 20–30 px | Width and height each in the inclusive range. |
| Short side 20–30 px | The smaller dimension is in range. Include elongated objects and report how many also qualify above. |
| COCO small | Use the evaluator's annotation-area range up to 32² px². Preserve the evaluator boundary rule. A strict less-than diagnostic needs its own label. |
| Early short-person studies | Height below 12 px. Preserve this historical denominator. |

Compare a whole-frame pass, an overlapping fixed grid and adaptive windows
with the same measured time budget **per original frame**. Also match
view counts to isolate allocation. Disclose source window size, resized
input, overlap, context, thresholds and merge rules. Include the overview,
routing decision and skipped areas. Map detections to original coordinates
and merge once before scoring against the entire frame.

Report AP, AR, misses, recall at fixed false positives per frame, p50
and p95 latency, complete frames/s and peak memory. Count all views,
transfers, resizing, inference and stitching. Give per-flight results
and uncertainty. A threshold chosen on the evaluation set is a retrospective
operating point. Test a frozen threshold separately to reveal drift.

**VisDrone DET has its own evaluator.** Follow the
[verified protocol](../../benchmarks/vismetric17.md#protocol-details)
with categories 1–10, pedestrian and people separate. Apply category-0
region filtering to labels and detections. Category 11 creates no ignored
region. Respect the zero-flag matching rule for repeatable ignored matches.
Order detections across classes before the image limits. Report weighted
AP with 500 detections and AR1/10/100/500. The category weights depend on
image frequency. Keep the optional macro average separate.

## Comparing detectors

For a 2.0 comparison, date the search and include the strongest available
systems at that date. Link primary results, exact model revisions and
licenses. Distinguish reported numbers from measurements on the same
test harness. Have an independent evaluator score the frozen systems
on unseen data. Publish both of the following comparisons.

- **Matched budget.** Align training data, additional labels, pretraining,
  teacher access, resolution, passes, candidate and output limits, latency
  or compute budget and hardware. Document remaining differences.
- **Best available configuration.** Allow each system its strongest
  declared recipe. Identify ensembles, test-time augmentation, repeated
  layers, tiling, extra data and larger output budgets explicitly.

Use identical splits, category mappings, evaluator versions and ignore
rules. Record precision, quantization, compiler, runtime, device, memory,
batch size, concurrency, warm-up, synchronization, input and output timing
boundaries and repetitions. Report accuracy and uncertainty alongside
throughput, latency distribution and peak memory. List parameters,
arithmetic and measured time separately. A value in a target range
cannot establish leadership by itself.

## Adding an experiment

1. Reuse an ID when testing the same prediction. For a new question take
   the next unused number in its chapter and add a permanent lowercase
   anchor. Link the entry in the [index](index.md) and update the
   [counts](../hypotheses.md#how-to-read-a-verdict) and cutoff.
2. Before evaluating, record the mechanism, prediction, baseline,
   intervention, size slices, thresholds, stopping rule, split exclusions,
   budget, seeds, intended finalist and tests that would overturn the
   conclusion. Include a plain continuation whenever adding training.
3. Add a dated result with absolute values, paired changes, uncertainty,
   adverse outcomes and missing evidence. Link public files or identify
   the study and mark the evidence as unpublished. Never expose private
   inputs. Report technical failures separately from scientific outcomes.
4. State exactly what was checked. **Rescoring saved predictions** tests
   metric computation. **Fresh inference** tests the checkpoint and
   execution path. **Repeated training** tests sensitivity to optimization
   and sampling. Record who independently checked which comparison and
   how. A checksum only verifies file identity.
5. Keep the earlier verdict and its date when the decision changes.
   Add the evidence that changed it, the new verdict, action and next
   decisive control. Check links, unique IDs, table widths, units and
   arithmetic before updating the overview.
