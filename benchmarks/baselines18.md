# Pilot 18 · Frozen detector controls

## Question and scope

How much of a gain on a high-resolution frame could a stronger pretrained
detector or a larger network input explain? This control keeps the original
pixels, class mapping, windows, merge and detection caps fixed. All numbers
describe development data. No test split was read. The separate VisDrone
experiment uses a task-specific checkpoint and all ten native classes.

The starting point is the [Pilot 09](rtx09.md) validation package. It holds
32 UAVid frames from two locations (407 boxes, 406 small), 45 SeaDronesSee
frames from 15 clips (172 swimmers, 59 small), and four native 7680×4320
frames from two scenes (192 boxes). One scene, Griffith Observatory, contains
190 of the 192 boxes and all 40 small boxes. UAVid boxes come from mask
components. A person absent from that export counts as an unmatched
prediction. COCO's `person` label also covers people outside the swimmer
task. Treat the error counts as specific to these annotations.

## Frozen COCO controls

* RF-DETR Small at 512, 768 and 1024 formed the first fixed set. A second
  plan added 640 to match EdgeCrafter ECDet-S and H2-DETR-S before running
  those three controls. Each control uses frozen COCO weights.
* Each 1024×1024 window, with nominal overlap 192, is resized to the stated
  input size. Batch size is four, including a shorter final batch when
  necessary. Each adapter may return up to 300 candidates per window across
  classes. Keep `person` (COCO ID 1) with score > 0. Save these candidates
  in source coordinates, apply `seam_nms` at IoU 0.50 with its independent
  0.25 seam threshold, and keep up to 500 boxes per frame.
* AP and small AP are in points at IoU 0.50 to 0.95 by 0.05, 101 recall
  levels, maxDets 500, using the full retained score range. Small means box
  area < 1,024 original pixels². TP/FP/FN use score > 0.25 and IoU ≥ 0.50.
  The last column uses a separate threshold per row, chosen on all frames
  of that cohort to allow at most 0.5 unmatched detections per frame on
  average. This is an exploratory calibration estimate.
* Apple M4 Max, MPS, eager float32, PyTorch 2.15.0, RF-DETR 1.13.2.
  One warm-up and one measured repeat. Concurrent CPU and GPU load limits
  the usefulness of latency comparisons. Raw records include timing. Each
  result was replayed from per-window candidates and separately checked
  against pycocotools and a separate matching implementation.

| Data | Detector | Input | AP | Small AP | TP/FP/FN | Small TP at budget |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8K | RF-DETR-S | 512 | 52.722 | 28.078 | 163/51/29 | 3 |
| 8K | RF-DETR-S | 640 | 55.067 | 24.480 | 159/50/33 | 1 |
| 8K | RF-DETR-S | 768 | 56.920 | 28.082 | 167/40/25 | 2 |
| 8K | RF-DETR-S | 1024 | 55.011 | 30.140 | 175/45/17 | 1 |
| 8K | H2-DETR-S | 640 | 56.838 | 31.869 | 161/72/31 | 5 |
| 8K | ECDet-S | 640 | 53.336 | 30.182 | 162/74/30 | 8 |
| UAVid | RF-DETR-S | 512 | 2.731 | 2.838 | 70/206/337 | 10 |
| UAVid | RF-DETR-S | 640 | 3.610 | 3.754 | 101/245/306 | 9 |
| UAVid | RF-DETR-S | 768 | 4.010 | 4.241 | 106/235/301 | 8 |
| UAVid | RF-DETR-S | 1024 | 4.914 | 5.107 | 124/259/283 | 9 |
| UAVid | H2-DETR-S | 640 | 3.057 | 3.428 | 80/226/327 | 11 |
| UAVid | ECDet-S | 640 | 1.984 | 2.333 | 67/273/340 | 5 |
| Sea | RF-DETR-S | 512 | 18.837 | 14.898 | 123/228/49 | 7 |
| Sea | RF-DETR-S | 640 | 20.524 | 13.198 | 125/244/47 | 7 |
| Sea | RF-DETR-S | 768 | 20.709 | 16.406 | 128/201/44 | 5 |
| Sea | RF-DETR-S | 1024 | 21.685 | 19.358 | 128/207/44 | 7 |
| Sea | H2-DETR-S | 640 | 14.419 | 11.726 | 97/250/75 | 5 |
| Sea | ECDet-S | 640 | 20.524 | 19.957 | 132/335/40 | 18 |

RF-DETR at 1024 had the highest fixed TP on native 8K and UAVid. In the 8K
set, RF at 768 ranked first on all-size AP and H2-DETR at 640 on small AP.
Each of the six controls found both Oregon Coast labels, one per frame.
At matched 640 input size RF led on UAVid small AP and ECDet-S led on Sea.
The size of the cohorts and the change in rankings limit generalization.

### Comparing VV Spatial with the 640 controls

The [comparison CSV](spatial-comparison.csv) contains one row per model,
training run and evaluation set. It combines the nine 640-input results
above with twelve evaluations of the [VisDrone-initialized VV Spatial models](pilot17.md#measured-transfer).
We rescored saved detections on the same frames, with the same person labels,
AP evaluator, 500-box limit and score > 0.25 for counts. AP columns use
points out of 100. Precision and recall use percentages.

For VV Spatial, average each metric over seeds 42, 17 and 91 within each
training and evaluation pair. The two 8K evaluations use the same four
frames with different weights. Neither model trained on 8K. Each COCO
control has a single published checkpoint. We counted parameters in the
inference networks, including the original COCO heads for the three controls
and a one-class head for VV Spatial. H2-DETR-S and ECDet-S use their
authors' `deploy()` conversion. VV Spatial ran on CPU and the controls on MPS.
The comparison measures complete systems with different training and input
budgets. It does not isolate the effect of architecture or establish a speed advantage.

## Where the misses arise

These are post hoc diagnostics on the same saved detections. One proposal
at IoU ≥ 0.50 suffices to cover a label and may cover several labels.
Coverage therefore bounds what re-ranking alone can achieve. This check
uses person proposals saved after the adapters' own top 300 limit. The union
uses all six configurations and ignores their combined cost and duplicate
predictions.

| Small labels | GT | RF-1024 before merge | RF-1024 after merge and cap | Union before | Union after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K | 40 | 40 | 38 | 40 | 40 |
| UAVid | 406 | 202 | 190 | 234 | 227 |
| Sea | 59 | 48 | 45 | 54 | 52 |

On UAVid, 172 of the 406 small labels lack a matching proposal before the
merge even across all six controls. For the 127 boxes shorter than 12
pixels the union covers 27 at both stages. This drops to 0.0625 on average
after applying the 32 [horizontal label shifts](geometry10.py). The union
covers 17 of 44 short labels at lakeside and 10 of 83 at the residential
site. After merge and cap RF-1024 covers 19, H2-DETR 16 and ECDet 1.
At score > 0.25, the corresponding short-label TP counts are 6, 1 and 0.
Prioritize proposal quality before suppression as well as score calibration.

A second diagnostic set the score threshold on all other capture groups
before scoring one held-out group at a time. Summing errors across groups
exceeded the budget on every row. The counts ranged from 11 to 29 against
2 on 8K, 24 to 33 against 16 on UAVid, and 25 to 30 against 22 on Sea.
These thresholds require independent calibration before deployment.

A device cross-check compared scores > 0.25 across all classes on the first
four UAVid windows for each external COCO control and the first four
VisDrone frames for the dedicated checkpoint. All 799 detections matched
between MPS and CPU using one-to-one assignment within class. Minimum
paired IoU was 0.99997 and maximum absolute score change was 0.000059.
This small check does not establish equality across the complete datasets.

## H2-DETR-S on VisDrone2019-DET val

The [authors' VisDrone configuration](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/configs/visdrone/h2detr_s_visdrone.yml)
uses a dedicated ten-class checkpoint. Run each full image at 640×640.
Retain all 300 ranked query/class pairs per image. Keep the unrounded
pixel coordinates, add one to the zero-based category index, and supply
the saved rows along with original image sizes to
[`vismetric17.score`](vismetric17.md). The toolkit weights each class by
the number of images in which it is present. The macro column weights
active classes equally. For a separate COCO calculation, omit ground truth
categories 0 and 11, use the same predicted boxes, and apply pycocotools
with maxDets 100. AP values are in points throughout this table.

The [published H2 configuration](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/configs/visdrone/h2detr_s_visdrone.yml)
specifies 162 epochs and a backbone checkpoint. The deployed ten-class
network has 9,885,775 parameters. The local VV Spatial model has 65,134
parameters and starts from scratch. The 548 original images contain
526,608,000 pixels. Whole-image H2 takes 224,460,800 input pixels after
resizing. Native VV Spatial processes 4,275 blocks of 464×464, or
920,390,400 input pixels including context and padding. Pixel counts
alone cannot determine compute cost or throughput.

| Split | VisDrone AP | AP50 | Macro AP | AR500 | COCO AP | COCO AP50 | COCO small AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full val, 548 | 30.985 | 53.857 | 30.709 | 45.468 | 30.296 | 50.437 | 21.132 |
| First 64 by stem | 33.459 | 56.462 | 33.789 | 47.019 | 33.394 | 50.927 | 19.841 |

### Same images and evaluator

The [Pilot 17 models](vision17.py) used two passes over the training
images. We checked all 548 image digests and per-class counts against
the H2 records. Values for VV Spatial follow seeds 42, 17 and 91. The
spread is the sample standard deviation over those seeds.

| Model | VisDrone AP by seed | AP, mean ± SD | Mean pedestrian AP | Mean AR500 |
| --- | --- | ---: | ---: | ---: |
| VV Spatial appearance | 2.017 / 2.130 / 2.003 | 2.050 ± 0.070 | 1.717 | 9.292 |
| VV Spatial detail | 2.749 / 2.807 / 2.313 | 2.623 ± 0.270 | 2.581 | 10.614 |
| H2-DETR-S | One checkpoint | 30.985 | 26.295 | 45.468 |

The detail stream improved on the appearance control in all three pairs
by 0.573 AP points on average. Its mean AP remained 28.362 points below
H2-DETR-S. Training duration, pretraining, parameter counts and image
processing differ, so this gap reflects the full systems.

There are 38,759 non-ignored category 1–10 labels before spatial filtering.
The prefix lacks bus annotations and overlaps the full set. Both sets keep
the two identical JPEGs bearing different names and annotations in the
original release. The [authors' table](https://github.com/Intellindust-AI-Lab/H2-DETR/tree/decdc730f7b0a711d5f36fcd1bb0b4713b73b694#visdrone2019-det-validation-results)
reports 30.0 AP and 50.2 AP50 in a COCO conversion. Our COCO result differs
by +0.30 and +0.24 points respectively. We did not isolate the cause.

For the same saved detections, the seven VisDrone aggregate scores agreed
with a separate Octave run of the [reference evaluator](vismetric17.md)
within 3.6 × 10⁻¹⁴ points on 11 frames. On all 548 frames, the maximum
difference was below 3.3 × 10⁻¹² points with the integral-image loop
replaced by two cumulative sums.

For context, [VGTok, Tables I and II](https://arxiv.org/pdf/2608.28706#page=6)
reports 48.38 AP on VisDrone val for a dense Co-DETR with EVA-02 ViT-L and
48.23 with an 80% token budget. That work uses a separate COCO evaluation
with maxDets 500, an ignored-region rule and 2048×1152 input. Comparisons
against it require matching the dataset conversion, evaluation, input and
training resources. None of the development checks establishes a leaderboard
result.

## Reproduce the controls

Use Python 3.12 with the vision dependencies installed, from the repository
root. Set `DATA` to the Pilot 09 `data` directory, `WEIGHTS` to the original
RF-DETR Small checkpoint, and `RUN` to a fresh working directory. `--data`
requires the three unchanged `valid` subdirectories. Both the annotations
and decoded RGB fingerprints are checked. Choose a fresh output directory
for each invocation.

```sh
export PYTHONPATH="$PWD/src:$PWD"
for control in rf rf640
do
  python -m benchmarks.baselines18 --data "$DATA" --control "$control" \
    --weights "$WEIGHTS" --device mps --output "$RUN/$control"
  python -m benchmarks.baselines18 --data "$DATA" --control "$control" \
    --records "$RUN/$control" --output "$RUN/replay-$control"
done
python -m unittest discover -s tests -p test_baselines18.py
```

An independent researcher with access to the models can also use
[`record`](baselines18.py) with a local zero-argument factory returning
a `volokitin_vision.Model`. Its adapter must implement `predict_batch`,
expose the pinned weight digest, map output head 0 to `person` ID 1, use
max_detections 300 and synchronize its device. Use
`record(dataset(data_path, domain), records_path / domain, name, factory)`
for each key of `COHORTS`. Set `name` to `ec` or `h2`, then use the same
`--records` command with the corresponding control. The local measurement
used original deployment modules, strict state dictionary loading with
`weights_only=True`, bilinear PIL RGB resize to 640×640, ImageNet mean and
standard deviation, and the 300 highest sigmoid scores across all query
and class pairs. Convert each chosen box from normalized center and size
to corner coordinates using the actual window width and height.

[ECDet-S source](https://github.com/Intellindust-AI-Lab/EdgeCrafter/tree/544de39d684e97aa1ff7eae1402fd21eb45b43cc)
and [weights](https://github.com/capsule2077/edgecrafter/releases/tag/edgecrafterv1)
are separate from the [H2-DETR source](https://github.com/Intellindust-AI-Lab/H2-DETR/tree/decdc730f7b0a711d5f36fcd1bb0b4713b73b694)
and [weights](https://github.com/capsule2077/H2-DETR/releases/tag/v1).
Both sets were evaluated privately for noncommercial benchmarking under
the [EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/544de39d684e97aa1ff7eae1402fd21eb45b43cc/LICENSE.md)
and [H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/LICENSE.md)
terms. Their code, checkpoints and local loaders are excluded from this
repository. [UHR-DETR](https://github.com/Li-JingFang/UHR-DETR/tree/7191833a4a2d87d6541c606282326a0c7d39e175)
documents training on STAR and testing with a caller-provided checkpoint.
No compatible checkpoint for these tasks was verified in that source.

| Checkpoint | SHA-256 |
| --- | --- |
| rf-detr-small.pth | `d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33` |
| h2detr_s.pth | `9cda6c62f2244d9839bdb33f6689d00e4fcb17eb8e81b5baa2d0880a00febe00` |
| ecdet_s.pth | `35340a45101d24a094becf8776aeaa327c9e6b37453e5e81dfd2923c134c4619` |
| h2detr_visdrone_s.pth | `1c556817f9a4ae1662a2331dd4c8c8de7a403f4de4c666f90fbb9c3762c22258` |
