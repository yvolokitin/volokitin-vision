# VV Field Edge

**34.91 COCO box AP, 9,987,081 parameters, one 640 × 640 image per forward.**
We trained a query decoder and an independent head that predicts the position
of each box edge. Both use features from the same VV Field network. The local
Edge bundle adds 148,997 parameters to the [released Wide-Rank](cocolab.md)
network. The 51 AP research target remains 16.09 points away.

[Validation and hashes](field-decoder.csv) · [80 categories](field-decoder-classes.csv) ·
[Paired intervals](field-decoder-intervals.csv) · [Selection data](field-decoder-selection.csv)

## Full validation on 15 December 2026

COCO val2017, 5,000 images, 36,335 non-crowd labels, 80 classes.
COCOeval bbox AP averages over IoU 0.50 through 0.95 in steps of 0.05.
Each model emits up to 100 detections per image. We evaluated loaded ZIP
files from a fresh process. A hook on the first feature layer counted exactly
5,000 inputs per new model. No mirrors, test-time ensembles or external
detector scores entered the evaluation.

| Model | Input | AP | AP50 | AP75 | Small | Medium | Large | AR100 | Person AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wide-Rank | 768 | 33.80 | 51.81 | 36.82 | 18.12 | 37.56 | 44.13 | 51.90 | 50.21 |
| [Compact100](field-next-local.md) | 640 | 34.33 | 52.99 | 37.29 | 18.69 | 37.84 | 44.58 | 52.02 | 50.54 |
| Letterbox100 | 768 | 34.34 | 52.95 | 37.30 | 18.52 | 37.79 | 44.49 | 52.16 | 50.66 |
| Context | 640 | 34.58 | 53.46 | 37.51 | 18.93 | 38.27 | 44.83 | 51.94 | 50.42 |
| **Edge** | **640** | **34.91** | **53.47** | **37.76** | **19.01** | **38.50** | **45.38** | **52.60** | **50.77** |

The 768 inputs include 64 pixels of padding on each side of a 640 core.
Edge gained 1.108 AP over Wide-Rank with a 95% paired image bootstrap
interval of +0.907 to +1.435. Against Compact100 the gain was 0.584
(+0.457 to +0.827). AP improved in 73 of 80 categories against the parent.
Sheep lost 9.525 AP. Heavily populated scenes contribute many high-confidence
unmatched detections in this class. All original annotations and all images
were retained. An independent COCOeval replay matched every category AP
and all 12 aggregate metrics for both new models.

**What changed between Context and Edge?** Image IDs, category IDs, scores
and their order matched exactly across 500,000 detections. Edge moved all
500,000 boxes, with a median IoU of 0.9612 between old and new boxes.
The change alone contributed +0.332 AP (+0.264 to +0.411), +0.004 AP50,
+1.088 AP90 and +0.658 AR100. The benefit was stronger on large objects
(+0.550 AP) than small ones (+0.078). The interval for small objects spans zero.
All intervals use 1,000 paired draws with seed 20261215 and fixed weights.
They exclude training variability. Repeated use of val2017 in this research
program makes this an exploratory validation result.

## Architecture and provenance

The [Wide-Rank network](../src/volokitin_vision/detectors/field/multi.py)
has 9,838,084 parameters. It uses an ImageNet-initialized ResNet-50 trunk
through layer3, a VV detail path, bidirectional multiscale fusion and four
dense prediction heads. Its original training adapted the middle and deep
trunk layers as well as VV layers. This experiment freezes that network.
No other object detector initializes the heads or supplies training targets.
The [Relay study](relay.md) has different origins and separate checkpoints.

1. [Feature extraction](field_decoder_data.py) resizes the long side to 640,
   pads on the right and bottom, and retains the original scale factors.
   Four levels with strides 4, 8, 16 and 32 supply 800 proposals. Class-wise
   NMS and weighted box voting seed up to 150 queries. Each carries its class,
   confidence, location and 36 statistics of support and competition.
2. [Context](field_decoder.py) adds 58,001 parameters. Four attention heads
   choose among 20 samples per query, at the center and near each side at
   four resolutions. A second attention operation exchanges information
   between queries using class agreement, IoU and area ratios. Training
   predicts a confidence residual and four side offsets. Selection retained
   only the confidence residual. The parameter count includes all outputs.
3. [Edge](field_edge.py) adds 90,996 parameters. Its independent head reads
   center features, signed differences of opposing sides and their deviations
   from the center. Each edge has 33 displacement bins from −0.24 to +0.24
   in units of width or height. An interpolated classification loss and a
   smooth L1 penalty supervise the distribution and its mean. The selected
   decoder uses the posterior mean and clips coordinates to the original image.

## Selection before validation

We cached 16,384 train2017 images using seed 6150, excluding the 2,500
held-out IDs and 34 demo sources. The [training targets](field_decoder_targets.py)
follow one-to-one COCO assignments at each IoU threshold with crowd handling.
Of 2,403,080 usable queries, 108,056 had a positive match. The base network
already trained on train2017. Dev and reserve therefore measure continuation
selection, with a different interpretation from the validation table above.

The [decoder protocol](field-decoder-plan.txt) fixed eight AdamW epochs,
batch 64, seed 6151. The 512-image dev split contains 79 scored classes.
The 1,654-image reserve includes all 80. The winner and its weights were
locked before reserve. Only a positive AP change against Compact100 could
advance at either step.

| Decoder | Dev AP with new scores | Dev AP with scores and boxes |
|---|---:|---:|
| Proposal statistics | 41.524 | 41.469 |
| Statistics and local visual attention | 41.648 | 41.614 |
| Local attention and query interaction | **42.016** | 41.972 |

Compact100 scored 41.634 on dev. On reserve, Context reached 41.428 against
40.947 (+0.481, paired interval +0.247 to +0.850). The [separate edge
experiment](field-edge-plan.txt) then held scores fixed, trained on positives
for 12 epochs with seed 6152 and compared two offset rules on dev. Mean
scored 42.378 and median 42.191. On reserve the mean reached 41.687 AP
and 45.929 AP75, beating Context on both required metrics. This follow-up
reused the development splits. The edge rule was locked before its validation.

The [resolution study](field-resolution-plan.txt) tested the same Edge
weights at 512, 640, 768, 896 and 1024. Dev AP was 40.69, 42.38, 41.03,
37.63 and 35.19 respectively. Increasing the side to 1024 raised small AP
from 28.66 to 29.58 while large AP fell from 56.96 to 37.94. We kept 640.
No alternative resolution reached validation.

A [separate learned selector](field_set_lab.py) removed hard NMS. On
reserve it gained 0.242 AP over native Wide-Rank (−0.004 to +0.503)
and lost 0.230 small AP, exceeding its predeclared 0.20 loss allowance.
We stopped it before val2017. This run used 8,192 training images,
native resolution with padding and a 6,556-parameter selector.

## Speed and operating limits

| Same M4 Max session | FPS | Mean ms | Median ms | p95 ms |
|---|---:|---:|---:|---:|
| Wide-Rank | 33.93 | 29.48 | 29.42 | 30.81 |
| Compact100 | 36.93 | 27.07 | 27.01 | 28.52 |
| Edge | 32.37 | 30.89 | 30.80 | 32.39 |

The [timer](field_decoder_speed.py) used the first 128 sorted COCO JPEGs
twice. It cycled through the six model orders and reversed each order on
the second pass, with four warm-ups per pass. Batch one, decoded RGB to
filtered boxes, score above 0.25, including CPU processing and MPS
synchronization. File reads, JPEG decoding and serialization are excluded.
The backbone ran on MPS and the learned query heads on CPU. Validation
used no 0.25 cutoff. These rates apply to a single view.

With the final 100 detections per image fixed, 5,551 labels have no box at
IoU 0.50 even when class is ignored. Of these, 4,335 are small. Requiring
the correct class raises the count to 6,807. A coverage test allows a box
to cover multiple labels. For a separate optimistic AP ceiling, we used
maximum one-to-one matching independently per image, class and IoU, with
perfect precision up to the maximum recall at each threshold. This gives
52.60 AP for the fixed Edge output. Reaching 51 by changing confidence alone
would require closing roughly 91% of this optimistic gap. The next priority
is generating and localizing small-object proposals before the final top 100.

## Use local weights

Run from the source checkout with the Field extra. The GitHub and Hugging Face
Wide-Rank downloads contain the parent. Edge requires its own bundle with
both parent and decoder weights. It is an offline research inference model
for 80 COCO classes. Custom-class training still uses the [Field trainer](cocolab.md#use-the-models).
An Edge ZIP cannot be passed directly to that trainer.

```bash
python -m pip install -e '.[field]'
python -m benchmarks.field_decoder_bundle predict --checkpoint VV-Field-Edge.zip \
  --image photo.jpg --threshold 0.25 --device mps --output boxes.json --overlay marked.jpg
python -m benchmarks.field_decoder_tiled --checkpoint VV-Field-Edge.zip \
  --image photo.jpg --classes person --device mps --batch-size 8 --output new-run
```

The second command combines a whole-frame pass with overlapping 640-pixel
windows. It accepts local boxes up to 248 pixels across, with four pixels
of clearance from internal crop boundaries, then applies class-wise NMS.
This preserves access to small details at the cost of more computation.
Use a new output directory. CPU and CUDA are also valid device arguments.

Two illustrative images show why both modes matter. At score >0.25, the
overview alone found all five Floorball players without a false person
detection. Tiling added one duplicate. On Oregon 8K the overview missed
two visible people. Tiling found both and a false positive on rocks.
Oregon lacks exhaustive labels. On M4 Max, changing from one to eight views
per batch reduced RGB-to-box time from 1.74 to 1.27 seconds at 4K and from
7.01 to 4.21 seconds at 8K. All 15 detections across classes retained their
coordinates and labels. These were single runs without warm-up.

## People on original 4K and 8K frames

We replayed the released Wide-Rank predictions and evaluated Edge on the same
[Pilot 31](pilot31.md) source frames. AP uses all scores after a 500-box limit
across classes, followed by the person filter. Counts use score >0.25 and
IoU ≥0.50. The 448 experiment reads smaller windows from the original photo
and enlarges each to 640. Its 192-pixel overlap permits a 184-pixel local
side limit. The network weights and the score threshold are unchanged.
This compares complete pipelines, including their different tiling rules.

| Pipeline | 8K TP / FP | UAVid TP / FP | SeaDronesSee TP / FP | Total TP / FP / FN | Person AP | Small TP |
|---|---:|---:|---:|---:|---:|---:|
| Wide-Rank | 161 / 36 | 65 / 94 | 75 / 98 | 301 / 228 / 470 | 19.64 | 115 |
| Edge, 640 windows | 154 / 23 | 47 / 49 | 62 / 59 | 263 / 131 / 508 | 20.45 | 88 |
| Edge, 448 windows | 151 / 31 | 72 / 79 | 66 / 75 | 289 / 185 / 482 | 19.02 | 114 |

Of 771 people in 81 images, 505 count as small. Edge at 640 lost 38 true
positives and removed 97 false positives relative to Wide-Rank. Precision
rose from 56.9% to 66.8% and recall fell from 39.0% to 34.1%. Its pooled AP
gain was +0.81 with a 95% paired group interval from −0.13 to +1.19
(2,000 draws over 19 groups, resampling within each dataset). A single
group accounts for 190 of 192 people in the four 8K frames. These data do
not establish a general advantage on high-resolution photographs.

A post-hoc check with a lower Edge cutoff of 0.15 gave 318 TP and 231 FP.
At the original 0.25 cutoff Wide-Rank gave 301 TP and 228 FP. No threshold
was changed in the primary table. The different score distributions merit
calibration on fresh data before deployment. [All scores and stream hashes](field-decoder-native.csv).

### Run the compact offline application

The [builder](../tools/pack_field_edge.py) uses the original public Wide-Rank
transport and an Edge bundle. It checks all parent tensors, category IDs,
names and the inference recipe. The application stores the same parent
payload and decoder state without further quantization. It needs Python,
PyTorch, torchvision, Pillow and NumPy. It runs from a directory without
a source checkout. Use a trusted build and check its SHA-256 before running.

```bash
python -m tools.pack_field_edge --public VV-COCO-wide-rank.zip \
  --edge VV-Field-Edge.zip --output VV-Field-Edge.pyz
python -I VV-Field-Edge.pyz photo.jpg --device mps --batch-size 8 \
  --classes person --output new-run
```

Omit the class filter for all 80 categories. Add `--whole` for one 640
overview or `--detail-size 448` to test magnification. The output contains
`predictions.json`, `overlay.jpg` and `summary.json`. Both app builds on the
test Mac yielded the same 15,248,971 bytes, SHA-256
`aae86a6b6cf9f7d9122ebef03360c0bf2e220624e5944a6fb6549300506378e0`.
CPU and MPS runs reproduced the corresponding Edge bundle detections.

## Reproduce the study

Use the repository root, an unused WORK directory and the same environment
as the [parent study](field-next-local.md#reproduction). ROOT contains COCO
annotations and val2017, TRAIN contains train2017 JPEGs. Use the parent
checkpoint PARENT and the original Compact100 head QUALITY from that study.
The selection and timing commands check the exact reference hashes. Use
the recorded files for exact replay. Training on another system can produce
different checkpoint hashes. Validation uses pycocotools 2.0.11. The
experiments used Python 3.12 and PyTorch 2.15.0 on M4 Max.

```bash
set -eu
mkdir -p "$WORK/edges" "$WORK/scale"
cp benchmarks/field-decoder-plan.txt "$WORK/plan.txt"
cp benchmarks/field-edge-plan.txt "$WORK/edges/plan.txt"
cp benchmarks/field-resolution-plan.txt "$WORK/scale/plan.txt"
cache_field_views() {
  python -m benchmarks.field_decoder_data --root "$ROOT" --train "$TRAIN" \
    --parent "$PARENT" --output "$WORK/cache" --part "$1" --device mps --batch 8
}
run_field_study() {
  python -m benchmarks.field_decoder_study "$1" --work "$WORK" \
    --quality "$QUALITY" --root "$ROOT"
}
cache_field_views dev
cache_field_views train
python -m benchmarks.field_decoder_fit --root "$ROOT" --cache "$WORK/cache" \
  --plan "$WORK/plan.txt" --parent "$PARENT" --output "$WORK/fit" --device mps
for variant in controls metadata local context select; do
  run_field_study "$variant"
done
cache_field_views reserve
run_field_study confirm
context="$WORK/VV-Field-Decoder.zip"
edge="$WORK/edges/VV-Field-Edge.zip"
python -m benchmarks.field_decoder_live export --work "$WORK" \
  --parent "$PARENT" --output "$context"
python -m benchmarks.field_decoder_live evaluate --checkpoint "$context" \
  --root "$ROOT" --device mps --output "$WORK/val-decoder"
python -m benchmarks.field_edge_study fit --work "$WORK" --root "$ROOT"
python -m benchmarks.field_edge_study screen --work "$WORK" --root "$ROOT"
python -m benchmarks.field_edge_export --work "$WORK" --parent "$PARENT" --output "$edge"
python -m benchmarks.field_decoder_live evaluate --checkpoint "$edge" \
  --root "$ROOT" --device mps --output "$WORK/val-edge"
python -m benchmarks.field32_bootstrap --root "$ROOT" --base "$WORK/val-decoder" \
  --candidate "$WORK/val-edge" --draws 1000 --seed 20261215 --output "$WORK/edge-intervals"
python -m benchmarks.field_resolution --root "$ROOT" --train "$TRAIN" \
  --work "$WORK/scale" --checkpoint "$edge" --device mps
python -m benchmarks.field_decoder_speed --root "$ROOT" --compact "$COMPACT_ZIP" \
  --checkpoint "$edge" --device mps --output "$WORK/edge-timing.json"
```

The timing command expects the original Compact100 archive in COMPACT_ZIP.
For parent and Compact100 intervals, repeat the bootstrap with the respective
prediction directories from the earlier study and a fresh output directory.

For the [native replay](field_decoder_native.py), DATA is the verified
Pilot 31 data root and REFERENCE is the frozen Wide-Rank predictions.bin.
In a new work directory, use the same test for both window sizes.

```bash
for side in 640 448; do
  python -m benchmarks.field_decoder_native --data "$DATA" --reference "$REFERENCE" \
    --checkpoint "$edge" --detail-size "$side" --device mps --output "$WORK/native-$side"
  python -m benchmarks.field_decoder_native --data "$DATA" --reference "$REFERENCE" \
    --predictions "$WORK/native-$side/predictions.bin" --output "$WORK/replay-$side.json"
done
```

## Where small objects disappear

We [traced the proposal pipeline](field_decoder_coverage.py) twice on CPU
using the 512 dev images. The per-label observations matched byte for byte.
Of 1,602 small ground-truth instances, 341 lacked a correct-class proposal
at IoU 0.50 among the first 800 candidates. After class-wise suppression
409 lacked one. Voting reduced this to 400. The first 150 queries missed
432, the top 100 by confidence missed 458 and Edge missed 469. At IoU
0.75 the last two stages missed 1,000 and 987. More precise edges help
at strict IoUs, with a cost at looser thresholds.

A separate check of all 34,000 spatial cells before top-k split the initial
341 misses into 131 with no suitable geometry, 181 with suitable boxes
excluded by ranking, and 29 with only another category retained. For 177 of
the 181 losses a suitable box existed at stride 4. Expanding the total budget
to 2,400 with a per-level limit of 1,600 recovered 104 additional small
matches before suppression. Final small AP fell from 28.66 to 28.35.

We next trained a [stride-4 confidence residual](field_seed.py) on 8,192
additional train2017 images using [coverage targets](field_seed_targets.py).
It adds 8,161 parameters, for a total of 9,995,242. The [selection rule](field-seed-plan.txt)
required higher overall AP and at least +0.20 small AP. All three blends
failed to meet both conditions on dev. The shipped research bundle keeps
the original Edge selector. No val2017 results were collected for this head.

| Residual weight | Dev AP | Small AP |
|---|---:|---:|
| 0 | 42.378 | 28.662 |
| 0.35 | 42.261 | 28.959 |
| 0.75 | 42.121 | 28.379 |
| 1.00 | 41.854 | 27.886 |

```bash
python -m benchmarks.field_decoder_coverage --root "$ROOT" --train "$TRAIN" \
  --checkpoint "$edge" --output "$WORK/coverage"
mkdir "$WORK/seeds"
cp benchmarks/field-seed-plan.txt "$WORK/seeds/plan.txt"
for action in collect train measure; do
  python -m benchmarks.field_seed_study "$action" --work "$WORK/seeds" \
    --root "$ROOT" --train "$TRAIN" --parent "$PARENT" --checkpoint "$edge" --device mps
done
```
