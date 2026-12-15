# VV Field · native detection

VV Field is a standalone detector. Training initializes part of an ImageNet
classifier, learns a feature pyramid, classifiers, box offsets, sizes and
localization quality on labeled detection images, and exports all parameters.
Inference runs offline with PyTorch, torchvision, Pillow and NumPy. It needs no
other detector or proposal service. **The weights are local research artifacts.**
The repository contains training code, evaluation code and results. Neither
the wheel nor the repository distributes research images or trained weights.

- [Field Lab confirmation on RTX 3090](fieldlab.md#verified-results) and [class scores](fieldlab-classes.csv)
- [Earlier VisDrone DET results including per-class AP](field32-vis.csv)
- [COCO-80 accuracy](#coco-results) and [inference speed](#throughput-on-apple-m4-max)
- [Full-frame person results including raw counts and operating points](field32-native.csv)
- [COCO error analysis and architecture experiments](field32-coco.md)
- [Four controlled COCO continuations on RTX 3090](cocolab.md)
- [Architecture and inference code](../src/volokitin_vision/detectors/field/)
- [VV Spatial reference](pilot17.md) and [VV Lab reference](cuda31.md)

## Local use

Install the current checkout and supply a trusted Field `model.pt`. The Field
adapter supports CPU, MPS and CUDA. Our measurements below used MPS. Network
weights for the input trunk are only needed when training the initial detector.

```bash
python -m pip install '.[field]'
volokitin-vision classes --adapter field --checkpoint "$MODEL"
volokitin-vision predict "$IMAGE" --adapter field --checkpoint "$MODEL" \
  --score .25 --json result.json --overlay marked.jpg
volokitin-vision train --adapter field --checkpoint "$MODEL" \
  --dataset "$DATASET" --epochs 20 --batch-size 6 --output-dir trained-field
volokitin-vision evaluate --adapter field --checkpoint trained-field/model.pt \
  --dataset "$DATASET" --ap --json field-evaluation.json
```

The Python equivalent is `load_model("field", checkpoint=path, device="auto")`.
The detector consumes the full RGB image. Leave tiling and NMS settings at
their defaults. The selected recipe controls all internal image views, ranking
and merging. File outputs and run directories must be new.

Fine-tuning accepts a [COCO Detection export](../docs/adapters.md) with
`train` and `valid` splits. Each epoch uses a focused crop per object and an
additional crop per image. The adapter copies the localization layers and
matching class rows. For unknown names it probes up to 20 training objects
per class at two scales and uses contrast against other new classes to
initialize the heads. Inspect `initial_rows` and `association` in the report.
A suggested parent class can be wrong. Dataset names and sparse category IDs
are always taken from the export. New heads remain trainable, including
randomly initialized rows. Datasets with fewer than 100 training frames keep
fixed batch normalization statistics. The stem stays frozen. This procedure
does not guarantee useful accuracy from one epoch or a handful of examples.

## Architecture and data

The single-head network uses [ResNet-18](../src/volokitin_vision/detectors/field/net.py)
through layer 3 with top-down feature fusion and a stride-four head.
The [three-head network](../src/volokitin_vision/detectors/field/multi.py)
uses ResNet-50 through layer 3. It projects the residual of each 4×4 block
after subtracting 2×2 averages into a separate fine-detail stream. Top-down
features return to the coarser grids after fusion with this stream. Grid
strides are 4, 8 and 16. The square root of box area selects overlapping
training bands below 42 pixels, 32–100 pixels and 80 pixels or more.
Nearby grid cells predict center offsets, log dimensions and quality. Losses
include focal classification, smooth L1, generalized IoU and a detached
IoU target. The three-head version also gradually couples class targets to IoU.

The optional [Wide checkpoint](cocolab.md) adds an independent fourth head
on the refined coarse features. Its format is `vv-field-wide/1`. Standard
prediction, grouped CPU inference, export and transfer select the matching
grids from the checkpoint. The original three-head format remains supported.

Use extracted VisDrone2019-DET train and val, original JPEGs and annotations.
The [reader](data17.py) keeps all source rows for [DET scoring](vismetric17.md).
The [trainer](fit_field32.py) withholds full numerical filename prefixes
by SHA-256 inside train. Of 6,471 images, 5,973 with 316,915 boxes train the
model. The remaining 498 belong to ten prefixes. One accounts for 366 of
these images. For selection we order images by SHA-256 of their stems and
take at most ten from each prefix, giving 70 images. Validation retains
all 548 images. The additional 520-image panel excludes all training
prefixes, including those withheld from optimization. It includes a repeated
JPEG. A filename prefix alone does not establish scene independence.
Neither panel is the private challenge test set.

Both fits use AdamW, seed 42, batch size 10, RGB crops of 384×384 and
a frozen stem. The first uses 14,000 steps. The second uses 32,000 steps
and an exponential moving average. The published VV Spatial numbers use
three seeds, a smaller network, different training inputs, no ImageNet
initialization and a different number of updates. A difference in AP across
these experiments cannot be attributed to a single architecture change.

## Reproduce the search

Use the classifier files `resnet18-f37072fd.pth` and `resnet50-11ad3fa6.pth`
from the torchvision distribution. Both constructors verify the full SHA-256.
Set `ROOT` to the directory containing the extracted VisDrone folders. The
optional `--cache` points to per-image `STEM.npy` RGB uint8 arrays decoded
with Pillow. Omitting it decodes original training JPEGs on demand.
The runs below use fresh directories. To resume, rerun the same training
command with `--resume`.

```bash
python -m benchmarks.fit_field32 --root "$ROOT" --backbone "$R18" \
  --output r18 --steps 14000 --save 1000
python -m benchmarks.fit_field32 --root "$ROOT" --backbone "$R50" \
  --output r50 --steps 32000 --save 2000 --warmup 1000 --workers 2 --multi --ema
```

For R18 measure steps 4,000, 8,000, 12,000 and 14,000. For R50 use 4,000,
8,000, 16,000, 24,000, 30,000 and 32,000. Maximize DET AP on the 70
withheld frames at scale 1, IoU 0.45, class score times quality. Keep
the earlier checkpoint on an exact tie. For example, the selected R18
checkpoint was step 12,000.

```bash
MODEL=r18/step-12000.pt
python -m benchmarks.field32_eval --root "$ROOT" --checkpoint "$MODEL" \
  --split balanced --raw --output internal
python -m benchmarks.field32_decode --root "$ROOT" --folder internal --output sweep
python -m benchmarks.field32_trial choose --root "$ROOT" --checkpoint "$MODEL" \
  --sweep sweep --output views
python -m benchmarks.field32_trial val --root "$ROOT" --checkpoint "$MODEL" \
  --recipe views/recipe.json --mode quality --output validation
python -m benchmarks.field32_trial native --root "$PILOT09_DATA" --checkpoint "$MODEL" \
  --recipe views/recipe.json --mode quality --output original-pixels
python -m tools.field32_export --mode quality --checkpoint "$MODEL" \
  --recipe views/recipe.json --person --output person.pt
```

The [decoder search](field32_decode.py) tests 128 combinations of score,
NMS and coordinate voting. The [view search](field32_trial.py) evaluates
30 nonempty combinations of four scales with and without reflection.
All choices use the internal 70 frames. These are inference settings on
shared weights. They are separate from the [128 training configurations](station32.md)
for VV Pyramid. The fast mode always uses scale 1 and one orientation.
Each view streams 640-pixel cores plus 64 pixels of context per side. The
detector retains up to 800 proposals per block, uses a common top 4,000
pool and returns up to 500 boxes. Multi-view processing costs additional
compute. Times collected during concurrent fits cannot establish rankings.

The exporter binds a recipe to the original checkpoint hash. Omit
`--person` to preserve the ten classes. With this flag, both VisDrone
human classes are merged **before** ranking and NMS. The default CLI
operating point is score > 0.25. For the 81 source images the CSV reports AP in
points, precision and recall as fractions. Counts use one-to-one matching
at IoU 0.50. The `budget_*` columns choose a threshold retrospectively per
evaluation domain for at most 0.5 false positives per frame. A separate
[calibration experiment](field32_operating.py) takes the next 20 withheld
images per prefix, giving 43 different frames. These still share prefixes
with the selection set. A source threshold may transfer poorly to other
camera angles or environments.

## What changed on R18

The first detector has 3,510,207 parameters. Among the 128 settings the
selected score was class probability times quality, NMS at 0.59 and box
voting at 0.65 with cubed weights. The quality recipe combines scales
0.75 and 1.9, each with a mirrored pass. In a follow-up experiment the
[consensus option](field32_consensus.py) used the same internal frames to
choose a score reduction for unconfirmed boxes and soft duplicate suppression.
It was evaluated separately after the primary experiment.

| R18 on 548 validation frames | AP | AP50 | AP75 | Pedestrian AP |
|---|---:|---:|---:|---:|
| Single view | 19.65 | 39.42 | 17.16 | 21.59 |
| Four views | 22.91 | 43.27 | 21.08 | 26.47 |
| Four views with consensus | 23.16 | 44.28 | 21.08 | 26.73 |

On four native 8K frames, the four-view model produced 150 matches and 294
false positives at the fixed threshold. Consensus reduced these to 138 and
114 respectively. The single view produced 147 matches and 94 false positives.
The four frames cover only two capture groups. All 40 small annotations come
from one clip. AP and operating-point counts answer different questions.

## Transfer

The [one-class trainer](field32_person.py) uses six VisDrone, two UAVid and
two SeaDronesSee views per update for the aerial recipe. Only the respective
training splits are used, including five UAVid frames from one location and
58 SeaDronesSee frames. There is no 8K training frame here. The other
recipes use COCO train2017, with all 34 images used in the CLI demonstration
excluded. The [COCO evaluator](field32_coco.py) distinguishes person-only
scoring from the full 80-category task. The [81 native frames](cuda31.md)
are recurring development data. They cannot establish generalization to
unseen collection sites.

## Portability

[The zipapp builder](../tools/pack_field32.py) combines an audited wheel,
a selected checkpoint and its recipes into a local executable archive.
It stores convolution coefficients as signed 12-bit values using one scale
per output channel. Other tensors keep their original precision. The app
restores FP32 tensors before inference. The size reduction does not imply
a corresponding inference speedup. The app uses locally installed runtime
dependencies and has no installer or weight downloader. Use trusted archives.

```bash
python -m tools.pack_field32 --checkpoint "$MODEL" --recipe views/recipe.json \
  --wheel "$WHEEL" --output Field.zip
python -I Field.zip predict "$IMAGE" --overlay detected.jpg --json detected.json
python -I Field.zip unpack model.pt --multiclass --quality
python -I Field.zip train --dataset "$DATASET" --epochs 20 --output-dir trained
python -I Field.zip predict "$IMAGE" --checkpoint trained/model.pt --json after.json
```

## R50 and inference cost

R50 has 9,564,541 parameters. The six internal single-scale checkpoints
scored 20.74, 24.23, 27.86, 30.05, 30.03 and 30.38 DET AP. Step 32,000
won. The decoder sweep selected NMS IoU 0.52, a quality exponent of 1
and box voting at 0.65 with cubed weights. The view search selected
scales 1.0, 1.4 and 1.9 without mirroring. The follow-up consensus
experiment reuses that recipe with `"consensus": "soft-v1"` inside the
quality block. It uses the R18 consensus rule without further fitting.

| Same R50 weights on 548 frames | AP | AP50 | AP75 | Pedestrian AP | AR500 |
|---|---:|---:|---:|---:|---:|
| Single view | 29.73 | 53.73 | 28.36 | 29.62 | 46.44 |
| Three views | 33.93 | 58.65 | 33.72 | 35.19 | 50.23 |
| Three views with consensus | 34.12 | 59.10 | 33.90 | 35.28 | 50.23 |

Single-view R50 processes 2,804 blocks of 768×768, or 1,653,866,496
input pixels. The three views cost 13,565 blocks, or 8,000,962,560
pixels. Both figures include context and padding. For each original
image and view, round each scaled dimension to the nearest pixel and
multiply the two ceiling divisions by 640 to count blocks. The
[previous reference](baselines18.md#h2-detr-s-on-visdrone2019-det-val)
processed 224,460,800 input pixels in total. The ranking depends on how
much computation each system can use. See [CPU experiments](field32_cpu.md)
for independent timing of two implementations.

### Are the gains stable across image groups?

Removing the 28 validation images with training prefixes leaves 520.
The files `0000022_00000_d_0000004` and `0000023_00000_d_0000008` contain
the same JPEG. Keeping the first gives 519 images from 52 numeric
prefixes. The full 548 and prefix-only 520 remain intact in the CSV.
The [paired bootstrap](field32_uncertainty.py) uses these 519 images,
2,000 draws and seed 20261214. Each draw resamples 52 prefixes with
replacement, keeps all their frames, recomputes AP with the original
class weighting and takes the difference between the paired results.
The intervals use the 2.5th and 97.5th percentiles.

| Change at fixed evaluation protocol | AP before | AP after | Change | 95% interval |
|---|---:|---:|---:|---:|
| R18 → R50, both single-view | 19.56 | 29.48 | +9.91 | [+9.20, +10.49] |
| R50 single → three views | 29.48 | 33.67 | +4.20 | [+3.75, +4.72] |
| R50 three views → consensus | 33.67 | 33.87 | +0.19 | [+0.12, +0.28] |

These intervals describe a fixed pair of checkpoints. The analysis does
not measure seed variation or account for all prior uses of the development
set. Numeric prefixes do not ensure distinct recording sites. Each pair
can be replayed from the saved `val` directories.

```bash
python -m benchmarks.field32_uncertainty --root "$ROOT" \
  --runs r18-single r50-single --output paired.json
```

For the separate threshold calibration, 19 of the 43 frames had appeared
in early R18 diagnostics. All four calibration prefixes also occur in the
70-frame selection panel. The calibration and selection panels have no
individual frames in common. A repeated calibration checks its saved
predictions and recomputes the threshold choices before applying them.

### Training continuations

The larger-context trial keeps the R50 inference recipe fixed and trains
on 512×512 crops for another 8,000 steps. The new checkpoint digest
must replace the parent digest in the copied recipe. Use the same
training cache as in the initial run. The separate one-class aerial
transfer has a fixed recipe with no search over native frames.

```bash
BASE=r50/step-32000.pt
python -m benchmarks.fit_field32 --root "$ROOT" --initial "$BASE" \
  --output context512 --steps 8000 --save 2000 --seed 91 --batch 8 \
  --workers 2 --side 512 --lr .00024 --warmup 400 --multi --ema
python -m benchmarks.field32_person --root "$ROOT" --native "$PILOT09_DATA" \
  --checkpoint "$BASE" --plan aerial --steps 3000 --lr .0002 --output aerial
```

The [Field Lab](fieldlab.md) queue is a separate four-GPU follow-up.
The macOS results above come from the original R50 recipe. Running the
queue is optional for inference, user fine-tuning and local evaluation.

### Scores on original 4K and 8K frames

All counts below use score > 0.25, IoU ≥ 0.50 and full source coordinates.
Each cell contains AP in points followed by true positives / false positives /
false negatives. Aerial and Mixed each include public UAVid and SeaDronesSee
training crops. General uses only VisDrone and COCO training images. The evaluation sets have 192, 407 and 172 labeled people
respectively. General R50 uses the same person weights and one view across all three sets.

| Detector | Four 8K images | 32 UAVid images | 45 SeaDronesSee images |
|---|---:|---:|---:|
| R50 single | 47.33 · 152/37/40 | 6.84 · 138/143/269 | 6.74 · 57/163/115 |
| R50 three views | 46.91 · 164/98/28 | 6.92 · 176/323/231 | 6.12 · 78/423/94 |
| R50 with consensus | 47.22 · 157/48/35 | 7.32 · 158/199/249 | 6.48 · 63/189/109 |
| Aerial R50 single | 46.65 · 157/57/35 | 8.56 · 165/227/242 | 12.05 · 100/259/72 |
| Aerial R50 five views | 47.82 · 167/244/25 | 9.35 · 216/640/191 | 12.02 · 123/1052/49 |
| General R50 single | 53.04 · 160/27/32 | 7.82 · 171/215/236 | 8.85 · 79/159/93 |
| General R50 five views | 51.39 · 169/124/23 | 7.74 · 208/554/199 | 10.16 · 102/401/70 |
| Mixed R50 single | 53.29 · 158/26/34 | 8.77 · 176/242/231 | 16.27 · 111/167/61 |
| Mixed R50 five views | 52.26 · 168/126/24 | 9.50 · 213/620/194 | 16.59 · 133/792/39 |

A single view offers the best balance for the two person transfers at
the default operating point. For example, on SeaDronesSee five views
of Mixed found 22 additional people but added 625 false positives.
The frozen 43-image VisDrone calibration chose a threshold of 0.29
for Mixed single-view F1. This gave 155/16/37 on 8K, 163/162/244 on UAVid
and 102/116/70 on SeaDronesSee. The same threshold was used on all three.


Aerial training increased recall on both drone sets. The increase in extra
boxes is a practical cost. For the single-view Aerial model, the 43-frame
calibration panel selected a score threshold of 0.29 for F1. This reduced the
three sets of matches / extra detections to 149/33, 151/154 and 89/151.
Five views at the independently calibrated 0.39 produced 133/17, 150/137 and
75/112. A score threshold calibrated on one domain offers no precision
guarantee in another. In particular the 8K frames do not establish reliability
at sea. See the [complete operating points and data hashes](field32-native.csv)
and the [calibration code](field32_operating.py).

### Sensitivity to the mix of scenes

The [pooled scores](field32-pooled.csv) reuse the saved detections from
the [six Pilot 18 settings](baselines18.md), General R50 and Mixed R50, with the same
source pixel digests and 771 person labels. For each model, concatenate
frames under unique (dataset, image ID) keys, rank by confidence across all
frames and compute 101-point AP at ten IoUs from 0.50 to 0.95. Limit each
frame to its first 500 predictions. The counts apply a strict score cutoff
of 0.25 after suppression. Per-dataset AP cannot be averaged to obtain this
score. The detector input and candidate budgets are different. On 4K and
8K, General uses 2.30× and 2.69× as many input pixels as the 640 controls,
respectively, counting all overlapping or padded pixels.

The 19 groups comprise two native 8K locations, two UAVid locations and
15 SeaDronesSee clips. For 2,000 paired draws, sample with replacement
within each dataset using its original group count. Use NumPy default_rng
with seed 20261214, drawing all 8K samples first, then UAVid, then Sea,
with groups sorted by ID. Include every frame of each sampled group with
its draw multiplicity. Recompute pooled AP for both models per draw.
General minus RF-DETR Small 1024 gives +0.496 with a 95% percentile interval
of [−3.423, +2.557]. Mixed minus that same reference gives +2.417
[−0.610, +4.006]. This is a retrospective sensitivity check. Two groups
in each of the first two domains are insufficient for a population claim.

Omitting Griffith Observatory alone leaves General at 8.45 AP, Mixed at
10.96 AP and RF at 10.43. It accounts for 190 of 192 native 8K labels. General found 158 there
with 24 false positives, and both Oregon Coast labels with three false
positives. On UAVid, it found 12 of 83 people shorter than 12 pixels in
Residential and 11 of 44 in Lakeside. Only 60 of 127 such labels had any
retained candidate at IoU ≥ 0.50 before applying the score threshold.

Use the [replay command](field32_pool.py) with the Pilot 18 record tree
and both single-view trial directories. It scores saved boxes without
running any network. The output directory must be new.

```bash
python -m benchmarks.field32_pool --data "$PILOT09_DATA" --controls "$PILOT18_RECORDS" \
  --general general-native-fast --mixed mixed-native-fast --output pooled
```

### Export and transfer checks

The executable R50 archive produced a 14,271,411-byte local file with the
original fast and three-view recipes. Its restored single-view weights scored
29.72366 versus 29.72615 DET AP on all 548 frames. On native 8K, UAVid and
SeaDronesSee, AP after transport was 47.282, 6.849 and 6.734. Every aggregate
TP/FP/FN count in the first row above was unchanged at score > 0.25.

The portable application also fine-tuned on a separate demo with 25 images
and 64 objects, using two custom labels with IDs 7 and 42. A 20-epoch run
restored the model in two new processes. Both returned the same seven
detections on a street composite. Accuracy on the two composite canvases
was poor at 1.83 AP, with zero true positives for the second class at
score > 0.25. This check covers the software path. It provides no evidence
of reliable few-shot transfer.

Repeating the 20-epoch run from the portable 44k COCO-80 checkpoint
raised this demo to **12.19 AP** and **29.94 AP50**. The training-only
probe mapped `scene_actor` to person and `road_transport` to truck. At
the default score cutoff, the first class produced 12/13/14 and the second
2/4/8 TP/FP/FN. Both independent reloads returned the same 13 detections
on the 4K composite. These labels reinterpret categories already present
in COCO. The two evaluation images are composites. This test demonstrates
that a renamed class can be transferred, with many errors remaining.

The [four-level variant](field32-coco.md#wide-adds-a-fourth-prediction-level)
also completed a one-epoch transfer on the same demo. The saved network
retained the `vv-field-wide/1` format and class IDs 7 and 42. Two fresh
CPU processes returned identical detections on the street image at a
low score cutoff of 0.05. Both reached the limit of 500 detections.
This only checks serialization and class mapping.

We repeated the same 20-epoch demo with the portable 50k models. The
training probe chose person and truck for both. Every run used batch size
6, 384-pixel crops and seed 42. The last column compares detections on one
4K image in two independent CPU processes. Evaluation uses both composites.

| Initial weights | AP | AP50 | ID 7 TP / FP / FN | ID 42 TP / FP / FN | Identical on reload |
|---|---:|---:|---|---|---:|
| COCO80 44k | 12.19 | 29.94 | 12 / 13 / 14 | 2 / 4 / 8 | 13 |
| Rank50 | 17.97 | 34.44 | 9 / 4 / 17 | 2 / 0 / 8 | 5 |
| Wide50 | 8.42 | 26.82 | 8 / 12 / 18 | 1 / 4 / 9 | 8 |

The best COCO checkpoint did not give the best transfer result here.
The demo has no group IDs to verify scene separation and only two
validation images. Test each starting checkpoint on independent scenes
from the target application before choosing a model for deployment.

The portable General archive occupies 14,276,275 bytes. In a separate
process its restored weights scored 52.965, 7.813 and 8.819 AP on native
8K, UAVid and Sea. The 12-bit transport version retained all three TP and FN
totals and produced one fewer extra detection per dataset. Tables elsewhere
use the original FP32 weights.

The 14,276,198-byte Mixed archive scored 53.114, 8.750 and 16.272 AP
on the same sets after transport. It preserved TP and FN totals on each.
Its false positives changed from 26, 242 and 167 to 26, 241 and 165.

### Reproduce the COCO training schedule

Use the full official COCO 2017 train archive and matching extracted images
as well as instances_train2017.json, instances_val2017.json and val2017.
The archive is checked against SHA-256. The warm-up manifest identifies
the first 50,000 JPEGs in archive order. After removal of CLI demo sources
it contains 49,987 training images with 359,370 non-crowd labels. Three
pairs of duplicate JPEGs with different annotations remain within this
training subset. The second stage uses the complete training split minus
the same exclusions. It initializes all 80 class rows and localization
weights from the warm-up model and starts a fresh optimizer. Each update
uses eight images from a shuffled stream and two class-balanced samples.

```bash
python -m benchmarks.field32_all --archive "$COCO_ZIP" --output train50k.json
python -m benchmarks.field32_person --root "$ROOT" --coco "$TRAIN2017" \
  --checkpoint "$BASE" --plan coco80 --output warm80 --subset train50k.json \
  --steps 12000 --save 2000 --workers 2 --side 384 --lr .00072
python -m benchmarks.field32_person --root "$ROOT" --coco "$TRAIN2017" \
  --checkpoint warm80/step-12000.pt --plan coco80 --output all80 \
  --steps 32000 --save 2000 --workers 2 --side 384 --lr .00052
python -m tools.field32_export --mode fast --checkpoint all80/step-32000.pt \
  --recipe all80/recipe.json --output coco80.pt
python -m benchmarks.field32_coco --root "$ROOT" --checkpoint coco80.pt --output coco80-val
```

The general person model and its subsequent mixed-domain transfer use
separate one-class heads. The first draws three VisDrone crops, six positive
COCO images and one COCO background image per step. The second uses four
VisDrone, three positive COCO, one background, one UAVid and one SeaDronesSee
sample. Category IDs in exports match the source labels, including the
non-consecutive COCO IDs. The evaluator uses each original JPEG without EXIF
rotation, retains the top 100 boxes per image and calls pycocotools on
all 5,000 validation images.

```bash
python -m benchmarks.field32_person --root "$ROOT" --coco "$TRAIN2017" \
  --checkpoint "$BASE" --plan general --output general --steps 18000 --save 2000 --lr .00035
python -m benchmarks.field32_person --root "$ROOT" --coco "$TRAIN2017" \
  --native "$PILOT09_DATA" --checkpoint general/step-18000.pt --plan mixed \
  --output mixed --steps 3000 --lr .00016
```

## Which R50 branches influence the predictions?

The [frozen-weight sensitivity test](field32_ablate.py) runs four evaluations
on CPU. Each intervention replaces the named feature tensors with zeros.
The intact run uses the same FP32 single-view checkpoint, decoder and
CPU as the three interventions. AP columns use all 548 frames. The last
column is the change relative to intact on the separate 519-frame analysis
and its paired 95% prefix bootstrap interval.

| Zeroed feature | AP | AP50 | AP75 | Pedestrian AP | Change on 519 images |
|---|---:|---:|---:|---:|---:|
| None | 29.726 | 53.734 | 28.361 | 29.617 | Reference |
| Subpixel detail | 29.688 | 53.636 | 28.441 | 29.596 | −0.037 [−0.099, +0.018] |
| Feedback into strides 8 and 16 | 27.916 | 53.171 | 26.330 | 29.104 | −1.782 [−2.012, −1.526] |
| Coarse context | 28.140 | 51.108 | 26.789 | 28.374 | −1.580 [−1.948, −1.241] |

The largest changes occur when removing feedback or coarse context. The
interval for the detail branch includes zero. A model trained without that
branch could behave differently. All branches still execute in this test,
so the intervention measures no speed savings.

```bash
python -m benchmarks.field32_ablate --root "$ROOT" --checkpoint r50-det-fast.pt \
  --output ablation --device cpu --threads 3
for b in detail feedback context; do
  python -m benchmarks.field32_uncertainty --root "$ROOT" \
    --runs ablation/intact "ablation/$b" --output "ablation/$b-paired.json"
done
```

### Context continuation at 512 pixels

All three Context measurements use the final 8,000-step continuation. The
decoder and three scales are identical to the original R50 recipe. The
fourth intervention in the sensitivity study above concerns the network's
coarse context branch. Here the network stays intact and the additional
training crops are larger.

| Context R50 · 548 validation images | AP | AP50 | AP75 | Pedestrian AP |
|---|---:|---:|---:|---:|
| Single view | 30.05 | 54.15 | 28.78 | 29.80 |
| Three views | 34.43 | 59.29 | 34.29 | 35.53 |
| Three views with consensus | 34.64 | 59.81 | 34.47 | 35.60 |

With three views on the 519-image diagnostic, the additional training
increased AP by 0.480 [0.347, 0.576] points. Consensus added another
0.224 [0.150, 0.327]. These point estimates refer to fixed training runs
with the same paired bootstrap protocol as above. The single-view Context
model regressed on all three original-resolution person sets, to 46.75,
6.66 and 6.50 AP respectively. Its multi-view consensus mode reached
46.15, 6.95 and 6.23. It is not a universal replacement for the first R50.

The Context R50 executable archive weighs 14,275,582 bytes with 12-bit
transport. A new process restored its full three-view consensus recipe
and ten classes. On all 548 validation images the restored model scored
34.63982 AP versus 34.63935 for the original weights. This difference
is negligible at two decimal places. The benchmark used the exported
network with original images in both cases.


### VisDrone by class

These are the two fixed Context R50 modes and the earlier
[VisDrone H2-DETR-S run](baselines18.md#h2-detr-s-on-visdrone2019-det-val).
The 548 JPEG hashes match. Label counts are after toolkit filtering. AP
and differences use the underlying values before rounding. Colors mark
the consensus difference against H2. Green indicates more than 0.5 points
of improvement and yellow indicates a difference within 0.5 points.

| Class | Labels | Context single | Context consensus | H2-DETR-S | Difference |
|---|---:|---:|---:|---:|---:|
| pedestrian | 8,803 | 29.80 | 35.60 | 26.29 | 🟢 +9.31 |
| people | 5,118 | 19.40 | 23.28 | 21.31 | 🟢 +1.97 |
| bicycle | 1,278 | 14.61 | 18.09 | 13.01 | 🟢 +5.08 |
| car | 13,978 | 60.92 | 65.22 | 61.05 | 🟢 +4.18 |
| van | 1,973 | 37.77 | 42.38 | 36.22 | 🟢 +6.16 |
| truck | 748 | 27.13 | 32.16 | 32.00 | 🟡 +0.16 |
| tricycle | 1,044 | 18.89 | 24.03 | 23.55 | 🟡 +0.49 |
| awning-tricycle | 528 | 11.41 | 14.26 | 13.76 | 🟡 +0.49 |
| bus | 247 | 43.11 | 49.94 | 49.93 | 🟡 +0.01 |
| motor | 4,882 | 27.30 | 31.94 | 29.97 | 🟢 +1.98 |

The largest difference was for pedestrians. Four of the ten class
differences were within half a point. Individual class gains have not
been tested for significance. The `people` and `pedestrian` categories
remain separate throughout this comparison.

### How much does resolution matter?

The same Context checkpoint was also run on one resized 640×640 image
with 300 detections maximum. This CPU diagnostic changes preprocessing
and keeps the normal single-scale decoder frozen. The other Field rows
use the original MPS runs. The 300-box consensus diagnostic simply keeps
the highest-scoring 300 boxes per frame after merging. H2 already has 300
queries. Both detectors retain their own preprocessing and training.

| VisDrone validation | AP on 548 | AP on 519 | Difference from H2 on 519 · 95% interval |
|---|---:|---:|---:|
| H2-DETR-S · whole 640² | 30.985 | 30.764 | Reference |
| Context · whole 640², cap 300 | 15.181 | 15.078 | −15.686 [−16.664, −14.797] |
| Context · native scale, cap 500 | 30.052 | 29.787 | −0.976 [−1.971, −0.095] |
| Context · three scales with consensus, cap 300 | 34.513 | 34.246 | +3.483 [+2.547, +4.234] |
| Context · three scales with consensus, cap 500 | 34.639 | 34.376 | +3.613 [+2.685, +4.364] |

The paired 519-image analysis follows the prefix protocol above using
the same H2 predictions restricted to those images. It cannot measure seed
variation or correct for all development choices. The gain survives the
300-box cap. It disappears when the native image is resized to 640×640.
These data do not establish an advantage at equal compute.

To repeat the 640 diagnostic with the [Field decoder](../src/volokitin_vision/detectors/field/decode.py),
use the Context checkpoint in evaluation mode and the single-view recipe.
Substitute the following function for the inference call in
[validation](field32_trial.py). It returns source-pixel coordinates.

```python
from PIL import Image
from volokitin_vision.detectors.field.decode import proposals, combine

def whole640(model, image, recipe):
    small = image.resize((640, 640), Image.Resampling.BILINEAR)
    boxes = proposals(model, small, core=640, halo=0)
    boxes[:, [0, 2]] *= image.width / 640
    boxes[:, [1, 3]] *= image.height / 640
    detected = combine([boxes], image.size, recipe)
    return detected[(-detected[:, 5]).argsort(kind="stable")[:300]]
```

### COCO selection and controls

The first 12,000 updates produced 13.089 AP on COCO val2017 at input
scale 1.0. Large-object AP was 12.59 versus 16.37 on medium objects.
That observation motivated a separate inference experiment. Before
evaluating the full continuation we selected additional settings using
only the warm-up model and 512 training images. The panel excludes
the warm-up image names, JPEG duplicates and all demo sources. The
full continuation subsequently trains on this panel. Its results are
internal selection measurements.

[The sweep](field32_coco_views.py) scores 52 variants. It combines one
to three scales from 0.55, 0.75, 1.0 and 1.35, with optional mirroring
and, for multiple views, optional consensus. Highest AP among single
views selected 0.75 (17.20 AP on the panel). Highest AP overall selected
0.55, 0.75 and 1.35, each mirrored and unmirrored, with soft-v1 consensus
(20.77 AP on the panel). The primary full-run setting remains scale 1.0.

```bash
python -m tools.field32_export --mode fast --checkpoint warm80/step-12000.pt \
  --recipe warm80/recipe.json --output early.pt
python -m benchmarks.field32_coco_views --root "$ROOT" --coco "$TRAIN2017" \
  --subset train50k.json --checkpoint early.pt --output views80
```

For the additional measurements use `single.recipe` and `overall.recipe`
from `views80/chosen.json` as `fast` and `quality` in a separate copy of the
full checkpoint recipe. Keep the final checkpoint hash. Export each mode
to its own file. Run the COCO evaluator once per file with a new directory.

### COCO results

These are FP32 exports on MPS. All rows use the same 5,000 original COCO
val2017 frames, the same class IDs and the same cap of 100 detections across
all categories per image. Steps count COCO updates after VisDrone training.
We checked the SHA-256 of every prediction stream and repeated COCOeval
from the saved boxes. All twelve AP and AR values agreed within 1e-9 points.

| Steps | Inference | AP | AP50 | AP75 | Small | Medium | Large | AR100 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 12,000 | 1× | 13.09 | 22.55 | 13.49 | 8.75 | 16.37 | 12.59 | 34.10 |
| 34,000 | 1× | 19.68 | 32.93 | 20.73 | 12.30 | 24.46 | 20.97 | 40.30 |
| 44,000 | 1× | 20.97 | 34.81 | 21.98 | 12.76 | 26.00 | 22.57 | 41.63 |
| 44,000 | 0.75× | 22.89 | 37.34 | 24.60 | 10.96 | 26.91 | 30.00 | 42.39 |
| 44,000 | Six views | 26.55 | 41.54 | 29.39 | 15.27 | 29.40 | 33.72 | 46.54 |

With one pass at original scale the additional 32,000 updates gained
**7.88 AP**. Downscaling to 0.75× gained another **1.91 AP**, concentrated
on large objects, at a cost of 1.80 AP on small ones. Both scales still
fill the same padded 768×768 network input for these images. Six views
improved both extremes. They require six forward passes or more when a
scaled image needs multiple blocks.

Performance differs widely by category. With six views the same 44k
checkpoint scored 57.89 AP on zebra, 46.86 on person, 3.35 on handbag and
0.08 on hair drier. The separate General model scores 39.96 AP on person
alone. Its single-class result is excluded from all 80-class comparisons.
The [complete scores](field32-coco.csv) and [per-class breakdown](field32-coco-classes.csv)
include both tasks. For a new evaluation, pass `--per-category` to
`benchmarks.field32_coco` to save class AP with the aggregate report.

### Longer local continuations

**Wide50** reaches 24.05 AP at original scale and 27.76 across six views.
At 1× it improved 79 of 80 categories over 44k. Train gained 13.39 AP,
cat gained 11.46 and bear gained 10.82. Snowboard lost 0.17. Shrinking the
input to 0.75× yielded nearly identical aggregate AP but gave up 2.93
points on small objects. The portable Wide50 model defaults to 1×.

| Model | Input | AP | AP50 | AP75 | Small | Medium | Large | ΔAP vs 44k at same scale, 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Rank50 | 1× | 22.23 | 36.93 | 23.37 | 13.63 | 27.32 | 24.32 | +1.26 [+1.09, +1.44] |
| Rank50 | 0.75× | 23.69 | 38.41 | 25.35 | 11.06 | 27.81 | 31.48 | +0.81 [+0.60, +0.96] |
| Rank50 | Six views | 27.07 | 42.32 | 30.01 | 15.69 | 30.47 | 34.45 | +0.52 [+0.35, +0.70] |
| Wide50 | 1× | 24.05 | 38.78 | 25.62 | 13.74 | 27.86 | 29.12 | +3.07 [+2.81, +3.40] |
| Wide50 | 0.75× | 24.04 | 38.79 | 25.85 | 10.81 | 27.59 | 33.40 | +1.16 [+0.91, +1.36] |
| Wide50 | Six views | 27.76 | 43.03 | 30.45 | 15.72 | 30.90 | 35.73 | +1.21 [+1.01, +1.45] |

The [paired intervals](field32-coco-intervals.csv) use the same
[2,000 bootstrap draws](field32-coco.md#how-sensitive-is-the-gain-to-the-validation-images)
as the short experiment. They reflect image sampling with fixed weights.
The [long-box audit](field32_long.py) at 1× counts 607 labels longer
than 576 px. At IoU 0.75 the 44k model matched 20, Rank50 matched 8
and Wide50 matched 278. At IoU 0.50 the counts were 466, 450 and 503.
The median predicted-to-true length ratio for matches at 0.50 rose
from 0.704 to 0.867 with Wide50. Rank50 illustrates how aggregate AP
can improve while a specific geometric failure gets worse.

Both experiments restart from the 44k weights and use 6,000 additional
updates, a batch of ten and a fresh AdamW optimizer. Rank50 uses three
scales, mixed crop and complete images, and a final 600 updates with
lighter augmentation. It redistributes 65% of each object's positive
weight using detached category confidence and localization quality.
Wide50 uses four scales, larger crops and the original target policy.
The compact representation avoids dense one-hot target arrays.

```bash
for arm in rank50 wide50; do
  if [ "$arm" = rank50 ]; then
    set -- --side 512 --coco-crops paired --rank-mix .65 --finish 600
  else
    set -- --side 640 --wide
  fi
  python -m benchmarks.field32_person --root "$ROOT" --coco "$TRAIN2017" \
    --checkpoint all80/step-32000.pt --plan coco80 --output "$arm" \
    --steps 6000 --save 1000 --workers 2 --seed 91 --lr .00024 --compact "$@"
done
```

Use the native and previously selected recipes above, rebinding each to the
new checkpoint digest. Evaluate six views only if native AP exceeds the
44k result of 20.97216577. Both comparisons are exploratory. They change
training budget and multiple settings together. Use the [matched 800-step
controls](field32-coco.md) to isolate the fourth prediction level.

### Wide50 transport

The [portable application](../tools/pack_field32.py) stores convolution
weights at 12 bits per element and restores FP32 for inference. The
14,704,988-byte Wide50 application has SHA-256
`245fe0991103ea7c3d52282b7e027033920311cba14140a96ed9751b66f00408`.
Both the portable Rank50 and Wide50 builds preserved all 80 category
names and sparse IDs. Running each archive on a 4K composite and opening
its unpacked checkpoint in another CPU process produced identical boxes
and scores within each pair (22 for Rank50, 15 for Wide50).

On all 5,000 COCO validation frames at 1× the original Wide50 checkpoint
scored 24.0453 AP. The restored model scored 24.0342, a loss of 0.0111
points. Its class AP is included separately in the [per-class CSV](field32-coco-classes.csv).
The six-view result in the table uses the original exported weights.

### People detected by the 80-class checkpoints

The [native test](field32_coco_native.py) calls the public prediction API
on the same 81 frames as the person-only evaluation. All 80 categories
share a limit of 500 detections. Only the COCO person category (ID 1) is
retained for scoring. The VisDrone projection of the first two classes
would incorrectly count bicycles here. Each model sees the original
image at 1×. Counts use score > 0.25 and IoU ≥ 0.50.

| Model | UAVid AP | SeaDronesSee AP | 8K AP | 8K TP / FP / FN | Pooled AP | Total TP / FP / FN |
|---|---:|---:|---:|---|---:|---|
| COCO80 44k | 3.80 | 13.71 | 51.65 | 145 / 31 / 47 | 18.48 | 261 / 177 / 510 |
| Rank50 | 4.24 | 13.22 | 52.22 | 151 / 41 / 41 | 18.91 | 273 / 191 / 498 |
| Wide50 | 4.48 | 12.89 | 52.69 | 149 / 26 / 43 | 19.13 | 258 / 142 / 513 |

Over all 771 people the Wide50 checkpoint has 64.5% precision and 33.5%
recall at the fixed cutoff. It removes 35 false positives relative to
44k but loses three true positives. Its gain in pooled AP over 44k is
+0.65 [+0.24, +0.95]. The difference from Rank50 is +0.22 [−0.07, +0.63].
The [paired intervals](field32-coco-native-intervals.csv) use the same
19 groups and 2,000 stratified draws as the [earlier analysis](#sensitivity-to-the-mix-of-scenes).
They give limited information about new locations. Wide50 misses 360 of
407 UAVid people at this cutoff. The one-class [General and Mixed
checkpoints](field32-native.csv) recover more people in this cohort.

```bash
python -m benchmarks.field32_coco_native --checkpoint "$MODEL" \
  --data "$PILOT09_DATA" --device mps --output coco-native
```

[Counts by split](field32-coco-native.csv) use the compact prediction
stream in `predictions.bin`. Replay it with `evidence31.unpack` and
`evidence31.summarize`. Pool with the same frame and annotation keys as
in [field32_pool.py](field32_pool.py).

### Throughput on Apple M4 Max

The [timing tool](field32_speed.py) times one complete decoded RGB image
at a time on MPS with PyTorch 2.15.0, FP32 and a 0.25 cutoff. The loaded
adapter processes up to four internal tiles per batch. Timings include
resizing, tensor preparation, the model, decoding, suppression and any
box voting or consensus. We synchronize before and after each request.
Model load, file reads, JPEG or PNG decoding, overlays and file writes
are excluded.

| Model and mode | Images | Calls | FPS ↑ | Median ms ↓ | p95 ms ↓ |
|---|---|---:|---:|---:|---:|
| COCO80 44k · 1× | COCO | 256 | 36.52 | 27.4 | 28.2 |
| COCO80 44k · 0.75× | COCO | 256 | 35.18 | 28.4 | 29.4 |
| COCO80 44k · six views | COCO | 256 | 4.46 | 206.4 | 259.8 |
| Rank50 · 1× | COCO | 256 | 35.80 | 28.0 | 29.0 |
| Rank50 · 0.75× | COCO | 256 | 34.57 | 28.9 | 30.2 |
| Rank50 · six views | COCO | 256 | 4.38 | 210.2 | 266.3 |
| Wide50 · 1× | COCO | 256 | 33.94 | 29.4 | 30.7 |
| Wide50 · 0.75× | COCO | 256 | 32.93 | 30.4 | 31.7 |
| Wide50 · six views | COCO | 256 | 3.89 | 243.5 | 310.2 |
| Context R50 · native | VisDrone | 548 | 10.37 | 111.1 | 115.5 |
| Context R50 · consensus | VisDrone | 548 | 2.04 | 523.9 | 619.3 |
| General R50 · person | 4K | 154 | 2.35 | 439.8 | 448.5 |
| General R50 · person | 8K | 20 | 0.68 | 1459.0 | 1525.3 |
| Mixed R50 · person | 4K | 154 | 2.60 | 385.6 | 393.3 |
| Mixed R50 · person | 8K | 20 | 0.73 | 1373.6 | 1410.1 |
| COCO80 44k · 1× | 4K | 154 | 2.14 | 469.9 | 481.8 |
| COCO80 44k · 1× | 8K | 20 | 0.61 | 1607.8 | 1732.6 |
| Rank50 · 1× | 4K | 154 | 2.26 | 438.2 | 478.6 |
| Rank50 · 1× | 8K | 20 | 0.56 | 1795.1 | 1934.7 |
| Wide50 · 1× | 4K | 154 | 2.03 | 493.5 | 523.6 |
| Wide50 · 1× | 8K | 20 | 0.59 | 1676.4 | 1748.6 |

Each run discards four warm-up calls. COCO timing uses the first 128
images in filename order twice. AP uses all 5,000. VisDrone uses one
pass over all 548 frames. The 4K measurements pool two passes each over
32 UAVid and 45 SeaDronesSee frames at 3840×2160. The 8K set contains only
four original 7680×4320 frames, each measured five times. FPS is the
reciprocal of mean seconds per image. The p95 is the nearest-rank 95th
percentile. Repeats do not increase the number of independent scenes.
These numbers describe this Mac and runtime. Cross-device FPS requires
separate measurements.

```bash
python -m benchmarks.field32_speed --device mps --checkpoint "$MODEL" \
  --images "$ROOT/val2017" --warmup 4 --repeats 2 --limit 128 --output timing.json
```

See the [timing records](field32-speed.csv) for the mean, input counts
and hashes. `checkpoint_sha256` identifies the exact exported file.
`source_sha256` identifies its training snapshot. The [person benchmarks](field32-native.csv)
use the source hash. Combined 4K rows derive from the two individual runs.
