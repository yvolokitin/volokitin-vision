# VV Relay · negative result on COCO-80

**Decision on 15 December 2026.** We paused development of this head.
At equal decoder depth, R3 lost 0.374 box AP and R4 showed no clear
improvement. Both increased model size and mean latency in the matched
test. The findings apply to these two fits on frozen
[H2-DETR-S](https://github.com/Intellindust-AI-Lab/H2-DETR/tree/decdc730f7b0a711d5f36fcd1bb0b4713b73b694).
The [VV Field experiments](field-decoder.md) use a separate architecture.

The original plan compared R3 to the full four-block model. That comparison
confounded dropping a block with changing the head. An independent review
added the native two- and three-block controls **after** validation. The
two-block model already scored 51.621 AP with its own weights. Crossing
the original 51 AP threshold therefore tells us little about the head.
We keep the original plans and measurements below for auditability.

**Research terms.** [The H2-DETR license](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/LICENSE.md)
restricts the derived models to non-commercial use without separate
permission. The parent code, checkpoints and local inference package are
outside this repository. The public VV Field downloads contain a different
detector. No extra weights are fetched by the Python package.

[Matched controls and swaps](relay-controls.csv) ·
[Original scores and hashes](relay-results.csv) · [Per-class AP](relay-classes.csv) ·
[Paired comparisons](relay-intervals.csv) · [Selection plan](relay-protocol.txt) ·
[Correction plan](relay-assignment.txt)

## Matched controls

COCO bbox AP uses IoU 0.50 to 0.95 across all 80 categories on all 5,000
val2017 images. The pipeline uses a single 640 × 640 bilinear resize and
one forward pass per image, FP32 on M4 Max MPS, batch six. It keeps the
100 highest-ranked valid query/class pairs globally after clipping boxes
to the original photograph. No flips, test-time augmentation, tiles or
supplementary detector contribute to these numbers.

For each native control we loaded the same original checkpoint strictly,
set both decoder evaluation indices to the selected depth minus one,
then called `deploy()`. This retains the original classifier and quality
estimator for the last selected block. No additional training was needed.

| Head | Blocks | Parameters | Box AP | Mean ms | Δ AP vs native at same depth | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Native | 2 | 8,626,835 | 51.621 | — | — | — |
| Native | 3 | 9,276,535 | 52.440 | 17.92 | — | — |
| Relay R3 | 3 | 9,363,659 | 52.066 | 18.29 | −0.374 | [−0.522, −0.200] |
| Native | 4 | 9,926,235 | 52.920 | 19.13 | — | — |
| Relay R4 | 4 | 10,013,359 | 52.939 | 19.46 | +0.018 | [−0.002, +0.088] |

AP differences use unrounded values. R3 lost in 62 of 80 classes.
R4 shared 497,703 of the 500,000 selected query/class pairs with the
four-block control. Each Relay added 87,124 parameters at equal depth.
The native modules retain a 15,552-parameter training-only embedding.
Excluding it increases the gap to 102,676.

The follow-up timed 384 synchronized batch-one requests per model
(128 predecoded frames, three passes, interleaved model order, eight
warm-ups). This run used top-k selection. The original timing below used
a full stable sort and two passes. Compare timings within each run only.

### Separating scores from box corrections

The uncorrected boxes from Relay matched the native boxes exactly at each
depth. We exchanged logits and boxes before clipping and top-100 selection.

| Score source | Box source | Three blocks AP | Four blocks AP |
|---|---|---:|---:|
| Native | Native | 52.4403 | 52.9202 |
| Native | Relay | 52.4381 | 52.9179 |
| Relay | Native | 52.0690 | 52.9410 |
| Relay | Relay | 52.0661 | 52.9387 |

Changing the scores alone cost R3 0.3713 AP. Its box corrections cost a
further 0.0029 AP. This isolates the combined scoring and ranking path.
We did not separately test each layer of the classifier.

### Verification

We rescored all nine prediction streams with COCOeval. All 12 aggregate
metrics matched for each stream. The original three streams matched the
review predictions as sets with multiplicity, including all scores and
box coordinates. Only the order of tied predictions differed. The
[control CSV](relay-controls.csv) hashes the review's COCO JSON files,
while the [original CSV](relay-results.csv) hashes our per-image JSONL.
We also repeated inference on 60 sampled validation images for each of
the five models. All 30,000 detections matched.

The paired image bootstrap used 1,000 draws per seed with fixed weights.
Seed 20261215 reproduced the intervals above. A second seed (47123)
gave [−0.550, −0.208] for R3 and [−0.003, +0.083] for R4. Across both
sets of draws R3 never outscored the three-block control.

## Original comparison against the four-block model

| Network | Parameters | AP | AP50 | AP75 | Small | Medium | Large | Person AP | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H2-DETR-S control | 9,926,235 | 52.92 | 70.21 | 57.37 | 34.90 | 57.31 | 71.24 | 62.66 | 69.81 |
| **VV Relay R3** | **9,363,659** | 52.07 | 68.97 | 56.52 | 33.67 | 56.36 | 69.97 | 62.60 | 69.28 |
| **VV Relay R4** | 10,013,359 | 52.94 | 70.24 | 57.41 | 34.94 | 57.36 | 71.25 | 62.71 | 69.81 |

## What we trained

Both models retain the pretrained backbone, feature fusion, encoder,
initial query selection and iterative box refinement of H2-DETR-S.
R3 removes the fourth decoder block and its box branch. Both remove the
original decoder classifier, localization-quality predictor and training
denoising embedding. The **119,525 parameters** of our [new head](relay_head.py)
were fitted in each model. All other retained weights stayed fixed.

The head combines a learned semantic projection and two nonlinear branches.
One branch reads a decoder embedding and 44 measurements of box position
and edge uncertainty. The other reads geometry alone. Together they learn
class scores, a reliability term shared across classes and four bounded
side corrections. A streaming ridge fit initializes the semantic mapping
from training pairs. The head then learns from the teacher's soft logits
and box coordinates, and from annotated class and localization targets.
The student accepts an RGB image at inference. The teacher and its scores
are absent from the deployed computation.

We used 12,288 train2017 images, 512 development images and 1,654
confirmation images. Their image IDs and JPEG hashes are disjoint from
each other and val2017. H2-DETR-S was already trained on train2017.
Development includes 79 categories and confirmation 80. These two samples
test individual changes to the head. Generalization is measured separately
on val2017.

| Training split check | H2-DETR-S | R3 | R4 |
|---|---:|---:|---:|
| Development | 62.850 | 61.925 | 62.848 |
| Confirmation | 62.595 | 61.379 | 62.591 |

The selection rule preferred the smallest model above 56 AP and within
1.25 points of the control on both splits. Both qualified. R3 remained
the primary candidate. The first run matched labels on only 80 sampled
queries per image. A separate audit found 792 excess positive pairs.
We repeated both runs with the same data and optimizer, moving assignment
before subsampling. Matching all 300 queries and selecting 64 leaders and
16 random remaining queries yields 93,201 positive pairs out of 983,040
sampled queries. The corrections changed validation AP by +0.0018 for R3
and +0.0001 for R4. Only the corrected versions appear in the table above.

An independent CPU replay of the five prediction files checked 2.5 million
boxes against the original COCO labels. All 12 aggregate metrics and 80
class AP values agreed exactly in every run. The replay used saved
predictions. One training seed and repeated use of val2017 limit inference
about new data. This is a validation result, with no COCO test-dev claim.

## Original cost and uncertainty against four blocks

| Model | FPS | Mean ms | p50 ms | p95 ms | ΔAP vs control | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| H2-DETR-S | 47.36 | 21.12 | 21.12 | 22.08 | — | — |
| R3 | 49.51 | 20.20 | 20.18 | 21.19 | −0.854 | [−1.071, −0.586] |
| R4 | 46.81 | 21.36 | 21.34 | 22.31 | +0.018 | [−0.002, +0.088] |

Compared with four native blocks, R3 reduced the parameter count by 5.67%
and improved throughput by 4.53% on this Mac. The native three-block
control was smaller and faster still in the follow-up. AP declined in
69 classes against four blocks. R4 improved AP in 50 classes,
but its aggregate interval includes zero. We used 1,000 paired image
bootstrap draws with seed 20261215. The intervals condition on fixed
weights and exclude training variability.

Timing used a single predecoded RGB photograph per request on MPS. Each
model had eight warm-ups and two passes over the first 128 sorted val2017
images, cycling all six orderings and reversing them on the second pass.
We synchronized MPS before and after each request. Latency includes input
resize, normalization, inference and CPU conversion into 100 detections.
It excludes disk I/O, JPEG decoding and JSON encoding. These rates apply
only to this one-view setup on the M4 Max.

## High-resolution checks

The [optional adapter](relay_hires.py) supports whole, tiled and context
inference with the existing VV window and seam logic. The research bundle
reads 640 × 640 per view. This test used 1,024 pixel windows with 192
pixels of overlap, threshold 0.25 and the person class.

| Model | Floorball 4K whole TP/FP/FN | Tiled | Context | Oregon 8K candidates, whole / tiled / context |
|---|---:|---:|---:|---:|
| R3 | 5 / 0 / 0 | 5 / 2 / 0 | 5 / 0 / 0 | 1 / 7 / 7 |
| R4 | 5 / 0 / 0 | 5 / 3 / 0 | 5 / 0 / 0 | 1 / 8 / 8 |

Floorball uses one previously studied UVG-VCM frame and one-to-one
matching at IoU 0.50. Oregon lacks exhaustive ground truth. Counts
there cannot establish precision or recall. The context pass uses
16 views on this 4K frame and 46 on 8K. No UHR AP or FPS claim follows
from the table.

## Reproduction

The [research archive](https://huggingface.co/yuravolokitin/vv-relay-coco80)
contains the two corrected checkpoints, the control CSV, license and
checksums. Follow the [standalone reproduction guide](https://huggingface.co/yuravolokitin/vv-relay-coco80/blob/main/REPRODUCE.md)
to run either checkpoint on one photograph or on COCO val2017 using
the pinned upstream source archive. The guide requires no private bundle.

We tested the example from [archive revision 098953f](https://huggingface.co/yuravolokitin/vv-relay-coco80/tree/098953fec506327865d38f6595db75ffb877fb79)
with a fresh copy of the upstream source ZIP. Both models produced 100
predictions on COCO image 139 on CPU. Fresh MPS inference on all 5,000
validation images per model reproduced 52.066135 AP for R3 and 52.938657
for R4. These checks use the same validation split as the original study.

### Original internal workflow

Use the source checkout and an authorized local research bundle. The
bundle supplies the third-party architecture and the two frozen models.
The separate training cache is needed only for a new fit. The actual
environment used Python 3.12, torch 2.15.0, torchvision 0.29.2 and
pycocotools 2.0.11. ROOT contains annotations and val2017. Set RUN to a
fresh directory. For an existing set of saved predictions, use
`--score-only` to check the report without importing the local model.

```bash
export PYTHONPATH="$BUNDLE:$PWD/src:$PWD"
python -m benchmarks.relay_eval --root "$ROOT" --variant R3 --device mps --output "$RUN/R3"
python -m benchmarks.relay_eval --root "$ROOT" --variant R4 --device mps --output "$RUN/R4"
python -m benchmarks.relay_eval --root "$ROOT" --score-only --output "$RUN/R3"
python -m benchmarks.relay_hires photo.jpg --model R4 --classes person --mode context \
    --device mps --output "$RUN/people"
python -m benchmarks.relay_fit --cache "$CACHE" --root "$ROOT" --depth 3 \
    --device mps --assignment full --output "$RUN/new-head"
```

[Training](relay_fit.py) expects states.npy and index.json with 12,288
images in draw order (seed 5201, excluding the 2,500 held-out and 34
demo images). The FP32 cache stores all 300 queries per image. Each row
holds the 192-dimensional state, 132 corner logits and four normalized
box coordinates from each of blocks 3 and 4, then 80 training-only teacher
logits. Use a batch of six when collecting features. The optimizer uses
14 epochs, batches of 64 images, seed 5133, AdamW at 0.002 and cosine
decay to 0.00008. The 64 + 16 sampling seed is 1512. The resulting
head.pt contains just the learned head. It cannot run without the matching
feature extractor. This experiment targets the fixed 80-class COCO vocabulary.
Custom-class fine-tuning remains on the existing VV Field and RF-DETR paths.

## Final installation check

We repeated inference in new processes using the two installed local
checkpoints and the isolated inference modules. For each model all
500,000 detection records and the stream manifest matched the corresponding
corrected validation run byte for byte. This verifies offline reload on the
same machine and software stack.
