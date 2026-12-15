# VV Field · single-pass experiments on Wide-Rank

On the M4 Max, a frozen [Wide-Rank](cocolab.md#results) with a 5,633-parameter
quality head reached **34.34 COCO box AP**. Removing 64 pixels of empty
padding on all sides gave **34.33 AP** with a 640 × 640 input. Both
checkpoints have 9,843,717 parameters. The 51 AP target remains open.

[Scores and SHA-256 digests](field-next-local.csv) · [AP by class](field-next-classes.csv) ·
[Paired intervals](field-next-intervals.csv) · [Separate four-GPU training plan](fieldnext.md)

## Validation on 15 December 2026

All rows use the same 5,000 val2017 images, 80 classes, COCO bbox AP at
IoU 0.50–0.95 and up to 100 detections per image. All use one unmirrored
pass. The baseline uses the released 12-bit transport restored as FP32 on
MPS. The [downloadable model](cocolab.md#use-the-models) still uses its
original decoder. The two local variants run through a [research CLI](field_candidate.py)
for RGB photographs with both sides at most 640 pixels. They have no
reported 4K or 8K results. The production tiling path is unchanged.

| Method | Input side | AP | AP50 | AP75 | Small | Medium | Large | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wide-Rank | 768 | 33.80 | 51.81 | 36.82 | 18.12 | 37.56 | 44.13 | 51.90 |
| Stretch to square | 768 | 30.91 | 48.33 | 33.59 | 16.66 | 34.87 | 37.82 | 50.27 |
| Letterbox | 768 | 33.91 | 51.94 | 36.99 | 18.39 | 37.62 | 43.69 | 52.16 |
| Original scale + quality head | 768 | 34.26 | 52.81 | 37.17 | 18.22 | 37.78 | 44.89 | 51.90 |
| Letterbox100 | 768 | **34.34** | 52.95 | 37.30 | 18.52 | 37.79 | 44.49 | 52.16 |
| Compact100 | 640 | 34.33 | 52.99 | 37.29 | 18.69 | 37.84 | 44.58 | 52.02 |

[Letterbox](field_resize.py) sets the longer side to 640, preserves aspect
ratio and pads to the right and bottom. Only 903 images change scale.
On the other 4,097 images the cached comparison reuses the native proposals.
The live evaluation reopens every JPEG. A forward hook counted exactly 5,000
calls per exported model. The Letterbox100 predictions matched the cached
stream byte for byte. An independent COCOeval run reproduced the parent,
letterbox and Letterbox100 aggregate scores and all 80 class AP values.

The [quality head](field51_head.py) learns on 8,192 train2017 images with
seed 5101, excluding the 34 demo sources. The parent previously trained on
train2017. Of 1,200,693 usable examples, 54,706 matched a label at one or
more IoU thresholds. We used the [original eight-epoch recipe](field51.md).
The head changes scores on the retained 100 boxes. Allowing promotion
from positions 101–150 gave 34.24 AP at the original scale and 34.32 with
letterbox. The CSV includes both the cached and live Letterbox100 row as
a replay check.

Letterbox100 gained 0.54 AP over the parent. The 95% paired image bootstrap
interval was +0.33 to +0.72 points over 1,000 draws. AP rose in 67 classes
and fell in 13. Person AP rose from 50.21 to 50.66. Compact100 gained 0.52
AP with an interval of +0.31 to +0.70 against the same parent. The 0.013
point difference between the two variants provides little basis for
preferring either on quality. These exploratory intervals condition on the
trained weights. Repeated use of val2017 for diagnosis and one training
seed limit generalization. There is no independent test-set claim.

## Latency on M4 Max

| Model | FPS | Mean ms | Median ms | p95 ms |
|---|---:|---:|---:|---:|
| Wide-Rank | 33.58 | 29.78 | 29.78 | 31.15 |
| Letterbox100 | 31.92 | 31.33 | 31.31 | 32.77 |
| Compact100 | **36.42** | **27.46** | **27.36** | **28.88** |

Compact100 processed 8.4% more images per second than Wide-Rank in this
session. We timed loaded predictors on the first 128 sorted JPEGs twice,
one RGB image per request, four warm-ups per pass and a score cutoff of
0.25. We cycled all six execution orders and reversed each image's order
on the second pass. Timing includes resizing, synchronized MPS execution,
CPU postprocessing and filtering. It excludes disk reads, JPEG decoding
and serialization. AP uses the full ranked output without this cutoff.

## Proposal refinement

The [Vote head](field_vote.py) uses 12,645 additional parameters to correct
scores and coordinates before class-aware suppression and box voting.
Version 1 recalibrated 320 proposals and left the tail on a different scale.
We excluded that run and retrained version 2 on all proposals, up to 800 per
image. Even an intervention on scores alone can change final coordinates
through suppression and weighted voting.

[Contour](field_contour.py) adds 126,981 parameters. It samples a 5 × 5 grid
across predicted box edges from the existing feature pyramid at stride 4, 8,
16 or 32. Training uses up to 64 proposals per frame. Evaluation reranks up
to 128. A second fit removes box loss for duplicates already claimed by
stronger predictions at all applicable thresholds. It keeps near misses
below 0.50 IoU. All three studies used the same 8,192 training images,
eight epochs and native image scale. The numbers of training samples and
updates differ across heads.

| Model | Score correction only | Geometry only | Joint |
|---|---:|---:|---:|
| Vote v2 | 33.91 | 33.42 | 34.07 |
| Contour | 33.73 | 33.77 | 33.70 |
| Contour excluding duplicate regression | 33.65 | 33.85 | 33.70 |

Before suppression, 3,766 of 36,335 non-crowd labels had no proposal of
any class at IoU 0.50. Of those, 3,153 were small. This diagnostic allows
one prediction to cover multiple labels. Recovering those objects requires
new proposals or better localization. Reordering scores alone cannot help.

## Feature distillation

We also tested a [training-only teacher](field_distill.py). Both arms
continued Wide-Rank for 2,000 AdamW updates each on the same 8,000
augmented train2017 inputs at 384 × 384, batch four, seed 5119. Input
digests matched through the final update. A 37,248-parameter projection
matched the stride-16 features to frozen DINOv2-S/14 embeddings on
aligned 336 × 336 views. The two exported networks each contain 9,838,084
parameters. Neither needs teacher weights during inference.

| Model | AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged Wide-Rank | 33.80 | 51.81 | 36.82 | 18.12 | 37.56 | 44.13 |
| Short continuation | 32.26 | 49.80 | 35.28 | 17.74 | 36.71 | 41.06 |
| Same continuation with teacher | 32.12 | 49.70 | 35.25 | 17.76 | 36.64 | 40.68 |

Both short continuations reduced AP, particularly for large objects.
The teacher changed AP by −0.15 points relative to the matched
continuation (95% paired image bootstrap interval −0.20 to −0.10).
This result concerns one short low-resolution schedule. The [four-GPU
study](fieldnext.md) uses 640 × 640 training and a separate selection split.

## Reproduction

Use the Field extra, pycocotools 2.0.11, the native Wide-Rank checkpoint
from [the verified archive](cocolab.md#use-the-models), and an unused RUN
directory. ROOT contains annotations and val2017. TRAIN contains train2017
JPEGs. The restored parent SHA-256 for this run was
`777991c5ec4273ffa0a0a4fb9cfc7be3d33ec94added161d08820c273b3fcf2a`.
The CSV records the hash of the artifact used in each evaluation. A head
also requires that parent and its original recipe. Bundles include both.

```bash
python -m benchmarks.field51_cache --root "$ROOT" --train "$TRAIN" \
  --checkpoint "$PARENT" --output "$RUN" --device mps
python -m benchmarks.field51 fit --root "$ROOT" --cache "$RUN" --output "$RUN/post"
python -m benchmarks.field51 evaluate --root "$ROOT" --cache "$RUN" \
  --head "$RUN/post/head.pt" --output "$RUN/posteval"
for m in stretch letterbox; do
  python -m benchmarks.field_resize collect --root "$ROOT" --mode "$m" \
    --checkpoint "$PARENT" --output "$RUN/resize/$m" --device mps
  python -m benchmarks.field_resize evaluate --root "$ROOT" --output "$RUN/resize/$m"
done
python -m benchmarks.field51 evaluate --root "$ROOT" --cache "$RUN/resize/letterbox/cache" \
  --head "$RUN/post/head.pt" --output "$RUN/letterpost"
for m in letterbox100 compact100; do
  file="$RUN/VV-Field-$m.zip"
  python -m benchmarks.field_candidate export --parent "$PARENT" --head "$RUN/post/head.pt" \
    --mode "$m" --output "$file"
  python -m benchmarks.field_candidate predict --checkpoint "$file" --device mps \
    --image "$ROOT/val2017/000000000139.jpg" --image-id 139
  python -m benchmarks.field_candidate evaluate --checkpoint "$file" --device mps \
    --root "$ROOT" --output "$RUN/live-$m"
  python -m benchmarks.field32_bootstrap --root "$ROOT" --base "$RUN/posteval/parent" \
    --candidate "$RUN/live-$m" --draws 1000 --seed 20261215 --output "$RUN/$m-intervals"
done
cmp "$RUN/live-letterbox100/predictions.jsonl" "$RUN/letterpost/fixed100/predictions.jsonl"
python -m benchmarks.field_candidate time --root "$ROOT" --device mps \
  --checkpoint "$RUN/VV-Field-letterbox100.zip" --compare "$RUN/VV-Field-compact100.zip" \
  --output "$RUN/time-candidates.json"
```

For the additional proposal experiments, use the same native cache.

```bash
python -m benchmarks.field_resize support --cache "$RUN" --root "$ROOT" --output "$RUN/support.json"
python -m benchmarks.field_vote_lab fit --root "$ROOT" --cache "$RUN" --output "$RUN/vote2"
python -m benchmarks.field_vote_lab evaluate --root "$ROOT" --cache "$RUN" \
  --head "$RUN/vote2/head.pt" --output "$RUN/vote2eval"
python -m benchmarks.field_contour --root "$ROOT" --train "$TRAIN" --cache "$RUN" \
  --checkpoint "$PARENT" --output "$RUN/contour" --device mps
for variant in spatial dedup; do
  flag=""
  if [ "$variant" = dedup ]; then flag=--skip-duplicates; fi
  python -m benchmarks.field_contour_lab fit --root "$ROOT" --cache "$RUN" \
    --features "$RUN/contour" --output "$RUN/$variant" $flag
  python -m benchmarks.field_contour_lab evaluate --root "$ROOT" --cache "$RUN" \
    --features "$RUN/contour" --head "$RUN/$variant/head.pt" --output "$RUN/${variant}eval"
done
```

For the matched training experiment, TEACHER holds the
[DINOv2-S/14 files](https://huggingface.co/facebook/dinov2-small/tree/main)
`model.safetensors` and `config.json`. The loader checks both hashes and
works offline. We used PyTorch 2.15.0, torchvision 0.29.2, transformers
5.27.1, safetensors 0.8.0 and Python 3.12.13.

```bash
python -m benchmarks.field_distill --root "$ROOT" --train "$TRAIN" \
  --checkpoint "$PARENT" --teacher "$TEACHER" --output "$RUN/distill-01" \
  --device mps --steps 2000 --side 384 --batch 4 --save 250
for arm in base teacher; do
  python -m benchmarks.field32_coco --root "$ROOT" --device mps --per-category \
    --checkpoint "$RUN/distill-01/$arm/model.pt" --output "$RUN/kd-$arm"
done
python -m benchmarks.field32_bootstrap --root "$ROOT" --base "$RUN/kd-base" \
  --candidate "$RUN/kd-teacher" --draws 1000 --seed 20261215 --output "$RUN/kdintervals"
```

## Two additional training checks

We evaluated the following changes on 512 development images from train2017.
This sample has 3,762 labels from 79 categories and was disjoint from the
new training runs. Wide-Rank had previously seen train2017. The numbers in
this section cannot be compared to COCO val2017 AP above.

* Re-estimating the batch normalization statistics from 256 other images
  without changing any learned parameters reduced Wide-Rank AP from 41.04 to
  28.62. The short continuations fell from 39.02 to 27.38 and from 38.80 to
  27.33. We kept the stored statistics.
* Two [edge predictors](field_edges.py) learned on 464,868 positive points
  across four levels from 8,192 training images. The 17-bin distribution
  head added 22,032 parameters and reached 41.001 AP. The scalar head added
  1,296 parameters and reached 40.990. The parent reached 41.043. The
  distribution head gained 0.367 at AP75, with a paired 95% interval from
  −0.199 to +1.060. Both missed the required +0.20 AP gain. Neither
  advanced to the reserve or validation split.

```bash
python -m benchmarks.field_edges_cache --root "$ROOT" --train "$TRAIN" \
    --parent "$PARENT" --output "$RUN/edges/cache" --device mps
python -m benchmarks.field_edges_lab fit --root "$ROOT" --parent "$PARENT" \
    --cache "$RUN/edges/cache" --output "$RUN/edges/fit"
python -m benchmarks.field_edges_lab evaluate --root "$ROOT" --train "$TRAIN" \
    --parent "$PARENT" --fit "$RUN/edges/fit" --device mps --output "$RUN/edges/eval"
```
