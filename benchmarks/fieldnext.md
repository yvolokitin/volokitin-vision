# VV Field v0.2.0 · COCO-80

These historical results and commands apply to v0.2.0. See the
[main guide](../README.md) for the current model and evaluator.

## Results

[VV Field v0.2.0](https://huggingface.co/yuravolokitin/vv-field-coco80/tree/784f196475916919d8131a6404f648b3e171dfcf)
reached **35.42 box AP** on COCO val2017, up **1.62 points** from
[v0.1.0](cocolab.md) at the same **9,838,084 parameters**. The gap to
the 51 AP research target is 15.58 points. The change was in training.
All four continuations used the same architecture and inference settings.

| Version or run | Box AP | AP50 | AP75 | Small AP | Person AP | RTX 3090 FPS |
|---|---:|---:|---:|---:|---:|---:|
| v0.1.0 · Wide-Rank | 33.80 | 51.80 | 36.82 | 18.11 | 50.21 | 44.04 |
| final-base · continued training | 35.03 | 53.38 | 37.98 | 19.43 | 51.10 | 46.26 |
| final-dynamic | 35.17 | 54.49 | 37.85 | 17.89 | 50.65 | 43.21 |
| final-vfl · prespecified primary | 35.28 | 54.35 | 38.24 | 18.29 | 50.88 | 43.39 |
| **v0.2.0 · final-scale** | **35.42** | **54.05** | **38.43** | **19.31** | **51.40** | **44.68** |

The Field Next2 queue finished all 12 jobs. The development split selected
`final-vfl` before validation, with 39.33 AP on that split. Its final score
improved on v0.1.0 by 1.48 AP (95% interval +1.21 to +1.72). The original
`VV-Field-Next-model.zip` contains that primary candidate.

We chose `final-scale` for release **after** seeing all four validation
scores. Its lead over `final-vfl` was 0.14 AP (−0.11 to +0.34), too small
to establish which training method is better. Relative to v0.1.0 the gain
was +1.62 AP (+1.30 to +1.84), with improvements in 74 of 80 classes.
Continuing the original recipe alone gained 1.23 AP. Adding mosaics gained
another 0.38 AP over that control (+0.19 to +0.55), with more source images
per update. Differences use unrounded scores.

Intervals use [paired image bootstrap](field32_bootstrap.py) with 1,000 draws
and PCG64 seed 20261215. They describe image sampling uncertainty for fixed
predictions. They omit training variance and the effect of selecting the
highest validation score.

[All 12 runs and hashes](fieldnext-results.csv) ·
[Per-class AP](fieldnext-classes.csv) ·
[Paired intervals](fieldnext-intervals.csv)

### Verification

All eight files in the transfer matched their SHA-256 manifest. The
[replay](../tools/fieldnext_replay.py) checked the original kit, job settings,
selection order, training records and timing samples. Replaying 1,999,940
detections from the four finalists with pycocotools reproduced all 48 summary
metrics and 320 per-class AP values within 1e-9. The eight screening scores
and GPU speeds come from station logs. The transfer includes prediction
streams for the four final runs only.

A fresh inference pass on all 5,000 images with the released weights on an
M4 Max gave **35.4217 AP** versus **35.4179 AP** on the RTX 3090.
[Per-class results on both devices](https://huggingface.co/yuravolokitin/vv-field-coco80/blob/784f196475916919d8131a6404f648b3e171dfcf/VV-Field-v0.2.0-classes.csv)
are available with the release. Each COCO image fits into one 640 × 640
core with a 64-pixel border, giving one 768 × 768 network input. AP uses
the top 100 detections at score threshold zero. The timing protocol below
uses a separate 0.25 threshold. For v0.2.0 the mean, median and p95 were
22.38, 22.50 and 24.03 ms on one RTX 3090.

The public ZIP is byte-identical to `VV-COCO-scale.zip`. Its restored
426 tensors match the [standalone PyTorch checkpoint](https://huggingface.co/yuravolokitin/vv-field-coco80/resolve/784f196475916919d8131a6404f648b3e171dfcf/VV-Field-v0.2.0.pt).
[SHA-256 checksums](https://huggingface.co/yuravolokitin/vv-field-coco80/resolve/784f196475916919d8131a6404f648b3e171dfcf/SHA256SUMS)
cover both downloads. To repeat the full inference check, install the
Field dependencies and pycocotools 2.0.11, and point `ROOT` at COCO 2017.

```bash
python -m tools.fetch_field --version 0.2.0 --output field.pt
python -m benchmarks.field32_coco --checkpoint field.pt --device mps \
  --root "$ROOT" --per-category --output field-coco
```

## High-resolution images

We evaluated people in the same 81 Pilot 31 frames on an M4 Max. The
[native runner](field32_coco_native.py) keeps up to 500 detections across
all classes per frame before filtering for people. AP uses the full ranked
list. Counts use score > 0.25 and IoU ≥ 0.50. Timings exclude image decoding.
On SeaDronesSee, swimmer labels serve as a proxy for people. Some unmatched
detections may be unlabeled people. See [dataset notes](../DATASETS.md).

| Sample | Frames | People | Person AP v0.1.0 → v0.2.0 | TP / FP / FN v0.2.0 | Median seconds v0.2.0 |
|---|---:|---:|---:|---:|---:|
| UAVid 4K | 32 | 407 | 5.17 → 5.37 | 73 / 92 / 334 | 0.42 |
| SeaDronesSee 4K | 45 | 172 | 12.12 → 12.76 | 76 / 101 / 96 | 0.44 |
| 8K | 4 | 192 | 54.99 → 53.85 | 163 / 50 / 29 | 1.49 |
| Pooled | 81 | 771 | 19.64 → 19.84 | 312 / 243 / 459 | 0.44 |

The new version found 11 more people and produced 15 more false positives
overall. Its 8K AP fell by 1.13 points. One scene group contributes 190 of
the 192 labels in that sample. This result gives little evidence about new
8K scenes. [Full counts, timings and prediction hashes](fieldnext-native.csv)
include both versions. The exact prepared Pilot 31 frames and annotations
are external to this repository. The [evaluator](evidence31.py) checks their
annotation and decoded pixel hashes. With those inputs, set `NATIVE` to
the directory containing `native8/valid`, `uav/valid` and `sea/valid`.

```bash
python -m benchmarks.field32_coco_native --checkpoint field.pt --device mps \
  --data "$NATIVE" --output field-native
```

## Experimental design

Every trial starts from the same
[Wide-Rank ZIP](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.1.0/VV-COCO-wide-rank.zip)
with SHA-256 `24e6f95937aec7e9f69d16607e1432faa9e8151aa015c59a62d36cfcdce953c0`.
The loader verifies the parent bytes and reads the weight payload with the
local transport implementation. Each run starts a fresh optimizer.
The 12-bit convolution transport restores FP32 parameters before training.

| Stage | Trials | Updates per trial | Fit images | Evaluation |
|---|---:|---:|---:|---|
| Screen | 8 | 18,000 | 115,753 | 2,500 train2017 development images |
| Final | 4 | 120,000 | 118,253 | 5,000 val2017 images |

The [split generator](../tools/fieldnext_split.py) removes 34 demo sources
from train2017 and takes the 2,500 lowest SHA-256 values of
`field-next/1/<image_id>` for development. The screen fit contains 831,531
non-crowd labels. The development split covers all 80 categories with
18,248 non-crowd labels. The parent had already trained on train2017.
This holdout separates the continuation updates from selection. It cannot
establish independent generalization of the parent.

The [scheduler](../tools/fieldnext_launch.py) records all eight screen
results, orders by descending development AP with alphabetical tie breaks
and writes `selection.json` before starting the final jobs. Base and the
best three other methods advance. The highest-ranked screen variant,
including Base if it ranks first, is the primary candidate. The four final
jobs start again from the released parent, with the development images
back in the training pool. Report all four validation scores. The primary
choice stays fixed even if another variant achieves higher validation AP.

## Ablations

The [training code](fieldnext_train.py) uses 640 × 640 inputs, seed 5107,
batch size 10, eight shuffled draws and two category-balanced draws.
AdamW uses a peak learning rate of 0.00016 on screen and 0.00024 in the final
stage, with warm-up and cosine decay. The stem stays fixed. Two deeper
backbone stages receive 18% of the main learning rate. CUDA uses BF16
autocast during the forward pass and FP32 losses. The last 10% of steps
use full views with mild augmentation. Each run exports the final EMA.

| Variant | Intervention |
|---|---|
| base | Continue the released rank-weighted recipe with mix 0.65. |
| support | Retain original positive cells and offer additional neighbors up to 2.5 cells away. Expand scale bands by factors of 0.7 and 1.4. |
| object | Normalize total assignment weight per object to four units. |
| tiny | Increase that weight up to six for small objects. |
| dynamic | Expand support, keep matches with at least 15% of each object's best alignment and equalize total mass. |
| vfl | Use dynamic assignment with detached overlap as both soft target and positive classification weight. |
| scale | Use the base loss with four-image mosaics in four of ten slots for the first 75% of updates. |
| fusion | Combine the overlap-weighted loss, dynamic assignment, small-object weighting and mosaics. |

See the [loss and augmentation implementation](fieldnext_loss.py).
Mosaics consume three extra source images per mosaic slot. Equal update
counts therefore do not imply equal numbers of source images or equal
wall time. Several variants combine changes. One seed per variant
cannot characterize training variance.

Each model is exported as a ZIP and restored before scoring. The evaluated
recipe has one unmirrored view at scale 1.0, class-wise suppression at
0.52 and box voting at 0.6. Report COCO bbox AP at IoU 0.50–0.95 across
80 categories with the best 100 predictions per image. The speed sample
uses four warm-ups and two repetitions on the first 128 sorted evaluation
images, with batch size one, score 0.25 and synchronization. It excludes
disk reads and image decoding. Jobs share one host and serialize scoring
to constrain CPU memory use.

## Build and run

To repeat the 12 training runs, start in the repository root with Python
3.12 and pip. The [builder](../tools/fieldnext_kit.py) checks the source
wheel against this checkout and verifies SHA-256 for both public downloads.
The evaluator targets Linux x86-64 even if you build the kit on macOS.

```bash
mkdir field-next-dist
curl -fL 'https://huggingface.co/yuravolokitin/vv-field-coco80/resolve/a8cefe32d8b5fa48639637f2147ac3de3044859c/VV-COCO-wide-rank.zip' \
  -o field-next-dist/VV-COCO-wide-rank.zip
python -m pip download --only-binary=:all: --no-deps --platform manylinux_2_17_x86_64 \
  --python-version 3.12 --implementation cp --abi abi3 pycocotools==2.0.11 --dest field-next-dist
SOURCE_DATE_EPOCH=1770000000 python -m pip wheel . --no-deps --wheel-dir field-next-dist
python -m tools.fieldnext_kit --parent field-next-dist/VV-COCO-wide-rank.zip \
  --evaluator field-next-dist/pycocotools-*.whl --wheel field-next-dist/volokitin_vision-*.whl \
  --output VV-Field-Next2.zip
```

Keep the ZIP and the SHA-256 printed by the builder. Pass that digest to
`--kit-sha256` during replay. The original run used an earlier build with
SHA-256 `960e8804e4d59ada3e230c12e92d902cf72db38adac13ed3220b62dde95f3f28`.
For compatibility, `--lab VV-COCO-Lab.zip` can replace `--evaluator` when
you already have the original kit. Both paths verify the same evaluator bytes.

For an optional local check, run `python -I VV-Field-Next2.zip check-cpu`
with the Field dependencies and pycocotools 2.0.11 installed for your host.
This tests two training updates, export, reload and prediction on synthetic data.

For training, copy the ZIP to a Linux x86-64 machine with one to four idle
RTX 3090 cards, Python 3.12, CUDA PyTorch, torchvision, Pillow and NumPy.
Verify the transferred ZIP against the builder's digest and launch it from
the directory containing the file.

```bash
python -I VV-Field-Next2.zip --work ~/vv-field-next2
python -I VV-Field-Next2.zip status --work ~/vv-field-next2
tail -f ~/vv-field-next2/run.log
```

The launcher selects idle cards automatically. Use `--gpus 0,1,2,3` to
choose specific cards. Wait for `PASS preflight` and `Started PID` before
disconnecting. The launcher downloads COCO 2017 or verifies a local copy.
Use `--cache PATH` for an existing cache and `--offline` to forbid downloads.
Allow 8 GiB beyond the dataset. To resume, rerun the same command with the
same ZIP and directory. Each job saves optimizer, model and EMA every 1,500 steps.

## Verify a training run

The training directory contains `VV-Field-Next-results.zip` with summaries,
fit settings, timing samples and the primary validation predictions.
`VV-Field-Next-model.zip` contains the prespecified primary model.
The v0.2.0 release uses `jobs/final-scale/VV-COCO-scale.zip`.
Keep those files separate when comparing checkpoints.

The [replay tool](../tools/fieldnext_replay.py) uses the trusted training
ZIP, pycocotools 2.0.11 and the original COCO instance annotations under
`$ROOT/annotations`. It validates identities, training records, timings,
selection and code hashes before scoring the archived predictions.
Set `KIT_SHA256` to the digest recorded at build time.

```bash
RUN="$HOME/vv-field-next2"
python -m tools.fieldnext_replay --kit VV-Field-Next2.zip \
  --kit-sha256 "$KIT_SHA256" --root "$ROOT" --output checked-next \
  --results "$RUN/VV-Field-Next-results.zip" --model "$RUN/VV-Field-Next-model.zip"
```

For each additional finalist pass `--artifact` twice, once for its
`jobs/final-<variant>/VV-COCO-<variant>.bin` predictions and once for the
corresponding ZIP. The report distinguishes metrics calculated from
predictions from training and timing information reported by the host.
