# VV Field Next · COCO-80 training and locked selection

The experiment tests whether changing supervision and the distribution of
training examples improves [VV Field Wide-Rank](cocolab.md) at the same
**9,838,084 parameters**. The parent achieved 33.80 COCO box AP. The target
is at least 51.0 box AP on all 5,000 val2017 images using a single forward
pass at the original scale. The target is a research goal. Completion of
the training queue by itself provides no evidence of reaching it.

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

The [builder](../tools/fieldnext_kit.py) requires a matching wheel from the
checkout, the released parent and the original COCO Lab kit for its pinned
Linux CPython 3.12 pycocotools 2.0.11 wheel. It includes local source and
the project license. It excludes datasets, optimizer snapshots and previous
results. Build into a fresh output directory with the project's pinned
build dependencies. The distributed kit used `SOURCE_DATE_EPOCH=1770000000`.

```bash
SOURCE_DATE_EPOCH=1770000000 python -m build --wheel --no-isolation --outdir field-next-dist
python -m tools.fieldnext_kit --parent VV-COCO-wide-rank.zip --lab VV-COCO-Lab.zip \
  --wheel field-next-dist/*.whl --output rebuilt.zip
python -I - <<'PY'
from zipfile import ZipFile, ZipInfo
with ZipFile("rebuilt.zip") as source, ZipFile("VV-Field-Next2.zip", "x") as dest:
    for name in sorted(source.namelist()):
        dest.writestr(ZipInfo(name), source.read(name))
PY
shasum -a 256 VV-Field-Next2.zip
```

The first kit stopped during the CUDA probe before any trial started.
The preflight tried to compare CUDA buffers with CPU normalization constants
during export. The corrected probe moves its model to CPU for serialization
and reloads the exported model on the accelerator. The full training jobs
already loaded the saved checkpoint on CPU before export. The corrected
kit passed preflight on four RTX 3090 GPUs on 15 December 2026.

The corrected 15,655,213-byte distribution uses uncompressed ZIP members
in lexical order with the default Python ZipInfo timestamp. It has the
SHA-256 below. Its contents match a compressed build. A rebuilt kit may
differ when the checkout or wheel metadata changes. Record the builder's
final uncompressed SHA-256 and keep that archive for resume and verification.
On the station with four free RTX 3090 cards use the existing Linux x86-64
Python 3.12 environment with CUDA PyTorch, torchvision, Pillow and NumPy.

```bash
cd ~
P=~/vv-3090-pilot01/.venv/bin/python
echo '960e8804e4d59ada3e230c12e92d902cf72db38adac13ed3220b62dde95f3f28  VV-Field-Next2.zip' | sha256sum -c - &&
  "$P" -I ~/VV-Field-Next2.zip --work ~/vv-field-next2 --gpus 0,1,2,3
"$P" -I ~/VV-Field-Next2.zip status --work ~/vv-field-next2
tail -f ~/vv-field-next2/run.log
```

Wait for `PASS preflight` and `Started PID` before disconnecting. Omit
`--gpus` to select idle cards automatically. The launcher can reuse
`~/vv-coco-lab/coco2017` or `~/vv-datasets` and rechecks every source
file. Use `--cache PATH` for another location and `--offline` to forbid
downloads. Allow 8 GiB for work files beyond the dataset. On interruption
rerun the same command with the original kit and directory. Optimizer,
model and EMA are checkpointed every 1,500 steps. The launcher checks
completed trials and retries unfinished trials once per invocation.

## Return and verification

Send `~/vv-field-next2/VV-Field-Next-results.zip` and
`~/vv-field-next2/VV-Field-Next-model.zip` separately. Each file has a
15 MiB ceiling. The first includes all 12 summaries, fit settings,
training logs, speed samples and the primary candidate's packed val2017
stream. The second contains that candidate's portable model. Keep the
station directory until verification is complete.

The [local replay tool](../tools/fieldnext_replay.py) requires the original
trusted application, pycocotools 2.0.11 and both original instances JSON
files under `$ROOT/annotations`. It validates the split, trial identities,
training records, timing protocol and score summaries. It compares all
returned Python code with the original application before any use of
the weights. It treats the returned archives as data. It reports separately
which AP scores were reproduced from predictions and which rely on the
station report.

```bash
python -m tools.fieldnext_replay --kit VV-Field-Next2.zip \
  --results VV-Field-Next-results.zip --model VV-Field-Next-model.zip \
  --root "$ROOT" --output checked-next
```

For a rebuilt kit supply `--kit-sha256` with the independently recorded
digest. For other finalists add repeated `--artifact FILE` arguments for
the corresponding `jobs/final-<variant>/VV-COCO-<variant>.bin` predictions
and `.zip` models. Keep them separate from the earlier COCO Lab archives
with the same names. Development AP, hardware identity and training
history remain station reports. The verifier can establish consistency
of those records and independently recompute supplied validation streams.
