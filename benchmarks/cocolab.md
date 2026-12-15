# COCO Lab · VV Field v0.1.0 on four RTX 3090 cards

These are historical results. See [VV Field v0.2.0](fieldnext.md#results)
for the next release and the [main guide](../README.md) for current usage.

This is a fixed experiment on the standalone 80-class detector. The
[Field Lab](fieldlab.md) queue instead trains ten VisDrone categories.
Both use separate directories and run without a persistent connection
from the Mac. Finish the earlier queue before starting this one.

## Results

The four jobs finished on 15 December 2026. **Wide-Rank reached 33.80
box AP** and 50.21 person AP on all 5,000 COCO val2017 images. Local
replay with pycocotools 2.0.11 reproduced the 12 summary metrics and
80 category scores for **each** model to within 1e-9. A second transfer
supplied the other three prediction streams and all four model ZIPs.
The verifier checked each archive against the original training kit and
the recorded SHA-256. Replay uses saved detections. GPU timings and
training histories come from the station.

| Model | AP | Small AP | Large AP | Person AP | RTX 3090 FPS | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Base | 30.88 | 18.09 | 37.37 | 47.92 | 48.30 | 22.56 |
| Rank | 31.30 | 17.74 | 37.72 | 48.04 | 44.21 | 24.61 |
| Wide | 33.49 | **18.49** | 43.41 | 50.11 | 43.18 | 25.03 |
| Wide-Rank | **33.80** | 18.11 | 44.13 | 50.21 | 44.04 | 24.56 |

[Metrics and artifact hashes](cocolab.csv) · [All 320 class scores](cocolab-classes.csv)

The fourth level gained 2.61 AP without Rank and 2.50 with it. Rank
gained 0.42 AP on Base and 0.31 on Wide but lost 0.36 and 0.38 small
AP respectively. The combination improved on Base in 73 of 80 classes.
Its overall gain of 2.92 points included +6.76 large AP and +0.02 small
AP. Keep Wide as a small-object control. Each variant ran once on a
different GPU, so the timings include device and workload differences.

Compared with the earlier [portable Wide50](field32.md#wide50-transport),
Wide-Rank gained 9.77 AP. Training duration, recipe and hardware changed
together. The earlier [quality-head experiment](field51.md) used Wide50
and its gain cannot be added to the station score.

For Wide-Rank's 500,000 returned boxes, [optimal matching](field51_bounds.py)
gives an optimistic AP upper bound of 51.89 with fixed geometry and
classes. This assumes perfect precision up to every attainable recall
point and independent assignments per overlap threshold. The 51 AP
target leaves very little room for errors with this candidate set.
Next, measure the effect of scoring candidates before suppression and
refining their boundaries.

The original kit SHA-256 is
`8fd1b40ec372ee302326d3d67b4f258c12df626ae4cdfeff38a92456ccd9298d`.
The 9,851,002-byte results archive SHA-256 is
`2600a4f80050bbf9e1f5c33d77b96c0012435b1efdc8dc6f997b78f21b06136e`.

## Use the models

Each ZIP includes a trained model and a Python application. Download one
from [GitHub Releases](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.1.0)
or [Hugging Face](https://huggingface.co/yuravolokitin/vv-field-coco80).
Of the four v0.1.0 models, Wide-Rank has the highest overall COCO AP. Wide scores highest on small
objects. Base was fastest on the station. These are research weights.
See [training sources and terms](../DATASETS.md#vv-field-coco-80-model-provenance).

From a current checkout, use Python 3.11–3.13 and a new checkpoint path.
The downloader verifies the archive against [cocolab.csv](cocolab.csv)
and extracts the tensors with local code. It never imports Python from
the downloaded ZIP. Add `--archive /path/to/VV-COCO-wide-rank.zip` to
skip network access. Other choices for `--variant` are `base`, `rank` and `wide`.

```bash
python -m pip install -e '.[field]'
python -m tools.fetch_field --variant wide-rank --output model.pt
volokitin-vision predict photo.jpg --adapter field --checkpoint model.pt --json boxes.json
volokitin-vision train --adapter field --checkpoint model.pt --dataset my_dataset \
  --epochs 1 --batch-size 2 --output-dir trained
volokitin-vision predict photo.jpg --adapter field --checkpoint trained/model.pt --json custom.json
```

Use the [COCO Detection train/valid layout](../README.md#train-on-your-own-classes).
Fine-tuning starts a new optimizer. The one-epoch example checks the workflow.
In a CPU check with 25 training images and two custom classes, two new
processes loaded the resulting checkpoint and produced identical detections
on the same 4K image.

### Standalone ZIP

In a new Python virtual environment with matching PyTorch and torchvision
builds, run the release without cloning the repository. The ZIP includes executable Python.
Verify the digest before invoking it. This example uses `shasum` on macOS.

```bash
python -m pip install 'torch>=2.6' 'torchvision>=0.21' 'Pillow>=10.1,<14' 'numpy>=1.26,<3'
curl -fL https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.1.0/VV-COCO-wide-rank.zip -o VV-COCO-wide-rank.zip
echo '24e6f95937aec7e9f69d16607e1432faa9e8151aa015c59a62d36cfcdce953c0  VV-COCO-wide-rank.zip' | shasum -a 256 -c - &&
  python -I VV-COCO-wide-rank.zip predict photo.jpg --json boxes.json --overlay marked.jpg
```

Use `python -I VV-COCO-wide-rank.zip unpack model.pt` to keep the restored
single-view FP32 checkpoint. All four ZIPs produced the same tensors and
CPU predictions as the local extractor on COCO image 139.

## People at native resolution

We ran the four exports on the [Pilot 31 frames](cuda31.md) on an M4 Max
with the default single view. Keep the top 500 detections across all 80
classes before selecting COCO person (ID 1). The table shows true positives
and false positives at score > 0.25 and IoU ≥ 0.50. Pooled person AP uses
all scores across the 81 images and 771 labels.

| Model | 8K · 192 labels, TP / FP | UAVid · 407, TP / FP | SeaDronesSee · 172, TP / FP | Pooled AP |
|---|---:|---:|---:|---:|
| Base | 153 / 31 | 60 / 73 | 73 / 73 | 19.45 |
| Rank | 158 / 31 | 61 / 89 | 68 / 90 | 19.79 |
| Wide | 157 / 37 | 64 / 69 | 73 / 82 | 19.86 |
| Wide-Rank | 161 / 36 | 65 / 94 | 75 / 98 | 19.64 |

These are development scenes. One group accounts for 190 of 192 labels
in the four 8K frames. UAVid contains many tiny pedestrians. The 45
SeaDronesSee frames use swimmers as a proxy for people. The small
differences in pooled AP do not establish a general ranking.
[Counts, metrics and hashes](cocolab-native.csv) · [Evaluation code](field32_coco_native.py)

## What the experiment can establish

The [plan](../tools/pack_cocolab.py) compares a fourth prediction level
and a change in how much training signal each positive cell receives.
All four models see the same image sequence and augmentations. Their
initial weights come from the same portable detector. There is one seed,
so differences can motivate a replication but cannot establish variability
across training runs.

| Job | Strides | Weight on adaptive term | Parameters |
|---|---|---:|---:|
| base | 4, 8, 16 | 0 | 9,580,431 |
| rank | 4, 8, 16 | 0.65 | 9,580,431 |
| wide | 4, 8, 16, 32 | 0 | 9,838,084 |
| wide-rank | 4, 8, 16, 32 | 0.65 | 9,838,084 |

Compare wide to base, rank to base, and the combination to both single
changes. The main metric is COCO bbox AP on all 5,000 val2017 images.
The primary combined model is wide-rank, fixed before scoring. Report
every row. Treat the highest observed AP as exploratory. All four fits
use the final EMA checkpoint. No intermediate validation score triggers
early stopping or chooses an epoch.

The [Wide implementation](../src/volokitin_vision/detectors/field/multi.py)
pools the refined stride-16 features in aligned 2×2 cells, then adds a
3×3 residual convolution with dilation 3. Its batch normalization scale
starts at zero. A separate classifier and geometry head copy the initial
stride-16 parameters. The geometric mean of width and height selects
levels with overlapping bands in pixels. Stride 16 takes [80, 224) and
stride 32 takes [176, infinity). A very thin object can still be assigned
to a finer level.

Rank keeps the original set of positive cells. For each object, multiply
each cell's center weight by the fourth power of its predicted IoU (floor
0.05) and the square root of the correct class probability (floor 0.01).
The IoU uses the decoded training box and target. Detach both factors and
normalize across all levels for the same object and image to preserve
its total positive weight. Mix 65% of this distribution with 35% of the
original center weights. The ranking term affects training only. This
experiment does not test dynamic selection of additional positive cells.

## Training and evaluation

The [trainer](cocolab.py) starts from the [44,000-update COCO run](field32.md#reproduce-the-coco-training-schedule)
after 32,000 earlier VisDrone updates. The kit transports convolution
weights in 12 bits per element and restores them to FP32 before training.
The Mac checkpoints evaluated before transport and the restored starting
point may differ slightly.

- 150,000 new updates per job, 600,000 total. Each 640×640 batch contains
  eight shuffled and two category-balanced draws from 118,253 training
  images after excluding 34 demo sources. Each job gets about 10.15 shuffled
  passes plus 300,000 additional draws with replacement.
- Seed 91, AdamW, peak learning rate 0.00036 with warm-up and cosine
  decay. The two deeper trunk stages get 18% of the main rate. The
  stem stays frozen. BF16 forward, FP32 loss and master weights.
- The [first 135,000 updates](field32_all.py) pair complete views and
  jittered crops. Target boxes are clipped to visible content with a
  25% visibility cutoff. The final 15,000 updates use full views, mild
  resizing, translation and horizontal flips without the color jitter.
- A compact eight-channel target tensor carries class, instance and
  geometry. The device reconstructs the full binary class tensor for the
  loss. The CPU tests check gradient agreement with the previous 86-channel
  representation when adaptive weighting is disabled.
- Each job exports a portable ZIP, reloads those exact transported
  parameters and predicts at scale 1.0, with up to 100 detections per
  image for pycocotools. Validation and training are separate. A six-view
  recipe is also bundled for optional use. The reported AP is single-view.
- The speed sample includes the complete prediction call on decoded RGB,
  four warm-ups, two repetitions of the first 128 sorted JPEGs and CUDA
  synchronization. Other workers can be busy on the same host. Treat
  these as workload measurements. GPU reductions can vary across runs.

## Build and run

The local builder checks the exact parent SHA-256 printed in the plan.
It needs the trusted original training checkpoint, a matching package
wheel and the pinned pycocotools 2.0.11 CPython 3.12 Linux x86-64 wheel.
The latter is embedded in the kit for private worker imports without
altering the station's environment.

```bash
python -m tools.pack_cocolab --checkpoint all80/step-32000.pt \
  --wheel "$VV_WHEEL" --evaluator "$COCO_WHEEL" --output VV-COCO-Lab.zip
```

On the station use Linux x86-64, Python 3.12, CUDA-enabled PyTorch,
torchvision, NumPy and Pillow. Check the trusted kit digest first.
The default command preflights the available cards, detaches and begins
data preparation. Wait for the process ID before closing the terminal.

```bash
P=~/vv-3090-pilot01/.venv/bin/python
"$P" -I ~/VV-COCO-Lab.zip
"$P" -I ~/VV-COCO-Lab.zip status
tail -f ~/vv-coco-lab/run.log
```

To queue the follow-up while the previous VV Field Lab is running, use
`"$P" -I ~/VV-COCO-Lab.zip after-field-lab` as the start command. The
detached process waits for the previous lock to be released, then checks
the 214 completed jobs and SHA-256 of the previous result. It starts GPU
probes only after that check. A failed or interrupted predecessor stops
the queue. This mode expects the original `~/vv-field-lab` folder.

Use `check` for preflight only, `run` for foreground operation and
`--gpus 0,1,2,3` to require all four cards. Automatic selection excludes
busy cards and failed probes. Each job runs on one GPU. Jobs can queue on
fewer than four cards. Data preparation looks for complete official
COCO-2017 archives under `~/vv-datasets` and `~/vv-datasets/raw`, or
verified extracted files. Missing archives can download from the official
bucket. Use `--offline` to disable downloads. The [data checks](../tools/cocolab_data.py)
verify all JPEGs and both instance annotation files. Allow 14 GiB for
training and results, plus about 21 GiB for extraction and another 19 GiB
if all archives need downloading. The launcher leaves the existing cache alone.

Keep the kit and work folder on interruption. Repeat the same start
command. The queue checks the original kit identity, verifies completed
jobs and resumes AdamW, model and EMA state every 2,500 updates. Work
since the last completed snapshot can repeat. One failed job gets one
automatic retry per invocation.

## Return and independent checks

Return `~/vv-coco-lab/VV-COCO-Lab-results.zip` first. The file contains
all four histories, metrics, timing samples, hashes, and the complete
wide-rank detection stream. Separate files under `jobs/<job>/` are
`VV-COCO-<job>.zip` for deployment and `VV-COCO-<job>.bin` for exact
prediction replay. Each return file has a 15 MiB ceiling. Keep the
station directory until checks finish.

```bash
python -m tools.verify_cocolab --results VV-COCO-Lab-results.zip \
  --kit-sha256 "$EXPECTED_KIT_SHA256" --root "$ROOT" --output checked
```

Supply additional prediction files with repeated `--artifact FILE`.
To check a model archive also pass `--kit VV-COCO-Lab.zip` from the
original trusted build. The verifier reads returned ZIPs as data.
It checks recorded evidence and replays pycocotools for the available
streams. The report lists which scores could be recalculated. Checksums
alone cannot authenticate a physical GPU, runtime or training history.
