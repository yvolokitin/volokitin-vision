# COCO Lab · VV Field on four RTX 3090 cards

This is a fixed experiment on the standalone 80-class detector. The
[Field Lab](fieldlab.md) queue instead trains ten VisDrone categories.
Both use separate directories and run without a persistent connection
from the Mac. Finish the earlier queue before starting this one.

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
