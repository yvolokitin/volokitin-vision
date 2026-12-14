# Pilot 32 · VV Pyramid station search

The [independent detector](search32_net.py) learns ten VisDrone classes
from scratch. Its source-pixel pyramid uses three output strides (4, 8,
16), top-down feature fusion, separate localization and quality outputs,
and streaming 512-pixel cores with 80 pixels of context on each side.
Each core proposes up to 256 boxes. The detector applies class-wise NMS
at IoU 0.50 and returns up to 500 full-frame detections.

## Search before evaluation

The [plan](../tools/bundle32.py) is frozen inside the application.
All 128 combinations of these seven binary factors train independently.

| Factor | Option A | Option B |
|---|---|---|
| Width | 32, 823,277 parameters | 48, 1,844,301 parameters |
| Context | Standard kernels | Dilation 2 in two deep residual blocks |
| Assignment | Closest cell | Up to five adjacent cells with distance weighting |
| GIoU coefficient | 1 | 2.5 |
| Score | Geometric mean of class and quality | Joint IoU targets, class times (1+quality)/2 |
| Background | Dense focal loss | Add 1.5 times the 128 hardest background cells per crop |
| Scale | Random zoom by 2 to the power ±0.25 | Random zoom by 2 to the power ±1 |

Each crop comes directly from a source RGB image with black padding at
the image boundary, as in inference. Each step samples two
source frames, six crops of 320×320 each. Two draws favor people, two favor
all classes, two cover random background or foreground. Reflect each with
probability 0.5. GIoU and smooth L1 supervise local geometry. A separate logit
predicts detached box IoU. Use AdamW with cosine decay, BF16 convolutions on
CUDA, FP32 loss, EMA updates every eight steps and FP32 evaluation.

The [data reader](search32_data.py) excludes the 297 training frames sharing
a filename prefix with validation. Of 6,174 remaining frames, 5,421 train
the search models. The other three groups provide distinct selection panels.
SHA-256 checks prevent identical training JPEGs crossing panels. Prefix
disjointness does not guarantee independent locations. The short screen
consumes 4,096 positions from its shuffled pool of 5,421 frames. Repeated
labels and scenes can reduce the effective sample size. Panel A contains
eight prefixes, one contributing 67 of 136 frames.

| Stage | Candidates | Seeds | Steps each | Evaluation |
|---|---:|---|---:|---|
| Screen | 128 | 42 | 2,048 | Train panel A, 136 frames |
| Refine | 24 | 42 | 8,192 | Train panel B, 206 frames |
| Repeat | 4 | 42, 17, 91 | 16,384 | Train panel C, 411 frames |
| Final | 1 | 42, 17, 91 | 32,768 | All 548 validation and 81 native frames |

Each stage retrains from scratch. Rank only within a stage by the mean
over seeds of 0.55 × DET AP + 0.30 × pedestrian AP + 0.15 × AP75. Ties
go to the lower model ID. Every job in a stage must finish before promotion.
The [evaluator](vismetric17.md) runs on the decoded observations. VisDrone
coordinates round to sixteenths of a pixel and scores to FP32. Final models
train on all 6,174 eligible frames. The native evaluation takes the best
pedestrian or people class per cell, merges them into person and follows
the [Pilot 31](protocol31.md) scoring protocol. Neither native results nor
VisDrone validation scores affect promotion. The datasets have been used
for prior development. These are exploratory comparisons.

Each final seed records consecutive decoded RGB image to final CPU box times
after a single full-image warmup per cohort. The measurement includes crop
creation, device transfers and NMS, synchronizes CUDA around the call, and
excludes disk I/O, image decoding and model load. Raw observations, p50,
p95, peak PyTorch allocation and reserved bytes are included. Other workers
can share host resources. Four 8K frames provide very little evidence
about tail latency. The fit time and peak allocation cover the latest
attempt of each job, which can start from a saved training state.

The schedule totals 753,664 optimizer steps, 9,043,968 crops and 28,928
VisDrone evaluation images across trials. In the 12 earlier Pilot 31 Lab
jobs the station recorded 155,304 total steps in 4,080 aggregate GPU-seconds,
including job overhead. That model had 64,837 parameters with 16 views at
240×240 per step. The new detector has 823,277 or 1,844,301 parameters and
uses 12 views at 320×320. A duration estimate requires actual measured speed.

## Station

Build with `PYTHONPATH="$PWD/src:$PWD" python -m tools.pack32 --output "$OUT/VV-Pilot32.zip"`.
Verify the printed SHA-256 separately before executing a trusted kit on Linux.
Reuse the Pilot 31 Python environment and `~/vv-pilot09/kit`. Only its
original kit manifest and validation folders are required. No pretrained
weights are read. Allow 10 GiB of free space for archives, indices, images,
checkpoints and outputs. Existing VisDrone train and val ZIPs in `~/vv-datasets`,
its raw subdirectory or `~/vv-pilot31` are read only. Missing files can be
downloaded over HTTPS to the new workspace (1.55 GB train and 82 MB val)
and verified against pinned hashes. Use `--offline` to forbid downloads.

```bash
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot32.zip
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot32.zip status
tail -f ~/vv-pilot32/run.log
```

The default launch detaches on Linux after preflight. Wait for the PID.
On each selected GPU the preflight tests BF16, training, a restart from
AdamW and EMA state, inference and NMS. The launcher checks worker software
versions and GPU identities before fitting. Every 64 training steps
`status` has a new throughput sample. It extrapolates the median observed
rate to the remaining optimizer steps, respecting stage barriers. Evaluation,
setup and waiting times are excluded. Later architectures may be slower.
Only idle RTX 3090 cards are eligible, up to four. Existing GPU jobs are
left alone. A worker retries a failed trial once. Rerunning the identical
application restores the latest 512-step checkpoint and validates completed
artifacts. A missing validation archive still permits all three selection
stages. Resolve the cause and restart a partial run in place. To use a
different workspace, repeat `--work` for every command including status.
Use `check --cpu-check --offline` for a CPU-only dependency, dataset and
training smoke test. No production trial is started by that check.

Return `~/vv-pilot32/VV-Pilot32-results.zip` (at most 15 MiB). The full
archive contains all 167 histories and scores plus the validation and native
predictions of the three final fits. Complete tensor-only models are
included in seed order 42, 17, 91 while space permits. The complete local
checkpoints stay on the station under `jobs/*/model.pt`, including all three
final seeds. Intermediate predictions stay there too. Preserve this directory.
If the archive includes no model and a local inference copy is needed,
`status` prints the seed 42 `model.bin` path to return separately (at most
7,403,564 bytes). Keep its name and use `--weights` during verification.

## Verification

```bash
PYTHONPATH="$PWD/src:$PWD" python -m tools.verify32 \
  --kit "$KIT" --kit-sha256 "$EXPECTED" --results "$RESULT" \
  --data "$DATA" --vis "$VIS" --export "$NEW_MODEL_DIRECTORY"
```

DATA is the Pilot 09 data directory. VIS contains the original extracted
VisDrone train and val folders. The verifier checks the adaptive schedule,
hashes, recorded metrics and every available final result, then decodes any
included tensor-only states. It never unpickles returned data. Omit
`--export` to check a packet without writing model files. On the station
`--local-jobs ~/vv-pilot32/jobs` also rescores every intermediate panel from
the saved predictions. The receipt cannot attest hardware or prove that
training occurred. Passing verification indicates internal consistency.

## Inference and user transfer

The checkout [adapter](search32_adapter.py) and the original application
can run any local Pilot 32 `model.pt` or a verified export. Choose a trusted
checkpoint, with seed 42 as the predeclared default. The following commands
use the original application. In the checkout, replace
`python -I ~/VV-Pilot32.zip detector` with
`PYTHONPATH="$PWD/src:$PWD" python -m benchmarks.search32_adapter`.

```bash
python -I ~/VV-Pilot32.zip detector predict --adapter pyramid-person --checkpoint "$MODEL" "$IMAGE"
python -I ~/VV-Pilot32.zip detector predict --adapter pyramid --checkpoint "$MODEL" "$IMAGE"
python -I ~/VV-Pilot32.zip detector train --adapter pyramid --checkpoint "$MODEL" \
  --dataset "$COCO" --epochs 10 --output-dir "$NEW_RUN"
python -I ~/VV-Pilot32.zip detector predict --adapter pyramid --checkpoint "$NEW_RUN/model.pt" "$IMAGE"
```

The person view pools VisDrone pedestrian and people. The standard view
preserves class IDs and names. Transfer training uses each new label as a
crop center once per epoch plus one random crop per image. It reuses shared
features, localization and quality outputs, and class logits for matching
names. Labels are remapped to the new dataset's category IDs. Omitting the
input checkpoint initializes configuration p000 from scratch. The checkout
adapter is experimental and is distributed in the station ZIP.
