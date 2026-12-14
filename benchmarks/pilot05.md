# Pilot 05 and 06 · when is another window useful?

These are experimental modules in the source checkout. They leave the default
RF-DETR adapter and public checkpoint format unchanged. This pilot asks whether
a limited number of high-resolution windows can recover misses without adding
too many unmatched boxes. The detector prototype is a separate feasibility test.

## Record and replay

Use the repository root, an installed training environment, local RF-DETR
Small COCO weights, and a single-class COCO export. Use the same class ID and
name as COCO person (1). Declare a `group_id` for every image and separate
capture groups between train and valid. Keep all data outside Git. Set
`DATASET`, `WEIGHTS` and `RUN` to absolute paths. Give each run a fresh directory.

```bash
mkdir "$RUN"
for split in train valid; do
  sed "s/\"split\": \"valid\"/\"split\": \"$split\"/" configs/pilot05.json > "$RUN/$split.json"
  python -m benchmarks.collect --dataset "$DATASET" --config "$RUN/$split.json" \
    --weights "$WEIGHTS" --device mps --output "$RUN/$split"
done
python -m benchmarks.pilot05 --dataset "$DATASET" --train-records "$RUN/train" \
  --valid-records "$RUN/valid" --output "$RUN/replay" --learn
python -m benchmarks.pilot_ap --records "$RUN/valid" --output "$RUN/ap.json"
```

Omit `--learn` to do a baseline replay without PyTorch. The AP command requires
pycocotools. Each source goes through whole 512, whole 960, a 1024 grid with
192 pixels of overlap, and a 512 grid with 96 pixels of overlap. Both grids
use input size 512. The smoke config uses one warmup per method and source size, one measured request
and a score floor of 0.01. Use a separate protocol for latency. The AP report
uses the first repeat, 101 recall points, IoU 0.50 to 0.95 and up to 500
post-merge detections per image. Small is strictly below 1,024 original
pixels squared. Undefined AP is null. The floor and output caps truncate the
curve. This is a local COCO-style diagnostic. New collections use the global
frame cap throughout. Schema 1 archives keep their original uncapped routing
counts and 500-box AP. The verifier rejects legacy manifests with schema 2
fields or frame records. Do not mix schemas across splits.

### Routing

At each budget the first whole-512 prediction remains outside selected
1024 windows. Coarse centers inside those windows are replaced with the
selected fine predictions, then same-class NMS runs at 0.5. Budgets round up.
The 25% budget costs four of fifteen windows at 4K or twelve of forty-five at
8K, plus the whole-image pass. At 100% use `grid-1024`. The label-assisted
greedy order is a diagnostic. It uses all true positives at score >0.25
and is neither deployable nor an exact upper bound. See [routing](routing.md).

Pilot 06 fits three small MLP regressors with seeds 17, 42 and 91. They see
geometry, contrast and coarse evidence including weak scores. Their training
targets are the number of GT centers, the number of missed centers and the
change in TP minus half the change in FP after replacing **one** window.
The last target includes lost hits and removed false detections. It is measured
against the original whole image. It cannot represent the marginal value of
a second overlapping window. Rankers are fitted on train only, reloaded and
checked before validation. Ground truth is excluded from ranking features.

Inspect `report.json` and `*-events.json`. The `fixed` operating point uses
score >0.25. For `train_cutoff`, each strategy uses the lowest train threshold
allowing at most 0.5 unmatched detections per frame, excluding all tied scores
at the cutoff. Check the actual rate on validation. The separate
`validation_envelope` chooses a threshold retrospectively on validation to
describe the curve. Do not deploy that threshold. For incomplete annotation
such as swimmer-only labels, unmatched people are not necessarily false alarms.

## Native detector prototype

`DetailNet` reads RGB tiles at full resolution with 16 pixels of halo.
Shallow stride-eight features and pooled global context reach one dense
classification and box head. A supervised hard selector refines some cores
from original RGB. Gradients train the selector via a separate loss.
All cores retain base features. Training retains activations and the complete
stride-eight map still grows with the frame. One class can place one center
per cell. The loss rejects collisions. The native adapter caps candidates
before internal NMS and returns frame coordinates to the existing API.

```bash
python -m benchmarks.detail_smoke --dataset "$DATASET" --output "$RUN/detail"
python -m benchmarks.detail_smoke --dataset "$DATASET" --hard-negatives 8 --output "$RUN/hard"
python -m benchmarks.detail_native --image "$IMAGE" --weights "$RUN/detail/detail.pt" \
  --device cpu --output "$RUN/frame.json"
```

The CPU exercise requires small training and validation objects. It uses
192-pixel crops, one random control and up to two jittered small-object crops
per frame. Top-one overlap on positive crops is a smoke metric. Test the
entire frame before drawing conclusions. The extra background loss is an
ablation. This experiment provides no pretrained general-purpose detector.

## Separate Linux CUDA quality queue

For an installed checkout on a machine with local data and weights, run
`python -m tools.pilot05_queue --dataset example="$DATASET" --weights "$WEIGHTS" --output "$RUN/queue" --gpus 0 --dry-run`.
Repeat `--dataset NAME=PATH` for independent cohorts and list up to four free
devices, for example `--gpus 0,1,2,3`. Remove `--dry-run` to launch. To resume,
use the same arguments with `--resume`. The queue checks input and result
hashes, validates every expected record and writes `results.zip`. It checks
both annotation files after collection and compares the recorded annotation
IDs, boxes and capture groups with the plan, including on resume. It includes
ground truth, relative paths and metadata. Keep it private. The manifest
includes cuDNN and driver information where available. To attach each
`run.log` explicitly, add `--include-logs` on all launches including resume.
Logs may disclose local paths. Concurrent jobs
share resources and cannot establish comparable timing.

## Interpretation and next comparison

The diagnostic source groups are [UVG-VCM](https://ultravideo.fi/UVG-VCM/index.html),
[SeaDronesSee](https://seadronessee.cs.uni-tuebingen.de/dataset) and
[Overlai](https://huggingface.co/datasets/Overlaiai/8K-Resolution). Keep native
footage separate from synthetic packing. Distinguish swimmers from all people.

On the first exploratory 45-frame maritime validation subset, whole 960
achieved 15.60 AP points on small swimmers versus 14.67 for the 1024 grid,
despite 34 versus 39 small matches at score >0.25. The table shows small
matches out of 59 and unmatched predictions across all 45 frames. Routes
use 25% of windows. The local heuristic combines coarse confidence mass
and image gradients.

| Method | Score >0.25 | Threshold from train | Retrospective ceiling |
|---|---:|---:|---:|
| Whole 960 | 34 / 157 | 6 / 16 | 7 / 22 |
| Grid 1024 | 39 / 233 | 3 / 13 | 7 / 22 |
| Coarse | 37 / 192 | 3 / 19 | 7 / 22 |
| Local | 38 / 202 | 3 / 17 | 8 / 22 |
| Gain 17 | 19 / 135 | 7 / 13 | 8 / 22 |
| Gain 42 | 18 / 136 | 8 / 13 | 9 / 22 |
| Gain 91 | 26 / 128 | 11 / 13 | 14 / 22 |
| Label-guided | 41 / 105 | 12 / 17 | 18 / 22 |

At fixed score all three gain models trailed local on small matches. The
ranking changed with the operating point. Capture days were correlated.
No robust advantage is established. The 19,622-parameter prototype failed
full-frame acceptance.

A next study should compare whole 960, a tuned grid and adaptive methods at
matched p95 and memory. Compare occupancy, the fraction of boxes covered,
single-window utility and utility conditioned on earlier selections.
[Dynamic Zoom-in](https://arxiv.org/abs/1711.05187) already explores gain.
[UHR-DETR](https://github.com/Li-JingFang/UHR-DETR) is a direct architectural
reference. Test for overlapping-window redundancy on new independently labelled
scenes. Keep this study separate from official VisDrone and STAR evaluation.
See the [research roadmap](../docs/hires-research.md).
