# Can a Low-Resolution Preview Improve Car Detection in 4K Drone Images?

**The preview helped place eight 1024-pixel tiles and rank weak detections.
A fixed grid of eight 1280-pixel tiles found more annotated cars.** The
original adaptive method missed its combined speed and quality target on
both devices.

This study uses a frozen **RF-DETR Small** detector and **VV-CarMap v2**,
a convolutional network that estimates where car centres are likely to be.
It covers 175 evaluation frames with 6,212 car annotations from the training
split of [Songdo Vision v2](../../DATASETS.md#songdo-vision-v2). Labels are
incomplete. The four locations had been seen during development. Transfer
to new flights remains untested. VV Field is a separate model.

## Verify the abstract

Run this from the repository root with Python 3.11 or later. No installation,
network access, GPU or dataset is needed.

```bash
python -m papers.paper01.verify
```

The [verifier](verify.py) checks the [SHA-256 manifest](SHA256SUMS),
numerical archive, selector weights and [175 frame records](frames.csv).
It pools counts and calculates changes from unrounded observations.
This verifies the arithmetic. To repeat
matching, layout selection and filtering from saved boxes, see the
[numerical replay](#replay-from-saved-detections).

## Pilot 03 primary comparison

Batch size was one tile. The baseline uses 15 fixed 1024-pixel tiles.
The adaptive method varies the crop layout and admits map-supported
detections with scores in (0.12, 0.20] alongside all scores above 0.20.
Each method's threshold was chosen on 126 validation frames and then fixed
for evaluation on both devices.

| Device | Grid → adaptive, mean ms | Speedup | Precision | Change | Recall | Change |
|---|---:|---:|---:|---:|---:|---:|
| Apple M4 Max | 321.92 → 156.79 | **2.05×** | 63.61% → 58.55% | −5.06 pp | 94.33% → 93.96% | −0.37 pp |
| NVIDIA RTX 3090 | 201.56 → 128.99 | **1.56×** | 63.69% → 58.61% | −5.08 pp | 94.38% → 94.01% | −0.37 pp |

Speedup is the ratio of mean times from decoded frame to final detections.
The goal required at least 2× speedup, precision within ±1 percentage
point (pp) and recall loss of at most 2 pp. Only M4 reached the speed
target. Both devices lost about five points of precision.

[Full Table 1 and sensitivity checks](songdo-03-en.md) ·
[Original report in Russian](../../experiments/songdo-03.md)

## Post hoc comparisons on saved M4 detections

**Tile placement.** At a common score threshold above 0.25, select eight
tiles per frame. The fixed 1024 layout was selected on validation frames
from all 6,435 subsets of eight out of 15 positions. The 1280 grid covers
the entire frame. Equal tile counts do not imply equal source coverage.

| Eight tiles | Matched annotations | Unmatched detections | Recall |
|---|---:|---:|---:|
| Fixed 1024, selected on validation | 5,171 | 1,836 | 83.24% |
| Map-guided 1024 | 5,513 | 1,927 | 88.75% |
| Fixed 1280 | 5,682 | 2,105 | 91.47% |

The map gained 542 matches and lost 200 relative to fixed 1024. The net
342 additional matches raised recall by **5.51 pp**. Relative to the map,
fixed 1280 gained 427 and lost 258, giving **169 more matches and 178
more unmatched detections**. An unmatched detection may be a real car
with a missing annotation.

**Weak detections.** On the full 15-tile grid, both rules retain the
same 8,505 boxes scoring above 0.25. For each frame the number of boxes
in (0.225, 0.25] sets a quota. Both rules fill that quota from the same
(0.15, 0.25] pool. Matching uses descending detector score after selection.

| Rule | Matches among 707 weak boxes | Matches among all 9,212 boxes |
|---|---:|---:|
| Detector score | **45** | 5,860 |
| Map support first, then score | **97** | 5,912 |

All comparisons use one-to-one matching at IoU ≥ 0.50. The post hoc
comparisons reuse predictions and have no measured end-to-end speedup.

## Replay from saved detections

The source checkout includes the numerical supplement and trained
VV-CarMap v2 selector. With NumPy installed, replay the study offline
from the repository root. The command reads the ZIP in memory.

```bash
python -m pip install 'numpy>=1.26,<3'
python -m papers.paper01.verify --replay
```

The expected result is `Numerical replay matched all 175 frame records.`
For an independently extracted copy, use `--inputs /path/to/directory`
instead of `--replay`. Leave the nested `controls.zip` intact.

[Replay code](replay.py) rematches the six primary detection streams,
selects the fixed layout on validation frames, repeats suppression, ranks
weak boxes and checks every field against the CSV. It reuses recorded
timings and predictions. It runs no detector or training steps.
Frame 01038 has a near-tie between two windows. The historical
selection uses float64 map weights and sums, retaining tile 10 over tile
5. The verifier reports a mismatch if the selection affects a count.

| File | Contents | SHA-256 |
|---|---|---|
| [songdo-paper01-inputs.zip](data/songdo-paper01-inputs.zip) | Numerical supplement, no photographs or weights | `aac4309529717fb55a9c1b7aee19bbf30f681d71867aa7a3d15a9df2f5373854` |
| [selector.pt](weights/selector.pt) | VV-CarMap v2, 26,921 parameters | `a355ecfd46962edaa782b46b7cb211e1c9a714cafe6fe47df8cfb7d9a0acb8f8` |

- `primary.json` contains Pilot 03 final boxes, scores, annotations and
  timings from the M4 and [RTX runs](../../experiments/rtx/provenance.json).
  The device-prefixed CSV fields use `grid` for 15 × 1024, `fixed` for
  8 × 1280 and `dynamic` for the adaptive method. Times are milliseconds.
- `controls.zip` retains only the original numerical inputs and index of
  the 1024-pixel controls, across 126 validation and 175 evaluation frames.
  `wide/` adds 12,988 proposals above 0.25 from the 1280-pixel evaluation
  windows. The unprefixed CSV columns `fixed`, `map` and `wide` refer to
  the three post hoc layouts in table order. Gains and losses compare each
  layout to the preceding row. The `weak` pair compares map priority to
  detector score.
The car annotations come from [Songdo Vision v2](../../DATASETS.md#songdo-vision-v2)
by Robert Fonod, Haechan Cho, Hwasoo Yeo and Nikolas Geroliminis (2026),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive
includes selected car coordinates and omits photos and unrelated metadata.

### Run the selector on a photograph

The [single-frame example](../../docs/legacy.md#one-unlabelled-4k-frame)
uses the bundled selector with separate RF-DETR Small weights and an
image supplied by the user. It runs the Pilot 02 operating point.
Pilot 03 uses its own [frozen thresholds](songdo-03-en.md#initial-comparison).

On the original JPEGs, CPU inference with the bundled selector reproduced
all 301 saved heatmaps exactly (126 validation and 175 evaluation frames).
This check covers the preview network only.

## Historical experiments

| Study | Question | Materials |
|---|---|---|
| [Pilot 01](../../experiments/pilot01/README.md) | Can a preview rank grid crops? | [Selector](../../vv/selector.py) |
| [Pilot 02](../../experiments/pilot02/README.md) | What changes when the preview guides crop placement and supports low-confidence detections? | [Window policy](../../vv/dynamic.py) · [Results](../../experiments/songdo-02.csv) |
| [Pilot 03](../../experiments/pilot03/README.md) | How well do frozen thresholds transfer to held-out frames? | [Splits](../../vv/split03.py) · [Results](../../experiments/songdo-03.csv) · [Controls](../../experiments/songdo-03-controls.csv) |
| [Pilots 04 and 04b](../../experiments/pilot04/README.md) | How do batch size, filtering and concurrent processing affect speed and recall? | [Protocol in English](protocol04b-en.md) · [Russian original](../../experiments/protocol04b.md) · [Paired timing](../../experiments/cross04b.md) · [Inference](../../vv/inference04b.py) |
| [Pilot 04c](../../experiments/rtx/README.md) | How sensitive are RTX timings to resizing and window size? | [Benchmark](../../experiments/rtx/04c/bench.py) · [Preprocessing](../../experiments/rtx/04c/fast04c.py) |

### Pilot 04b paired comparison

The [six-window candidate](../../experiments/pilot04/candidate.json) uses fixed
windows. The preview helps filter weak detections. Each device ran the strict
15-window grid and the candidate on the same 175 frames with 6,212 car labels.
The table gives mean milliseconds per decoded frame, the ratio of those means
and recall at IoU 0.50. Timing includes three repeats. Counts use the first.

| Device | Grid | Six windows | Speedup | Grid recall | Six-window recall |
|---|---:|---:|---:|---:|---:|
| Apple M4 Max | 170.27 ms | 81.93 ms | 2.078× | 93.61% | 92.84% |
| NVIDIA RTX 3090 | 104.30 ms | 69.23 ms | 1.507× | 93.66% | 92.80% |

These are single-session measurements on the **training split** of
[Songdo Vision v2](https://doi.org/10.5281/zenodo.21728430). The four scene
groups revisit locations used during development. On each device, recall
fell by more than two percentage points in two groups. See the
[group results and uncertainty](../../experiments/pilot04/README.md) and
[RTX comparisons](../../experiments/rtx/README.md). The official test split
was unused.

## Audit the historical runs

**From a source checkout.** The historical `vv` modules are available in
this repository. Run the following from the root with Python 3.12 in a
fresh environment to check the benchmark source hashes without a dataset,
weights or GPU.

```bash
python -m pip install -r requirements.txt
PYTHONPATH="$PWD/src:$PWD" python -m unittest discover -s tests -p test_legacy_fixes.py -k frozen_sources -v
```

**With archived measurements.** The [read-only audit](../../tools/audit_songdo.py)
requires `pilot03/manifest.json`, `pilot03/split/split.json` and the three
original ZIP files `VV-RTX03-results.zip`, `VV-RTX04b-results.zip` and
`VV-RTX04c-results.zip` under `VV_DATA`. It checks the [SHA-256 inventory](../../experiments/rtx/provenance.json)
and recomputes paired RTX comparisons.

```bash
export VV_DATA=/path/to/vision-data
python -m tools.audit_songdo --data "$VV_DATA"
```

With the original M4 Pilot 04 and 04b run directories, add `--mac` to the
audit above. To check the M4 frame records and tables in the full 04b
archive independently, run the following command.

```bash
python tools/check_cross04b.py "$VV_DATA/pilot04b/20261213T095639Z-m4"
```

**For a new measurement.** The checkout supplies the trained selector.
Full historical runs also require separate images, RF-DETR Small weights,
frozen input manifests and the original measurement environment.
Follow the [data notes](../../DATASETS.md), [setup and single-frame example](../../docs/legacy.md#songdo),
[Pilot 03 input preparation](../../experiments/pilot03/README.md#rebuild-and-verify-the-input-files)
and the [M4](../../experiments/pilot04/checkout.md) or
[RTX](../../experiments/rtx/README.md#stage-or-measure-from-the-checkout) instructions.

## Source snapshots

- [`c734dcde`](https://github.com/yvolokitin/volokitin-vision/tree/c734dcde312abb243669d43a9a2baf487f927a2d) preserves the [04b protocol](https://github.com/yvolokitin/volokitin-vision/blob/c734dcde312abb243669d43a9a2baf487f927a2d/experiments/protocol04b.md) and [RTX sources and checksums](https://github.com/yvolokitin/volokitin-vision/tree/c734dcde312abb243669d43a9a2baf487f927a2d/experiments/rtx).
- [`d68ebe2a`](https://github.com/yvolokitin/volokitin-vision/tree/d68ebe2a7dfe5293013492d543457b7b9cf39289) records the [setup example](https://github.com/yvolokitin/volokitin-vision/blob/d68ebe2a7dfe5293013492d543457b7b9cf39289/docs/legacy.md#L80-L97) and [detector and selector hashes](https://github.com/yvolokitin/volokitin-vision/blob/d68ebe2a7dfe5293013492d543457b7b9cf39289/experiments/pilot04/candidate.json#L5-L23).
