# Transfer and conditional inference · Pilots 24–28

These experiments use the [frozen controls](baselines18.md) and the
[VisDrone refinement head](pilot21.md). The trainable VV component corrects
coordinates and confidence. Other networks supply the initial detections.
The results describe development data reused across pilots.

## 24 · Image evidence at the candidate

The [pixel model](pixels24.py) reads 24 × 24 bilinear RGB samples in a
rectangle 1.5 times the candidate's width and height, with border
replication. Its convolutional branches see local averages and either
high-frequency detail or the same averages. Both variants have 36,961
parameters, use the same draws from 482,939 candidates on 1,024 VisDrone
training images, and run 3,000 updates with batch size 128 per seed.
Each candidate keeps its class. The model adjusts the four coordinates
and adds a third of its quality output to the score logit.

On 548 VisDrone validation frames mean DET AP was 35.159 for NMS,
35.407 for the low-frequency control and 35.419 for detail. The paired
difference of +0.012 over the control was positive in two of three fits.
Pedestrian AP was 33.48 versus 33.40. The small gain passed the internal
rule. It provides weak evidence for the need to read detail again.

In transfer to RF-DETR Small at 1024, small AP on original pixels was

| Development set | RF only | Low | Detail |
|---|---:|---:|---:|
| Native 8K | 30.140 | 30.731 | 31.047 |
| UAVid 4K | 5.107 | 5.276 | 5.292 |
| SeaDronesSee | 19.358 | 19.141 | 19.238 |

The maritime loss failed the transfer rule. Patches also add sampling
and per-box inference cost. Keep this branch out of the default detector.

## 25 · Changing the source of the boxes

For each 1024 window with nominal 192 overlap, take its full view and
the four 9/16 corner views at network resolution 640 × 640. Apply the
[three frozen heads](transfer25.py) separately by seed 42, 17 and 91.
The one-view control in this table means one pass per window. All other
columns have five inputs per window. Within-window NMS uses IoU 0.50.
The masked control disables peer inputs during training and prediction.
Run the same final seam suppression and retain the best 500 on the source
frame. The original detector's limit is 300 per network input across
classes. The vote path requires score > 0.005 before refinement.

On H2-DETR-S VisDrone retain the original pedestrian and people categories
during refinement and combine them only for the target person evaluation.
For RF-DETR Small COCO map person to the learned pedestrian row.
Neither source is fine-tuned here. The table shows small AP in points
at IoU 0.50…0.95 and area strictly below 1,024 original pixels². On native
8K one additional label has area exactly 1,024. The inclusive COCO
convention would change that subset. COCO val2017 below uses its own rules.

| Source | Set | One view | NMS | Weighted | Masked | VV Vote | Overall AP, NMS → VV |
|---|---|---:|---:|---:|---:|---:|---:|
| H2 VisDrone | 8K | 24.704 | 19.903 | 19.985 | 20.657 | 22.128 | 46.589 → 48.851 |
| H2 VisDrone | UAVid | 3.942 | 4.873 | 4.697 | 4.884 | 5.068 | 4.637 → 4.927 |
| H2 VisDrone | Sea | 13.628 | 12.524 | 12.900 | 12.881 | 13.427 | 13.870 → 15.534 |
| RF COCO | 8K | 24.480 | 29.596 | 28.414 | 31.630 | 33.059 | 55.135 → 58.153 |
| RF COCO | UAVid | 3.754 | 6.073 | 5.958 | 6.217 | 6.328 | 5.898 → 6.188 |
| RF COCO | Sea | 13.198 | 17.116 | 17.132 | 17.443 | 18.388 | 22.001 → 22.644 |

On both detectors mean small AP exceeded all three equal-view controls,
with at least two of three paired wins and no reduction in mean overall AP
on each domain. H2's single view retained higher small AP on 8K and Sea.
RF at 1024 with a single input per window also beat five-view RF on Sea.
Only four native 8K frames are labeled. All 40 small instances are from
one clip. UAVid labels originate from masks in two locations. On Sea only
swimmers count. Some unmatched boxes can be people outside the task.

## 26 · A separate generalization check

On [COCO val2017](coco26.md), person, the frozen seed 42 head on H2-DETR-S
COCO improved small AP from 41.65 for one whole image to 45.29, while
overall AP fell from 62.83 to 49.07. Even the five-view masked head had
higher overall AP at 50.79. Both acceptance rules failed.

## 27 · Fewer views

The [selector](budget27.py) first evaluates each window with RF at 640.
For every retained person proposal with score p > 0.005 and area A,
add p(1−p)/(1+√A/32) to its window priority. Break ties in grid order.
Give the highest ranked quarter or half, rounded up per frame, four
additional views each. Keep using the same head on the other windows,
where no peer can vote. Uniform controls use equally spaced grid indices
at the same budget. The label-based diagnostic counts small centers in
each window. It overlaps across windows and is only an approximate guide.

| Set | Full inputs | Quarter inputs | Full small AP | Uniform ¼ | Priority ¼ | Priority ½ | Label guide ¼ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | 900 | 372 | 32.767 | 25.635 | 32.896 | 32.793 | 39.927 |
| UAVid | 2,400 | 992 | 6.337 | 3.986 | 6.123 | 6.340 | 7.148 |
| Sea | 3,375 | 1,395 | 18.178 | 13.429 | 17.738 | 18.320 | 18.767 |

The preselected seed 42 passed the replay rule at both budgets. Each
domain required ≥95% of overall AP and small AP of the full variant
and higher small AP than uniform. The summed small TP at a limit of 0.5
FP per frame had to retain ≥95% of the full count. Each method and
domain uses its own threshold calculated on these same frames. At ¼,
356 of 1,335 windows got extra views, reducing inputs from 6,675 to
2,759 (−58.67%). This measures computation in network inputs. At the
fixed score > 0.25, small TP dropped from 188 to 180.

Two subsequent sensitivity runs used the other heads without changing
the rule. The 648 frame/route selections matched across seeds. The
full route reproduced every Pilot 25 prediction for the corresponding
seed. Counts can involve different label identities.

| Seed | Small TP full | Small TP ¼ | Small TP ½ | Decision ¼ / ½ |
|---|---:|---:|---:|---|
| 42, primary | 16 | 18 | 16 | pass / pass |
| 17 | 19 | 19 | 19 | pass / pass |
| 91 | 21 | 18 | 21 | fail / pass |

An [online check](timing27.py) on the first four frames of each domain
matched both routes exactly. On all twelve frames ¼ was faster than full,
while the unrefined 640 grid was faster than ¼. The median paired ratio
full/quarter was 2.24. Background workloads, one measured request per
method and different wrappers for the original grid limit the timing
comparison. The first four Sea frames have no small labels.
## 28 · Repeated online comparison

[One API](limits28.py) for all methods, one request in flight. RF-DETR
Small COCO, PyTorch 2.15.0, RF-DETR 1.13.2, M4 Max MPS and a CPU vote head,
seed 42. Every request starts with a decoded RGB image. Count common
conversion, window selection, network inputs, transfers, postprocessing
and returning up to 500 final boxes on CPU. Synchronize before and after.
Keep reading and decoding separate. Use two warm-ups per method per
domain and three shuffled repeats of all frames and methods with seed
280042. Durations are milliseconds per frame, p50 is the median and p95
uses the nearest rank rounded up. Score the first repeat. The Mac also
handled ancillary CPU work during this study.

| Domain | Method | Mean | p50 | p95 | AP | Small AP | Small TP ≤0.5 FP/frame | TP/FP/FN at 0.25 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 8K | Whole 2048 | 369 | 366 | 390 | 28.259 | 9.632 | 0 | 38/5/154 |
| 8K | Grid 1024 | 2,087 | 2,083 | 2,199 | 55.011 | 30.140 | 1 | 175/45/17 |
| 8K | Priority ¼ | 1,768 | 1,766 | 1,850 | 58.453 | 32.896 | 3 | 163/40/29 |
| UAVid | Whole 2048 | 441 | 434 | 563 | 1.686 | 1.819 | 5 | 25/56/382 |
| UAVid | Grid 1024 | 828 | 830 | 992 | 4.914 | 5.107 | 9 | 124/259/283 |
| UAVid | Priority ¼ | 665 | 648 | 809 | 5.978 | 6.123 | 7 | 116/147/291 |
| Sea | Whole 2048 | 467 | 476 | 521 | 19.390 | 16.430 | 10 | 126/153/46 |
| Sea | Grid 1024 | 878 | 871 | 952 | 21.685 | 19.358 | 7 | 128/207/44 |
| Sea | Priority ¼ | 685 | 683 | 738 | 21.752 | 17.738 | 8 | 121/168/51 |

Across 729 measured requests every repeat returned identical scores and
coordinates. All 81 conditional routes and predictions reproduced the
replay. MPS exposes current allocations and driver counters here, leaving
peak memory unknown. Only twelve requests per method enter the 8K p95,
so it is the observed maximum. [CUDA measurement](cuda29.md) is separate.

The development rule required p95 at most that of Grid 1024, higher
small AP than **both** controls and no loss in overall AP or small TP
at the FP budget versus Grid 1024 in every domain. **Failed.** Native 8K
passed the development rule. UAVid lost two small matches at the budget,
and Sea lost 1.620 small AP. Whole 2048 was the fastest in each domain
and had the most small matches at the maritime FP budget.

The [paired error check](paired28.py) matches identities at IoU ≥ 0.50.
Relative to Grid 1024 at score > 0.25, the adaptive route gained/lost
2/14 labels on 8K, 23/31 on UAVid and 3/10 on Sea. Within 16 pixels of
the source boundary, 0, 4 and 4 labels respectively were available.
Misses changed from 0/3/2 to 0/4/3 across the domains. This is too little
edge evidence for a firm conclusion. The script exports per-group
and per-height AP as well as additions, losses and matched error budgets.
A missing metric indicates a subset without eligible objects.

## Reproduction

Use a source checkout with torch, torchvision, RF-DETR 1.13.2, NumPy,
Pillow and pycocotools. Each output path must be new. Start from the
[VisDrone proposals and fits](pilot21.md) in `pilot21` and `pilot22`.
`ROOT` is the extracted VisDrone root, `NATIVE` the Pilot 09 data directory,
`RF` the original Small weights, and `GRID` the RF records directory from
[Pilot 18](baselines18.md) with one subdirectory per domain.

```bash
export PYTHONPATH=src
python -m benchmarks.pixels24 prepare --root "$ROOT" --train-folder pilot22/train --output p24/input
python -m benchmarks.pixels24 train --folder p24/input --output p24/fits
python -m benchmarks.pixels24 evaluate --root "$ROOT" --train-folder pilot22/train --validation pilot21/val --inputs p24/input --fits p24/fits --native-root "$NATIVE" --rf "$GRID" --output p24/eval
python -m benchmarks.transfer25 extract --root "$NATIVE" --weights "$RF" --device mps --output p25/rf
python -m benchmarks.transfer25 evaluate --root "$NATIVE" --detector rf --folder p25/rf --train pilot22/train --fits pilot22/fits --output p25/eval/rf
for s in 42 17 91; do
  python -m benchmarks.budget27 --root "$NATIVE" --proposals p25/rf --reference p25/eval/rf --checkpoint "pilot22/fits/cross-$s.pt" --seed "$s" --output "p27/replay-$s"
done
python -m benchmarks.timing27 --root "$NATIVE" --weights "$RF" --checkpoint pilot22/fits/cross-42.pt --replay p27/replay-42 --output p27/live --device mps
python -m benchmarks.vote_adapter pack pilot22/fits/cross-42.pt p28.vvpt
python -m benchmarks.limits28 --root "$NATIVE" --weights "$RF" --checkpoint p28.vvpt --replay p27/replay-42 --output p28 --device mps
python -m benchmarks.paired28 --root "$NATIVE" --folder p28 --replay p27/replay-42 --output paired
```

For the additional H2 run use `transfer25.extract(Path(native), Path("p25/vis"), detector, "vis")`
with the local adapter from Pilot 21, then evaluate using `--detector vis`
and the corresponding folder and output. The original `.pt` and training
record are required for checking the proposal provenance in Pilot 27.
The standalone `.vvpt` is sufficient for prediction with the standard
RF-DETR weights in the local RF cache. The full and conditional variants
are source-checkout experiments for person only. Each owns its grid.
Use the normal RF adapter for general COCO inference or RF fine-tuning.

```bash
python -m benchmarks.vote_adapter predict frame.jpg --adapter votes-budget --checkpoint p28.vvpt --json boxes.json --overlay overlay.jpg
python -m benchmarks.vote_adapter predict frame.jpg --adapter votes-rf --checkpoint p28.vvpt --json full.json
```
