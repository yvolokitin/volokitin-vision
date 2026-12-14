# VV Field R50 on CPU

An optional predictor reduces the work spent on overlapping borders and
padding. It runs one native, unmirrored view of the three-level
[VV Field R50](field32.md) model. On 48 held-out VisDrone frames, it reduced
mean time from **3.002 to 1.465 seconds** on a shared M4 Max. The benefit
depends strongly on the dimensions. A separate 8K timing check included a
slowdown.

## Use from Python

Install the Field extra and use a trusted R50 checkpoint with a single
`[[1.0, 0]]` view. The optional predictor supports the same class selection,
threshold and result exports as standard prediction.

```python
from volokitin_vision import load_model

model = load_model("field", device="cpu", checkpoint="field-r50-fast.pt")
fast = model.adapter.optimize_cpu()
result = fast.predict("image.jpg", score=0.25)
result.save_json("detections.json")
```

Create the predictor once and reuse it across frames. It has a separate
copy of the network for inference. Fine-tune the original model and create
a new predictor after loading new weights. The original weights, training
path, checkpoint format and CLI remain unchanged. The result records
`stats["field_cpu_optimization"] == "folded-grouped-v1"` alongside the source
checkpoint digest. Other devices, R18 checkpoints, mirrored views and
multi-view recipes are rejected.

## What changes

The [grouped predictor](../src/volokitin_vision/detectors/field/grouped.py)
folds 65 evaluation-mode batch normalization layers into their convolutions.
Small float32 rounding differences can affect ranks. It also runs adjacent
640 × 640 cores in a shared rectangle, chooses the layout with the fewest
input pixels and retains 64 pixels of context around the group. Input
dimensions are rounded up to multiples of 32. Each forward processes at
most 2,490,368 pixels, compared with up to 2,359,296 for the original
four-crop batch. Keep enough memory for the second network and its activations.

The three feature maps are split back onto the original grids. Each core
keeps up to 800 proposals. Global ranking retains up to 4,000 for suppression
and box voting, with at most 500 final detections. Context changes across
internal seams and near the right and bottom edges, so detections can change.

## Paired trial on 48 real images

| Metric | Standard | Folded and grouped |
|---|---:|---:|
| Mean seconds per frame | 3.002 | 1.465 |
| Median seconds per frame | 2.897 | 1.341 |
| p95 seconds per frame | 5.942 | 2.954 |
| Network input, million pixels in total | 247.73 | 127.44 |
| VisDrone DET AP | 27.009 | 27.050 |
| AP50 | 46.661 | 46.792 |
| AP75 | 27.058 | 27.076 |
| Macro AP | 23.030 | 23.003 |
| Pedestrian AP | 27.154 | 27.087 |
| AR500 | 45.067 | 45.109 |
| TP / FP at score > 0.25 | 1,382 / 843 | 1,385 / 844 |

All 48 frames ran faster in this trial. The ratio of total times was **2.050×**
and the median paired ratio was 2.077×. The changes in accuracy were small
and mixed. Counts require the same class and IoU of at least 0.50, excluding
ignored detections. [VisDrone DET scoring](vismetric17.py) reports AP in
points out of 100. The panel covers four camera prefixes and 45 of 48 frames
belong to two of them. These results do not establish accuracy on new scenes.

A second run through the integrated package reproduced all 128 output arrays
exactly across the 48 frames and four variants. It measured 3.646 seconds
standard and 1.762 seconds optimized on average, a **2.070×** ratio of total
times. The optimized path was again faster on every frame.

The panel excludes all 5,973 training frames by camera prefix and all 70
checkpoint and decoder selection frames by name and JPEG hash. It shares
camera prefixes with the selection set. Sort remaining frames within each
prefix by SHA-256 of `speed32:` followed by the filename stem. Take up to 48
in round-robin order over sorted prefixes, skipping duplicate JPEGs. The
runner verifies a digest covering names, dimensions, image bytes and labels.

| Real frame dimensions | Frames | Total time ratio |
|---|---:|---:|
| 1360 × 765 | 3 | 2.729× |
| 1400 × 1050 | 23 | 2.131× |
| 2000 × 1500 | 22 | 1.990× |

### First 16 frames with each component enabled separately

| Variant | Mean seconds | Total time ratio | DET AP |
|---|---:|---:|---:|
| Standard | 1.984 | 1.000× | 28.056 |
| Fold only | 1.814 | 1.094× | 28.059 |
| Group only | 1.094 | 1.814× | 28.035 |
| Both | 0.956 | 2.075× | 28.038 |

## Synthetic size checks

A separate diagnostic repeated one held-out JPEG across each canvas, with
two paired measurements in opposite order. These checks measure computation
on full-size inputs. They provide no evidence of detection quality on real
4K or 8K scenes.

| Canvas | Standard mean seconds | Optimized mean seconds | Total time ratio |
|---|---:|---:|---:|
| 3840 × 2160 | 6.745 | 4.976 | 1.356× |
| 7680 × 4320 | 27.944 | 26.113 | 1.070× |

**The first 8K pair regressed from 29.761 to 30.828 seconds.** The reverse
order gave 26.128 seconds standard and 21.399 optimized. With only two
pairs and simultaneous work on the machine, a reliable 8K speedup remains
unproven. At this size the standard grid wastes less padding and grouping
reduces input pixels by only 17.6%.

## Reproduce the 48-frame trial

Use the repository checkout, the original training split under
`$ROOT/VisDrone2019-DET-train`, a trusted ten-class R50 checkpoint and a new
output directory. No external weights or validation data are fetched.
The reference checkpoint was step 32,000 with SHA-256
`d9dc2c20e119fb3165ae153a9c8513d375ea105062aef1fe7481aea85b54685b`.
All variants use a fixed single-view decoder with quality exponent 1,
NMS IoU 0.52, vote threshold 0.65 and voting power 3. The benchmark fixes
this decoder even for raw training checkpoints.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
python -m benchmarks.field32_cpu --root "$ROOT" --checkpoint "$CHECKPOINT" --output "$OUTPUT"
```

The [runner](field32_cpu.py) records the trial order, input and source
digests, software versions and one-time preparation cost in `plan.json`.
It saves decoded detections in one NPZ per image, paired
measurements in `timing.jsonl` and metrics in `summary.json`. It alternates
execution order, runs all four variants on the first 16 frames and checks
exact repeatability on four frames in reverse order. Repeats do not count
toward AP or the primary timing summary.

The prototype warmed up on one prior selection frame. The integrated
runner uses the first of the 48 frames for this untimed warmup, keeping
all network passes within the panel.

The reference run used a shared Apple M4 Max, PyTorch 2.15.0, float32,
channels-last tensors and two CPU threads. Timing starts at an in-memory
RGB image and ends at final box arrays. It excludes disk access, JPEG
decoding, output serialization and one warmup per variant. Other jobs were
active on the machine. Only CPU inference was measured.

## Paired trial on 81 native person frames

On a shared M4 Max using two CPU threads during parallel MPS work, the
optimized predictor was faster on **81 of 81 frames**. Total time fell
from 1,088.18 to 768.67 seconds (1.416×). The ratio was 1.412× when the
standard method ran first and 1.419× in the other order.

| Cohort | Frames | p50 seconds, standard → optimized | p95 seconds, standard → optimized | Speedup |
|---|---:|---:|---:|---:|
| 8K | 4 | 43.646 → 34.182 | 48.275 → 37.374 | 1.278× |
| UAVid | 32 | 11.877 → 8.378 | 14.808 → 10.260 | 1.434× |
| SeaDronesSee | 45 | 12.004 → 8.223 | 14.427 → 10.432 | 1.454× |
| All | 81 | 11.969 → 8.366 | 15.548 → 11.355 | 1.416× |

| Cohort | Labels | AP, standard → optimized | TP / FP / FN, standard | TP / FP / FN, optimized |
|---|---:|---:|---:|---:|
| 8K | 192 | 47.331 → 47.374 | 152 / 37 / 40 | 152 / 36 / 40 |
| UAVid | 407 | 6.837 → 6.822 | 138 / 143 / 269 | 137 / 143 / 270 |
| SeaDronesSee | 172 | 6.738 → 6.812 | 57 / 163 / 115 | 57 / 161 / 115 |
| All | 771 | 16.777 → 16.828 | 347 / 343 / 424 | 346 / 340 / 425 |

The fixed threshold lost one true positive and removed three false positives.
On UAVid frame 732354, annotation 38353 measures about 5 × 8 pixels. Its
best ranked match moved from score 0.25231 to 0.24236 while IoU rose from
0.692 to 0.700. The box remained in the ranked output for AP but fell below
the operating threshold. The other 346 matched annotation identities were
preserved. A separate diagnostic on that frame isolated the score drop to
grouping. Folding alone gave 0.25231 and grouping alone gave 0.24235.
The [full table](field32_cpu_native.csv) includes latency, precision,
recall, AP50, small-object AP and evidence hashes. With only four 8K samples,
the 8K tail latency is descriptive. All timings reflect concurrent machine load.

The [native runner](field32_cpu_native.py) checks the original Pilot 09
annotation and decoded RGB digests for four 7680 × 4320 frames, 32 UAVid
frames and 45 SeaDronesSee frames. All 77 UAVid and SeaDronesSee frames
measure 3840 × 2160. These are development cohorts with 771 person labels.
The four 8K frames have provisional labels and UAVid labels may be incomplete.
An apparent false positive may be an unlabelled person.

Both CPU paths use the same local `VV-Field-R50-person-fast.pt` checkpoint
with SHA-256 `828581bc4b27689e519eea2b78891e7dd496b0e8a1d685d55f4803553d1ae596`.
It merges the pedestrian and people channels before suppression. Each
case uses one native-scale view. The runner warms each path once, alternates
which runs first on each frame and interleaves consecutive pairs across
domains. Both methods receive the same in-memory RGB image. Timing includes
`predict_frame(image, 0.0)` and the strict score filter `> 0.25`. A single
forward schedule supplies both the full ranked output for AP and the fixed
operating point. Image decoding, pixel verification, disk I/O, metric
computation and predictor construction are outside the timer.

Report COCO-style 101-point AP at IoU 0.50 through 0.95 across the full
ranked output, up to 500 detections per frame. Use IoU 0.50 for one-to-one
matching at the fixed threshold. The pooled AP ranks all 81 frames
together. Each image key includes its domain. Per-domain AP and pooled AP
measure different distributions. Times use the ratio of summed elapsed
times and linear interpolation for p50 and p95.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
python -m benchmarks.field32_cpu_native --root "$PILOT09_DATA" \
  --checkpoint "$PERSON_FAST" --output "$NATIVE_OUTPUT"
python -m benchmarks.field32_cpu_native --root "$PILOT09_DATA" \
  --verify --output "$NATIVE_OUTPUT"
```

The first command requires a new output directory. The second runs offline
without loading the detector. It validates the panel, order and checksums
of 81 prediction archives and recomputes `summary.json` from full float32
boxes and the time records in `frames.jsonl`. The two `.bin` files also
allow replay through the Pilot 31 evidence format at 1/2048-pixel coordinate
precision. Raw AP values in JSON are fractions. Tables use points out of 100.
