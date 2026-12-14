# Rank 32 • learning to rank and refine VV Lab person boxes

Can a small second stage turn more of the frozen [Lab 31](lab31.md)
proposals into good detections? This experiment keeps the first model,
its NMS and its cap of 500 boxes unchanged. It can correct inaccurate
boxes and suppress false positives by lowering their scores. A person
with no nearby surviving box is still likely to be missed.

## Findings

The locked **local RGB head** improved AP in all 36 paired checks
(12 proposal networks × 3 datasets). The same frames and training
data recur across the pairs. The median gains across proposal networks
were 14.64 AP points on 8K, 1.04 on UAVid and 1.90 on SeaDronesSee.

The table uses the predetermined primary source, the original
workstation boxes and a CPU second stage. Metrics are on a 0–100
scale. The two middle columns isolate the changed scores and coordinates.

| Dataset | Frames | Lab AP | Scores only | Boxes only | Both | Both AP small | Both AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native 8K | 4 | 7.41 | 11.88 | 12.42 | **19.76** | 2.82 | 42.63 |
| UAVid | 32 | 2.66 | 3.60 | 2.87 | **4.09** | 4.09 | 12.89 |
| SeaDronesSee | 45 | 0.10 | 1.02 | 0.34 | **2.54** | 4.98 | 9.31 |

| Dataset | People | TP before → after | FP before → after | TP at 0.5 FP/frame budget |
|---|---:|---:|---:|---:|
| Native 8K | 192 | 37 → 89 | 63 → 99 | 12 → 24 |
| UAVid | 407 | 153 → 129 | 3,794 → 679 | 13 → 17 |
| SeaDronesSee | 172 | 27 → 50 | 5,116 → 474 | 1 → 10 |

At the fixed threshold, 8K gained true positives at the cost of more
false positives. On UAVid the number of people under 12 pixels high
found among 127 fell from 28 to 15. The corrected proposals still cover
only 40 at IoU 0.50 before score filtering. On these datasets the
[RF-DETR Small native-512 control](cuda31.md) reached 55.65, 7.73 and
18.69 AP respectively. The gap is substantial.

The UAVid recall loss at 0.25 appeared with every proposal source.
In the primary comparison the residential group lost 24 hits and the
lakeside group stayed at 58. The first true positive below 12 pixels
required admitting six false positives with Lab and 41 after refinement.
Future versions need to preserve evidence from tiny people at the top
of the ranking. The native 8K gain was also concentrated in one location.
Griffith Observatory accounted for 190 of the 192 labels and 51 of
the 52 extra correct detections.

### Separate VisDrone validation

On 519 images with 13,310 person labels, 11,829 small, the paired
95% percentile interval for the F1 gain was **+12.16 to +15.13 points**.
The resampling unit is a filename prefix. Different prefixes can still
show related locations.

| Model | AP | AP small | AP50 | TP | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Lab | 8.29 | 8.30 | 25.28 | 6,066 | 26,932 | 26.20 |
| Lab + Rank | 16.45 | 16.00 | 40.10 | 6,817 | 14,123 | 39.81 |

### Internal selection

Two preliminary 3,750-update runs on the first 1,200 fit images
motivated the local control. The full runs used 654,685 proposals,
including 164,219 with IoU at least 0.25, and 151,374 separate
selection proposals. The two draw streams matched at every 250-step
check. Both full fits used one CPU thread each. The initial dual
attempt was restarted from the seed after CPU contention. Its first
6,000-step checkpoint matched the restart byte for byte.

| Head | AP at 6,000 | AP at 12,000 | AP at 18,000 | AP small at 18,000 |
|---|---:|---:|---:|---:|
| Two scales | 13.46 | 15.42 | 16.07 | 15.10 |
| Local only | 13.99 | 15.86 | **16.52** | **15.63** |

Internal baseline AP was 7.93 and AP small was 7.79. The selected
18,000-update local checkpoint uses the full coordinate correction.
Its score logit combines 65% original, 17.5% objectness and 17.5%
quality. In total the detector has 232,155 trainable parameters.

### CPU replay and verification

The local zipapp ran both stages on all 81 frames in a fresh Python
3.12.13 process with PyTorch 2.15.0, NumPy 2.5.5 and Pillow 13.0.0.
The isolated environment had no installed VV package, torchvision,
RF-DETR or OpenCV. The table shows detector wall time on a shared M4
Max with three Torch CPU threads, one warm-up per dataset and one
timed pass per frame. It excludes image decoding, process startup,
export and display. These timings do not establish a speed advantage
over other detectors.

| Dataset | CPU AP | Detector p50 | Detector p95 |
|---|---:|---:|---:|
| Native 8K | 19.750 | 3,522 ms | 3,586 ms |
| UAVid | 4.085 | 948 ms | 1,008 ms |
| SeaDronesSee | 2.545 | 982 ms | 1,060 ms |

TP and FP at 0.25 matched the mixed-device replay per dataset. Tiny
numerical differences are expected when refining raw CPU proposals
instead of the quantized workstation outputs. Separate CLI calls
produced the exact CPU API scores and boxes at 0.25 on one image per
dataset. JSON, COCO and overlays were saved and the input hashes were
unchanged. An independent pycocotools check matched 200 values (AP,
AP50 and their small variants) across the 42 transfer, two validation
and six CPU cases to within 5 × 10⁻¹⁷ on the 0–1 scale.

The local checkpoint is 943,170 bytes with SHA-256
`eed60bc73694bebbaea11b32d940c49d359091f12c06795159176592a802a9ac`.
The 968,227-byte zipapp includes the project CLI from the local source
tree. Both are local research outputs.

## Protocol

* Use the 12 original first-stage checkpoints from the [Pilot 31](cuda31.md)
  return. The primary deployable detector uses `lab-native-4-42`, fixed
  before the replay. Every other source is a sensitivity check. There
  is no averaging of models at inference time.
* Use only VisDrone2019-DET-train to fit and select the second stage.
  Keep each numeric filename prefix together. Select prefixes where
  the first two big-endian bytes of SHA-256 of `rank32:<prefix>` modulo
  nine are zero. Deduplicate JPEG bytes across the two partitions,
  giving selection priority. In each partition sort by SHA-256 of
  `order32:<stem>` and assign sources round-robin in `lab31.jobs()` order.
  This leaves 6,132 fit images from 183 prefixes (511 per source) and
  337 selection images from 25 prefixes (28 or 29 per source). The
  first-stage networks saw the original 6,471 training images, including
  this internal selection set.
* Merge pedestrian and people. Assign a proposal to its highest-overlap
  label. For fit and selection, drop proposals covered at least halfway
  by any ignored region if the best label IoU is below 0.25. For fit,
  retain every proposal with IoU at least 0.25, the top 48 remaining
  boxes by score and up to 32 randomly selected others per image.
* The 167,318-parameter head samples a local RGB patch and optionally
  a 2.5× wider patch on a 32 × 24 grid with equal horizontal and vertical
  pixel spacing. The local control duplicates the first patch. Both
  heads get log width, log height and the proposal score logit. A
  convolutional network predicts objectness, quality and bounded center
  and log-scale corrections. Quality is supervised from the corrected
  box IoU with the gradient stopped. Horizontal flips and color changes
  are shared between the two views.
* Run both heads with seed 42, AdamW, 18,000 updates of 128 examples
  sampled with replacement, warm-up and cosine decay from 0.002.
  Check the two sample streams by hash. Save checkpoints at updates
  6,000, 12,000 and 18,000. For each, consider correction gains
  {0, 0.5, 1}, object-logit fractions {0, 0.5, 1} within the head
  and original-logit fractions {0, 0.2, 0.4, 0.65} in the final score.
  Pick one of 216 combinations by mean of AP and small AP on selection,
  breaking ties by AP, AP50, then iteration order. The 216 settings
  share six snapshots from two training runs.
* Lock one checkpoint and one blend before replaying [the same 81
  development frames](cuda31.md). Use actual CUDA boxes as the inputs
  to the new CPU stage and the same binary representation for rescoring.
  Also measure the primary with only score changes or only coordinate
  changes. No second NMS. The same 81 frames have appeared in earlier
  experiments. Only two groups each represent native 8K and UAVid.
* Check the frozen model on VisDrone DET val. Remove the 28 frames in
  prefixes also present in train and one byte-identical duplicate. Keep
  519 images from 52 prefixes. Score all returned proposals including
  those on ignored regions. This is a person-only diagnostic with
  stricter false-positive accounting than the internal selection split.
  It is distinct from the official ten-class VisDrone DET task.
* AP averages 101 recall points at ten IoUs from 0.50 to 0.95. Small
  means original area below 1,024 pixels². Counts use IoU 0.50 and
  score strictly above 0.25. The optional fixed FP budget uses a
  threshold derived from each target set and describes the ranking.
  Its threshold must stay out of deployment. Paired F1 intervals on
  VisDrone val resample prefixes 10,000 times with seed 20261214.

## Reproduce from a source checkout

Use a Python environment with the project's `detail` extra. OpenCV
5.1.0 is optional. Its remap accelerator must pass a fractional-pixel
probe. The NumPy fallback can differ by one intensity level at rounding
ties. Ensure the source checkout is on the Python path. Set `VIS` to
the directory containing both extracted DET splits, `P31` to the
verified return ZIP, `DATA` to the Pilot 09 data directory containing
`native8`, `uav` and `sea`, and `RUN` to a new run directory.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/src"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$RUN"
python -m benchmarks.rank32_cache --vis "$VIS" --archive "$P31" --output "$RUN/boxes"
python -m benchmarks.rank32_patches --vis "$VIS" --proposals "$RUN/boxes" --output "$RUN/crops"
for mode in dual local
do
  python -m benchmarks.rank32_train --folder "$RUN/crops" --mode "$mode" \
    --steps 18000 --seed 42 --threads 1 --output "$RUN/$mode"
  for step in 6000 12000 18000
  do
    python -m benchmarks.rank32_select --folder "$RUN/crops" --threads 1 \
      --checkpoint "$RUN/$mode/step-$step.npz" --output "$RUN/$mode/select-$step.json"
  done
done
python -m benchmarks.rank32_adapter freeze --archive "$P31" \
  --dual "$RUN/dual" --local "$RUN/local" --output "$RUN/VV-Rank32.vvpt"
python -m benchmarks.rank32_eval --archive "$P31" --data "$DATA" \
  --checkpoint "$RUN/VV-Rank32.vvpt" --threads 1 --output "$RUN/transfer"
python -m benchmarks.rank32_holdout --vis "$VIS" \
  --checkpoint "$RUN/VV-Rank32.vvpt" --threads 1 --output "$RUN/vis-hold"
python -m benchmarks.rank32_pack "$RUN/VV-Rank32.vvpt" "$RUN/VV-Rank32.pyz"
```

The optional zipapp carries the source CLI and both sets of weights.
Use only trusted local artifacts. Python, PyTorch, NumPy and Pillow
must already be installed. The app runs on CPU and detects people.
It supports inference and evaluation. Train a new head from the source
checkout. This experimental format is separate from Spatial checkpoints.

```bash
python -I "$RUN/VV-Rank32.pyz" predict photo.jpg --score 0.25 \
  --json boxes.json --overlay marked.jpg
```
