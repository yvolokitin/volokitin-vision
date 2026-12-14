# Cross-view refinement on VisDrone DET

**Development result, 14 December 2026.** A trainable VV head with 5,826
parameters improved AP from 35.159 to **36.094** over class-aware NMS
on identical five-view proposals from frozen H2-DETR-S. All three initializations
beat the paired controls. The detector, image representations and initial
detections come from [H2-DETR](https://github.com/capsule2077/H2-DETR).
VV learns how to use spatial agreement between detections to adjust edges
and scores. This is a result for a refinement head on a development split.
The evidence does not establish an independent detector record or a speed gain.

## Results

Use the [DET toolkit protocol](vismetric17.md) on 548 validation images
with all ten categories and original ignore regions. AP is in points at
IoU 0.50…0.95. The overall AP weights each class by the number of images
containing it, following the reference implementation. Macro AP averages
the ten classes equally. `pedestrian` and `people` are separate. The score
of a mean row averages metrics over seeds 42, 17 and 91. No ensembling.

| Method | Views | AP | AP50 | AP75 | Macro AP | Pedestrian AP |
|---|---:|---:|---:|---:|---:|---:|
| Original H2-DETR-S | 1 | 30.985 | 53.857 | 30.065 | 30.709 | 26.295 |
| Corner views, NMS | 4 | 35.029 | 61.105 | 34.189 | 34.503 | 33.309 |
| Whole + corners, NMS | 5 | 35.159 | 60.778 | 34.475 | 34.857 | 32.972 |
| Weighted edges | 5 | 35.289 | 60.923 | 35.004 | 34.935 | 33.078 |
| Pilot 22 control, neighbor inputs masked | 5 | 35.497 | 61.166 | 34.754 | 35.237 | 33.633 |
| Pilot 22 geometry only | 5 | 35.812 | 60.963 | 35.504 | 35.481 | 33.777 |
| Pilot 22 full head, seed 42 | 5 | 36.048 | 61.442 | 35.665 | 35.783 | 34.126 |
| Pilot 22 full head, seed 17 | 5 | 36.158 | 61.587 | 35.785 | 35.887 | 34.157 |
| Pilot 22 full head, seed 91 | 5 | 36.076 | 61.598 | 35.698 | 35.827 | 34.019 |
| **Full head, mean** | **5** | **36.094** | **61.542** | **35.716** | **35.832** | **34.101** |

**Cost.** Each view requires a 640 × 640 detector input. Four additional
views alone explain 4.174 points of the total 5.109-point gain against the
single view. On M4 Max MPS, extraction took 62.4 ms per five-view request
on average, from decoded RGB through synchronization. The single-threaded
CPU replay of the full head, including NMS and feature construction, had
per-seed medians of 13.43, 13.33 and 13.64 ms. NMS alone took 0.51 ms at
the median. Concurrent jobs and separately timed stages preclude a direct
end-to-end comparison. Use the paired full and masked heads to isolate the
effect of neighbor information. Both compute the features and execute the
same layers. The masked head has the same parameter count and fewer
informative inputs.

## What changed

Both studies freeze the VisDrone [H2-DETR-S release](https://github.com/capsule2077/H2-DETR/releases)
at source `decdc730f7b0a711d5f36fcd1bb0b4713b73b694` and checkpoint SHA-256
`1c556817f9a4ae1662a2331dd4c8c8de7a403f4de4c666f90fbb9c3762c22258`.
The author implementation uses deploy mode and FP32. Inputs are RGB, resized
to 640² and normalized with ImageNet means and standard deviations. See the
[measured baselines and source terms](baselines18.md). Retain all 300
predictions per view, with floating-point edges in the supplied crop.
Use the full image and four corners of width and height rounded up to 9/16
of the original. Drop nonpositive-area rows (three on Pilot 21 train and
eight on validation) before scoring. The one-view reference uses the original
output. Other variants start with score > 0.005, class-aware NMS at 0.50
and a global cap of 500 after merging. There is no test-time label access.

* **Pilot 21, rejected.** Train on the first 256 training frames sorted by
  stem. A [candidate-level MLP](fusion21.py) takes an individual box and
  optionally its best same-class match in another view. It adjusts scores
  and coordinates before NMS. For each of 2,000 AdamW steps, sample 192
  random candidates and 64 positive ones. The full head achieved 34.945,
  35.034 and 34.982 AP. The masked controls scored 34.929, 34.486 and 34.569.
  Average change against NMS was −0.172 [−0.610, +0.206] AP and −1.939
  [−3.622, −0.556] pedestrian AP.
* **Pilot 22, retained for transfer checks.** Start from the 500 highest
  NMS winners. For each, look up the same-category box of greatest IoU in
  each other view, requiring IoU ≥ 0.30. A [shared network](votes22.py)
  processes nine relative geometry, score and view features per match.
  A separate sigmoid weight for each edge competes with a unit-weight
  anchor. Aggregate the learned features over the unordered set of matches.
  Predict four residual edges and an additive logit correction from those
  features, the anchor and pooled offsets. Limit movement to one quarter
  of width or height. Apply one third of the score correction at inference.
  The geometric control retains base scores and the same refined boxes.
  The simpler voting baseline averages edges with confidence weights at
  IoU ≥ 0.55 and retains the original scores.
* Choose 1,024 training images by the smallest SHA-256 of `vv22:<stem>`
  after excluding the first 256. Apply original ignore masks. For each
  valid proposal, use the fraction of IoU thresholds met against the best
  same-class label as a soft quality target. Train edge offsets only for
  matches at IoU ≥ 0.50. Use 3,000 AdamW updates of 256 draws at 0.002.
  Both paired heads received identical draws from 482,939 candidates.
  The proposal model itself was trained on this training split. The second
  pilot changes sampling and architecture together, so its improvement
  against Pilot 21 cannot be attributed to an isolated design choice.

## Uncertainty and scope

Recompute AP on the same 2,000 bootstrap resamples for all methods. Group
by filename prefix and join two groups with a shared JPEG. Keep both
validation records, including their separate annotations. Each draw
samples 75 groups with replacement. Average the paired AP differences
over three fixed seeds. The intervals below are 95% percentiles. They
describe sensitivity to this grouping, with no adjustment for multiple
exploratory comparisons.

| Pilot 22 full head minus | Mean AP difference [95%] | Pedestrian difference [95%] |
|---|---:|---:|
| NMS | +0.935 [0.827, 1.044] | +1.129 [0.902, 1.394] |
| Weighted edges | +0.805 [0.707, 0.908] | +1.023 [0.825, 1.236] |
| Neighbor inputs masked | +0.597 [0.521, 0.681] | +0.468 [0.324, 0.632] |
| Geometry only | +0.282 [0.218, 0.348] | +0.324 [0.218, 0.446] |

The decision required a positive mean AP change against all three main
controls, at least two paired wins and no mean pedestrian decrease.
All conditions passed. Independent rescoring recovered the same 267,927
NMS anchors. Each leave-one-group-out comparison with NMS was positive
(+0.916 to +0.954 AP). The mean improved for all ten categories but
intervals for bicycle and awning-tricycle included zero against NMS.
Excluding 28 frames sharing prefixes with the full training split left
520 frames. The gains were +0.925 over NMS and +0.580 over the masked head.
Prefixes are proxies for capture groups. The same development images
informed both rounds of research. Test-dev remained closed.

## Prior work and comparison boundary

The scope of the contribution is narrow. [Learning non-maximum suppression](https://arxiv.org/abs/1705.02950)
already studies learned reasoning over candidate boxes. [IoU-Net](https://arxiv.org/abs/1807.11590)
learns localization confidence. [Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302)
combines coordinates using detector confidence. Here the anchor set is
fixed by NMS. The experiment evaluates the added value of a learned
per-edge trust estimate over one match per other view. The weighted
baseline uses those same anchors, so it differs from a full WBF clustering
implementation. The ablation does not establish priority for this idea.

The [VGTok preprint](https://arxiv.org/pdf/2608.28706) reports 48.38 AP
for its dense Co-DETR configuration and 44.64 at 40% of tokens, using
COCO AP, maxDets 500 and single-scale inference on VisDrone validation.
These results involve a different pretraining budget, architecture and
evaluation convention. Our five-view toolkit AP cannot be ranked against
that table. A claim of general superiority would require direct reproduction
under matched conditions and independent data.

## Reproduction from a checkout

Install the project with its `rfdetr` extra for torch and torchvision.
Use the [original dataset layout](cuda17.md). External detector source,
data, proposals and weights stay outside this repository. Supply a local
adapter with `raw(images)` yielding zero-based class IDs, xyxy boxes and
scores for each image, `synchronize()` and the attributes `backend`,
`weights_sha256`, `version` and `device`. The private development run used
a separately checked local adapter. The commands below assume it is
available as `detector` in the calling Python environment.

```python
from pathlib import Path
from benchmarks import data17, fusion21, votes22

root, a, b = Path("extracted"), Path("pilot21"), Path("pilot22")
fusion21.extract(detector, data17.read_split(root, "train")[:256], a / "train")
fusion21.extract(detector, data17.read_split(root, "val"), a / "val")
fusion21.extract(detector, votes22.sample(root), b / "train")
```

```bash
export PYTHONPATH=src
python -m benchmarks.fusion21 train --root extracted --folder pilot21 --fits pilot21/fits
python -m benchmarks.votes22 train --root extracted --train-folder pilot22/train --fits pilot22/fits
for mode in whole tiles nms; do
  python -m benchmarks.fusion21 evaluate --root extracted --folder pilot21 --fits pilot21/fits --mode "$mode" --output "pilot21/eval/$mode"
done
for seed in 42 17 91; do
  for mode in single cross; do
    python -m benchmarks.fusion21 evaluate --root extracted --folder pilot21 --fits pilot21/fits --mode "$mode" --seed "$seed" --output "pilot21/eval/$mode-$seed"
  done
  for mode in single cross geometry; do
    python -m benchmarks.votes22 evaluate --root extracted --train-folder pilot22/train --validation pilot21/val --fits pilot22/fits --mode "$mode" --seed "$seed" --output "pilot22/eval/$mode-$seed"
  done
done
python -m benchmarks.votes22 evaluate --root extracted --train-folder pilot22/train --validation pilot21/val --fits pilot22/fits --mode weighted --output pilot22/eval/weighted
```

[Paired bootstrap](uncertainty22.md) describes the interval calculation.
[Transfer studies](pilot24.md) apply the frozen head to full-size images
and change the underlying detector.
### Export and additional checks

The reference DET evaluation for the seed 42 head was also run in GNU
Octave on all 548 frames. With the substitutions described in the
[scoring notes](vismetric17.md) the largest absolute difference across
AP, AP50, AP75 and the four recall limits was below 1e-11 points.

A separate diagnostic with pycocotools bbox evaluation retained 38,759
labels in classes 1–10, removed categories 0 and 11 without masking
regions, and scored the saved proposals at 500 detections. In this
alternative convention whole, NMS, weighted and mean cross got 30.322,
34.325, 34.392 and 35.195 AP. This does not reproduce an external
leaderboard protocol. Keep these numbers separate from DET toolkit AP.

Export a standalone vote head from the saved training record. Use only
trusted weights. For local ten-class inference, supply the same external
H2-DETR-S VisDrone adapter as for extraction, including the verified weights.
The [adapter](vote_adapter.py) accepts the ten native classes, checks the
base digest and uses a single set of five views of the complete frame.
The exported file contains only the learned VV parameters and identifiers.

```bash
python -m benchmarks.vote_adapter pack pilot22/fits/cross-42.pt vote.vvpt
```

```python
from pathlib import Path
from volokitin_vision import Model
from benchmarks.vote_adapter import VisDroneVotes, load_head

model = Model(VisDroneVotes(detector, load_head(Path("vote.vvpt"))))
detections = model.predict("aerial.jpg", score=0.25).detections
```
