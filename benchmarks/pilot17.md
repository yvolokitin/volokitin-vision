# VV Spatial · Pilots 17–20

**Result.** In six complete fits the spatial detail stream improved
VisDrone validation AP by 0.573 points over a matched, low-frequency
control. The absolute result of 2.623 AP is far behind the measured
30.985 AP of pretrained H2-DETR-S. Retain the architecture as a small
research reference. Use [the frozen controls](baselines18.md) to judge
the gap to available detectors.

## Model and boundaries

[VV Spatial](../src/volokitin_vision/detectors/spatial_net.py) is a
trainable multiclass detector that works directly on source pixels. The
first stream processes local 2 × 2 RGB averages. The second stream
rearranges 4 × 4 pixel groups into channels and processes the residuals
from those averages. The control sends repeated averages to this stream.
The comparison preserves the convolution shapes, initialization, labels
and training draws. The signals in the control are redundant, so equal
parameter counts do not guarantee equal functional capacity.

A convolutional trunk fuses both streams. The two heads learn a dense
class heatmap and shared center offsets and log box sizes at stride four.
The loss combines focal center supervision and smooth L1 regression at
positive cells. Known ignored regions and padded background are masked.
One cell holds one box. Coincident centers can move to free nearby cells.
The 3 × 3 per-class peak filter may suppress real adjacent objects. Blocks
have a 384-pixel core, 40-pixel halo and a maximum of 100 candidates.
Inference streams four blocks at a time, runs class-aware NMS at 0.50 and
retains 500 detections in full-frame coordinates. The final short block
is padded. All 65,134 parameters of the ten-class model train from scratch.
The model has no dependency on RF-DETR or a pretrained image backbone.
[Public adapter and fine-tuning](../docs/adapters.md) use the same checkpoint.

## 17 · Paired learning

The [reader](data17.py) keeps original rows for [DET scoring](vismetric17.md).
Use the original VisDrone2019-DET train and val ZIPs as described in the
[offline kit](cuda17.md). Place the extracted split directories with
`images` and `annotations` under `ROOT`. Keep 6,471 train images and
343,204 positive-area training boxes. Ignore 10,343 flagged or excluded
boxes for background supervision and skip three zero-height training
labels. Validation retains 548 frames. The original splits have two extra
JPEG copies within train and one within validation. There is no shared
JPEG digest across splits. Twenty-four numerical filename prefixes overlap,
so the split cannot guarantee scene independence. No test split was opened.

Each Mac CPU run used 6,471 AdamW updates, eight 192-pixel crops at a time,
two source frames per update and two complete passes over training images.
For each source image sample three object-centered crops when labels
exist and one uniform crop. Random flips and the schedule are independent
of the model. The learning rate decays from 0.002 to 0.0002. Hashes of
training crops and targets matched in all three pairs. Every evaluation
loaded the saved model in a new process. Scores are in points out of 100.

| Model | Seed | AP | AP50 | AP75 | AR500 | Pedestrian AP |
|---|---:|---:|---:|---:|---:|---:|
| Appearance | 42 | 2.017 | 6.205 | 0.784 | 9.332 | 1.780 |
| Detail | 42 | 2.749 | 7.955 | 1.249 | 11.008 | 2.955 |
| Appearance | 17 | 2.130 | 6.441 | 0.874 | 9.282 | 1.606 |
| Detail | 17 | 2.807 | 8.119 | 1.214 | 10.758 | 2.455 |
| Appearance | 91 | 2.003 | 6.036 | 0.799 | 9.261 | 1.764 |
| Detail | 91 | 2.313 | 7.024 | 0.902 | 10.076 | 2.332 |
| Appearance mean | all | 2.050 | 6.227 | 0.819 | 9.292 | 1.717 |
| Detail mean | all | 2.623 | 7.699 | 1.122 | 10.614 | 2.581 |

The rule required positive mean AP change, at least two paired AP wins and
no loss of mean pedestrian AP. All three pairs won, with pedestrian AP up
0.864 on average. A preliminary 256/64-frame run at seed 42, 1,200 steps,
gave 0.801 and 1.021 AP. Exclude that run from the table. The separate
20,000-step CUDA plan has a larger batch and is a future comparison.

Use a source checkout with the `detail` extra and pycocotools. Each output
location must be new.

```bash
export PYTHONPATH=src
for seed in 42 17 91; do
  for mode in appearance detail; do
    run="$OUT/vis/$mode-$seed"
    python -m benchmarks.vision17 train --root "$ROOT" --mode "$mode" --seed "$seed" --steps 6471 --batch 8 --output "$run/fit"
    python -m benchmarks.vision17 evaluate --root "$ROOT" --checkpoint "$run/fit/model.pt" --output "$run/eval"
  done
done
python -m benchmarks.audit20 vis --root "$ROOT" --folder "$OUT/vis" --output "$OUT/vis-audit"
```

## 18 · Independent controls

[Six COCO configurations](baselines18.md) use the same 81 native development
images, 1,024-pixel windows, overlap, class map and caps. The highest small
AP among these configurations differed by domain. For UAVid, only 27 of 127
labels below 12 pixels had a proposal at IoU ≥ 0.50 anywhere in the combined
stored proposals from the six configurations. This label-guided diagnostic
does not measure the performance of any deployable ensemble.

## 19 and 20 · Limited-data adaptation

Use the Pilot 09 `data` directory as `NATIVE`. The optional COCO component
needs [train2017 annotations](https://cocodataset.org/#download) under
`$ROOT/annotations`. From the 64,115 images with non-crowd person labels,
take the first 256 sorted by SHA-256 of `vv19:<image_id>`. Use
`benchmarks.transfer19.prepare_coco` to create
`$ROOT/annotations/vv19_person_train256.json`, then supply those original
JPEGs under `$ROOT/train2017`. There are 1,042 non-crowd person boxes and
23 crowd regions. This small transfer study does not approximate full
COCO training.

Use three origins per seed. Start from scratch, 1,200 steps of COCO
pretraining, or the complete VisDrone detail fit. A source output row
transfers by exact class name. COCO has a `person` row. VisDrone has
`pedestrian` and `people`, so only shared features and box regression
transfer to `person`. Select all five UAVid training images. For SeaDronesSee,
select nested sets of 2, 10 and 50 from 58 training frames, starting with
two positive examples from distinct training clips. The draw varies by seed.
Within one seed the target images, crop hashes and targets must agree across
origins. Use 1,000 updates with three focused and three uniform crops each.
Origin pretraining adds compute. No native 8K image contributes to fitting.

```bash
for seed in 42 17 91; do
  coco="$OUT/pretrain/coco-$seed"
  python -m benchmarks.transfer19 --root "$ROOT" --task coco --size 256 --seed "$seed" --output "$coco"
  for origin in scratch coco vis; do
    extra=()
    if [ "$origin" = coco ]; then extra=(--parent "$coco/model.pt"); fi
    if [ "$origin" = vis ]; then extra=(--parent "$OUT/vis/detail-$seed/fit/model.pt"); fi
    for subset in uav-5 sea-2 sea-10 sea-50; do
      job="$origin-$subset-$seed"
      task="${subset%-*}"
      size="${subset#*-}"
      python -m benchmarks.transfer19 --root "$NATIVE" --task "$task" --size "$size" --seed "$seed" "${extra[@]}" --output "$OUT/models/$job"
      for domain in "$task" native8; do
        if [ "$domain" = native8 ] && [ "$size" != 5 ] && [ "$size" != 50 ]; then continue; fi
        python -m benchmarks.native20 --root "$NATIVE" --domain "$domain" --folder "$OUT/models/$job" --output "$OUT/native/$job/$domain"
      done
    done
  done
done
python -m benchmarks.audit20 native --root "$NATIVE" --folder "$OUT/native" --models "$OUT/models" --vis-models "$OUT/vis" --coco-models "$OUT/pretrain" --output "$OUT/native-audit"
```
### Measured transfer

The 36 target fits produced 54 scored sets of predictions. The audit
checked the parent weights, sample identities, crop hashes, class map,
per-frame predictions and metrics. The table shows mean **AP for small
people** on the original pixels across the three draws. Small means area
strictly below 1,024 pixels². The last column gives the mean number of
matched small labels for the three origins, in table order, at a separate
threshold per domain and fit allowing at most 0.5 false positives per
frame on that development set. These are counts, not percentages.

| Target training | Evaluation | Scratch | COCO-256 | VisDrone | Small TP at equal FP budget |
|---|---|---:|---:|---:|---:|
| UAVid 5 | UAVid 32 | 0.056 | 0.026 | 0.418 | 0.67 / 0.00 / 4.00 |
| Sea 2 | Sea 45 | 0.300 | 0.733 | 0.939 | 0.67 / 1.33 / 1.67 |
| Sea 10 | Sea 45 | 0.866 | 1.150 | 0.786 | 0.33 / 0.00 / 0.33 |
| Sea 50 | Sea 45 | 2.508 | 2.642 | 3.330 | 2.33 / 3.00 / 2.00 |
| UAVid 5 | Native 8K | 0.005 | 0.010 | 0.360 | 0.00 / 0.00 / 0.33 |
| Sea 50 | Native 8K | 0.030 | 0.168 | 0.107 | 0.00 / 0.33 / 0.00 |

The improvement from 2 to 10 frames is inconsistent. At 50, the
VisDrone-initialized runs reached 3.33 small AP with sample SD 1.77,
well below the frozen RF-DETR 1024 reference at 19.36. The latter also
found seven small swimmers at the same FP budget. At a fixed score of
0.25 the three 50-frame VisDrone-initialized runs averaged over 6,000
false detections on 45 frames. The native detector needs better features
and calibration before practical use. [Changing local peak suppression](peaks23.md)
did not fix this. See the [separate learned refinement work](pilot21.md)
for results using a pretrained detector.
