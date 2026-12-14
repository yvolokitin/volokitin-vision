# Pilot 26 · Frozen VisDrone votes on COCO person

Can cross-view votes learned from VisDrone improve localization and ranking
when both the detector checkpoint and the image distribution change?
[The experiment](coco26.py) uses the entire COCO val2017 split. This is
a transfer check on one category. It cannot establish 4K or 8K performance,
overall COCO accuracy, or a state-of-the-art result.

## Result on 5,000 validation images

**Both preregistered checks failed.** Cross-42 had the highest AP-small.
It gained 0.664 points on small people over single-42, while overall
person AP fell by 1.721 points. The full view retained a much stronger
overall result. Its advantage over cross-42 was 13.761 points. These
results do not justify enabling five-view voting by default.

| Variant | Person AP | Person AP-small | Detections | Empty outputs |
|---|---:|---:|---:|---:|
| Whole | **62.828** | 41.653 | 202,189 | 140 |
| Five-view NMS | 39.650 | 44.642 | 300,223 | 4 |
| Weighted | 38.824 | 44.307 | 300,223 | 4 |
| Single-42 | 50.787 | 44.622 | 300,223 | 4 |
| Cross-42 | 49.066 | **45.286** | 300,223 | 4 |

Five-view extraction yielded 999,813 positive-area person candidates.
On the shared Mac the five-view call took a median 116.75 ms and p95
151.85 ms. This includes cropping, preprocessing, detector inference and
person selection. JPEG decoding, the voting heads, merging and scoring
are excluded. Other jobs ran concurrently, so these are indicative costs.

The original report SHA256 is
`49610bf3301f64829625735cca63bd04d7d13a9760c7f25b7f1dca0e1678f770`.
All five prediction files have 5,000 ordered records. A separate local
check reproduced whole and NMS predictions exactly on ten frames using
NumPy. It also checked the proposal and prediction hashes, output counts
and decisions from the full-precision results.

## Locked protocol

The local plan was recorded before inference with SHA256
`f8992e89e8fe55d66d989cb6906fd1269f27bb8d8e8d6dc58dc0ea3c66191b6e`.
The criterion for transfer requires **both** AP and AP-small for cross-42
to exceed each of NMS, weighted voting and single-42 before rounding.
A practical gain also requires AP at least as high as whole and strictly
higher AP-small. The seed 42 was fixed in advance to limit cost.

- Use all 5,000 original JPEGs in increasing image ID order. Keep the 2,693
  images containing non-crowd people and all other images. The original
  annotations contain 10,777 non-crowd and 227 crowd person instances.
- Run the frozen COCO H2-DETR-S in float32 on MPS. In one batch per frame
  process the full RGB image and four corner views. The crop width and
  height are each 9/16 of the original dimension rounded up. Resize each
  view to 640×640. Each view returns its top 300 results over 80 classes.
  Keep positive-area head-0 person boxes only. Pilot 22 sees them at
  VisDrone head 0, pedestrian. The exported COCO category ID is 1.
- Whole uses only the full view without a new threshold, clipping or NMS.
  The four other variants use all five views and share Pilot 22's score
  cutoff (>0.005), clipping, NMS at IoU 0.50 and cap of 500. Weighted voting
  uses the closest match per other view with IoU ≥0.55, weighted by score.
  The single and cross heads were trained on 1,024 VisDrone train images.
  Both remain frozen. Only cross receives the neighboring votes.
- Sort by final score, keep at most 100 per image, retain explicit empty
  records and evaluate with pycocotools COCOeval bbox. Use person only,
  all image IDs, standard IoUs from 0.50 through 0.95 and maxDets 1, 10, 100.
  Report stats[0] and stats[3] in percentage points with maxDets 100.
  Standard COCO area and crowd handling apply, including the original
  annotated area for small ground-truth instances.

## Reproduction

The run uses Python 3.12.13, torch 2.15.0, torchvision 0.29.2, NumPy 2.5.5,
Pillow 13.0.0 and pycocotools 2.0.11. Supply the package and repository on
the Python path. No dataset, external detector code or model weights are
distributed here.

- `$DATA` contains `annotations/instances_val2017.json` and `val2017/*.jpg`.
- `$M22` contains the original Pilot 22 training manifest and frozen
  `fits/{single,cross}-42.{pt,json}`.
- `$M26/proposals` contains the frozen `manifest.json` and one
  `<image_id>.npy` per frame. The numeric columns are x1, y1, x2, y2,
  score, head 0 and view 0 through 4 in original image coordinates.
- `$OUT` must be a new path. With the original predictions already
  available, skip prediction and run evaluation with that directory
  and a fresh report filename. Scoring needs only the annotation file,
  the prediction manifest and the five JSONL files.

```bash
python -m unittest discover -s tests -p test_coco26.py
python -m benchmarks.coco26 predict --root "$DATA" --folder "$M26/proposals" \
  --train "$M22/train" --fits "$M22/fits" --output "$OUT"
python -m benchmarks.coco26 evaluate --root "$DATA" --output "$OUT" \
  --report "$OUT/replay.json"
```

For a new extraction call `extract(root, output, adapter, plan)` with Path
arguments for the data, fresh proposal directory and original plan, plus
the verified private adapter. Its `raw(images)` returns one triple of
zero-based labels, xyxy boxes in view coordinates and scores per input.
The H2 source revision is `decdc730f7b0a711d5f36fcd1bb0b4713b73b694`.
The module pins the annotation, image identity, H2 and both head
fingerprints. The manifest includes per-frame SHA256 checks and elapsed
time for the shared five-view call. That duration cannot be used to
estimate a standalone whole-view call.

COCO validation data are public and could have influenced the pretrained
detector's development. A single seed gives no estimate of variation across
training runs. The class mapping, domains, model weights and image scales
all change at once.
