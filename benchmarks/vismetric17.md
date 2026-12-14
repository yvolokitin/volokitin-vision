# Pilot 17 · VisDrone DET scoring

[vismetric17.py](vismetric17.py) implements the evaluation semantics of the
[VisDrone team's DET toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit/tree/005445782213e20cb91bc50a597db3dd949e749a).
The toolkit is for research. This implementation uses NumPy and ships no
upstream files, data or model weights. Cite Zhu et al.,
[Vision Meets Drones](https://arxiv.org/abs/1804.07437), when reporting results.

## Input and units

Pass image stems mapped to the original eight columns for both annotations
and detections. Supply sizes in width, height order. Use the same keys on
both sides and an explicit empty list for an image with no detections.
Feed predictions in descending score order across all categories. Supply
unrounded source-pixel coordinates if that is what the submitted files
contain. A detection row has left, top, width, height, confidence,
category ID and two placeholders of −1.

```python
from PIL import Image
from benchmarks.data17 import read_split
from benchmarks.vismetric17 import score

frames = read_split(root, "val")
sizes = {}
for frame in frames:
    with Image.open(frame.path) as image:
        sizes[frame.name] = image.size
report = score({f.name: f.rows for f in frames}, predictions, image_sizes=sizes)
print(report["ap"], report["per_class"]["1"]["ap"])
```

AP, AP50, AP75 and AR1, AR10, AR100, AR500 are **points out of 100**.
The `per_class` keys are decimal strings, with pedestrian at `"1"` and
people at `"2"`. Each includes the number of images containing the class
after region filtering and the number of retained GT rows. Categories
without GT have zero entries and zero aggregate weight. An entire dataset
without an evaluable category raises an error. `macro_ap` is an additional
unweighted mean over the present categories.

## Protocol details

1. [Category-0 regions](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/005445782213e20cb91bc50a597db3dd949e749a/utils/dropObjectsInIgr.m)
   form a binary union including the far edge. The original integral-image
   query excludes the near edge of a tested rectangle. Apply the same
   one-based clamping, rounding of each component and image-edge clipping,
   preserving the unclipped area in the denominator. Drop both annotations
   and detections at or above 50% coverage. Disjoint strips reproduce this
   query without an image-sized buffer. Class 11 has no AP row and creates
   no ignored region.
2. [The evaluator](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/005445782213e20cb91bc50a597db3dd949e749a/utils/calcAccuracy.m)
   first restricts each image to the initial 1, 10, 100 or 500 surviving
   detections across classes in input order. It then selects a class and
   ranks within it. Tied scores preserve file order and lexical image order.
3. [Matching](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/005445782213e20cb91bc50a597db3dd949e749a/utils/evalRes.m)
   prefers ordinary annotations, with a single match per label, the last
   available annotation winning equal overlaps. A zero flag on a retained
   class 1–10 row permits multiple matches according to intersection over
   detection area. Those detections add neither hits nor errors. The GT row
   remains in the reference recall denominator.
4. [Integrated precision](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/005445782213e20cb91bc50a597db3dd949e749a/utils/VOCap.m)
   uses the upper precision envelope at changes in recall. AP uses 500
   detections and averages ten IoU thresholds from 0.50 to 0.95. The code
   appends a class index once per image containing that class, giving each
   category weight proportional to its image count. Report `ap` for this
   reference and keep `macro_ap` separate. COCO's 101 recall samples give
   a different statistic.

## Verification

Run the [regression cases](../tests/test_vismetric17.py) from a source checkout.

```bash
python -m unittest discover -s tests -p test_vismetric17.py
```

The test `test_upstream_aggregate_reference` includes the seven raw scores
from the pinned toolkit for 14 small boundary cases. To check them with
the upstream evaluator, write each pair of matrices from the test to
comma-separated files under the matching image stem, preserving row
order. Use 80 × 60 images. Only their dimensions affect this calculation.
Run the following with the toolkit's `utils` directory on the MATLAB path.

```matlab
names = findImageList(gtPath);
n = numel(names);
[gt, det] = saveAnnoRes(gtPath, resPath, imgPath, n, names);
[ap, ap50, ap75, ar1, ar10, ar100, ar500] = calcAccuracy(n, gt, det);
disp([ap ap50 ap75 ar1 ar10 ar100 ar500])
```

The local cross-check ran these unmodified functions under GNU Octave
10.3.0 with `mean2(x)` supplied as `mean(x(:))`. The 14 boundary cases,
24 generated frames and 11 VisDrone validation frames with deliberately
perturbed annotations as predictions produced 21 aggregate comparisons.
The maximum absolute difference was below 5.5 × 10⁻¹³ points.

A second check used 300 unrounded H2-DETR-S detections per validation
image. On 11 images with the original toolkit the seven aggregates agreed
within 3.6 × 10⁻¹⁴ points. On all 548 images (164,400 detections) the
maximum difference was 3.3 × 10⁻¹² points. For that larger run only,
the Octave integral-image helper used two cumulative sums over the
binary mask. The sums are exact integers in double precision for these
image sizes. The original matching, ranking and scoring code was retained.
These checks cover local protocol agreement on validation data. No test
submission or official leaderboard evaluation was performed.
