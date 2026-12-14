# Pilot 12 · Sensitivity to size, sampling and grid position

[The preceding experiment](pilot11.md) exposed uncertainty in the sizes of
very short people. This CPU study keeps the three frozen Pilot 11 baselines.
It tests geometry with exact coordinates, localizes rescaled real people at
known positions, then shifts complete images. Public inference is unchanged.

## Three controls

**Coordinate arithmetic.** [The oracle](oracle12.py) encodes boxes of height
6, 8, 10, 12, 16, 24 and 32 pixels with width half their height. It inverts
the bounded regression transform to produce ideal logits and uses the actual
decoder. Tests span 3840 × 2160, 7680 × 4320 and two odd sizes, all 16
integer phases, both sides of a tile boundary, interior and clipped corners.
All 2,240 decoded boxes agree within 0.000001 pixel. For an interior person
eight pixels high, removing center offsets reduces exact IoU ≥ 0.5 coverage
from 16 to 6 phases. In the zero-offset test across all sizes and positions,
71 of 75 exact ties at IoU 0.5 fall below the threshold after float32 size
decoding. There are no disagreements away from these ties.

**Local image content.** [Source selection](sources12.py) rebuilds the
one-to-one human mask associations directly from UAVid validation masks.
Require a visible foreground person, an unshared component of at least
16 pixels with centroid inside the box, COCO height h ≥ 16, and distance
from the box center to all frame edges ≥ 12h. Of 101 eligible annotations
retain the tallest per sequence and track, breaking ties by annotation ID.
The 67 tracks cover six sequences from 26 frames. No model predictions or
prior review flags enter this selection.

[The collector](phase12.py) applies one Lanczos resize to the RGB neighborhood
at each height. Box coordinates scale continuously. The comparison at 8→16
bilinearly doubles the center of the very same eight-pixel view. For each
136 × 136 raster, integer cropping places the box center at (64+x, 64+y) in
128 × 128 patches for x and y from 0 to 3. A separate (4,4) input checks the
full stride. Maximum absolute differences between corresponding local logits
for (0,0) and (4,4) were below 0.000054 for all three seeds. The tolerance was
0.0001. Exact transformed labels do not resolve uncertainty about the true
outline. A second reference uses the transformed bounds of the human mask.

Measure the top-scoring cell of the 3 × 3 neighborhood around the labeled
center, breaking ties in row-major order. A hit requires IoU ≥ 0.5. Also test
whether any cell in those nine has sufficient overlap. Shift the reference
and neighborhood together 24 pixels in either horizontal direction to
estimate background overlap. Other people can occur at the control positions.
Local hits assume a known position and cannot be interpreted as image-level
recall or AP.

**Full frame.** [The image experiment](full12.py) uses baseline-42 on all
32 validation frames of 3840 × 2160. It translates RGB by each integer phase
without interpolation, filling exposed pixels with 128. For 12 of 512 inputs,
subtract four along one axis to preserve a label near the far edge. Undo
the translation after per-window selection, NMS and the 500-box limit. Match
one-to-one in original coordinates. Predictions at zero shift must exactly
reproduce Pilot 11. The separate 30-frame cohort excludes both boundary
cases at every phase.

## Results

The local percentages average paired phases and seeds with equal weight
per track. A switch means at least one hit and one miss across the 16
positions of a given track and seed. The mask column evaluates the same
score-selected prediction against the alternative reference.

| Height | Selected | Any of nine | Mask | Selected and score >0.25 | Switch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 | 10.45 | 16.54 | 13.31 | 5.91 | 32.84 |
| 8 | 22.42 | 41.54 | 21.30 | 9.45 | 53.23 |
| 10 | 29.45 | 58.61 | 26.87 | 11.57 | 62.19 |
| 12 | 32.49 | 67.01 | 28.39 | 13.34 | 69.15 |
| 16 | 43.72 | 79.57 | 36.47 | 13.59 | 70.65 |
| 8→16 | 47.23 | 81.56 | 38.25 | 11.07 | 61.69 |
| 24 | 61.44 | 89.37 | 50.75 | 14.68 | 62.19 |
| 32 | 66.42 | 91.11 | 50.87 | 10.54 | 59.20 |

Only 14 sources are at least 24 pixels high and four reach 32 pixels.
The upper steps often enlarge existing pixels. At 16 pixels, 74 of the
142 switching track/seed pairs still had a qualifying box in the nine cells
at every phase. At eight pixels, 94 of 107 switching pairs had no qualifying
box in at least one phase. Both box geometry and candidate selection merit
separate checks.

| Full-frame metric over 32 images | Zero shift | Phase mean | Range |
| --- | ---: | ---: | ---: |
| COCO small AP in points out of 100 | 0.1016 | 0.1014 | 0.0715–0.1825 |
| Matches above score 0.25 | 42 | 37.69 | 30–44 |
| Unmatched above score 0.25 | 2,212 | 2,159.19 | 2,084–2,225 |
| Matches within the first 500 | 66 | 64.88 | 58–71 |
| Of these, height <12 | 17 | 13.69 | 10–19 |
| Small matches at 16 unmatched predictions | 1 | 0.50 | 0–1 |

The last cutoff is fitted separately per phase on the same development
data. Of 127 short people, two were matched in every phase, 28 in some and
97 in none. The 30-frame cohort gave 2, 27 and 97 out of 126. The 406 labels
used for small AP are defined by area, below 1,024 square pixels.

## Development decision

[The comparison](compare12.py) requires passing at least two of the three
paired seeds at each site. For the two size comparisons, the change must
also remain positive after subtracting the mean of both horizontal controls.

- **Scale.** The required increase from 8 to 16 is 10 percentage points.
  Lakeside gained 6.12 points on average and Residential gained 34.38.
  Only Residential passed. Removing the dominant sequence at each site
  leaves just 10 and 7 tracks. The gains become −5.83 and +50.89 points.
- **Detail.** The direct 16-pixel image had to outperform 8→16 by at least
  five points. The observed mean differences were −3.23 and −3.76.
  Neither site passed. This small, centered comparison gives no basis for
  changing the backend's resize policy.
- **Grid position.** Require at least 25% switching at the same height
  (8 or 16) at both sites and changes in full-frame matches for short
  people. Both heights passed in all six site/seed combinations. Full-frame
  translations also change tile boundaries, padding and competition for
  retained proposals. They cannot isolate the cause of the variation.

Keep the one-pass baseline and investigate shift consistency in training.
A successful follow-up must retain localization and full-frame detection
quality. A detector that misses everyone would be perfectly stable. Both
locations have been used for development before.

## Where the persistent misses occur

After the decision, [a second pass](coverage12.py) on the 30 frames that
contain short labels checked dense proposals, window filtering, NMS and
the frame limit. For each of the 97 never-matched labels, count the last
stage with any qualifying overlap in at least one of the 16 positions.
This overlap is nonexclusive and can occur by chance.

| Last stage with overlap | Labels | Of which visually supported |
| --- | ---: | ---: |
| None, including the dense grid | 54 | 8 |
| Dense only | 36 | 11 |
| Top 100 per window | 1 | 1 |
| After NMS | 6 | 2 |
| Top 500 per frame | 0 | 0 |

The earlier Pilot 08 review marked 75 of the 97 labels ambiguous. These
flags only partition the results. At least one dense overlap occurs for
43 of 97 labels, compared with a mean of 26.38 under the 32 translated-label
controls from Pilot 10. Only seven survive the window budget in any phase,
compared with a control mean of two. This does not establish that all 43
examples can be recovered by learning a better score.

## Reproduction

Run in a checkout with the Pilot 11 environment, the unchanged private
Pilot 09 UAVid dataset, the original directory containing `uav/masks`,
and the Pilot 11 run root with its saved models and reference predictions.
The frozen analysis verifies the raster digest from Pillow 13.0.0, model
state, per-frame translations and raw outputs. Set `DATA`, `MASKS`,
`P11` and a fresh `OUT` before running. Keep all data outside Git.

```bash
set -eu
export PYTHONPATH="$PWD/src:$PWD"
python -m benchmarks.oracle12 --output "$OUT/oracle"
python -m benchmarks.phase12 --dataset "$DATA" --masks "$MASKS" \
  --models "$P11/models" --output "$OUT/measurements"
python -m benchmarks.full12 --dataset "$DATA" --pilot11 "$P11" --output "$OUT/full"
python -m benchmarks.compare12 --dataset "$DATA" --inputs "$OUT/measurements" \
  --phases "$OUT/full/phases" --output "$OUT/analysis"
python -m benchmarks.coverage12 --dataset "$DATA" --models "$P11/models" \
  --phases "$OUT/full/phases" --output "$OUT/post"
```
