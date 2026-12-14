# Pilot 13 · Paired translations during training

[Pilot 12](pilot12.md) found that sub-stride translations changed which short
people were detected. Here we test whether an additional consistency loss
helps a one-pass detector match the same person in two different positions.
This experiment uses the CPU and the same two UAVid development locations.
The public inference path is unchanged.

## Controlled comparison

[Training](train13.py) reads only the five training frames from Avenue. Train
six CenterNet09 detail models from scratch, with 46,277 parameters each.
Within each seed (42, 17, 91), the two models share initial parameters, the
AdamW schedule, 3,000 updates and all inputs. Each update contains three
pairs of 160 × 160 crops. Half of the pairs across the run start near a
person, the rest at a uniformly sampled position. Both views use the same
reflection. Draw a nonzero pair of residues uniformly on the 4 × 4 grid,
randomly choosing a positive or equivalent negative shift for each nonzero
axis. Extract both crops from the original RGB image.

Apply the original focal and localization losses on all six crops. Use box
identity within a pair to link primary positive cells, including when a shift
changes the assigned cell. Skip a pair of labels in the consistency term if
either center is outside the supervised area or shares its primary cell.
The original assignment still supervises collisions in neighboring cells.

For each matched label, compute the residual between the bounded prediction
and the target in each view. Center residuals are in stride units. Subtracting
them cancels the translation and the cell origin change. Size residuals
use log width and height. Compare these four residuals and the two predicted
object probabilities with smooth L1 (beta 0.25), summed over the five
components and averaged over assigned pairs. Both views receive gradients.
The control multiplies this term by zero. The experimental weight is 0.25.
No additional parameters or views are needed during inference.

## What counts as an improvement

Given k hits across 16 positions of one label, its single-position hit
probability is k/16. Its probability of two hits in two distinct random
positions is k(k−1)/240. A label missed everywhere scores zero. The chance of
exactly one hit in a pair is 2k(16−k)/240. Report that separately since higher
two-hit probability alone does not imply less disagreement.

[Decision checks](compare13.py) require each of these comparisons to pass in
at least two of three paired seeds. Tests use the stored final weights.

1. For each site, increase the two-hit probability for people under 12 pixels
   high while preserving or increasing the single-position hit rate in the
   very same seed. Match one-to-one at IoU ≥ 0.5 after the 500-box frame cap.
2. Maintain mean small AP at both sites and overall. Also maintain the pooled
   mean count of small matches at a ceiling of 16 unmatched predictions over
   32 images. The threshold is fitted separately per model and phase on these
   development images. Small AP is by area, below 1,024 square pixels.
3. On the controlled crops, require the same paired and single-position
   conditions as in the first test at heights 8 and 16 for each site.
   The score-selected box comes from the same 3 × 3 neighborhood as Pilot 12.

[Full-frame validation](full13.py) evaluates 32 full 4K images at each of
the original 16 shifts, with no merging across positions. A separate replay
at zero shift measures dense overlap, top 100 per window, NMS and top 500
per frame with the 32 translated-label controls. [Local validation](local13.py)
reconstructs the same 67 tracks and 536 rasters as Pilot 12 and retains all
logits. Logit disagreement above 0.0001 for the extra full-stride translation
warns, and above 0.001 invalidates the run.

## Results

The new loss failed the decision rule. In each location only one of three
pairs improved two-hit probability on the full frame without sacrificing
the single-position rate. There were 44 short labels at Lakeside and 83
at Residential. Each row below averages the three seeds. The first six
metrics concern people with height below 12 pixels among the top 500
per frame. AP and matches at the error limit concern objects with area
below 1,024 square pixels.

| Full-frame metric | Paired control | Consistency |
| --- | ---: | ---: |
| Single-position match | 9.63% | 8.38% |
| Two matches at different positions | 5.70% | 5.33% |
| One hit and one miss | 7.86% | 6.10% |
| Missed at every position, out of 127 | 98.67 | 103.67 |
| Found at every position, out of 127 | 1.67 | 2.00 |
| Mean short matches per 32 frames | 12.23 | 10.65 |
| Small AP, points out of 100 | 0.0583 | 0.0818 |
| Small matches at the pooled error limit | 0.42 | 0.19 |

The mean small AP increase came from one seed on the combined sample.
Small AP decreased in all three pairs at Lakeside and increased in all
three at Residential. In the original position the mean number of short
labels covered by any dense proposal fell from 45.33 to 38.67. Mean
overlap counts on translated labels fell from 15.10 to 13.67. After the
100-per-window cut the corresponding real counts were 16.00 and 16.33.
Raw overlaps can be incidental.

| Local two-hit probability | Pilot 11 baseline | Paired control | Consistency |
| --- | ---: | ---: | ---: |
| 8 pixels | 13.62% | 11.80% | 11.08% |
| 16 pixels | 31.58% | 22.38% | 29.62% |

The local 16-pixel criterion passed at both sites. At eight pixels all
three pairs failed at Lakeside and passed at Residential. On the full
frames without translation, Pilot 11 averaged 12.67 short matches,
compared with 11.33 in the paired control and 11.00 under consistency.
The Pilot 11 reference used six independently sampled crops per update.
Its comparison with the new sampler is descriptive. Only the two new
arms share identical batches. On these results we keep the earlier
one-pass reference and do not adopt the new loss.

## Reproduce

Use the Pilot 12 CPU environment, private UAVid directory `DATA` and
original mask root `MASKS`. Pick a fresh `OUT` outside the checkout.
The collector requires the same validation pixels as Pilot 12.
Training, full-frame evaluation and local evaluation run in separate
processes. The comparison verifies hashes and recomputes summaries.

```bash
set -eu
export PYTHONPATH="$PWD/src:$PWD"
for seed in 42 17 91; do
  for method in control consistent; do
    name="$method-$seed"
    python -m benchmarks.train13 --dataset "$DATA" --seed "$seed" \
      --method "$method" --output "$OUT/models/$name"
    python -m benchmarks.full13 --dataset "$DATA" --model "$OUT/models/$name" \
      --threads 2 --output "$OUT/full/$name"
  done
done
python -m benchmarks.local13 --dataset "$DATA" --masks "$MASKS" \
  --models "$OUT/models" --output "$OUT/local"
python -m benchmarks.compare13 --dataset "$DATA" --models "$OUT/models" \
  --full "$OUT/full" --local "$OUT/local" --output "$OUT/analysis"
```
