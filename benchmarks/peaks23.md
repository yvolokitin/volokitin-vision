# Pilot 23 · Neighboring objects in VV Spatial

The [spatial head](../src/volokitin_vision/detectors/spatial_net.py)
trains a heatmap for each class. Two centers can occupy adjacent cells,
including when the trainer moves a conflicting center to a free cell.
The decoder keeps local maxima over 3×3 neighborhoods. For adjacent
centers of the same class it discards the lower logit even when the
decoded rectangles are disjoint. The [synthetic regression test](../tests/test_peaks23.py)
reproduces this with two 2×2 boxes and correct geometric predictions.

## Fixed comparison

[The runner](peaks23.py) reuses the saved [Pilot 17](vision17.py) detail
models on VisDrone2019-DET val. The three decoders consume each feature
map in one shared forward pass on CPU. Keep 100 candidates across classes
per 384×384 source block with 40 pixels of context. Rank by logit, clip to
the image, apply class-wise NMS above IoU 0.50 and retain at most 500 boxes.
The runner compares every baseline score, category and coordinate to the
original Pilot 17 list before it reports results.

| Decoder | Rule before the per-block limit |
| --- | --- |
| `peak` | Keep the local maximum in each 3×3 neighborhood within a class, including ties. |
| `geometry` | Allow a weaker neighbor only if every stronger neighbor of that class meets all three conditions below. |
| `none` | Rank all valid cells directly. |

The geometry exception requires both decoded box areas below 1,024
pixels², a Euclidean center distance of at least two source pixels and
IoU ≤ 0.10 before clipping. It never uses the labels. Thresholds were
set before comparing the alternatives. We knew the earlier Pilot 17
preview and had inspected center collisions in the annotations.

[VisDrone AP](vismetric17.md) is in points. The neighbor diagnostic uses
GT after ignored-region filtering. A pair requires equal classes, areas
below 1,024 pixels², pair IoU ≤ 0.50, centers inside the same source
block and cell indices at most one apart on each axis. Count each GT
involved in any such pair once. An object counts as found when matched
at IoU ≥ 0.50 in the retained list. A complete pair requires both objects
to be matched. The code cross-checks the match outcomes against the
evaluator and uses the same tie break.

The primary comparison is `geometry` minus `peak`. The rule requires a
positive mean AP change, AP gains in at least two of three paired seeds,
a nonnegative mean pedestrian AP change and a strictly positive mean
change in the number of neighboring objects found. The `none` arm is
a sensitivity check. The preview has no pass/fail decision. All data
are development data, with no independent test-set claim.

## Preview

The run uses seed 42, 1,200 updates, the first 256 training images and
64 validation images in stem order. The prefix lacks bus annotations.
All 149 neighboring labels belong to one or more of 78 pairs.

| Decoder | AP | AP50 | AP75 | AR500 | Pedestrian AP | Neighbor hits | Complete pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| peak | 1.02086 | 3.85234 | 0.12847 | 5.75133 | 3.51592 | 37 | 2 |
| geometry | 1.02086 | 3.85234 | 0.12847 | 5.75133 | 3.51592 | 37 | 2 |
| none | 0.95783 | 3.50732 | 0.13190 | 4.52362 | 3.54524 | 33 | 6 |

The geometry and peak lists were identical in all 64 frames. In a separate
post hoc replay the geometry rule added five eligible candidates to 794,056
local peaks. None of the five made its block's top 100.

A further diagnostic counted a neighboring label as covered when any box
overlapped it at IoU ≥ 0.50. It permitted a candidate to cover more than
one label, before ignored-region removal from the predictions. Even if
scores and classes could be assigned freely, the dense geometry from
3,934,800 valid cells covered only 88 of the 149 labels. After requiring
the right class and keeping 100 per block, coverage was 44 for peak and
geometry and 42 without peaks. After NMS and the frame cap it was 43 and
35 respectively. The actual one-to-one counts are lower.

## Full VisDrone validation

The three detail checkpoints each used 6,471 updates with batch size eight.
The evaluation retained 38,599 labels after ignored-region filtering. There
were 2,111 neighboring labels in 1,210 pairs. All counts below use the
same IoU ≥ 0.50 assignment. AP and AR use the toolkit's full IoU range.

| Seed | Decoder | AP | AP50 | AP75 | AR500 | Pedestrian AP | All hits | Neighbor hits | Complete pairs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | peak | 2.74869 | 7.95525 | 1.24898 | 11.00812 | 2.95498 | 15,515 | 352 | 2 |
| 42 | geometry | 2.74869 | 7.95525 | 1.24898 | 11.00812 | 2.95498 | 15,515 | 352 | 2 |
| 42 | none | 2.57778 | 7.34015 | 1.18194 | 8.55480 | 2.93005 | 13,367 | 378 | 54 |
| 17 | peak | 2.80721 | 8.11896 | 1.21439 | 10.75836 | 2.45536 | 15,599 | 316 | 1 |
| 17 | geometry | 2.80721 | 8.11896 | 1.21439 | 10.75836 | 2.45536 | 15,599 | 316 | 1 |
| 17 | none | 2.61045 | 7.37218 | 1.17502 | 8.23085 | 2.47278 | 13,217 | 358 | 62 |
| 91 | peak | 2.31273 | 7.02400 | 0.90210 | 10.07621 | 2.33213 | 14,711 | 350 | 3 |
| 91 | geometry | 2.31273 | 7.02400 | 0.90210 | 10.07621 | 2.33213 | 14,711 | 350 | 3 |
| 91 | none | 2.16050 | 6.41460 | 0.86707 | 7.88400 | 2.33888 | 12,653 | 372 | 54 |

**The geometry exception failed the decision rule.** It changed only six
of the 1,644 lists across the three seeds. Mean AP changed by −2.76 × 10⁻⁸
points, pedestrian AP by −3.43 × 10⁻⁸ and the number of neighbor hits
stayed constant in every pair. One seed had a positive AP change smaller
than 0.000001 points.

Removing the local filter increased the mean number of neighbor hits by
30 and complete pairs by 54.67, but cost 2,196 hits across all objects.
Average AP fell from 2.62288 to 2.44958 and AR500 fell by 2.39102 points.
Retain the original decoder. A follow-up could test whether distinct
localization hypotheses per cell improve close-pair recall while preserving
coverage with the fixed budget. These results establish neither the effect
of retraining nor the benefit of that future design.

The original 1,644 lists matched exactly. Replaying all saved lists
reproduced both CSVs and the decision byte for byte. A separate local
implementation using scalar IoU, all GT pairs and greedy matching after
the same ignored-region filter independently reproduced all class, crowd
and pair counts.

## Reproduction

Use a source checkout with the `detail` extra on CPU, the original
VisDrone splits and separate Pilot 17 folders for preview and full runs.
Set `DATA` to the directory containing `VisDrone2019-DET-train` and
`VisDrone2019-DET-val`. Set `MODELS` to the folder containing the Pilot 17
`detail-42`, `detail-17` and `detail-91` directories with their `fit`
and `eval` artifacts. Each command requires a fresh output directory.

```sh
export PYTHONPATH="$PWD/src:$PWD"
python -m unittest discover -s tests -p test_peaks23.py
python -m benchmarks.peaks23 --root "$DATA" --models "$MODELS" --output "$RUN"
python -m benchmarks.peaks23 --root "$DATA" --models "$MODELS" \
  --records "$RUN" --output "$REPLAY"
```

For the preview use the 256/64 prefix and corresponding `detail-42`
directory, adding `--preview` to both invocations. Each per-seed report
retains the input identities, checkpoint digest, original and revised
prediction digests, per-class scores and neighbor counts. The compressed
JSON Lines contain all three final lists, in image order. The `--records`
pass checks the data and model identities, compares the baseline against
the original output and recomputes all scores. It requires the same
source version. Compare `scores.csv`, `pairs.csv` and `decision.json`
between the two runs.
