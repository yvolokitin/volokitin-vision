# Pilot 11 · Does predicting height help box regression?

[The previous spatial control](pilot10.md) found that 83 of 127 short people
lacked a qualifying box even before ranking. To isolate the effect of scale,
we kept the stride-four detail detector, training recipe, and one forward pass
per window. There are three experimental arms.

- **baseline** reproduces the Pilot 09 output. The additional projection is
  inactive.
- **aux** adds a classifier for height below 12 source pixels. Its binary
  cross-entropy contributes weight 0.25 at assigned positive cells only.
  It leaves the original regression formula intact.
- **scale** uses the same auxiliary loss and predicts a two-channel size
  correction d. Given the predicted probability p of a short person, the
  size input to the bounded transform is `s + (2p − 1)d`. This interpolates
  between `s − d` and `s + d`. The decoder uses the original confidence
  and center channels. Shared gradients can still change those estimates.

All three models start with the same parameters for each seed. The new
projection starts at zero. Preserving the original order of parameters
matters for floating-point reductions during gradient clipping. An initial
trial changed the order and diverged from the frozen baseline by update 100.
It was excluded before evaluation and all three models for that seed were
trained again. The corrected seed 42 baseline exactly reproduced all recorded
training losses, 44 original tensors and the original full-frame predictions.

## Fixed comparison

Use five training frames from UAVid Avenue, 3,000 updates with six crops per
update, and seeds 42, 17 and 91. Validation uses 32 full 3840 × 2160 images
from Lakeside and Residential, with 407 person labels. There are 127 labels
under 12 pixels high, 44 and 83 respectively. COCO small AP uses the separate
area cutoff of 1,024 square pixels and includes 406 labels. Hold the candidate
budget at 100 per window and 500 per full frame. Repeat the 32 horizontal
controls from Pilot 10.

For each short label take the cell containing the true center and average
the two absolute log ratios of predicted to labeled width and height. The
primary geometry statistic is the median of those errors, including missed
objects. Ground truth enters the diagnostic after prediction. Coverage is
a separate, nonexclusive overlap measure. Detection counts use one-to-one
matching at IoU ≥0.5.

The decision requires lower size error and higher small AP at both locations
against each control, with each comparison won for at least two of the three
paired seeds. The count of small matches at a pooled ceiling of 16 unmatched
predictions over 32 frames must hold or improve in at least two pairs against
each control. The cutoff is fitted to the same development sample. This is
a diagnostic, with one training site and two previously seen validation sites.

## Outcome

| Site | Seed | Baseline error | Auxiliary error | Scale error |
| --- | ---: | ---: | ---: | ---: |
| Lakeside | 42 | 0.294 | 0.314 | 0.310 |
| Lakeside | 17 | 0.296 | 0.284 | 0.256 |
| Lakeside | 91 | 0.290 | 0.313 | 0.328 |
| Residential | 42 | 0.725 | 0.691 | 0.500 |
| Residential | 17 | 0.530 | 0.618 | 0.813 |
| Residential | 91 | 0.575 | 0.564 | 0.849 |

The scale variant beat the baseline once at each site. Mean pooled small AP
in points out of 100 was 0.0804 for baseline, 0.0575 for aux and 0.0724
for scale. At the pooled error limit the original model matched 1, 0 and 1
small people. Both new variants matched zero in all runs. The decision is
to keep the baseline. This comparison does not change public inference.

Of 127 short labels, 41 had prior visual support. The remaining 86 are
ambiguous. In the supported subset scale improved on baseline for all three
seeds at Lakeside and two at Residential. That subset has only 15 and 26
short labels per site. Recomputing the median on all 41 supported figures
together leaves one win in three. The objects at the middle of the pooled
distribution can differ from those at the middle of each site's distribution.
This sensitivity analysis cannot replace the primary population. Only 27 of
127 short validation boxes and two of 60 short training boxes could be paired
unambiguously with a segmented human silhouette.

After the decision, we tested the classifier at annotated centers. Its ROC
AUC was 1.00 on the training data and 0.802, 0.718 and 0.780 on validation.
Forcing the endpoint corresponding to the true height group gave median
errors of 0.459, 0.702 and 0.635 on all 127 short labels, compared with
0.431, 0.566 and 0.572 using the learned mixture. Forcing endpoints also
changes the magnitude of the correction. This diagnostic alone cannot
identify the cause of the regression.

## Reproduce the nine runs

From the repository root with PyTorch and the project installed, use the
same private grouped UAVid data as Pilot 09. The training command only reads
the train split. Evaluation opens the saved model in a new process. Pick a
new output directory. No images, weights or prediction files belong in Git.

```bash
set -eu
export PYTHONPATH="$PWD/src:$PWD"
for seed in 42 17 91; do
  for method in baseline aux scale; do
    name="$method-$seed"
    python -m benchmarks.scale11 --locked --dataset "$DATA" \
      --method "$method" --seed "$seed" --output "$OUT/models/$name"
    python -m benchmarks.pilot11 --locked --dataset "$DATA" \
      --model "$OUT/models/$name" --output "$OUT/runs/$name"
  done
done
python -m benchmarks.compare11 --models "$OUT/models" --runs "$OUT/runs" \
  --output "$OUT/analysis"
```

[Training](scale11.py) records hashes of the initial state, every input
batch and target in sequence, and the final weights. [Evaluation](pilot11.py)
records the predictions, metrics, [per-label geometry](geometry11.py)
and probabilities at labeled centers. [The comparison](compare11.py)
checks the nine locked runs and emits `metrics.csv` and `decision.json`.
The exact frozen comparison requires matching input and output digests.
For separate experiments on another grouped person-only dataset, omit
`--locked` in the training and evaluation calls. The comparison command
is specific to these nine UAVid runs.
