# Pilots 14–16 · Where small people disappear

These are development experiments on five UAVid training frames and the
same 32 3840 × 2160 validation frames used in [Pilot 11](pilot11.md).
There are 407 labels, 406 with area below 1,024 original pixels², and
127 shorter than 12 pixels. They come from two locations. Separate the
[translated-label controls](pilot10.md) from true matches. The controls
measure accidental overlap when the prediction density changes.

## 14 and 15 · Changing the detector

Use the original six independently sampled 160-pixel crops at each of
3,000 steps, with seeds 42, 17 and 91. Preserve one feature extraction
pass. Verify the input hashes against the original training histories.
All three full-frame reference outputs exactly matched Pilot 11. Use 384
pixels of core and 32 of context on each side, batches of four, 100
candidates per window and up to 500 after suppression. Test the denser
output with a 20-channel head. The control pools four predictions at
stride 4. The treatment assigns them to four distinct centers via pixel
shuffle at stride 2. Compare context separately, with the original head.
The local control uses the same gated convolutions. The pyramid pools by
two and upsamples before adding the result to the original features.

| Method | Parameters | Small AP | Short hits in top 500 | Small TP at ≤16 FP |
|---|---:|---:|---:|---:|
| Original | 46,376 | 0.0804 | 12.67 | 0.67 |
| Four pooled predictions | 46,772 | 0.0856 | 13.67 | 0.67 |
| Four distinct centers | 46,772 | 0.0651 | 15.00 | 0.00 |
| Local context | 48,741 | 0.0570 | 9.67 | 0.67 |
| Pyramid context | 48,741 | 0.0943 | 9.33 | 0.67 |

AP is in points out of 100 at IoU 0.50 to 0.95. All values are averages over
three fits. In each comparison require a small AP gain on both sites within
two or more pairs and preserve overall small AP, short matches and matches
at the error budget against both controls. Thresholds for the budget are
chosen on the same development sample.

* **Reject the dense head.** Before pruning, short labels with any candidate
  at IoU ≥ 0.50 rose from 38.0 to 49.67 against the pooled control. Mean
  coverage of horizontally translated labels also rose from 14.25 to
  21.40. Only one pair improved AP on both sites.
* **Reject the context change.** The AP condition passed, but short hits
  declined. Keep the original detector as the reference for routing.

## 16 · Changing the work per frame

A ridge regressor fit to training data predicts the log of one plus the
number of small centers in a block. It uses color, contrast, gradients and
texture sampled every eight pixels. Pick 15 of 60 blocks. The uniform
comparison spreads the same number over the flattened grid. A label-based
ranking could cover all 406 centers. Coverage of a center does not imply
a correct detection. Each measurement includes the selector and only
constructs the selected blocks. The full route reproduced every original
prediction in all 96 frame evaluations.

| Route | Small centers | Small AP | Short hits | Small TP at ≤16 FP | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|
| Full | 406 | 0.0804 | 12.67 | 0.67 | 343 / 382 |
| Uniform | 168 | 0.0461 | 5.00 | 0.67 | 88 / 96 |
| Image features | 32 | 0.0074 | 0 | 0 | 95 / 112 |

**Reject routing.** Lower p95 was the only passing check. The regressor lost
AP at both sites and missed the 95% retention target at the error budget.
Timings on M4 Max CPU start with decoded RGB, after a warm-up. These means
of three runs reflect concurrent activity. Do not compare absolute times
across pilots or extrapolate them to CUDA.

## Reproduction

Use a source checkout with the detail extra. Set `DATA` to the Pilot 09
UAVid dataset with group IDs, `REF` to the prefix of the Pilot 11 models
(append `-42` to get one run directory), and `OUT` to a fresh root.

```bash
export PYTHONPATH=src
for seed in 42 17 91; do
  python -m benchmarks.full14 --dataset "$DATA" --model "$REF-$seed" --output "$OUT/full/baseline-$seed"
  for name in coarse dense local pyramid; do
    case "$name" in
      coarse|dense) head="$name"; context=off ;;
      local|pyramid) head=original; context="$name" ;;
    esac
    python -m benchmarks.train14 --dataset "$DATA" --head "$head" --context "$context" --seed "$seed" --steps 3000 --output "$OUT/models/$name-$seed"
    python -m benchmarks.full14 --dataset "$DATA" --model "$OUT/models/$name-$seed" --output "$OUT/full/$name-$seed"
  done
done
python -m benchmarks.compare14 --prefixes "$OUT/full/baseline" "$OUT/full/coarse" "$OUT/full/dense" --output "$OUT/check14"
python -m benchmarks.compare14 --prefixes "$OUT/full/baseline" "$OUT/full/local" "$OUT/full/pyramid" --output "$OUT/check15"
python -m benchmarks.route16 --dataset "$DATA" --prefix "$REF" --output "$OUT/check16"
```
