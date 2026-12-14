# Pilot 22 · Paired uncertainty on VisDrone DET

[uncertainty22.py](uncertainty22.py) compares the learned post-NMS
refinement against weighted voting, NMS, the same network without peer
messages and the version that changes only the geometry. The [VisDrone
DET scoring rules](vismetric17.md) apply throughout. All differences are
points out of 100. Positive values favor cross-view refinement.

## Reproduce from the saved runs

The checkout and the package's NumPy and Pillow dependencies are sufficient.
The analysis reads existing local files. It does not import training code,
load model parameters, compile an extension or fetch data.

- `$DATA` contains `VisDrone2019-DET-train/annotations/*.txt` (only their
  names are used) and the original `VisDrone2019-DET-val/{images,annotations}`.
- `$M21` contains `val/manifest.json` and `eval/nms/`.
- `$M22/eval` contains `weighted` and the nine `single-<seed>`,
  `cross-<seed>`, `geometry-<seed>` runs with seeds 42, 17 and 91.
  Each evaluation folder must contain `predictions.jsonl` and `report.json`.
  Use the original files, preserving frame identities, row order and numbers.

```bash
python -m unittest discover -s tests -p test_uncertainty22.py
python -m benchmarks.uncertainty22 --root "$DATA" --pilot21 "$M21" \
    --pilot22 "$M22" --output "$RUN/paired-22.json"
```

Use a fresh output path. To check inputs with a shorter local run, add
`--draws 5`. The shorter run still computes every leave-one-out score.
Its five draws are insufficient to estimate tails. The standard run uses
2,000 replicates per subset with PCG64 seed 20261214. Progress goes to
stderr. The output includes hashes of the raw predictions and the complete
little-endian int32 matrix of cluster counts, both sets of group sizes,
point estimates and differences. It verifies source JPEG hashes, dimensions,
the matching validation manifest and prediction hashes, and the original
AP, AP50, AP75 and ten category APs within 10⁻¹⁰ points before reporting.

## Sampling unit and interpretation

1. Use the first underscore-separated token of the filename stem as a
   sequence proxy. Join sequences sharing byte-identical images, retaining
   both original annotations. In this validation release, tokens `0000022`
   and `0000023` share a JPEG. There are 75 groups across all 548 frames.
   A second analysis excludes every group with any token in the full
   training split. This leaves 520 frames in 51 groups.
2. Draw as many groups with replacement as are present in each subset.
   Include every frame of every selected group. All methods and seeds use
   the same group multiplicities. To match the original private calculation,
   an intervening set of draws for Pilot 21's 546-frame sensitivity subset
   advances the generator before the 520-frame analysis. A shortened run
   consumes the same 2,000 draws per subset and retains the requested prefix.
3. Compute each model's AP on the pooled resampled frames. Within a replicate
   subtract the control's AP from the corresponding cross AP, pairing the
   three seeds. For each fixed control, reuse its one AP for that replicate.
   Average the three differences **before** calculating the 2.5th and
   97.5th percentiles. The leave-one-out range reports the minimum and
   maximum changes after dropping one complete group at a time.
4. `tables.full` and `tables.exclude_all_training_prefix` contain the
   per-method means and the comparisons `cross-weighted`, `cross-nms`,
   `cross-single` and `cross-geometry`. For each metric, `delta` is the
   difference on that subset, `seeds` preserves 42, 17, 91 order,
   `percentile95` describes the clustered bootstrap, and `leave_one_out`
   reports the sensitivity range. Both human categories are retained.

These are exploratory intervals conditional on the three fitted pairs and
the observed groups. Token grouping cannot establish geographic independence.
Using the same validation split to develop successive methods, checking many
contrasts, or changing the training set can affect interpretation. These
intervals provide neither a guarantee for new cities nor a correction for
method selection. Official test results require a separate evaluation.

## Computation and cross-check

Matching is local to an image. Apply ignored-region filtering and the
500-response cap before storing ranked image-level outcomes. For each
draw, recompute the pooled ranks, class counts, number of images per class
and precision envelope. Repeated copies of an untied true positive have
nondecreasing precision, so the final copy determines the envelope for the
whole run. Repeated rows tied on score within one frame are copied as an
ordered block. This preserves even mixed true and false positives. Tests
compare against literal duplication of frames including ignored instances,
absent classes, tied scores and zero detections.

The reproducible implementation shares the project's NumPy matcher. The
independent local audit used a dense integral mask, a separate C matcher
and explicit true-positive ranks. That audit also checked training input
and checkpoint provenance. Both the five-draw check and the full 2,000-draw
NumPy run reproduced the corresponding resamples and all 962 numerical
table checks on the two validation subsets within 7 × 10⁻¹² points. The
private audit tools are unnecessary for running this analysis.
