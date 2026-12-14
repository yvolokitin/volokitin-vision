# Pilot 31 · Detail and ranking

## Status

The Mac study compares H2-DETR-S with VV under a three-input budget.
A separate [21-job station protocol](protocol31.md) tests RGB detail,
assignment stride and coverage on native 4K and 8K frames.
[All 21 CUDA jobs were verified](cuda31.md). Smaller RF windows improved
proposal coverage on UAVid. Neither detector reliably recovered people
under 12 pixels tall at the false-positive ceiling. Keep the public defaults.

## Mac · VisDrone DET validation

Reuse [the H2-DETR-S VisDrone control and VV Vote](pilot21.md) privately,
including the frozen seed-42 Vote head. Each of the 548 frames gets
a 640² overview. The four candidate corners span 9/16 of each original
dimension, rounded up. The density control selects two windows by summing
`score / (1 + (s/32)^2)` for overview box centres in each window.
Here `s` is the square root of the predicted area in the 640² overview.
Centres in the overlap can contribute to both sums. There is no label
access at selection time.

Two 2,753-parameter MLP policies used the same overview statistics and
1,024 training images. The first target counted per-corner incremental
matches across IoU thresholds with a penalty of 0.1 per false positive,
normalised by class frequency within the image. The exploratory follow-up
used per-image AP instead. Both used 1,000 AdamW steps, batch 64, seeds
42, 17, 91. No seed selection. The two policy means were 32.081 and
34.183 AP. Both fell short of the density control.

| Method | Inputs | AP | Pedestrian AP | Live p95 ms |
|---|---:|---:|---:|---:|
| H2 overview | 1 | 30.985 | 26.295 | 32.26 |
| Best fixed pair plus overview and Vote | 3 | 34.777 | 32.207 | — |
| Density and NMS | 3 | 34.669 | 32.106 | 76.56 |
| Density and Vote | 3 | 35.285 | 32.951 | 83.89 |
| All views and NMS | 5 | 35.159 | 32.972 | — |
| All views and Vote | 5 | 36.048 | 34.126 | 90.07 |

Use the [VisDrone DET evaluator](vismetric17.md) on all ten classes.
The table reports replay AP points. A fresh M4 Max MPS FP32 pass over
six methods, 3,288 decoded RGB requests, matched replay AP within 0.00017
points. Three warm-ups per method, one measured request per image and
method in shuffled order. The three-view method requires two sequential
batches, while all five fixed views can be processed together. Concurrent
CPU work and a single observation per method and frame limit latency
interpretation.

For density, paired resampling over 75 groups with 500 draws gave a
Vote gain over NMS of 0.616 AP points, descriptive 95% interval
[0.515, 0.723]. Excluding groups shared with training left 520 frames
and a gain of 0.601. The comparison to all five views with NMS gave
+0.126 [−0.099, 0.370]. The best fixed pair was chosen on validation.
An independent C replay checked all 30 variants and the fresh predictions.
The data were already used in development. Additional independent
detectors and held-out scenes remain necessary.

At a retrospective ceiling of 274 pedestrian false positives the
density/Vote combination found 14 of 543 pedestrians under 12 pixels
tall. Its full returned detections matched 312 of these pedestrians.
This motivates examining score calibration and missed proposals separately.

An exploratory five-fold group split excluded overlapping training
prefixes, leaving 520 frames. The original cross-fitted calibration
exceeded the evaluation ceiling at 317 false positives versus 260 allowed.
A follow-up halved the calibration allowance before applying thresholds
to different groups. Against unmodified scores with the same allowance,
the adaptive policy changed tiny pedestrian matches from 3 to 15 of 513,
overall matches from 2,711 to 2,743 and false positives from 184 to 173.
The 95% resampling interval for the overall match change spanned
−109.64 to +182.00. This result is sensitive to the groups and does not
establish preservation of overall quality. No defaults were changed.

The local RF-DETR 1024-window control on all 81 native development frames
gave 55.011 AP on 8K, 4.914 on UAVid and 21.685 on SeaDronesSee. Of 127
very short UAVid labels, 21 had a pre-merge candidate at IoU 0.50,
19 retained support after the cap and zero matched at the FP ceiling.
The H2 and RF measurements use different datasets and label spaces.

## Run the CUDA experiment

Build with `PYTHONPATH="$PWD/src:$PWD" python -m tools.pack31 --output "$OUT/VV-Pilot31.zip"`.
Keep the printed SHA-256 separately. Compare the digest before running a
trusted application on Linux. Use the existing Pilot 30 environment and
the intact `~/vv-pilot09/kit`. Allow at least 6 GiB free on the output disk.
The application reads `~/vv-datasets/VisDrone2019-DET-train.zip`. If absent,
it can fetch that archive into the new workspace over HTTPS using curl,
checking SHA-256 before extraction. No COCO or dependency download is needed.
Use `--offline` to disable this fallback. The RF jobs can proceed if the
VisDrone input fails. Keep any `PARTIAL` return for diagnosis.

```sh
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot31.zip
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot31.zip status
tail -f ~/vv-pilot31/run.log
```

The default start detaches after preflight. Wait for `Started PID`.
Only idle RTX 3090s are eligible, up to four. A single worker handles one
job on its assigned UUID. Existing GPU jobs are left alone. Check the
reported device indices. Use `--gpus 0,1,2,3` to require those physical
indices at start. The default tolerates unavailable cards. Each job has a
six-hour limit per attempt and one automatic retry. An identical restart
validates completed work, resumes [Lab](lab31.md) checkpoints and reuses
verified [RF](rf31.md) frame caches. Keep the application and existing
run directory in place. Use `--work` for a separate experiment and repeat
it on status queries. `check --cpu-check --offline` exercises the installed
dependencies and training data without starting the queue.

Return only `~/vv-pilot31/VV-Pilot31-results.zip`. Final boxes are always
included for completed jobs, with pre-merge evidence summaries for RF.
Check `receipt.json` for optional portable weights. Decode only after the
trusted verifier below has checked the kit and the complete return. The
decoder reads raw fixed-size tensors. No source from the result is run.

```sh
PYTHONPATH="$PWD/src:$PWD" python -m tools.verify31 \
  --kit "$KIT" --kit-sha256 "$EXPECTED" --results "$RESULT" --data "$DATA"
```

`DATA` is the Pilot 09 data directory. A complete return must match the
recorded runtime, training plan, paired hashes and geometry counts. The
verifier recomputes all post-cap metrics. It cannot attest the physical
GPU or reconstruct discarded proposals. Exit code 2 with JSON output
means a consistent partial return. Retry the original launch to finish.
A successful execution makes no claim of improved quality.
