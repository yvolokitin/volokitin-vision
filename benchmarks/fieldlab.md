# VV Field Lab · R50 continuation on four RTX 3090s

The selected VV Field R50 checkpoint has 9,564,541 parameters, ten VisDrone
classes, and 32,000 training steps on the Mac. Its ResNet-50 stem and stages
started from ImageNet. The detector includes three direct heads, subpixel
detail, a deeper context branch and bottom-up feedback. Field Lab runs the
same deployed network with a search over its training architecture, objective,
optimizer and sample policy. All source hashes and decisions are in the
[protocol](../tools/fieldlab_bundle.py). No detector weights or packages are
downloaded. A matching local PyTorch, torchvision, Pillow and NumPy installation
is required. The kit includes a fixed Volokitin Vision wheel's Python sources.

## Verified results

The four RTX 3090s finished **214/214 jobs** in 13 h 45 min between the
first start and last finish. The 208 training jobs used 3,047,424 optimizer
updates in total. Two pooling jobs and four confirmation jobs followed.
The selected network averages the four final EMA states of configuration
`f039` in weight space. It runs **one** 9,564,541-parameter network per
view. Each of the four final fits started at step 32,000 and added 98,304
updates. The deployed checkpoint records step 130,304.

| VisDrone DET val2019 · 548 frames | AP | AP50 | AP75 | AR500 | Macro AP | Pedestrian AP | AP on 520 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source, native scale | 29.72 | 53.73 | 28.39 | 46.42 | 28.72 | 29.62 | 29.47 |
| Lab R50, native scale | **33.61** | 59.47 | 32.59 | 49.29 | 32.89 | 32.88 | 33.35 |
| Source, three scales | 33.94 | 58.64 | 33.71 | 50.26 | 32.93 | 35.18 | 33.68 |
| Lab R50, three scales | **38.04** | 64.41 | 38.34 | 53.10 | 37.49 | 37.90 | 37.79 |

Both use the same decoder, a 500-box limit and the same 12-bit transport
round trip before FP32 inference. Quality mode uses 1×, 1.4× and 1.9×.
The [per-class results](fieldlab-classes.csv) improve for all ten classes
in both modes. The full-set gain in quality mode ranges from 1.59 points
on car to 7.43 on bus. [All confirmation metrics](fieldlab-confirm.csv)
include both the official split and the 520 frames without shared train
prefixes. The latter retain one pair of byte-identical JPEGs.

| Paired change in AP | All 548, 76 prefixes | 520 frames, 52 prefixes |
|---|---:|---:|
| Native scale | +3.89 [+3.56, +4.19] | +3.88 [+3.55, +4.21] |
| Three scales | +4.10 [+3.80, +4.42] | +4.11 [+3.80, +4.45] |

The [intervals](fieldlab-intervals.csv) use 2,000 paired bootstrap draws
of sequence prefixes per split, with replacement and seed 20261215.
Each draw gives all frames from a prefix the same multiplicity and uses
the [weighted VisDrone estimator](field32_uncertainty.py) for each side.
Both point differences were positive in every draw on each split.
These 95% percentile intervals reflect scene mix with fixed weights.
The 520 frames are a subset of the 548. Prefixes can share locations.
These results cannot establish performance on COCO or on unseen domains.

### What the search found

The winner placed **19th of 144** on panel A, second of 36 on B and first
of eight on C after averaging three seeds. It used the plain head, 512
crops, balanced sampling, the center-distance loss option, a peak learning
rate of 0.00036 and a trunk multiplier of 0.28. On D its four individual
selection scores ranged from 30.16 to 30.29. Averaging the weights raised
the score to 30.83 versus 28.35 for the source. These are selection scores
on 105 frames. The table above reports validation AP separately.

The [factor means](fieldlab-screen.csv) cover the complete 144-way grid
at 6,144 updates on A. The 512 crop setting averaged 28.56 AP versus
28.37 at 384, with different pixels and crop counts. Balanced sampling
averaged 28.53 versus 28.46 for standard and 28.40 for tiny-focused
sampling. The three training branch means were within 0.03 AP. The
final gain combines additional training, recipe selection and averaging.
No single factor can be credited with four AP points.

### People at native resolution on RTX 3090

The deployed VisDrone model projects its pedestrian and people rows to
one category for this separate diagnostic. It was never selected using
these 81 frames. Counts use score > 0.25 and IoU ≥ 0.50.

| Split | Mode | Source AP | Lab AP | Lab TP / FP / FN | Lab FPS | p95 ms |
|---|---|---:|---:|---:|---:|---:|
| UAVid 4K | Fast | 6.86 | 6.55 | 153 / 215 / 254 | 3.46 | 292 |
| SeaDronesSee 4K | Fast | 6.75 | 6.14 | 66 / 275 / 106 | 3.47 | 294 |
| 8K | Fast | 47.27 | 47.50 | 159 / 48 / 33 | 1.07 | 936 |
| UAVid 4K | Quality | 6.94 | 6.89 | 184 / 385 / 223 | 0.49 | 2,062 |
| SeaDronesSee 4K | Quality | 6.17 | 5.62 | 80 / 787 / 92 | 0.49 | 2,066 |
| 8K | Quality | 46.87 | 47.69 | 167 / 129 / 25 | 0.13 | 7,452 |

The [raw timing summary](fieldlab-native.csv) comes from one synchronized
inference per decoded frame after one warm-up per split on each GPU.
FPS is the reciprocal of mean frame time. p95 uses linear interpolation.
Only four 8K images were available. Each confirmation job used one GPU,
with other jobs running concurrently. Network inference, tiling, merging
and conversion to detections are timed. Loading images and scoring are
excluded. The VisDrone job duration includes image I/O and scoring, so it
is unsuitable for the same FPS calculation. CUDA 12.6 and PyTorch
2.14.1+cu126 were reported by the station.

The VisDrone gain comes with more false positives at native resolution.
For example, the three-view setting on 8K found three more people than
the source but added 34 false detections. See the [separately trained
person models](field32-native.csv) for deployment alternatives.

### Verification record

| Artifact | SHA-256 |
|---|---|
| Input application | `0a91a1c5aed286d6afa6e8564712516681d4be28bf12438c4fa62aff002bbd31` |
| Returned results | `85000380bc1dcdba73d0a9c8b7d414e968ebe0babb40831670351a652e85f308` |
| Returned model | `bb7500d94cb5471b4001ff6e11905a0e65fd097021b6e756221514f659cbddf7` |
| Selected packed weights | `2d997b8ab1c1aeebd1e7a1b1b2ddcd38c115a4aa037a6fcbf3790591c608c3a7` |

The frozen verifier reproduced the promotion order, checked the full
schedule, and replayed the six panel D and four final prediction streams
against the original labels. All four native runs were also rescored.
Earlier screening, refinement and repeat scores come from the job
reports. The [214 job records](fieldlab-search.csv) flag each replayed
stream. The verifier compared the returned application code to the local
input kit. The restored person checkpoint and the application returned
identical detections on one original 8K frame in separate CPU processes.

### Local inference follow-up

We ran the selected 12-bit transport payload again on all 548 frames
with the Mac MPS backend in FP32. We reused its weights for two additional
exploratory settings. These were chosen after the station results were
known. They do not change the selection or the returned application.

| Mac inference | AP | AP50 | AP75 | AP on 520 |
|---|---:|---:|---:|---:|
| Original fast | 33.61 | 59.46 | 32.60 | 33.35 |
| Original quality | 38.04 | 64.41 | 38.34 | 37.80 |
| Quality with consensus | **38.30** | **64.92** | **38.55** | **38.05** |
| Consensus with three additional mirrors | 37.26 | 61.91 | 38.39 | 36.99 |

For replication, restore the ten-class quality export and leave all
decoder parameters fixed. Use `views=[[1,0],[1.4,0],[1.9,0]]` for the
quality run and the first view alone for fast. In the last two rows
add `consensus="soft-v1"` to the quality recipe. In the last row append
`[[1,1],[1.4,1],[1.9,1]]` to the views. Run
[`fieldlab_eval.evaluate`](fieldlab_eval.py) on the original validation
set and [score the 520 subset](fieldlab_data.py) from the resulting wire
predictions. We reused identical view proposals across recipes and
checked their combined output against direct inference on the first
image. [All scores and digests](fieldlab-mps.csv) use the same coordinates
and class-aware 500-box budget as the RTX run.

## Fixed inputs

| Artifact | SHA-256 |
|---|---|
| Step 32,000 | `d9dc2c20e119fb3165ae153a9c8513d375ea105062aef1fe7481aea85b54685b` |
| Mac decoder recipes | `751f9b368c31ee9aa0130f01d9c0be9f5d7fe6e40728c2071511727c54d43b9c` |
| 0.4.0a1 wheel | `a9d8b4030a7b17faf61f2933cc19a2ed3bbaf62977326e707e6c7ba74d3a2f5e` |

The [12-bit codec](../tools/pack_field32.py) quantizes convolution kernels
per output channel and restores FP32 weights before use. All continuations
share exactly the same decoded starting state. The embedded fast recipe
uses one unflipped view at scale 1.0, NMS IoU 0.52, quality exponent 1,
vote IoU 0.65 and vote exponent 3. The quality recipe adds unflipped views
at scales 1.4 and 1.9. Only the fast recipe participates in selection.

## Separation of training, selection and assessment

The [split](fieldlab_data.py) reproduces the original ordered list of 5,973
training frames. Of them, 286 shared a filename prefix with validation.
Those are excluded from all continuation updates. There are 5,687 eligible
training frames. The original weights still carry the history of the first fit.

All ten prefixes held out of the parent training run stay excluded from
optimization. Within those 498 held-out images we remove prefixes shared
with validation and exclude the first 30 hash-ordered frames per prefix,
reserving earlier checkpoint, decoder and calibration work. Only two
prefixes have remaining frames. Each of four mutually image-disjoint
panels includes both of them. Filename groups recur across panels.
Each panel has all ten classes. Duplicate JPEGs cannot cross between the
selection images, the parent training pool and official validation. These
are development panels with limited scene diversity.

The deployment choice is locked to disk before extraction and scoring
of official validation in the search. Final assessment uses all 548
VisDrone validation frames and reports a separate score on the 520
frames from 52 prefixes absent from the entire original train archive.
It also evaluates person detection on all 81 Pilot 09 frames. Those
external cohorts were used in previous project experiments. Their scores
never determine the promotion, chosen model, thresholds or recipes here.

## 214 jobs, including 208 continuation fits

| Stage | Candidates | Seeds | Updates per fit | Evaluation |
|---|---:|---|---:|---|
| Screen | 144 | 42 | 6,144 | A, 88 frames |
| Refine | 36 | 42 | 16,384 | B, 96 frames |
| Repeat | 8 | 42, 17, 91 | 49,152 | C, 96 frames |
| Extend | 1 | 42, 17, 91, 73 | 98,304 | D, 105 frames |
| Pool | EMA mean and original control | — | — | D, 105 frames |
| Confirm | Original and selected, fast and quality | — | — | 548 and 81 frames |

Each new fit restarts independently from the warm weights. Different seeds
control data order and augmentation. Every stage waits for all its jobs.
The criterion in points is 0.65 × VisDrone DET AP + 0.20 × unweighted
mean per-class AP + 0.15 × DET AP75. Average the criterion across seeds in
the repeat stage. Ties go to the lexically earlier identifier. Training
budgets total 3,047,424 updates. At a sustained ten updates per second per
GPU on four idle cards the training arithmetic alone gives 21.16 hours.
Real throughput varies with the selected configuration and host resources.
Evaluation, retries, setup and GPU waits are additional.

The three training architectures share identical initial outputs.
The [training code](fieldlab_train.py) adds zero-initialized parallel filters
ahead of shared batch normalization in ten context, fusion and head layers.
The center variant adds a 1×1 convolution and the axial variant adds 1×3
and 3×1 convolutions. Each extra kernel is added to the relevant entries of
the original 3×3 weights before scoring. This exact linear transformation
leaves the inference graph and output vocabulary unchanged.

| Search factor | Choices |
|---|---|
| Training branches | Plain, center, axial |
| Crop budget | 12 × 384² or 8 × 512² pixels from four frames per update |
| Sampling | Standard, class-balanced, tiny-object focus |
| Peak head learning rate | 0.00012 or 0.00036 |
| Trunk multiplier | 0.08 or 0.28 |
| Loss | Original aligned loss or higher positive floor plus normalized center distance |

The balanced and tiny variants focus one crop on each of two selected
source frames per update. Tiny uses area below 1,024 pixels². The focused
pool requires a minor axis of at least two pixels and aspect ratio at
most 16. All original annotations remain available to ordinary supervision.
The stem is frozen. AdamW uses weight decay 0.01, warmup and cosine decay.
Training uses CUDA BF16 autocast on the network, FP32 loss and EMA snapshots.
Batch order is reproducible on resume. CUDA hardware may introduce
numerical differences. Every 1,024 updates a complete private checkpoint
is committed atomically. The permanent model.pt stores the folded FP32
state and can be reopened through the ordinary Field adapter.

On panel D each of the four continuations, the mean of their folded
FP32 EMA states and the parent are all evaluated **after** 12-bit transport.
Batch counters in the mean use the maximum. The highest-scoring continuation
or mean is the fixed deployment candidate. The original model is a separate
control. An explicit flag records whether the candidate led on D. Even a
negative outcome is returned and cannot trigger a new selection on the
four confirm results.

## Reading a running search

The `report.metrics` object of each finished job in `jobs/*/job.json`
contains AP, AP50, AP75 and macro AP. Only read entries with a matching
`complete.json`. A loss sampled from an ongoing worker gives no validation
score. The ranking criterion combines three metrics and can select a
different leader from AP alone.

The following reference measurements use the actual shipped 12-bit parent
on CPU, the fast recipe and exact wire format of the job evaluator, on the
same development panels. Use the reference for the current stage only.
The ranking formula is evaluated before rounding.

| Stage | Frames | AP | AP50 | AP75 | Macro AP | Ranking score |
|---|---:|---:|---:|---:|---:|---:|
| Screen A | 88 | 28.412 | 49.709 | 27.948 | 24.161 | 27.492 |
| Refine B | 96 | 30.439 | 53.789 | 29.761 | 26.263 | 29.502 |
| Repeat C | 96 | 28.181 | 50.579 | 27.451 | 25.089 | 27.453 |

Separately, the Mac Context continuation in FP32 scored 28.889 AP and
28.058 ranking points on panel A at native scale. This comparison checks
the size of an observed change. It does not participate in the locked
selection. CPU and CUDA can differ numerically. These small panels share
recording prefixes. Final confirmation still requires the separate 548
validation frames and the 81 native person images.

## Execution

Build locally with the three artifacts listed above.

```bash
PYTHONPATH="$PWD/src:$PWD" python -m tools.pack_fieldlab \
  --checkpoint "$CHECKPOINT" --recipe "$RECIPE" --wheel "$WHEEL" \
  --output "$OUT/VV-Field-Lab.zip"
```

Check the published application digest independently before execution.
The original Pilot 09 manifest and validation sets must be in
`~/vv-pilot09/kit`. Reserve 18 GiB of free disk space. VisDrone train and
val ZIPs are reused from `~/vv-datasets`, `~/vv-datasets/raw`, the Lab
workspace or previous workstation runs. Missing archives may be fetched
over HTTPS and must match fixed hashes. Supply `--offline` to forbid
network access entirely. All workers run offline in isolated processes.

```bash
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Field-Lab.zip
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Field-Lab.zip status
tail -f ~/vv-field-lab/run.log
```

On Linux the default command detaches after actual optimizer recovery,
folding, codec and detection probes on up to four idle RTX 3090 cards.
Wait for the PID before disconnecting. No other GPU processes are stopped.
Inspect `~/vv-field-lab/jobs/NAME/worker.log` and `progress.json`.
Status extrapolates only the current training stage from measured rates.
A worker retries once. Repeat the same start command after an interruption
or a partial run. Preserve the kit, environment, driver and full workspace.
An unavailable validation set can be supplied before resuming the last
stage. Use `check --cpu-check --offline` to exercise dependencies and
both dataset indices without starting a production search. A check may
extract validation for file integrity. Its labels are never used by the
training or promotion code.

## Evidence and model handoff

The [evaluator](fieldlab_eval.py) applies the shipping FP32 decoder and
scores the transmitted boxes. VisDrone coordinates use sixteenths of
a source pixel and scores use FP32. The native person projection merges
pedestrian and people and uses the Pilot 31 evidence format and score
protocol. Each native domain gets one full-frame warmup. Timing includes
inference and CPU box handling between CUDA synchronizations, excluding
file decode. GPU memory statistics are peaks observed by PyTorch.
Host contention and the small native 8K sample limit timing claims.

The primary `VV-Field-Lab-results.zip` contains all reports and as many
complete prediction sets as fit. The four final sets have priority over
the six panel D sets. If even the four final sets exceed 15 MiB, the
launcher also writes `VV-Field-Lab-control.zip` with the original quality
observations and prints its path. Every artifact individually fits the
15 MiB cap. The separate `VV-Field-Lab-model.zip` is the candidate itself.
Keep all raw model and prediction files on the station.

Verify with a trusted copy of the exact input ZIP on the receiving machine.

```bash
python -I "$APP" verify --kit-sha256 "$EXPECTED" --results "$RESULT" \
  --data "$PILOT09_DATA" --vis "$EXTRACTED_VISDRONE" --model "$CANDIDATE" > report.json
```

Supply `--control "$CONTROL"` for overflow, and `--local-jobs ~/vv-field-lab/jobs`
to re-score all retained trial observations on the station. The verifier
checks the selection graph and score arithmetic, then recomputes all
available final scores. It compares all executable bytes of the optional
deployment archive against the trusted local kit. No returned Python code
or model pickle is executed during verification. A successful receipt
cannot certify actual hardware or guarantee an improvement.

After checking the model's provenance and digest, run its trusted ZIP.

```bash
python -I "$CANDIDATE" predict "$IMAGE"
python -I "$CANDIDATE" predict "$IMAGE" --multiclass --quality
python -I "$CANDIDATE" train --multiclass --dataset "$COCO" --epochs 10 --output-dir "$NEW_RUN"
python -I "$CANDIDATE" predict "$IMAGE" --checkpoint "$NEW_RUN/model.pt"
```
