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
