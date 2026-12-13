# Pilot 09 · Detail features and transfer on native frames

[Pilot 08](pilot08.md) found zero full-frame matches for the first prototype,
even on its training images. The first requirement here is to learn a single
frame and reproduce its detections from a checkpoint. The next question is
whether preserving individual pixel values helps on other locations. This is
a private development experiment. The public detector and defaults stay unchanged.

## Full-frame diagnostic

[CenterNet09](detail09_net.py) predicts object centers on a stride-four grid,
subcell offsets and bounded log sizes. The base path groups pooled pixels.
The detail path adds local deviations from the 2×2 means. Both variants share
initial values in common layers at each seed, crop sequences and optimization.
They differ in capacity (40,805 vs 46,277 parameters). A positive result would
still need a capacity-matched control. Anchors use training geometry only.

The [training probe](detail09.py) uses six 160-pixel crops per step, half
anchored to people. For evaluation it covers the entire image in 384-pixel
cores with 32 pixels of context, then ranks globally after NMS. The gate uses
the first positive training frame by ID, 500 steps, seed 42, and requires at
least one match at IoU ≥0.5 and score >0.25. Independent evaluation on the
same device must reproduce the per-frame predictions byte for byte.

Local CPU checks on an M4 Max gave these results. Small AP is in points
out of 100. Unmatched counts include potential gaps in the annotations.

| Frames | Variant | Steps | TP | Unmatched | FN | Small AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| One UAVid training frame | base | 500 | 23 | 5 | 0 | 97.73 |
| Same training frame | detail | 500 | 23 | 2 | 0 | 99.41 |
| UAVid validation | base | 3,000 | 19 | 2,827 | 388 | 0.038 |
| UAVid validation | detail | 3,000 | 42 | 2,212 | 365 | 0.102 |

Both gates passed. Generalization remains weak. Pilot 08's pretrained RF-DETR
Small grid at input 512 reached 2.84 points on the same small-object metric.
One initialization and two validation locations cannot establish superiority.
No claim about GPU performance follows from these CPU checks.

## Fixed workstation queue

The [supervisor](../tools/night09.py) creates 37 independent jobs in three phases.

1. Run [RF-DETR timing](reference09.py) alone on one GPU. Compare whole-2048,
   grid-512, grid-1024 and context-512 on 32 native 4K UAVid and four native 8K
   frames. Use ten warmups per mode and frame shape, followed by five shuffled
   repeats (80 warmups, 720 measured requests). Use repeat zero for counts.
   The synchronized timing includes the merged top 500 and excludes decoding.
   Keep the 8K results separate. All 40 small labels in that cohort come from
   a single clip. A memory retry invalidates this comparison.
2. Run the two gates. A failed gate skips that variant's nine dependent jobs.
3. Run up to four workers with one GPU per job. Evaluate the original COCO
   weights for both 4K domains and both RF input sizes. For seeds 17, 42, 91
   run these comparisons on UAVid and SeaDronesSee separately.
   - [RF-DETR transfer](transfer09.py) starts from Small COCO weights with a
     frozen backbone and new classifiers. Train for 16 epochs on five UAVid
     frames or three epochs on 58 swimmer frames. Use 1024-pixel windows,
     overlap 192, batch size four and input sizes 512 and 768. Evaluate each
     checkpoint in a fresh process on 32 or 45 full frames respectively.
   - Train paired base and detail variants for 500 and 3,000 steps on UAVid
     and 3,000 steps on swimmers. Repeat evaluation in a new process.

Report each seed, paired differences and dispersion. Separate small AP with
maxDets 500, counts at score >0.25 and the exploratory operating point at
0.5 unmatched predictions per frame. The latter threshold is computed on
the same development sample. Never pool swimmers and street scenes or
treat the training gate as validation. Interpret latency only within the
isolated first phase. Three seeds measure training variability on fixed data.
They do not supply independent locations for the [decision rule](decision.md).

## Private kit and verification

The source checkout includes only code. Use authorized local data and keep the
resulting ZIP private. Input directories must contain the reviewed grouped
COCO splits for `uav` and `sea`, `native8/valid`, the two provenance JSON
files and `SOURCES-RU.md`. The [builder](../tools/pack09.py) checks the cohorts,
144 unique decoded pixel digests, the original weights and solver wheel.
The kit embeds the VV source, RF-DETR Small checkpoint, torch-hungarian 0.1.0,
data, instructions and plan. It uses an existing Linux environment with CUDA
PyTorch, torchvision, RF-DETR 1.13.2 and dependencies. No pip step is needed.

```bash
PYTHONPATH=src python -m tools.pack09 --data "$DATA" --weights "$WEIGHTS" \
  --solver "$SOLVER_WHEEL" --notes "$NOTES" --output "$RUN/VV-Pilot09.zip"
```

On the workstation, copy the ZIP to the home directory and run the verified
interpreter. Wait for `Started PID` after the assignment check. The default
limit is eight hours per launch. Use `run` for foreground operation.

```bash
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot09.zip
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot09.zip status
```

An exclusive lock protects the run directory. To stop after active jobs,
create `~/vv-pilot09/STOP`. Remove that marker before resuming with the
original command. Valid completed jobs are reused. Interrupted jobs restart
from step zero. Use `pack` after a hard interruption to recover a snapshot.
Keep `~/vv-pilot09/jobs/*/fit/model.pt` on the station until analysis is complete.
Only transfer `~/vv-pilot09/VV-Pilot09-results.zip` back for verification.

```bash
python -m tools.verify09 --kit "$RUN/VV-Pilot09.zip" \
  --results "$RUN/VV-Pilot09-results.zip"
```

The [verifier](../tools/verify09.py) checks kit and output digests, plan,
receipts, frame identities, timing coverage and summary consistency. Exit
codes are 0 for complete, 2 for partial and 1 for invalid. Independently
recompute AP from the exported predictions before interpreting improvements.
The returned archive cannot validate the contents of weights left on the station.
