# Songdo car profile on RTX 3090

These runs used the original `vv` detector code on one RTX 3090, RF-DETR
Small COCO and the same 175 Songdo train frames (6,212 car annotations)
as Pilot 03. They do not measure the multiclass backend, the person class
or 8K inference. [Data and attribution](../../DATASETS.md).

| Experiment | Candidate | Reference grid (ms) | Candidate (ms) | Ratio | Candidate TP / FP / FN |
| --- | --- | ---: | ---: | ---: | --- |
| 03 primary | Dynamic | 201.56 | 128.99 | 1.56× | 5840 / 4125 / 372 |
| 03 frozen25 | Pilot 02 | 203.04 | 128.86 | 1.58× | 5758 / 2658 / 454 |
| 03 validation80 | Peaks | 203.34 | 130.57 | 1.56× | 5688 / 2068 / 524 |
| 04b cross | `six_support_edge_thread` | 104.30 | 69.23 | 1.507× | 5765 / 2720 / 447 |
| 04c evaluation | `linear_small` | 94.71 | 62.40 | 1.518× | 5798 / 2601 / 414 |

**No tested RTX mode met the 2× goal.** Both 04 comparisons above had
zero frames at 2× or faster. Pilot 03 used batch one. Pilot 04b interleaved
the strict B=15 grid (5818 / 2684 / 394) with two B=8 alternatives. On this
device the six-window candidate lost 0.85 percentage points of recall
overall, 2.65 in park-canopy+tree-median and 4.30 in glass-terminal.
The aggregate hides failures of the two-point allowance in two groups.
In 04c, `area_grid` B=15 (5817 / 2695 / 395) won on validation and
`linear_small` used six 1344-pixel windows, stride 1248 and B=8.
It was an exploratory result on familiar frames. `linear_grid` and
`area_grid` produced identical detections in all 525 paired trials.

04c's native preprocessing showed an intermittent 15–20 ms penalty
early in the run that disappeared late. The apparent benefit from changing
the resize implementation requires a new controlled measurement. The
original logs lack driver and cuDNN versions, system load and enough
information to identify a cause. The original 04b result stores full
boxes only on repeat one and fingerprints on all three. 04c stores all
boxes. These trials measured RGB input to boxes, including CPU processing
and GPU synchronization, excluding decoding and scoring. Ratios divide
mean frame latencies. Pilot 03 measured each frame once per method.
Pilots 04b and 04c averaged three repeats of each frame before aggregation.

## Verify the originals without a GPU

[Provenance](provenance.json) gives the SHA-256 of each original kit,
result ZIP, package, launcher, benchmark source, detector, selector and
input manifest. The source maps for 04b and 04c match `code_sha256` in
the original result configurations. [04](04/bench.py), [04b](04b/bench.py),
[04c](04c/bench.py) and [the 04c input pipeline](04c/fast04c.py) preserve
the exact benchmark bytes. There is no 04 results ZIP in this audit.
The archive launchers depended on a specific machine's prior jobs and
environments. [The checkout launcher](../../tools/launch_rtx04.sh) uses
a fresh output directory and explicit paths instead.

From a checkout, supply the three original `VV-RTX*-results.zip` files
(03, 04b, 04c) and the frozen `pilot03/manifest.json` and `pilot03/split/split.json`
under `VV_DATA`. The optional `--mac` reads the archived raw MPS records.

```bash
python -m tools.audit_songdo --data "$VV_DATA" --mac
```

This reads archives as data, verifies checksums, compares the result
sources to the checkout, reads the 03 ratios and re-matches first-repeat
boxes for the two 04 comparisons above against the car annotations. It
checks fingerprints on all repeats and reports paired 95% percentile
intervals from 20,000 frame bootstrap draws. The 04b ratio interval is
[1.498, 1.515]. Only four scene groups contributed. Correlated frames,
reuse for development and one session per device limit these intervals.

## Stage or measure from the checkout

Use the [Pilot 03 inputs](../pilot03/README.md), indexed train JPEGs at
`$VV_DATA/songdo-v2/train/images`, `$VV_DATA/weights/rf-detr-small.pth`
and the original `$VV_DATA/VV-RTX03-results.zip` as the control. Keep
the selector at `$VV_DATA/pilot03/baseline02/runs/m4-selector108/selector.pt`.
Model files and private inputs stay outside Git. Staging alone verifies
source and input hashes, uses a private HOME layout and links the image
folder read-only by convention. The benchmark checks the selected JPEG
bytes before inference. Use fresh output names on every run.

```bash
python -m tools.stage04 rtx04c --data "$VV_DATA" --out "$VV_DATA/stage-04c"
```

For live measurements use Linux x86_64, CPython 3.12 and exactly one
available RTX 3090. Start in an isolated virtual environment. Set the
visible GPU to one allocated for this job. The launcher stages a new
copy itself and records system details, start/end GPU snapshots, stdout
and stderr alongside the benchmark files. Review the log for local
paths before sharing the resulting `results.zip`.

```bash
python -m pip install -r requirements-rtx03.txt
export CUDA_VISIBLE_DEVICES=0
bash tools/launch_rtx04.sh rtx04b "$VV_DATA/repeat-04b"
bash tools/launch_rtx04.sh rtx04c "$VV_DATA/repeat-04c"
```

These commands target the frozen historical code. The replacement
launcher was checked locally through staging. A new live CUDA run is pending.
