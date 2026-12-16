# Pilot 04 and 04b · VV-Car4K

| Study | Protocol | Parameters | Historical runbook |
| --- | --- | --- | --- |
| 04 | [Fallback grid and batch size](../protocol04.md) | [Config](../config04.json) | [Reproduction](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/experiments/reproduce04.md) |
| 04b | [Filter controls](../protocol04b.md) and [counterbalanced follow-up](../cross04b.md) | [Config](../config04b.json) and [candidate](candidate.json) | [Reproduction](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/experiments/reproduce04b.md) |

These experiments reused the 175 Pilot 03 evaluation frames. Pilot 04
changed the fallback grid for 65 weak-map frames. The B=1 count was
17 TP higher than Pilot 02. The paired frame bootstrap 95% interval was
[−16, +58] and 18.8% of draws gave a nonpositive difference. The data
do not establish a gain. The ratio to the strict 15-window grid fell
from 2.061× at B=1 to 1.851× at B=8.

Pilot 04b tested planning, weak support, edge rejection and CPU overlap.
The 4 px edge band was chosen after inspecting the same evaluation frames.
The six-window candidate was selected from 22 settings. Its CNN supports
weak detections. In the counterbalanced follow-up, the strict grid used
B=15 and `six_support_edge_thread` used B=8 on both devices.

| Device | Grid (ms) | Candidate (ms) | Speedup [95% interval] | Frames ≥2× | Candidate TP / FP / FN |
| --- | ---: | ---: | --- | ---: | --- |
| M4 Max | 170.27 | 81.93 | 2.078× [2.074, 2.083] | 174/175 | 5767 / 2718 / 445 |
| RTX 3090 | 104.30 | 69.23 | 1.507× [1.498, 1.515] | 0/175 | 5765 / 2720 / 447 |

**The 2× result is specific to one M4 Max session.** The MPS B=8 grid
shifted by 8.2% between sessions and B=15 latency rose about 23% from
the first to the last quarter of the interleaved run. The historic
`summary.csv` uses a grid measured in another series for the thread
rows. Use `cross/summary.csv` for the paired comparison. The intervals
above use 20,000 paired frame bootstrap samples within each session.
Across the four scene groups, the change in MPS recall ranged from
−3.85 to +3.16 percentage points. Recall fell by more than the allowed
two points in Glass terminal (−3.85) and Park / median (−2.65).
Across the 94 Park / median frames, the candidate detected 3,161 of
3,354 annotated car instances, compared with 3,250 for the grid.
The −2.12 percentage point change applies to the 145 frames pooled
after excluding Field / crossroads.

On RTX 3090, the earlier 03 comparisons gave 1.56–1.58× for Dynamic,
frozen Pilot 02 and Peaks. In the exploratory 04c comparison,
`linear_small` gave 1.518× against the fastest validation grid. The
two-point recall allowance failed in two of four groups for 04b on RTX.
See the [RTX results, SHA-256 records and runnable sources](../rtx/README.md)
for limitations and [the Pilot 03 overlap audit](../pilot03/README.md).
All measurements here concern car detection on Songdo train only.

## Check archived runs

Run these read-only checks from the repository root using the original
external run trees with raw records and inputs.

```bash
export BASE="$VV_DATA/pilot04/20261212T234025Z-m4"
B="$VV_DATA/pilot04b/20261213T095639Z-m4"
python tools/verify04.py --run "$BASE"
python tools/verify04b.py --run "$B"
python tools/replay_check04b.py --run "$B" --live
python tools/branches04.py "$BASE"
python tools/check_cross04b.py "$B"
```

## Repeat from this checkout

The original archived `REPRODUCE.md` files refer to snapshots of a dirty
working tree, matching patches and an old virtual environment. For a new
run use [the checkout recipe](checkout.md). It rebuilds the measurement
directories from the current source, verified Pilot 03 inputs and the
parent 04 records. No patch or historical working tree is required.

For single images, the [isolated Python API](../../docs/legacy.md)
calls the original `vv.inference04b.detect` directly. The selector guard
accepts the original file SHA-256 or the same exact PyTorch ZIP members
under another top-level name. All member bytes, including metadata, are
checked before deserialization.
