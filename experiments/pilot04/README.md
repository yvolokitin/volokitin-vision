# Pilot 04 and 04b · VV-Car4K

| Study | Protocol | Parameters | Historical runbook |
| --- | --- | --- | --- |
| 04 | [Fallback grid and batch size](../protocol04.md) | [Config](../config04.json) | [Reproduction](../reproduce04.md) |
| 04b | [Filter controls](../protocol04b.md) and [counterbalanced follow-up](../cross04b.md) | [Config](../config04b.json) and [candidate](candidate.json) | [Reproduction](../reproduce04b.md) |

These experiments reused the 175 Pilot 03 evaluation frames. Pilot 04
changed the fallback grid for 65 weak-map frames. It gained 17 TP over
Pilot 02. Its speed ratio to the strict 15-window grid fell from 2.061
at batch size one to 1.851 at batch size eight.

Pilot 04b tested planning, weak support, edge rejection and CPU overlap.
In the counterbalanced follow-up on M4 Max, the strict grid (B=15) averaged
170.27 ms and `six_support_edge_thread` (B=8) averaged 81.93 ms. The latter
recovered 5,767 cars with 2,718 FP and 445 FN. Its six windows are fixed.
The CNN provides support for weak detections. Results varied across the
four scene groups. This candidate still needs independent validation.

## Check archived runs

Run these read-only checks from the repository root using the original
external run trees with raw records and inputs.

```bash
export BASE="$VV_DATA/pilot04/20261212T234025Z-m4"
B="$VV_DATA/pilot04b/20261213T095639Z-m4"
python tools/verify04.py --run "$BASE"
python tools/verify04b.py --run "$B"
python tools/replay_check04b.py --run "$B" --live
```

## Repeat the historical measurements

The original `REPRODUCE.md` commands operate **inside the external run
directories**. Their `src/` contains a frozen copy of the old repository,
including `vv/` and `tools/`. Keep that directory structure. Start from the
corresponding original run, specify the original `REPO` with its matching
environment and source snapshot, and choose a new output directory. The
runbooks require local snapshots, measurement manifests and patches outside
Git. The version of `src/` in this repository is the library package tree.
The shell scripts check fingerprints and run layout before measurement.
Never apply a pilot patch to the library tree.

For single images, the [isolated Python API](../../docs/legacy.md)
calls the original `vv.inference04b.detect` directly.
