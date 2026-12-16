# Repeating the M4 measurements from a clean checkout

Start from the repository root in an environment with PyTorch and RF-DETR
installed. The old MPS runs used CPython 3.12, torch 2.15.0, torchvision
0.29.2, rfdetr 1.13.2, supervision 0.33.2, NumPy 2.5.5 and Pillow 13.0.0.
Set `VV_DATA` to the absolute path of the existing external data store.
Use fresh directories on AC power with an idle GPU. Do not use Python's
`-O` flag. The historical runners rely on assertions.

The staging command needs the [Pilot 03 inputs](../pilot03/README.md),
the original `pilot03/m4/frozen25/report.json` and `misses.csv`,
the 1,000 indexed JPEGs and `weights/rf-detr-small.pth`. The pinned
[SHA-256 inventory](../rtx/provenance.json) is external to the run.
For 04b the parent can be the original complete 04 archive or a fresh
measurement. The hashes in a new run describe local provenance. They
provide no independent timestamp or guarantee of statistical independence.

## Pilot 04

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HUB_OFFLINE=1 RF_HOME="$VV_DATA/weights"
unset PYTHONPATH
export BASE="$VV_DATA/repeat-mac04"
python -m tools.stage04 mac04 --data "$VV_DATA" --out "$BASE"
python tools/verify04.py --run "$BASE" --inputs-only
(cd "$BASE/src" && caffeinate -i -s python -B -u -m vv.run04)
python -m vv.analysis04 --run "$BASE"
python tools/verify04.py --run "$BASE"
python tools/branches04.py "$BASE" --write
python -m vv.report04 --run "$BASE"
```

The input-only verifier can run on CPU. The measurement stage starts at
`caffeinate`. After an interruption re-run that line in the same directory
once the earlier process has stopped. Never set `--write` on an archive.

## Pilot 04b

Retain the environment above. For an existing 04 control set
`BASE="$VV_DATA/pilot04/20261212T234025Z-m4"` and export it first.
The replay uses stored predictions and makes no timing claim. Run
`shasum` once after the replay and before starting inference.

```bash
B="$VV_DATA/repeat-mac04b"
python -m tools.stage04 mac04b --parent "$BASE" --data "$VV_DATA" --out "$B"
python tools/verify04b.py --run "$B" --inputs-only
(cd "$B/src" && python -B -m vv.replay04b)
python tools/replay_check04b.py --run "$B"
(cd "$B" && shasum -a 256 protocol.sha256 replay.sha256 replay.json > measurement.sha256)
(cd "$B/src" && caffeinate -i -s python -B -u -m vv.run04b)
python -m vv.analysis04b --run "$B"
python tools/verify04b.py --run "$B"
python tools/replay_check04b.py --run "$B" --live
python -m vv.report04b --run "$B"
```

For the additional counterbalanced measurement, proceed only when the
validation selection chose the strict grid at B=15 and threaded
predictions matched the sequential results. The runner checks both.
The default CSV checker is read-only. Use `--write` once to create
tables for a new run.

```bash
mkdir "$B/cross"
cp experiments/cross04b.md "$B/cross/protocol.md"
(cd "$B" && shasum -a 256 cross/protocol.md selection.json thread_evaluation.json \
  summary.csv groups.csv src/vv/cross04b.py > cross/before.sha256)
(cd "$B/src" && caffeinate -i -s python -B -u -m vv.cross04b)
python tools/check_cross04b.py "$B" --write
python tools/check_cross04b.py "$B"
```

The staging and CPU replay paths were checked against the historical
inputs. Repeating the multi-hour live timing experiment is a separate
measurement. The [archived instructions](https://github.com/yvolokitin/volokitin-vision/blob/80d1e749236fb35f4e5075d1dbb46aa67e0fc963/experiments/reproduce04b.md) describe
the original snapshot and patch mechanism only.
