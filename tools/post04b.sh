#!/bin/bash
# CPU-only analysis of a finished measurement directory.
set -euo pipefail
export RUN="$(cd "$(dirname "$0")/../.." && pwd)"
export REPO="${REPO:-$HOME/repos/volokitin-vision}"
export VV_DATA="${VV_DATA:-$HOME/vision-data}"
export BASE="${BASE:-$VV_DATA/pilot04/20261212T234025Z-m4}"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$RUN/cache/mpl" XDG_CACHE_HOME="$RUN/cache" TMPDIR="$RUN/cache"
export PYTORCH_ENABLE_MPS_FALLBACK=1 RF_HOME="$VV_DATA/weights" HF_HUB_OFFLINE=1
unset PYTHONPATH
py="$REPO/.venv/bin/python"
cd "$RUN"
"$py" -B -c 'import json,sys; sys.exit(0 if json.load(open("status.json"))["stage"]=="inference_complete" else "Incomplete measurements")'
shasum -a 256 -c protocol.sha256 replay.sha256 measurement.sha256 > logs/preflight.log
cd "$RUN/src"
"$py" -B -m unittest discover -s tests -v > "$RUN/logs/tests.log" 2>&1
"$py" -B -m vv.analysis04b --run "$RUN" > "$RUN/logs/aggregate.log" 2>&1
"$py" -B tools/replay_check04b.py --run "$RUN" --live > "$RUN/logs/verified-replay.json" 2> "$RUN/logs/verify-replay-error.log"
"$py" -B tools/verify04b.py --run "$RUN" > "$RUN/logs/verification.json" 2> "$RUN/logs/verify-error.log"
if [[ ! -e "$RUN/index.html" ]]; then
    "$py" -B -m vv.report04b --run "$RUN" > "$RUN/logs/html.log" 2>&1
fi
"$py" -B -m vv.freeze04b --verify > "$RUN/logs/integrity.json"
cat "$RUN/logs/integrity.json"
