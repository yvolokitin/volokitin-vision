#!/bin/bash
set -euo pipefail
export RUN="$(cd "$(dirname "$0")/../.." && pwd)"
export REPO="${REPO:-$HOME/repos/volokitin-vision}"
export VV_DATA="${VV_DATA:-$HOME/vision-data}"
export BASE="${BASE:-$VV_DATA/pilot04/20261212T234025Z-m4}"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$RUN/cache/mpl" XDG_CACHE_HOME="$RUN/cache" TMPDIR="$RUN/cache"
export PYTORCH_ENABLE_MPS_FALLBACK=1 RF_HOME="$VV_DATA/weights" HF_HUB_OFFLINE=1
unset PYTHONPATH
cd "$RUN/src"
if ! pmset -g batt | grep -q 'AC Power'; then echo 'Connect AC power for timing.'; exit 1;fi
exec /usr/bin/caffeinate -i -s "$REPO/.venv/bin/python" -B -u -m vv.cross04b >> "$RUN/cross/measurement.log" 2>&1
