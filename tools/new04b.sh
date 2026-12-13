#!/bin/bash
# Prepare another isolated copy from the immutable Pilot 04 tree and the patch.
set -euo pipefail
export REPO="${REPO:-$HOME/repos/volokitin-vision}"
export VV_DATA="${VV_DATA:-$HOME/vision-data}"
export BASE="${BASE:-$VV_DATA/pilot04/20261212T234025Z-m4}"
template="$(cd "$(dirname "$0")/../.." && pwd)"
export RUN="${1:-$VV_DATA/pilot04b/$(date -u +%Y%m%dT%H%M%SZ)-rerun}"
[[ $RUN == "$VV_DATA/pilot04b/"* ]] && [[ -f "$template/pilot04b.patch" ]] || { echo "Expected isolated archive with patch and valid RUN path. See experiments/pilot04/README.md." >&2; exit 2; }
mkdir "$RUN"
mkdir "$RUN"/{inputs,logs,cache}
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$RUN/cache/mpl" XDG_CACHE_HOME="$RUN/cache" TMPDIR="$RUN/cache"
export PYTORCH_ENABLE_MPS_FALLBACK=1 RF_HOME="$VV_DATA/weights" HF_HUB_OFFLINE=1
unset PYTHONPATH
py="$REPO/.venv/bin/python"
cp -R "$BASE/src" "$RUN/src"
cp "$template/"{pilot04b.patch,REPRODUCE.md} "$RUN/"
cp "$template/inputs/request.txt" "$RUN/inputs/"
cp "$BASE/inputs/"{frames.json,order.json} "$RUN/inputs/"
cp "$BASE/config.json" "$RUN/inputs/pilot04.json"
cp "$BASE/SHA256SUMS" "$RUN/inputs/pilot04.sha256"
cmp "$template/inputs/pilot04.sha256" "$RUN/inputs/pilot04.sha256"
git -C "$REPO" --no-optional-locks status --porcelain=v1 -uall > "$RUN/inputs/git-before.txt"
git -C "$REPO" rev-parse HEAD > "$RUN/inputs/head.txt"
cd "$RUN/src"
git apply -p1 --check "$RUN/pilot04b.patch"
git apply -p1 "$RUN/pilot04b.patch"
cp experiments/protocol04b.md "$RUN/protocol.md"
"$py" -B -m pip --disable-pip-version-check freeze > "$RUN/inputs/packages.txt"
"$py" -B -m vv.freeze04b > "$RUN/logs/freeze.log" 2>&1
cmp experiments/config04b.json "$RUN/config.json"
cmp "$template/protocol.md" "$RUN/protocol.md"
cmp "$template/config.json" "$RUN/config.json"
cd "$RUN"
shasum -a 256 protocol.md config.json inputs/* src/vv/freeze04b.py > protocol.sha256
shasum -a 256 src/vv/{inference,replay}04b.py > replay.sha256
chmod a-w protocol.md config.json protocol.sha256 replay.sha256
cd "$RUN/src"
"$py" -B -m vv.replay04b > "$RUN/logs/replay.log"
cd "$RUN"
cmp "$template/replay.json" replay.json
shasum -a 256 protocol.sha256 replay.sha256 replay.json src/vv/run04b.py src/tools/measure04b.sh src/vv/{inference04,run04,freeze04,dynamic,compare,selector,seams,prepare,infer}.py > measurement.sha256
chmod a-w measurement.sha256
printf 'bash "%s/src/tools/measure04b.sh"\n' "$RUN" > RESUME.txt
printf 'Prepared %s\n' "$RUN"
