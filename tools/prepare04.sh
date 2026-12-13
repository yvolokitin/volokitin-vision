#!/bin/bash
# New measurement directory only. Never applies a patch to the user's repository.
set -euo pipefail
export REPO="${REPO:-$HOME/repos/volokitin-vision}"
export VV_DATA="${VV_DATA:-$HOME/vision-data}"
template="$(cd "$(dirname "$0")/../.." && pwd)"
export RUN="${1:-$VV_DATA/pilot04/$(date -u +%Y%m%dT%H%M%SZ)-replay}"
[[ $RUN == /* ]] && [[ -f "$template/pilot04.patch" ]] && [[ -d "$template/snapshot" ]] || { echo "Expected isolated archive with patch and valid RUN path. See experiments/pilot04/README.md." >&2; exit 2; }
mkdir "$RUN"
mkdir "$RUN"/{inputs,logs,cache}
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$RUN/cache/mpl" XDG_CACHE_HOME="$RUN/cache"
export PYTORCH_ENABLE_MPS_FALLBACK=1 RF_HOME="$VV_DATA/weights" HF_HUB_OFFLINE=1
unset PYTHONPATH
py="$REPO/.venv/bin/python"
cp -R "$template/snapshot" "$RUN/snapshot"
cp -R "$template/snapshot" "$RUN/src"
cp "$template/pilot04.patch" "$RUN/"
cp "$template/inputs/"{source-files.z,request.txt} "$RUN/inputs/"
git -C "$REPO" --no-optional-locks status --porcelain=v1 -uall > "$RUN/inputs/git-before.txt"
git -C "$REPO" rev-parse HEAD > "$RUN/inputs/head.txt"
cd "$RUN/src"
git apply -p1 --check "$RUN/pilot04.patch"
git apply -p1 "$RUN/pilot04.patch"
cp experiments/protocol04.md "$RUN/protocol.md"
cp experiments/reproduce04.md "$RUN/REPRODUCE.md"
"$py" -B -m pip --disable-pip-version-check freeze > "$RUN/inputs/packages.txt"
"$py" -B -m vv.freeze04 > "$RUN/logs/freeze.log" 2>&1
cmp experiments/config04.json "$RUN/config.json"
for f in protocol.md config.json inputs/{frames.json,frozen25.json,frozen25-misses.csv,pilot01-proof.json,order.json} src/vv/{freeze,inference,run,audit}04.py src/tools/measure04.sh; do
    cmp "$template/$f" "$RUN/$f"
done
cd "$RUN"
shasum -a 256 protocol.md config.json inputs/* src/vv/{freeze,inference,run,audit}04.py src/tools/measure04.sh > before.sha256
printf 'bash "%s/src/tools/measure04.sh"\n' "$RUN" > RESUME.txt
printf 'Prepared %s\n' "$RUN"
