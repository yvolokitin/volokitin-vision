#!/bin/bash
# Local postprocessing only, after the single MPS session has finished.
set -euo pipefail
export RUN="$(cd "$(dirname "$0")/../.." && pwd)"
export REPO="${REPO:-$HOME/repos/volokitin-vision}"
export VV_DATA="${VV_DATA:-$HOME/vision-data}"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$RUN/cache/mpl" XDG_CACHE_HOME="$RUN/cache"
export PYTORCH_ENABLE_MPS_FALLBACK=1 RF_HOME="$VV_DATA/weights" HF_HUB_OFFLINE=1
unset PYTHONPATH
py="$REPO/.venv/bin/python"
cd "$RUN"
"$py" -B -c 'import json,sys; sys.exit(0 if json.load(open("status.json"))["stage"]=="inference_complete" else "Incomplete measurements")'
shasum -a 256 -c before.sha256 > logs/preflight.log
(
    cd "$RUN/snapshot"
    "$py" -B -m unittest discover -s tests -v
) > logs/tests-before.log 2>&1
cd "$RUN/src"
"$py" -B -m unittest discover -s tests -v > "$RUN/logs/tests.log" 2>&1
"$py" -B -m vv.analysis04 --run "$RUN" > "$RUN/logs/aggregate.log" 2>&1
"$py" -B tools/verify04.py --run "$RUN" > "$RUN/logs/verification.json" 2> "$RUN/logs/verify-error.log"
"$py" -B tools/branches04.py "$RUN" --write
if [[ ! -e "$RUN/index.html" ]]; then
    "$py" -B -m vv.report04 --run "$RUN" > "$RUN/logs/report.log" 2>&1
fi
"$py" -B -m vv.freeze04 --verify > "$RUN/logs/integrity.json"
"$py" -B - <<'PY' > "$RUN/logs/source-check.json"
from vv.freeze04 import ROOT,REPO,SRC,I,read,sha
import os,json
expected=read(I/'sha256.json')
names={os.fsdecode(k) for k in (I/'source-files.z').read_bytes().split(b'\0') if k}
snapshot=ROOT/'snapshot'
assert names=={str(p.relative_to(snapshot)) for p in snapshot.rglob('*') if p.is_file()}
for name in sorted(names):
    assert sha(snapshot/name)==sha(SRC/name)==expected[str(REPO/name)],name
print(json.dumps(dict(unchanged_files=len(names), extra_files=sorted({str(p.relative_to(SRC)) for p in SRC.rglob('*') if p.is_file()}-names))))
PY
cat "$RUN/logs/"{integrity,source-check}.json
