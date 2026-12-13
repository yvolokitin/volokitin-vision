#!/usr/bin/env bash
# Run only a new, checksum-verified checkout copy on one explicitly allocated GPU.
set -euo pipefail
umask 077
if [[ $# != 2 || ! $1 =~ ^rtx04[bc]?$ ]]; then
    echo "Usage: bash tools/launch_rtx04.sh rtx04[b|c] NEW_DIRECTORY" >&2
    exit 2
fi
: "${VV_DATA:?Set VV_DATA to the external data root}"
: "${CUDA_VISIBLE_DEVICES:?Select one idle RTX 3090}"
if [[ $CUDA_VISIBLE_DEVICES == *,* ]]; then
    echo "Expected exactly one visible GPU" >&2
    exit 2
fi
python -m tools.stage04 "$1" --data "$VV_DATA" --out "$2"
cd "$2"
sha256sum --check before.sha256
export HOME="$PWD/home" VV_DATA="$PWD" RF_HOME="$PWD/weights" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH
nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu --format=csv > gpu-start.csv
python - <<'PY' > system.json
import json
import platform
import torch

print(json.dumps(dict(system=platform.system(), kernel=platform.release(), cpu=platform.processor(),
                      python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                      cudnn=torch.backends.cudnn.version())))
PY
python -s -u bench.py 2>&1 | tee run.log
nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu --format=csv > gpu-end.csv
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

with ZipFile("results.zip", "x", ZIP_DEFLATED) as z:
    for path in sorted(Path("out").iterdir()):
        z.write(path, path.name)
    for name in ("before.sha256", "gpu-start.csv", "gpu-end.csv", "system.json", "run.log"):
        z.write(name)
    for path in [Path("bench.py"), *sorted(Path("vv").glob("*.py")), *sorted(Path("experiments").glob("*.json"))]:
        z.write(path, "src/" + path.as_posix())
PY
