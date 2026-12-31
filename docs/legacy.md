# Compatibility with development checkouts

## CLI migration

The package exposes `volokitin-vision` and `python -m volokitin_vision`.
It is distributed through GitHub releases and is not on PyPI.
The original module invocation `python -m volokitin_vision.cli` still works.
Keep existing arguments and change only the program name. Another
[PyPI project](https://pypi.org/project/vv/0.0.7/) installs a `vv` executable.
Use a fresh virtual environment when moving from a development build.

For an unchanged shell script that calls `vv`, activate your virtual environment
and run from this checkout on macOS or Linux.

```bash
PATH="$PWD/compat/bin:$PATH" vv --version
PATH="$PWD/compat/bin:$PATH" ./my-old-script.sh
```

The [wrapper](../compat/bin/vv) uses the active Python interpreter. This
override lasts for that command only. The wheel never writes a `vv` executable.

## Songdo

This is the historical car-detection workflow from the original README.
The checkout retains the old `python -m vv.*` commands, reports, VV-CarMap
and mode IDs. These require the source tree. The `legacy` extra adds OpenCV.
The [VV-HiRes API](backend.md) has its own class mapping,
geometry, training and evaluation. Historical experiment notes are preserved
in their original language.

| Stage | What to reproduce |
| --- | --- |
| [Pilot 01](../experiments/pilot01/README.md) | Compare a whole image, fixed grids and ranked windows on the initial 40-image prefix. |
| [Pilot 02](../experiments/pilot02/README.md) | Train the 108-frame selector and compare dynamic plans with strict and weak detections. |
| [Pilot 03](../experiments/pilot03/README.md) | Reuse frozen cohorts and evaluate transfer of validation thresholds. |
| [Pilots 04 and 04b](../experiments/pilot04/README.md) | Check the fallback-grid change, support, batch sizes, CPU overlap and the counterbalanced series. |

## Environment and inputs

Run shell commands from the repository root. Start in a separate environment.
The historical Mac setup used arm64 CPython 3.12. On Linux, select an
appropriate PyTorch and torchvision build for the driver before installing the
training dependencies. See the [RTX 3090 runbook](../experiments/rtx03.md)
for the pinned Pilot 03 configuration.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,legacy]'
python -m pip check
python -m unittest discover -s tests -v
export VV_DATA="$HOME/vision-data"
export RF_HOME="$VV_DATA/weights"
```

The [dataset notes](../DATASETS.md) identify sources, checksums and licensing.
The historical tree under `VV_DATA` contains `songdo-v2/train/images`,
`prepared` datasets and manifests, `weights`, `runs`, `comparisons`, `exports`,
`scenes` and pilot run directories. Keep them outside version control.
Choose new names for every dataset, run and exported JSON.

## One unlabelled 4K frame

The Pilot 02 CLI looks for the selector under `$VV_DATA/runs/`. Verify
the [bundled selector](../papers/paper01/weights/selector.pt) and copy
it once into a new run directory. This example also requires RF-DETR
Small COCO weights and a 3840 × 2160 or 2160 × 3840 JPEG. Use a fresh
output filename.

```bash
python -m papers.paper01.verify &&
  mkdir -p "$VV_DATA/runs/m4-selector108" "$VV_DATA/comparisons" &&
  cp -n papers/paper01/weights/selector.pt "$VV_DATA/runs/m4-selector108/selector.pt" &&
  cmp papers/paper01/weights/selector.pt "$VV_DATA/runs/m4-selector108/selector.pt" &&
  python -m vv.infer "$VV_DATA/songdo-v2/train/images/04785.jpg" \
  --selector m4-selector108 --device mps --output "$VV_DATA/comparisons/frame-04785.json"
```

`--strict` removes weak detections. `--revisit` enables an experimental extra
pass. The output contains crop origins and rows of `[x1, y1, x2, y2, score]`
in original pixels. The single-class code uses Songdo car category 1,
pretrained COCO car category 3 and the prepared local car category 0.
The custom selector is a CNN for relative car-centre priorities.

Run the Python example below from the repository root with `PYTHONPATH="$PWD/src:$PWD"`.
The historical `vv` package and `volokitin_vision.models.carmap` both require
the source checkout. For the separate Pilot 04b candidate use the original selector and a native
RF-DETR Small COCO detector. The following example reads the selector
directly from the checkout. Supply the RF-DETR weights and a full-sized,
correctly oriented source frame. VV-CarMap
verifies the selector SHA-256 before deserialization. The expected detector
digest is in [candidate.json](../experiments/pilot04/candidate.json).

```python
import os
from pathlib import Path
from PIL import Image
from rfdetr import RFDETRSmall
from volokitin_vision.models.carmap import VVCarMap

data = Path(os.environ["VV_DATA"])
selector = VVCarMap(Path("papers/paper01/weights/selector.pt"))
detector = RFDETRSmall(device="mps", pretrain_weights=str(data / "weights/rf-detr-small.pth"))
with Image.open(data / "songdo-v2/train/images/00041.jpg") as image:
    priorities = selector.heatmap(image)
    cars = selector.detect_car4k(detector, image)
print(priorities.shape, cars.shape)
```

## From the full train archive

For a fresh data tree, `vv.download --limit` limits extraction after fetching
the entire 12.9 GB train archive. It verifies MD5 before extraction and supports
resuming partial transfers. The subset selected by sorted filenames differs
from the [Pilot 01 archive prefix](../experiments/pilot01/README.md).

An existing `$VV_DATA/songdo-v2/train.zip` can be reused. After an interrupted
transfer the downloader resumes at the size of `train.zip.part`. It starts
curl at most 25 times and stops after five consecutive failures without
progress. Run the same command again to resume. If the server refuses a
range request, move the partial file aside before restarting. Omit
`--limit` to extract the remaining images from a verified archive.

```bash
python -m vv.download --limit 40
python -m vv.prepare --limit 40 --dataset pilot --budget 12
python -m vv.compare --dataset pilot --device mps --limit 3 --run before
python -m vv.train --dataset pilot --device mps --run mac-smoke --epochs 2 --batch 2 --workers 0
```

Inspect the `prepared/pilot/preview-*.jpg` files and manifest. Predictions
and summary metrics are under `comparisons/before/report.json`. The unbatched
whole/grid comparison uses 0.25 confidence and IoU 0.5 for matching. Timings
include cropping, inference and merging after warmup. COCO AP and JPEG
decoding are outside this comparison. For CUDA, switch the device argument
and use distinct run names. The original training CLI accepts MPS or CUDA.

## Scene splits and further training

A frame-level split can retain similar viewpoints across splits. Group
images by location before preparing crops. After the following commands,
review contact sheets under `$VV_DATA/scenes/s400`. Copy the generated
`groups.csv` to `experiments/s400.csv` and fill in the `scene` column.
Keep the `image_id,scene` header and assign matching locations the same ID.

```bash
python -m vv.download --limit 400
python -m vv.scenes --name s400 --limit 400
```

Check the approximate 20% validation split by group and inspect car counts.
To compare against all crops, prepare another named dataset with `--budget 0`.
Compare optimizer steps and elapsed time as well as epochs.

```bash
python -m vv.prepare --limit 400 --groups experiments/s400.csv --budget 12 --dataset s400
python -m vv.compare --dataset s400 --device cuda --limit 0 --run s400-before
python -m vv.train --dataset s400 --device cuda --run s400-k12 --epochs 20 --batch 4 --accum 4 --workers 2
CKPT="$VV_DATA/runs/s400-k12/checkpoint_best_total.pth"
python -m vv.compare --dataset s400 --device cuda --limit 0 --run s400-after --checkpoint "$CKPT"
```

The legacy trainer uses native RF-DETR checkpoints. For multiple GPUs on
one Linux host, the previous launchers used an effective batch size of 16.
Choose one launch and confirm the visible devices with `nvidia-smi -L`.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m vv.train --dataset s400 --device cuda --gpus 2 --run s400-ddp2 --batch 4 --accum 2 --epochs 20
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 -m vv.train --dataset s400 --device cuda --gpus 4 --run s400-ddp4 --batch 4 --accum 1 --epochs 20
```

For a geometry-only audit using annotations, run the original utility.

```bash
python tools/coco_crop_audit.py "$VV_DATA/songdo-v2/train/coco_annotations.json" --category car --input 512 --tiles 512 768 1024 --overlap .1875 --budget 12
```

## Historical model export

`python -m vv.export --help` describes the existing native RF-DETR wrapper.
Conversion and runtime parity on target hardware remain unverified. These
commands are for separate experimental environments and native weights.
An exported network still needs preprocessing, crop offsets and merging.
VV-HiRes saves its own checkpoint and exports predictions separately.

```bash
python3.12 -m venv .venv-coreml
.venv-coreml/bin/python -m pip install "rfdetr[coreml]==1.13.2"
.venv-coreml/bin/python -m vv.export --target coreml
python3.12 -m venv .venv-litert
.venv-litert/bin/python -m pip install "rfdetr[litert]==1.13.2"
.venv-litert/bin/python -m vv.export --target litert
```

The other original options are `--target coreml-fp16`, `--target onnx`
(with the corresponding RF-DETR extra) and `--checkpoint "$CKPT"`.
Outputs go to `$VV_DATA/exports/<target>/<timestamp>`.
