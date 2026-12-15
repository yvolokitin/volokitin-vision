# VV Query · replacing the final heads of D-FINE-S

**Decision on 15 December 2026** — stop this candidate before COCO val2017.
The joint head gained 0.228 AP on the train2017 development images and
lost 0.114 AP on the second train2017 sample. It failed the positive-gain
requirement in the [experiment plan](query-protocol.txt).

This is a transfer study. The [pinned Objects365 + COCO initialization](https://huggingface.co/ustc-community/dfine-small-obj2coco/tree/2b548d12a7623d674bb2aa2bf24022ce090b7736)
provides the backbone, encoder, iterative boxes and semantic projection.
The [new head](query_head.py) reads two decoder states, side distributions,
box motion and competition between queries. It replaces the final quality
and classification modules. Joint also learns per-class and geometric
corrections. The exported joint detector contains 10,291,000 parameters,
of which 47,478 were optimized in this study. Its [offline loader](query_bundle.py)
uses local Transformers code. The baseline uses the same preprocessing,
input size and clipped top 100 query/class pairs.

## Selection

We used 12,288 train images for optimization, 512 for development and
1,654 for confirmation. The partitions are disjoint for this experiment.
The source network already trained on train2017. Development covers 79
categories, with no hair drier instances. These AP numbers do not estimate
validation AP. The unmodified source gave 59.416, 59.001, 59.076 and 58.462
on development at 640, 704, 768 and 832 respectively. We used 640.

| Training queries per image | Margins | Motion | Joint |
|---|---:|---:|---:|
| 100 highest scoring | 59.501 | 59.614 | **59.643** |
| All 300 | 59.476 | 59.639 | 59.471 |

Both series evaluate all 300 queries. In the first, the 100-query training
context differs from inference, and the loss omits some low-prior positive
classes. The second keeps those positives and regularizes unselected
negatives. We trained for six epochs with AdamW and seed 5201. The
[selection checker](query_select.py) reconstructed the original lock
from all ten controls and trials. The 0.0039 point gap between first and
second on development has no demonstrated statistical significance.

| Confirmation, train2017 | AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| D-FINE-S | 59.104 | 75.918 | 65.026 | 40.958 | 64.512 | 79.081 |
| Joint | 58.990 | 75.794 | 64.877 | 41.069 | 64.372 | 79.120 |

The separate [stride-4 detail head](query_detail.py) has only unit and
synthetic tests. There is no measured COCO gain for it.

## Reproduction

Use a source checkout with torch 2.15.0, torchvision 0.29.2, Transformers
5.27.1, safetensors, Pillow, NumPy and pycocotools 2.0.11. ROOT contains
annotations, TRAIN contains train2017 JPEGs, ORIGIN holds the two files from
the pinned revision, and RUN is empty. Follow the [upstream usage terms](https://github.com/Peterande/D-FINE)
for the initialization. All experiment stages can run locally.

```bash
export PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1
mkdir "$RUN/origin"
cp "$ORIGIN/config.json" "$ORIGIN/model.safetensors" "$RUN/origin/"
cp benchmarks/query-protocol.txt "$RUN/plan.txt"
python -m benchmarks.query_source --root "$ROOT" --train "$TRAIN" --origin "$ORIGIN" \
    --part dev --output "$RUN/cache" --side 640 704 768 832 --batch 4
python - "$RUN" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
scores = {side: json.loads((run/f"cache/dev-{side}/manifest.json").read_bytes())["metrics"]["AP"]
          for side in (640,704,768,832)}
side = min(scores, key=lambda x: (-scores[x],x))
assert side == 640
(run/"side.json").write_text(json.dumps({"side":side,"dev_AP":scores}))
PY
mkdir "$RUN/full"
cp -R "$RUN/cache/dev-640" "$RUN/full/"
for pair in "cache first 100" "full complete 300"; do
    set -- $pair
    python -m benchmarks.query_source --root "$ROOT" --train "$TRAIN" --origin "$ORIGIN" \
        --output "$RUN/$1" --part train --side 640 --batch 6 --train-queries "$3"
    python -m benchmarks.query_fit fit --root "$ROOT" --origin "$ORIGIN" \
        --cache "$RUN/$1" --side 640 --output "$RUN/$2"
done
```

The recorded run selected the joint head from the first series. Export
the winning series and verify the decision before creating the reserve.

```bash
python -m benchmarks.query_eval export --fit "$RUN/first" --origin "$ORIGIN" \
    --checkpoint "$RUN/first/model.pt"
python -m benchmarks.query_select --run "$RUN" --root "$ROOT" --write
python -m benchmarks.query_source --root "$ROOT" --train "$TRAIN" --origin "$ORIGIN" \
    --output "$RUN/full" --part reserve --side 640 --batch 4
python -m benchmarks.query_fit confirm --root "$ROOT" --origin "$ORIGIN" \
    --cache "$RUN/full" --side 640 --output "$RUN/first"
```
