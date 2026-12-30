# Evaluation and training

| Goal | Start here |
|---|---|
| Reproduce the Songdo 4K car detection study | [Paper 01](../papers/paper01/README.md) |
| Compare VV Field v0.4.0 and v0.5.0 on COCO val2017 | [Paired results](../docs/releases/field-0.5.0/README.md) · [80 classes](../docs/releases/field-0.5.0/VV-Field-v0.5.0-classes.csv) · [Run the evaluator](../README.md#reproduce-the-coco-evaluation) |
| Assess a checkpoint at the default score or a fixed false-box count | [Five settings](../docs/releases/field-0.5.0/VV-Field-v0.5.0-points.csv) · [Matching and uncertainty](../docs/releases/field-0.5.0/README.md#evaluation-protocol) |
| Compare public weights with internal prototypes | [Full-set results](../docs/research.md#where-we-stand) · [Preview checks](../docs/research/preview.md) |
| Understand the cost of a larger input | [Five resolutions with the same weights](../docs/research/controls.md#a07) · [Original pixels and crop selection](../docs/research/views.md) |
| Follow the detector trained from scratch | [Origin experiments](../docs/research/origin.md) · [Data boundaries](../docs/research/protocol.md#data-and-selection) |
| Check crop coverage or CPU repeatability without a dataset | [Windows 11 and local CPU checks](../docs/ptl-windows.md) |
| Find the relevant control before a new experiment | [Agent guide](../docs/agent-guide.md) · [Search the register](../docs/commands.md#tools-in-the-checkout) |
| Check v0.4.0 on 4K and 8K images | [Tiled person detection and limitations](../README.md#people-in-4k-and-8k-images) |
| Measure VV Field v0.2.0 on COCO val2017 | [v0.2.0 results and verification](fieldnext.md#verification) |
| Repeat the v0.2.0 continuation training runs | [Inputs and commands](fieldnext.md#build-and-run) |
| Compare v0.1.0 and v0.2.0 on high-resolution images | [Native evaluation](fieldnext.md#high-resolution-images) |
| Check the original four COCO-80 variants | [v0.1.0 results](cocolab.md) |
| Evaluate VisDrone detection | [Dataset and scoring conventions](vismetric17.md) |
| Profile whole-frame and tiled inference on your data | [Benchmark collector](#benchmark-collector) |
| Estimate the potential of adaptive window selection | [Routing analysis](routing.md) and [decision protocol](decision.md) |

Keep the dataset, label set, resolution, detection limit and timing scope
fixed within a comparison. The Songdo study measures car recall and latency.
The COCO benchmark measures box AP over 80 categories. The native image
check evaluates people on a small development sample.

## Benchmark collector

From a checkout with the library and RF-DETR installed, use a small COCO Detection
dataset with preassigned `train` and `valid` splits. Every category must match a
model category by both name and ID. Provide local COCO weights, or replace
`--weights` with `--checkpoint` and a compatible VV checkpoint. These commands
write a **new** directory.

```bash
python -m benchmarks.collect --dataset "$DATASET" --config configs/hires.json \
  --output runs/bench-mac --weights "$WEIGHTS" --device mps
python -m benchmarks.collect --verify runs/bench-mac
python -m benchmarks.collect --verify runs/bench-mac --score 0.25 --match-iou 0.5
```

For one RTX 3090 use the same inputs and config with
`CUDA_VISIBLE_DEVICES=0 python -m benchmarks.collect --dataset "$DATASET" --config configs/hires.json --output runs/bench-3090 --weights "$WEIGHTS" --device cuda`.
Keep hardware, backend, weights, precision and source IDs fixed within comparisons.

### Output files

- `manifest.json` records model identity, weight SHA-256 when provided, software versions,
  runtime if reported by the adapter, dtype, device, hardware, head mapping,
  detector output limit per input and the complete configuration. The
  `config_sha256` field uses the configuration encoded as sorted, compact
  Python JSON with ASCII escapes and UTF-8 bytes. Each split-local frame ID
  includes the upright RGB digest, original dimensions, groups and ground truth
  as pairs of dataset category ID and absolute xyxy. The split is in the config.
  Schema 2 hashes the exact frame log bytes and the canonical manifest excluding
  its own digest. Keep a separate copy of the manifest hash to check provenance.
  Local checksums detect accidental changes. They provide no authentication.
  Older schema 1 logs display a warning and `legacy-unhashed` in the summary.
  They remain readable for exploratory replay and cannot drive a locked decision.
- `frames.jsonl` contains one measured request per line in execution order.
  Join rows to the manifest on image ID, split and run hashes. Within `stats`,
  `windows` gives the actual ordered source crops. The square detector input
  side is `input_size`. Partition the crops by `batch_sizes`, with failed calls
  in `retries`. A native frame model can report a null side and use the original
  dimensions. `candidates` stores source-coordinate predictions before external
  merging, `detections` after merging. Both include tile provenance. With the
  default config only scores **above 0.01** survive, subject to the model's
  per-input limit. Schema 2 also applies a shared top 500 per frame across all
  classes after merging. `stats.before_frame_cap` reports the preceding count.
  The batch baseline explicitly uses class-wise NMS to preserve the routing
  comparison. Production tiled prediction uses a separate seam merger.
  Curves below this floor
  or beyond the returned proposals cannot be reconstructed.
- `summary.json` reports mean, median and nearest-rank p95 per stage, method
  and original resolution under `by_resolution`. Below 20 requests p95 is null.
  Check scene count independently, as many repeats can share a scene.
  The verifier checks the entire expected
  frame × method × repeat product, dimensions and run metadata. It fails on
  missing, unexpected or duplicated rows. With `--score`, verification also
  recomputes class-wise precision and recall at a chosen IoU from the first
  measured repeat. Only merged detections above the requested score count.
  This replay needs neither images nor a model. It does not compute COCO AP.

### Timing scope

The supplied config is a smoke comparison of whole-frame RF-DETR at 512 and
960 and a complete overlapping grid at 512. Each method receives ten warmups
per distinct source resolution before five measured repeats. A seeded generator shuffles frames per repeat and
methods within each frame. One frame is requested at a time. `total` covers
decoded RGB through the final boxes including planning, crops, transfers, network
execution, projection, merging, frame limit and synchronization. `decode` covers reading,
orientation and RGB conversion separately. Startup, verification and JSON writes
are outside both. CUDA records peak allocated tensor bytes per request including
resident model tensors. MPS reports current allocator and driver bytes only.
Peak process RSS covers the process lifetime, including startup and validation.

Select a registered model through `--adapter` or the top-level `adapter` config
key. If both are given they must agree. For Field, provide `--checkpoint`
and `"adapter": "field"`. Field v0.1.0 and v0.2.0 use `"mode": "native"`.
For v0.4.0, v0.5.0 and the local E60 preview use
`"methods": {"field": {"mode": "whole"}}` with `"batch_merge": "seam_nms"`
and `"iou": 0.55` to preserve the detector's whole-frame rule. Both public
checkpoints support experimental `"mode": "tiled"`. E60 supports whole
images only. Tiled quality remains unverified for v0.5.0. The collector defaults
to a separate NMS baseline when `batch_merge` is omitted.
The collector imports Unix `resource`. On Windows use the
[local CPU lab](../docs/ptl-windows.md) for stability checks.

For general collection, `--require-groups` checks
that every train and validation image declares a capture `group_id`.
The development diagnostic requires this automatically.

Alternatively, pass a zero-argument model factory to
`benchmarks.collect.collect(dataset, config, output, factory)`. Provide the same
prediction result and adapter metadata, plus a method with `"mode": "native"`
for an internally routed model. Smoke measurements are for checking the
instrumentation. Freeze the evaluation protocol and obtain independent
scenes before making performance claims.
