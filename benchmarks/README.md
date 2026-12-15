# Full-frame benchmark

[The development decision](decision.md) pins the person-only evaluation and
the stopping rule. [Pilots 05 and 06](pilot05.md) describe the exploratory routing experiment,
the native detector prototype and the optional CUDA quality queue.
[Pilot 07](pilot07.md) examines tile boundaries. [Pilot 08](pilot08.md) tests
input resolution and [Pilot 09](pilot09.md) compares local detail features
with pretrained and fine-tuned controls on the same development frames.
[Pilot 09 on CUDA](rtx09.md), [frozen controls](baselines18.md),
[VV Vote](pilot21.md), [conditional inference](pilot24.md) and
[Pilot 29 on RTX 3090](cuda29.md) record the subsequent comparisons.
[Pilot 30](pilot30.md) tests published routing implementations, compares
seven selectors at a fixed RF-DETR budget and follows missed targets from
window selection through final ranking. See the [plan](protocol30.md),
[MPS measurements](pilot30.csv), [verified RTX 3090 results](cuda30.md)
and [offline CUDA instructions](station30.md).
[Pilot 31](pilot31.md) compares H2-DETR window choices on VisDrone.
The [four-GPU results](cuda31.md) and [per-run metrics](cuda31.csv)
cover all 12 VV Lab fits and nine RF-DETR controls.
[Pilot 32](field32.md) trains VV Field, measures its [ten-class recognition](field32-vis.csv)
and [native person detection](field32-native.csv), and tests local transfer.
[Pooled 4K and 8K results](field32-pooled.csv) compare two person checkpoints
against six fixed settings. The [group analysis](field32.md#sensitivity-to-the-mix-of-scenes)
shows how the result changes with the sample of scenes.
See the [CPU measurements](field32_cpu.md), [MPS timings](field32-speed.csv)
and [Field Lab results](fieldlab.md#verified-results). The four-GPU search
selected one ten-class checkpoint with 33.61 AP at native scale and 38.04 AP
at three scales on VisDrone DET.
The [COCO results](field32-coco.csv) include [per-category scores](field32-coco-classes.csv)
for all 80 classes. The [COCO analysis](field32-coco.md) measures the effect
of training scale, crop policies and a fourth prediction level in six
[matched continuations](field32-crops.csv).
[COCO Lab](cocolab.md) tests a fourth prediction level and adaptive cell
weighting in four controlled runs on 80 categories.
The [single-pass quality experiment](field51.md) measures the limits of
ranking fixed boxes and trains a lightweight head on the parent's proposals.
The [Wide-Rank follow-up](field-next-local.md) tests resizing, proposal
refinement and feature distillation on an M4 Max. [VV Field Edge](field-decoder.md)
adds cross-object attention and side localization. It reached 34.91 AP on
COCO val2017 with 9,987,081 parameters. [VV Field v0.2.0](fieldnext.md#results)
reached 35.42 AP with 9,838,084 parameters. The report includes all four
finalists, a fresh MPS evaluation and the 81-frame high-resolution check.
[VV Relay](relay.md) records a negative result on frozen H2-DETR-S.
The [same-depth controls](relay-controls.csv) show a loss of 0.374 AP for
R3 and no clear gain for R4. Development of this head is paused.
[VV Query](query.md) records the
D-FINE-S experiment that failed confirmation before validation.
Other experiments include [VV Lab refinement](rank32.md) and a
[standalone architecture search on four GPUs](station32.md).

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

## What to read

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

## Timing scope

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
key. If both are given they must agree. For a native DetailNet checkpoint
set `"adapter": "detail"` and `"methods": {"detail": {"mode": "native"}}`,
then provide `--checkpoint`. For general collection, `--require-groups` checks
that every train and validation image declares a capture `group_id`.
The development diagnostic requires this automatically.

Alternatively, pass a zero-argument model factory to
`benchmarks.collect.collect(dataset, config, output, factory)`. Provide the same
prediction result and adapter metadata, plus a method with `"mode": "native"`
for an internally routed model. Smoke measurements are for checking the
instrumentation. Freeze the evaluation protocol and obtain independent
scenes before making performance claims.
