# Detector adapters

An adapter connects a detector to the shared CLI, image loader, dataset
validation and evaluation code. Choose the adapter explicitly when loading a
trusted checkpoint. The file cannot select a plugin.

```python
from volokitin_vision import load_model

model = load_model("field", checkpoint="VV-Field-v0.5.0.pt", device="cpu")
assert model.adapter.version == "0.5.0"
print(model.adapter.weights_sha256)
print([(c.category_id, c.name) for c in model.categories])
```

| Adapter | Model input | How to start |
|---|---|---|
| `field` | v0.4.0, v0.5.0 and the unreleased v0.6.0 whole or tiled, earlier releases native, E60 whole only | Supply a trusted local file with `checkpoint` or `weights`. See [Field checkpoint selection](backend.md#choose-the-field-checkpoint). |
| `rfdetr` | Crops or a whole image | Use official COCO weights, a local `weights` file, or a trained VV checkpoint for inference. This is the default adapter. |
| `spatial` | Full image | Train from scratch or transfer a local Spatial checkpoint. Experimental. |
| `detail` | Full image | Train from scratch and supply a local checkpoint for prediction. Experimental. |

## Field checkpoint identity

The [Field loader](../src/volokitin_vision/detectors/field/__init__.py)
reads and hashes the same file contents. The [v0.5.0 checkpoint](releases/field-0.5.0/MODEL-CARD.md#checkpoint)
shares the `vv-field-0.4.0` format with v0.4.0 and the unreleased v0.6.0.
The adapter reports `0.6.0`, `0.5.0` or `0.4.0` only for the exact digest and `custom` for
any other file in this format, including fine-tuned and re-saved weights.
A different file with the same name cannot establish that identity and
raises a warning. Use the downloader to verify
release files before loading. Both releases use whole-image inference
by default, support head fine-tuning and offer experimental tiling.

The [E60 preview](backend.md#local-e60-preview) has a separate checkpoint
format and reports `e60-research-1`, formerly `0.5.0a1`. It is a separate
model and not a pre-release of v0.5.0. Its local adapter supports whole-image
prediction and evaluation only. The Field downloader defaults to v0.4.0
and requires `--version 0.5.0` to fetch the newer public checkpoint.

## Registration

In Python, `register_adapter("my-detector", factory)` registers a factory in
the current process. To make the same factory available in a new process or
through the CLI, declare an entry point in your own package and install it
in the same environment as Volokitin Vision.

```toml
[project.entry-points."volokitin_vision.detectors"]
my-detector = "my_detector:factory"
```

The factory accepts keyword arguments `device`, `weights` and `checkpoint`.
The [registry](../src/volokitin_vision/registry.py) accepts at most one of
the two file arguments. Return an initialized detector, or a trainer for a
model that can start without weights. Reject unsupported modes and
incompatible files explicitly. Local registrations and built-in names take
precedence over entry points. Multiple matching entry points cause an error.

```bash
volokitin-vision predict photo.jpg --adapter my-detector --mode native --checkpoint model.pt
```

## Inference

Implement one of the [detector protocols](../src/volokitin_vision/detectors/__init__.py).
Expose `categories` as a tuple of immutable
`Category(category_id, name, head_index)` records. The category ID belongs
to the dataset. The head index selects a model output and may differ from
that ID. Provide `backend`, `version`, `device` and `synchronize()`. Include
`weights_sha256`, `dtype`, `runtime` and `max_detections` when available.
An optional `default_score` sets the cutoff used when the caller gives no
score. Without it the cutoff is 0.25.

Return `Prediction(head_index, score, xyxy)` records with scores in [0, 1]
and half-open pixel edges in the supplied image. The
[inference runner](../src/volokitin_vision/inference/__init__.py) applies
the requested score and class filters, clips boxes and counts rejections.

### Frame detectors

Implement `predict_frame(image, score)`. The adapter receives one upright
8-bit RGB image at source resolution and handles scaling, patching,
duplicate suppression and detection limits internally. The runner selects
`native` mode automatically. Return boxes in full-image pixels.

An optional `frame_stats()` method returns extra measurements. Core fields
take precedence. To reject unsupported inference settings, expose
`fixed_inference = (batch_size, iou)` with the accepted CLI defaults.
See the [original VV Field frame adapter](../src/volokitin_vision/detectors/field/__init__.py).

### Batch detectors

Implement `predict_batch(images, score, *, input_size=None)`. Return one
sequence of predictions per crop, in input order. Undo resizing inside the
adapter. The runner adds the crop offset and merges observations. It
supports `whole`, `tiled` and `context` modes. The supplied threshold can be
lower than the user's output threshold so the merger can use seam evidence.

A batch adapter can specify `default_mode`, `supported_modes`, `max_batch_size`
and a fixed `whole_iou`. Its optional `view_policy(mode, tile_size, overlap)`
returns a planner and merger for a single call. Passing a custom merger
keeps the adapter's plan. Passing a custom planner replaces the paired
policy. See the [shared adapter of v0.4.0 to v0.6.0](../src/volokitin_vision/detectors/field/v04/__init__.py).

To restore training geometry, expose an optional `settings` mapping with
integer `tile_size`, `overlap` and `input_size` entries. Explicit overrides
emit a warning when they change a saved value. Without saved geometry the
grid defaults to 1024 pixels with 192 pixels of minimum overlap. If the
runner omits `input_size`, keep the optional `default_input_size` attribute
consistent with the adapter's own default.
See [RF-DETR](../src/volokitin_vision/detectors/rfdetr/__init__.py).

## Training

`Model(adapter).train(...)` validates the [full-image splits](backend.md#train-on-your-own-classes)
and calls `adapter.fit(dataset, output_dir, settings)` in a temporary
directory. The adapter owns the architecture, preprocessing, optimization
and checkpoint format. Set `default_lr` for an adapter-specific learning
rate. Set `supports_crowd = True` only if the trainer handles the per-box
flags in `Frame.crowd`. Other adapters reject crowd annotations.

1. Train a separate detector, leaving the starting model usable.
2. Write a standalone `model.pt` inside `output_dir`. Preserve the exact
   dataset category IDs, names and head indices. Head indices follow
   ascending category ID.
3. Return `(trained_adapter, metadata, history)`. Use JSON-serializable
   dictionaries for metadata and history and include enough information
   to identify the parent checkpoint and recipe.
4. Check that the installed package restores the detector from `model.pt`
   in a fresh process. Compare predictions on the same image and device.

The [training runner](../src/volokitin_vision/training/__init__.py) checks
the category map, hashes the checkpoint, writes `config.json` and
`report.json`, then publishes the completed directory. See the
[Field class transfer code](../src/volokitin_vision/detectors/field/v04/train.py)
for an implementation. The report records `parent_version` (`0.4.0`,
`0.5.0`, `0.6.0` or `custom`) and `parent_sha256` separately from the trained
model's `checkpoint_sha256`. The new file keeps the v0.4.0 format and
reports the version `custom`.

## Experimental models

Install `python -m pip install -e '.[detail]'` from the checkout to try
either prototype. Both require local training data. No pretrained weights
are distributed for them.

### VV Spatial

The [Spatial adapter](../src/volokitin_vision/detectors/spatial.py) uses a
384-pixel core with 40 pixels of context. It processes four blocks at a
time and keeps up to 500 detections after class-wise suppression. Its
local evidence can be insufficient for large objects and nearby centers
can compete for the same cells.

```bash
volokitin-vision train --adapter spatial --dataset my_dataset --output-dir spatial-run --epochs 1 --lr 0.002
volokitin-vision predict photo.jpg --adapter spatial --checkpoint spatial-run/model.pt
```

Training batches contain 192-pixel crops. Omit external tiling and input
settings. To transfer a `vv-spatial/1` checkpoint, pass it to `train` with
`--checkpoint`. The trainer copies rows for matching class names, initializes
new rows and starts a fresh optimizer.

### DetailNet

The [DetailNet adapter](../src/volokitin_vision/detectors/detail.py) trains
on entire frames. Start with small images because full-frame gradients
consume substantial memory. Its head can represent only one center per
class per 8 × 8 cell. Training uses `--tile-size` as an internal patch size
in multiples of eight and `--batch-size` for gradient accumulation.

```bash
volokitin-vision train --adapter detail --dataset small_dataset --tile-size 128 --output-dir detail-run
volokitin-vision predict photo.jpg --adapter detail --checkpoint detail-run/model.pt
```

Keep the report for the training settings. The `vv-detail/1` checkpoint
stores the architecture, weights and class map.
