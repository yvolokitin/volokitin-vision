# Detector contracts

`load_model("rfdetr", weights=path)` and `VVHiResSmall(weights=path)` share
the same RF-DETR implementation. Use `load_model("detail", checkpoint=path)`
for the first native model or `load_model("spatial", checkpoint=path)` for
the multiclass source-resolution model. A checkpoint never selects executable
code. The caller chooses a trusted adapter. Use a new Python process to
test loading from just the checkpoint and the installed package.

## Registration

In Python, `register_adapter("my-detector", factory)` registers a factory for
the current process. For the CLI and the collector, publish the same callable
as an entry point in your **own** installed package.

```toml
[project.entry-points."volokitin_vision.detectors"]
my-detector = "my_detector:factory"
```

The factory accepts keyword arguments `device`, `weights` and `checkpoint`.
It must return an initialized adapter, or a trainer for a model that has no
initial weights. Reject unsupported modes and incompatible weights explicitly.
Built-in names take precedence and ambiguous plugin names fail. Select with
`volokitin-vision predict photo.png --adapter my-detector --mode native --checkpoint model.pt`
or set `"adapter": "my-detector"` in a collection config.

## Inference

Implement [the detector protocols](../src/volokitin_vision/detectors/__init__.py).
Use one immutable `Category(category_id, name, head_index)` per class. Report
`backend`, `version`, `device`, `synchronize()` and preferably `weights_sha256`,
`dtype`, `runtime` and `max_detections`. Return `Prediction(head_index, score,
xyxy)` objects using half-open coordinates in the supplied image. The runner
filters on score and class, clips geometry and reports dropped counts.

- Batch models implement `predict_batch(images, score, *, input_size=None)`.
  Restore the coordinates of each supplied crop inside the adapter. The
  runner adds frame offsets and merges the resulting observations.
  To restore trained geometry, expose an optional `adapter.settings` mapping
  with integer `tile_size`, `overlap` and `input_size` entries after training
  and loading. Explicit prediction options override them with a warning.
  With no settings the built-in grid uses 1024 and 192. Without an explicit
  or saved input size the runner omits the keyword and uses the adapter's
  optional `default_input_size` for reporting. Keep it consistent with the
  actual default in `predict_batch`.
- Frame models implement `predict_frame(image, score)`. The image is upright
  8-bit RGB at source size. The model owns all patching, routing, suppression
  and internal limits. Optional `frame_stats()` returns additional telemetry.
  Core measurement fields take precedence.

## Training

`Model(adapter).train(...)` validates both full-frame splits and calls
`adapter.fit(dataset, output_dir, settings)` in a private staging directory.
Return `(trained_adapter, metadata, history)`. Write a standalone `model.pt`
in that directory, restore category IDs and names exactly, and keep the
source model untouched. Return JSON-serializable metadata and history.
The runner checks the class map, hashes the checkpoint, writes the report
and publishes the complete directory. Implement changes to architecture,
optimizer, encoding and checkpoint version exclusively inside the adapter.
See [RF-DETR](../src/volokitin_vision/detectors/rfdetr/fit.py) and the
[native trainer](../src/volokitin_vision/detectors/detail.py).

The native trainer uses `tile_size` as the internal patch size (multiple
of eight), `batch_size` as the gradient accumulation group size, and
`epochs`, `seed` and `lr` for optimization. It reads entire frames. External
crop overlap, visibility filters and image resizing have no role in its loss.
The prototype's `vv-detail/1` files preserve its architecture, weights and
class map. Keep the report for the training settings. Its deployments remain
experimental, as documented in [Pilot 05](../benchmarks/pilot05.md).

## VV Spatial

The [spatial adapter](../src/volokitin_vision/detectors/spatial.py) receives the
full RGB image and creates internal blocks with a 384-pixel core, 40 pixels of
context and padding at the image boundary. It uses four blocks per batch, up
to 100 local peaks per block, per-class NMS at 0.50 and 500 final detections.
The adapter advertises fixed inference settings. Non-default batch size and
NMS arguments fail early. For training, `batch_size` controls the number of
192-pixel crops per update. Omit external tiling and network input settings.

Use `load_model("spatial", device="cpu")` for training from scratch. An
untrained adapter cannot predict. `load_model("spatial", checkpoint=path)`
restores a `vv-spatial/1` model with the detector variant, sparse class IDs,
head indices and full state dictionary. Its `train` method initializes a
separate detector, copies shared layers, copies output rows with identical
names and leaves new rows at their seeded initialization. The source remains
usable. No optimizer state is transferred. Only load trusted checkpoints.

This route supervises each training center in a focused crop and adds a
uniform crop per image. It can encode a large box extending beyond the crop
but only sees local evidence. Multiple coincident centers can exhaust the
available cells. Neighboring same-class peaks compete. See [the controlled
study](../benchmarks/pilot17.md) for limitations and the independent research
sampler. The [cross-view experiment](../benchmarks/pilot21.md) uses a separate
head trained on detections produced by a frozen external model.
