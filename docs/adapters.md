# Detector contracts

`load_model("rfdetr", weights=path)` and `VVHiResSmall(weights=path)` share
the same RF-DETR implementation. Use `load_model("detail", checkpoint=path)`
for the experimental native model. A checkpoint never selects executable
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
