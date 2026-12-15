# Changelog

## Unreleased

- Use [VV Field v0.2.0](benchmarks/fieldnext.md#results) by default in
  `tools.fetch_field`. The [Hugging Face model](https://huggingface.co/yuravolokitin/vv-field-coco80)
  reached 35.42 COCO box AP. Use `--version 0.1.0` or the previous
  `--variant` options for archived weights. Model versions are independent
  of Python package versions.

- Publish four [VV Field COCO-80 models](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.1.0)
  and add a [SHA-256 verified downloader](tools/fetch_field.py) with offline
  extraction. Replay all four COCO prediction streams and record
  [native-resolution results](benchmarks/cocolab-native.csv).
- Add the standalone VV Field detector and the `[field]` extra. Predict on
  original frames, transfer the trained network to custom COCO categories,
  save a checkpoint with its inference settings and restore it offline.
- Add COCO-80 transfer, a fourth prediction level for large objects and
  [paired COCO measurements](benchmarks/field32-coco.md). Include the
  [COCO Lab](benchmarks/cocolab.md) training queue and offline verifier.
- Record [VV Field measurements](benchmarks/field32.md), [Pilot 31](benchmarks/cuda31.md)
  and the [compact model refinement study](benchmarks/rank32.md).
- Protect nested and neighboring detections at tile boundaries. The experimental
  context mode can fall back to tiled inference if the overview runs out of memory.
  Replaying an older checkpoint with this merger may change final detections.
- Preserve JSON and COCO results on overlay failures and keep operating counts
  at the requested score during AP evaluation.
- Exclude subpixel RF training targets after resizing. RF now saves version 2
  checkpoints and loads versions 1 and 2. Use the current reader for new models.
- Check wheel RECORD, dependency markers and Python requirements. Pin build tools.
- Record the Pilot 29 CUDA result and pin the decision rule separately from collection.

- Add the experimental `spatial` native detector. Train a multiclass model, reload a standalone checkpoint and transfer shared weights by class name. RF-DETR Small remains the default.
- Add paired source-resolution experiments, a VisDrone DET evaluator, cross-view refinement studies and an offline CUDA training queue to the source checkout.

## 0.4.0a1

First public alpha of Volokitin Vision for Python 3.11–3.13. Distributed under Apache-2.0.

- Run RF-DETR Small on whole images or overlapping tiles. Restore full-image coordinates, merge detections at tile boundaries and export JSON, COCO results and overlays.
- Select `--mode context` to check tile boundaries against a full-frame prediction. The default `tiled` mode uses local evidence. Both modes keep seam decisions consistent across score thresholds.
- Recover eligible training boxes missed by every grid crop and record coverage in the version 3 tile manifest.
- Respect the output umask, check hard-link support before inference and report a missing local weights file in offline mode.
- Validate COCO splits, fine-tune on custom classes, reload a standalone checkpoint and evaluate predictions on full frames.
- Use `Model`, `VVHiResSmall`, `load_model` and `register_adapter` from `volokitin_vision`. Add batch or full-frame detectors through the `volokitin_vision.detectors` entry point group.
- Keep the base install lightweight. Select `[rfdetr]` for inference, `[train]` for fine-tuning or `[detail]` for the experimental native model.
- Use `volokitin-vision` or `python -m volokitin_vision` for the CLI. The development command `vv` conflicts with another PyPI project. A scoped compatibility wrapper, Songdo modules and VV-CarMap remain in the checkout. The `[legacy]` extra supplies OpenCV for those scripts.

Model weights, images, datasets and research outputs are external. RF-DETR Small uses `rfdetr==1.13.2` and the `vv-hires/1` checkpoint format. Checkpoint compatibility and detector APIs may change during the alpha.
