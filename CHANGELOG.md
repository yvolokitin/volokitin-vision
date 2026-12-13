# Changelog

## 0.4.0a1

First public alpha of Volokitin Vision for Python 3.11–3.13. Distributed under Apache-2.0.

- Run RF-DETR Small on whole images or overlapping tiles. Restore full-image coordinates, merge detections at tile boundaries and export JSON, COCO results and overlays.
- Validate COCO splits, fine-tune on custom classes, reload a standalone checkpoint and evaluate predictions on full frames.
- Use `Model`, `VVHiResSmall`, `load_model` and `register_adapter` from `volokitin_vision`. Add batch or full-frame detectors through the `volokitin_vision.detectors` entry point group.
- Keep the base install lightweight. Select `[rfdetr]` for inference, `[train]` for fine-tuning or `[detail]` for the experimental native model.
- Use `volokitin-vision` or `python -m volokitin_vision` for the CLI. The development command `vv` conflicts with another PyPI project. A scoped compatibility wrapper, Songdo modules and VV-CarMap remain in the checkout. The `[legacy]` extra supplies OpenCV for those scripts.

Model weights, images, datasets and research outputs are external. RF-DETR Small uses `rfdetr==1.13.2` and the `vv-hires/1` checkpoint format. Checkpoint compatibility and detector APIs may change during the alpha.
