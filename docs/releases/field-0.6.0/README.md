# VV Field v0.6.0 · release files

Research preview evaluated on 1 January 2027. These are the documents and tables of the [GitHub release](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.6.0). The weights, the wheel and the bundle are attached to the release and are not stored in Git.

| File | Content |
|---|---|
| [MODEL-CARD.md](MODEL-CARD.md) | Intended use, how the weights were made, validation and limitations |
| [RELEASE-NOTES.md](RELEASE-NOTES.md) | What changed and what to check before switching |
| [README-RU.md](README-RU.md) | Instructions in Russian |
| [VV-Field-v0.6.0-comparison.csv](VV-Field-v0.6.0-comparison.csv) | 12 COCO metrics for v0.4.0, v0.5.0 and v0.6.0 |
| [VV-Field-v0.6.0-classes.csv](VV-Field-v0.6.0-classes.csv) | AP of the 80 classes for the three versions |
| [VV-Field-v0.6.0-points.csv](VV-Field-v0.6.0-points.csv) | True detections and false boxes at the default cutoffs on four datasets |
| [VV-Field-v0.6.0-metrics.json](VV-Field-v0.6.0-metrics.json) | Aggregate metrics, intervals, operating points, CUDA repeat and images without annotations |
| [SHA256SUMS](SHA256SUMS) | Digests of the release files |
| [LICENSE](LICENSE), [NOTICE](NOTICE) | Apache-2.0 and attribution, as shipped in the bundle |

## Download

```bash
python -m tools.fetch_field --version 0.6.0 --output VV-Field-v0.6.0.pt
```

The command runs from the root of a source checkout and verifies the SHA-256
`e7f576aafe66c36573584e6db442c03fce9556a310557c1a1b180e931a0aec24` before it writes the file. Without a checkout, take the [bundle](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/VV-Field-v0.6.0.zip) and follow the [quick start](https://github.com/yvolokitin/volokitin-vision#quick-start).

## Evaluation protocol

- **Inference.** One 640 × 640 view per image, FP32, per-class NMS at IoU 0.55 over 800 candidates and at most 100 boxes per view. VisDrone used the package modes `whole` and `tiled` unchanged, with scores above 0.01 and up to 500 boxes per image.
- **Hardware and runtime.** One Windows 11 computer with an Intel Core Ultra 9 386H. The COCO comparison ran in OpenVINO 2026.5.1, with v0.4.0 and v0.5.0 on the CPU and v0.6.0 on the integrated GPU. PASCAL VOC 2007 and VisDrone ran in PyTorch 2.16.0 on the integrated GPU for all three checkpoints. The package evaluator ran in PyTorch on the CPU and gave the same AP to the third decimal.
- **Scoring.** pycocotools 2.0.11, box AP on a 0–100 scale over the full capped list without a score filter.
- **Intervals.** Paired bootstrap over images against v0.5.0, 95% percentile interval, 1,000 resamples on val2017 and 300 on PASCAL VOC 2007 and VisDrone. The empty-scene interval uses 10,000.
- **Operating points.** One-to-one, score-ordered matches of the same class at IoU ≥ 0.50. Unmatched predictions covered at least halfway by a crowd region of the same class are ignored.
- **Conditions set in advance.** Six checks with pass limits were written down before the first number of this validation. Five passed. On the 48 val2017 images without annotated objects the count rose from 76 to 93, above the preset limit of 83. Some boxes may correspond to real objects. Check the cutoff on representative backgrounds.

To repeat the COCO number with the package:

```bash
python -m pip install -e '.[field,coco]'
volokitin-vision evaluate-coco --checkpoint VV-Field-v0.6.0.pt --root /path/to/coco --batch-size 8 --device cpu --output evaluation-060
```

On the same 5,000 COCO val2017 images the package evaluator scored 43.810049 AP on the Intel CPU and 43.810047 AP on an NVIDIA GeForce RTX 3090 (CUDA, FP32, TF32 disabled, batch size 8). The CUDA run gave 24.473728 AP on small objects. These measurements use the full ranked output, before the default score cutoff. Use `--device cuda` instead of `--device cpu` to repeat the CUDA check.

## Not covered

The results of v0.4.0 and v0.5.0 in these tables were measured again on the same computer, so their last digit can differ from their own releases: v0.5.0 reads 40.930 here and 40.929 there. Open checks include a full macOS evaluation, speed, night scenes, 4K and 8K frames and fine-tuning. The intermediate weights and the raw predictions are not published.

See also the [summary in the main README](https://github.com/yvolokitin/volokitin-vision#vv-field-v060-results) and the [data sources](https://github.com/yvolokitin/volokitin-vision/blob/main/DATASETS.md#vv-field-v060).
