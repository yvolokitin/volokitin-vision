# VV Field v0.6.0

**Intended use** • Whole-image object detection for the 80 COCO classes. Research preview. Against v0.5.0 it raises COCO box AP from 40.93 to 43.81 with the same network, and it gains on two datasets that took no part in its training. Its scores run higher, so its default cutoff is **0.283**. Package 0.6.0 applies it when no score is given. At that cutoff it found 1,279 more objects on COCO val2017 than v0.5.0 at 0.25, with 1.9% more false boxes. On 108 COCO images without annotated objects it returned about a quarter more boxes than v0.5.0. Some detections may correspond to real objects. Cutoffs tuned for earlier versions do not carry over.

## Checkpoint

| Property | Value |
|---|---|
| Author | Yura Volokitin |
| CUDA evaluation | 1 January 2027 |
| File | VV-Field-v0.6.0.pt |
| SHA-256 | e7f576aafe66c36573584e6db442c03fce9556a310557c1a1b180e931a0aec24 |
| Model size | 5,903,772 parameters, 24,078,798 bytes, 20.7 GFLOPs at 640 × 640 |
| Input | One 640 × 640 view, results in original image coordinates |
| Output | At most 100 boxes per image after per-class NMS at IoU 0.55 over 800 candidates |
| Default cutoff | Scores above 0.283 |
| Formats | PyTorch checkpoint only. No exports or quantized variants |
| Lineage | Epoch 60 of the VV Field v0.4.0 training run, HGNetv2-B1 feature extractor, four detection heads |
| Training data | COCO train2017 with its labels and COCO unlabeled2017 with boxes predicted by D-FINE-L. The feature extractor starts from timm HGNetv2-B1 weights trained with SSLD distillation on ImageNet-1k and images mined from ImageNet-22k |
| License | Apache-2.0 for the package and these weights. Dataset terms may still apply to your use. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [data sources](https://github.com/yvolokitin/volokitin-vision/blob/main/DATASETS.md#vv-field-v060) |

The file uses the v0.4.0 serialization, so neither its name nor its contents name the release. Package 0.6.0 identifies v0.6.0 by the exact file digest and gives it the cutoff of 0.283. A re-saved, fine-tuned or otherwise altered file reports the version `custom` and gets 0.25. **The 0.5.0 wheel does not know this file.** It labels it 0.4.0 and applies 0.25, which returns 33% more false boxes than v0.5.0. Use package 0.6.0, or pass `--score 0.283` yourself.

## How the weights were made

The checkpoint is the plain average of nine weight sets that continue one starting point: epoch 60 of the v0.4.0 training run with normalization statistics recomputed on 1,024 training images. Three sets come from short branches of 6,000 steps, and five are the ends of five learning-rate cycles of 6,000 steps each. All parameters were trained, the feature extractor included. The normalization statistics stayed fixed after they were recomputed.

The cycles mixed 110,633 COCO train2017 images with 95,984 COCO unlabeled2017 images. The team used a pool of 96,000 unlabeled images to set pseudo-label thresholds and excluded 16 near copies from the cycles. **The boxes on the unlabeled images were predicted by another detector**, D-FINE-L, which its authors trained on COCO train2017 and publish under Apache-2.0. One of the short branches also followed its intermediate feature maps. The gain came from averaging together with the mixed data. The last cycle alone was no better than its starting point.

Each branch ran once on one Intel integrated GPU. The three short branches used seed 1 and the five-cycle run used seed 2. There were no independent repeats of the full recipe. The [training tools](https://github.com/yvolokitin/volokitin-vision/tree/main/experiments/ptl01) are published. The intermediate weights and the raw predictions are not.

## Validation

FP32, release suppression at IoU 0.55, at most 100 detections per view, one 640 × 640 view per image except for the tiled row. All three checkpoints ran on the same images on one Windows computer with an Intel Core Ultra 9 386H. The COCO pass used OpenVINO, with v0.4.0 and v0.5.0 on the CPU and v0.6.0 on the integrated GPU. The other datasets used PyTorch on the integrated GPU. The 95% intervals come from a paired bootstrap over images, with 1,000 resamples on val2017 and 300 elsewhere. They describe sensitivity to the choice of images. They do not cover the spread between trainings, grouped scenes or deployment shifts.

| Box AP, 0–100 | Images | v0.4.0 | v0.5.0 | v0.6.0 | v0.6.0 minus v0.5.0 |
|---|---:|---:|---:|---:|---|
| COCO val2017 | 5,000 | 40.773 | 40.930 | **43.810** | +2.881 (+2.464 to +3.278) |
| PASCAL VOC 2007, 20 classes | 9,946 | 62.319 | 62.775 | **66.350** | +3.575 (+3.245 to +3.835) |
| The same at 0.35 contrast | 9,946 | 60.015 | 60.510 | **64.386** | +3.876 (+3.511 to +4.174) |
| VisDrone val, whole image | 548 | 9.647 | 9.670 | **11.171** | +1.501 (+1.167 to +1.899) |
| VisDrone val, 640-pixel tiles | 548 | 17.006 | 17.091 | **19.339** | +2.248 (+1.770 to +2.648) |

| COCO val2017 | v0.4.0 | v0.5.0 | v0.6.0 |
|---|---:|---:|---:|
| AP50 | 58.934 | 59.137 | 62.888 |
| AP75 | 43.165 | 43.384 | 46.429 |
| AP small | 20.800 | 20.856 | 24.474 |
| AP medium | 44.358 | 44.479 | 47.331 |
| AP large | 57.143 | 57.498 | 60.035 |
| AR100 | 56.396 | 56.538 | 59.631 |
| AR small | 35.680 | 35.502 | 38.691 |

AP rose for 79 of 80 classes against v0.5.0. Hair drier fell by 6.75 points, a class with 11 objects in val2017. No intervals were computed per class. On this computer v0.5.0 reads 40.930, against 40.929 in its own release on an RTX 3090. See the [12 metrics](VV-Field-v0.6.0-comparison.csv), the [class breakdown](VV-Field-v0.6.0-classes.csv) and the [machine-readable results](VV-Field-v0.6.0-metrics.json).

On the same 5,000 COCO val2017 images the package evaluator scored 43.810049 AP on the Intel CPU and 43.810047 AP on an NVIDIA GeForce RTX 3090 (CUDA, FP32, TF32 disabled, batch size 8). The CUDA run gave 24.473728 AP on small objects. The evaluation wheel had SHA-256 `a9134f7c36783a536a2d8bc70538e4026aea16e48e88431bdb8156d978c1c213`. The packaged wheel has the same Python files. Only its description and RECORD changed. These measurements use the full ranked output, before the default score cutoff. With scores above 0.283 the two runs had the same TP, FP and ignored counts for every image. The coordinates and low-score predictions were not bitwise identical.

On VisDrone the ten classes were mapped to the matching COCO classes: pedestrian and people to person, car and van to car, bicycle, truck and bus to the classes of the same name, and motor to motorcycle. Other classes and ignore regions counted neither as hits nor as errors, and up to 500 boxes per image were scored. PASCAL VOC 2007 used its 20 classes on 9,946 images after 17 images close to training images were removed.

## At the default cutoff

The cutoff of 0.283 was chosen on 1,250 COCO train2017 images held out from this training, to match the false-box count of v0.5.0 at 0.25. The team then checked this cutoff on another 1,250 images before measuring its operating point on val2017. The first val2017 AP measurement for these weights preceded calibration. AP uses the full ranked output. Matches use IoU ≥ 0.50.

| Data | True detections, v0.5.0 at 0.25 → v0.6.0 at 0.283 | False boxes |
|---|---:|---:|
| COCO val2017 | 26,432 → 27,711 | 42,533 → 43,329 |
| PASCAL VOC 2007 | 22,893 → 23,275 | 42,344 → 42,144 |
| VisDrone val, whole image | 14,942 → 15,750 | 23,317 → 20,398 |
| VisDrone val, tiles | 23,006 → 23,324 | 51,362 → 39,154 |

At 0.25 v0.6.0 returned 28,353 true detections and 56,604 false boxes on val2017. The [operating points](VV-Field-v0.6.0-points.csv) list every row with ignored boxes, images with a false box and matches of objects from 20 to 30 pixels.

## Limitations

- **More detections on COCO images without annotated objects.** On 48 such val2017 images the count rose from 76 to 93, exceeding the preset limit of 83. For another 60 train2017 images the count rose from 63 to 81. Of those 60, 14 were in the cutoff calibration set and two were in the cutoff check set. The earlier training run saw the remaining 44. The direction of any resulting bias is unknown. The combined counts were 139 and 174, with a paired difference of +35 (interval +9 to +64). Some boxes may mark real objects without annotations. Validate the cutoff on representative backgrounds.
- More accurate detectors exist at this compute cost. See [how VV Field compares](https://github.com/yvolokitin/volokitin-vision#how-vv-field-compares). No standard latency figure exists for this checkpoint. Its architecture is that of v0.4.0.
- COCO val2017 was scored repeatedly in the development of this project. These weights were chosen on held-out training images and fixed before their first val2017 pass. PASCAL VOC 2007 served as a second check while the weights were selected, so VisDrone is the more independent result. Neither was used for training.
- One short branch using unlabeled images included four near copies of val2017 images and four near copies of three held-out images. The later cycles excluded these images but inherited weights from that branch. Excluding the four affected val2017 images from both evaluations leaves 4,996 images. On this subset, AP was 40.922 for v0.5.0 and 43.802 for v0.6.0. This sensitivity check uses the existing predictions.
- The model depends on another detector for part of its training boxes. It is not a COCO-train2017-only model in the sense of v0.4.0 and v0.5.0.
- Open evaluations include a full macOS run, COCO-O, night scenes, native 4K and 8K frames, fine-tuning from this checkpoint, accuracy by region, lighting, camera type or group of people. The `person` class locates people and does not identify them.
- Do not use the detector alone for safety-critical decisions.

Training images, validation images, raw predictions and optimizer state are not included. The Apache-2.0 license covers the author's rights in the code and checkpoint. It does not convey rights to datasets or dependencies and does not clear the terms of ImageNet or COCO.
