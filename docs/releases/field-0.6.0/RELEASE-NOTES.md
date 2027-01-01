# VV Field v0.6.0 · Whole-image research preview

The new weights raise COCO box AP from **40.93 to 43.81** with the same 5.90 million parameters, input size and post-processing. The gain also shows on PASCAL VOC 2007 (62.78 → 66.35) and on VisDrone drone images (9.67 → 11.17 for whole images, 17.09 → 19.34 with tiles). Neither dataset was used in training. The default Field download stays at v0.4.0.

## Before you switch

- **Use package 0.6.0.** It recognizes this file and gives it a default score cutoff of **0.283**. The 0.5.0 wheel labels the file 0.4.0 and applies 0.25, which returns 33% more false boxes than v0.5.0.
- At 0.283 it found 1,279 more objects on COCO val2017 than v0.5.0 at 0.25, with 1.9% more false boxes. Cutoffs tuned for v0.4.0 or v0.5.0 do not carry over.
- **More detections on images without annotations.** On 108 such COCO images it returned 174 boxes against 139 for v0.5.0. v0.4.0 returned 166. On the 48 val2017 images without annotated objects the count rose from 76 to 93, above the preset limit of 83. Some boxes may correspond to real objects. Check the cutoff on representative backgrounds.
- The boxes for part of the training images were predicted by another detector, D-FINE-L. See the model card.
- On the same 5,000 COCO val2017 images the package evaluator scored 43.810049 AP on the Intel CPU and 43.810047 AP on an NVIDIA GeForce RTX 3090 (CUDA, FP32, TF32 disabled, batch size 8). The CUDA run gave 24.473728 AP on small objects. These measurements use the full ranked output, before the default score cutoff. Only COCO v0.6.0 was repeated on CUDA.

## Quick start

Extract this bundle to an empty directory. Open a terminal in it, create and activate a Python 3.11–3.14 virtual environment there and add your own photo.jpg. Use fresh output names. The wheel expects compatible dependencies, including PyTorch and torchvision. For an offline install, supply them in wheels/ and add --no-index --find-links wheels to pip install.

~~~sh
shasum -a 256 -c SHA256SUMS
python -m pip install "./volokitin_vision-0.6.0-py3-none-any.whl[field]"
volokitin-vision predict photo.jpg --adapter field --device cpu --checkpoint VV-Field-v0.6.0.pt --json result.json
~~~

The first command checks the extracted files on macOS and Linux. Use the explicit Field adapter and checkpoint together. The JSON reports boxes in the original image coordinates and the cutoff it used as `stats.score`. The package identifies the checkpoint by its SHA-256 digest, so keep the file as it is: a re-saved copy reports `custom` and gets the cutoff 0.25.

## Scope of the update

- The architecture, the 80 classes and the checkpoint format are those of v0.4.0 and v0.5.0. All parameters were trained further from epoch 60 of the v0.4.0 training run.
- The weights are the plain average of nine weight sets from learning-rate cycles on labeled COCO train2017 images and unlabeled COCO images with boxes from D-FINE-L.
- AP rose for 79 of 80 COCO classes against v0.5.0. Small-object AP rose from 20.86 to 24.47.
- Package 0.6.0 gives each model its own default cutoff, reports `custom` for any altered file and keeps the fixes made since the 0.5.0 wheel. It accepts Python 3.14.
- The evaluation covers a single 640 × 640 view, plus tiles on VisDrone. Validate thresholds on separate, representative data before deployment, including empty scenes.

Read the [model card](MODEL-CARD.md), [metrics](VV-Field-v0.6.0-metrics.json), [Russian instructions](README-RU.md), [license](LICENSE) and [attribution](NOTICE). The bundle includes a wheel, a Python source distribution, weights, evaluation tables and SHA256SUMS. It contains no training images or runtime dependency wheels.
