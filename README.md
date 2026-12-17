![Volokitin Vision — four cars marked on a highway interchange](https://raw.githubusercontent.com/yvolokitin/volokitin-vision/main/assets/volokitin-vision-1280x640.jpg)

# Volokitin Vision · VV Field v0.4.0

**40.77 box AP on COCO val2017 · 5.90 million parameters · 80 classes**

VV Field detects people, vehicles and other objects in photographs. Run it
offline, export boxes in original image coordinates or fine-tune the detector
on your own classes. This research preview accepts 4K and 8K images.
[Read the limits of tiled detection](#people-in-4k-and-8k-images) before using it on aerial photos.

[Download the app and weights · 23.0 MiB](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.zip) ·
[Weights only](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.pt) ·
[Python source](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-source.zip) ·
[Checksums](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/SHA256SUMS) ·
[Release notes](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.4.0) ·
[Hugging Face](https://huggingface.co/yuravolokitin/vv-field-coco80)

**Looking for the Songdo paper?** [Reproduce the study](papers/paper01/README.md)
with the bundled VV-CarMap weights and saved RF-DETR Small detections.
The results below are for VV Field.

## Quick start

Use Python 3.11–3.13 in a fresh environment with compatible PyTorch and
torchvision builds. Replace `photo.jpg` with your own image. Run the ZIP
directly, without extracting it.

```bash
python -m pip install 'torch>=2.6' 'torchvision>=0.21' 'Pillow>=10.1,<14' 'numpy>=1.26,<3'
curl -fL -o VV-Field-v0.4.0.zip https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0.zip
echo 'e23298903d953472ba6975fd88ee8a42a83b0b3ef8c50da0bc3f094aa8ab6520  VV-Field-v0.4.0.zip' | shasum -a 256 -c - &&
  python -I VV-Field-v0.4.0.zip verify &&
  python -I VV-Field-v0.4.0.zip predict photo.jpg --output result
```

Open `result/overlay.jpg` to see the detections. The same directory contains
`predictions.json` and `summary.json`. Choose a new output directory for each run.
Use `--device cpu`, `--device cuda` or `--device mps` to select a device.

The release ZIP contains the v0.4.0 model definition, inference code, fine-tuning
tools and COCO evaluator. The repository CLI at this release supports VV Field
through v0.2.0. Use the ZIP for v0.4.0, including when you download the weights
separately. With the source-only ZIP, use `--weights VV-Field-v0.4.0.pt`
for COCO or `--checkpoint trained/model.pt` for your own weights.

## COCO results

| VV Field | Parameters | Box AP | AP50 | AP75 | Small | Medium | Large |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **v0.4.0** | **5.90M** | **40.77** | **58.94** | **43.16** | **20.80** | **44.37** | **57.15** |
| v0.2.0 | 9.84M | 35.42 | 54.05 | 38.43 | 19.31 | 39.49 | 46.23 |

The new model gains **5.36 AP** over the previous public release with **40% fewer
parameters**. AP improved in 76 of 80 classes. Person AP rose from 51.40 to
54.90. The change uses unrounded scores. A paired bootstrap over images
(1,000 draws) gave a 95% interval of **+4.87 to +6.01 AP**. It measures image
sampling uncertainty only.

Both runs used one view per image on all 5,000 COCO val2017 images on an
RTX 3090. Box AP averages precision over IoU thresholds from 0.50 to 0.95
and all categories. v0.4.0 uses a 640 × 640 input. v0.2.0 added a 64-pixel
border on each side of its 640-pixel window. Architecture, training and
preprocessing all changed between releases.

[All metrics](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-metrics.json) ·
[AP by class](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-classes.csv) ·
[Paired comparison](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-comparison.csv)

### How the detector works

VV Field combines four feature maps at strides of 4, 8, 16 and 32 pixels.
A separate path extracts local RGB contrast and feeds the finest map.
The maps exchange information in both directions. Each detection head
predicts class scores and a distance distribution for each box edge.

Of 5,903,772 parameters, 2,197,004 belong to the HGNetv2-B1 feature extractor.
Training started from an [ImageNet classifier](https://huggingface.co/timm/hgnetv2_b1.ssld_stage2_ft_in1k/tree/ec7014d7f1d0dd1ea2bf3012bc51dc95c5919fd2)
and used 115,753 COCO train2017 images for 100 epochs on four RTX 3090s
(361,800 updates, global batch size 32). The release contains the exponential
moving average of the weights at the end of training.

## People in 4K and 8K images

Start with the default whole-image pass. It fits the photo into a 640-pixel
square, which can hide small objects. The experimental `--tiled` mode adds
overlapping crops at original resolution.

```bash
python -I VV-Field-v0.4.0.zip predict photo.jpg --classes person --output people
python -I VV-Field-v0.4.0.zip predict photo.jpg --classes person --tiled --score 0.65 --output tiles
```

**Tiled person AP fell from 19.84 to 16.88** on 77 development images at 4K
and four at 8K. With a score above 0.25 and IoU of at least 0.50, v0.4.0
found 434 of 771 labels with 2,162 unmatched detections. v0.2.0 found 312
with 243 unmatched detections. A score above 0.65 reduced the v0.4.0 counts
to 275 matches and 214 unmatched detections. Tune this threshold on your own
validation images.

The sample uses swimmer labels as a proxy for people in SeaDronesSee.
One scene group accounts for 190 of 192 preliminary 8K labels.
[High-resolution measurements](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-hires.json) report AP on a 0–1 scale.

## Train on your own classes

Put upright photos and a COCO detection file named `_annotations.coco.json`
in each of `my_dataset/train/` and `my_dataset/valid/`. Use the same class IDs
and names in both splits. Keep related scenes in one split. The README inside
the ZIP includes an annotation example.

```bash
python -I VV-Field-v0.4.0.zip train --dataset my_dataset --epochs 1 --device cpu --output trained
python -I VV-Field-v0.4.0.zip predict photo.jpg --checkpoint trained/model.pt --output custom
```

This updates the four detection heads on CPU or CUDA while keeping the feature
extractor and normalization statistics fixed. One epoch checks the workflow.
Evaluate the saved checkpoint on separate images before deployment.

## Reproduce the COCO evaluation

Place the original images in `/path/to/coco/val2017/` and the annotations in
`/path/to/coco/annotations/instances_val2017.json`.

```bash
python -m pip install pycocotools==2.0.11
python -I VV-Field-v0.4.0.zip evaluate --root /path/to/coco --batch-size 8 --output evaluation
```

The evaluator keeps up to 100 detections per image. The reference score was
40.7747 AP on an RTX 3090. A separate run with the packaged weights scored
40.7731 AP on an Apple M4 Max. Device and batch size can affect the last digits.

## License and citation

The **v0.4.0 code and weights** are available under [Apache-2.0](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-LICENSE.txt).
See the [attribution notice](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.4.0/VV-Field-v0.4.0-NOTICE.txt) and
[COCO terms](https://cocodataset.org/dataset/termsofuse.htm).
Earlier weights retain their [original terms](https://huggingface.co/yuravolokitin/vv-field-coco80/blob/784f196475916919d8131a6404f648b3e171dfcf/README.md).

When [citing the software](CITATION.cff), include the Git revision and model version.

[Songdo study](papers/paper01/README.md) ·
[Repository CLI](docs/backend.md) ·
[Earlier experiments](benchmarks/README.md) ·
[Repository license](LICENSE)
