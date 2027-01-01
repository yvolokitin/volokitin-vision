# Data and model sources

The source code uses [Apache-2.0](LICENSE). The source checkout includes
the Paper 01 numerical supplement and VV-CarMap v2 selector. Training
images, VV Field checkpoints and optimizer state remain outside Git.
Each external source has its own terms.

## Songdo Vision v2

Robert Fonod, Haechan Cho, Hwasoo Yeo, Nikolas Geroliminis (2026). [Songdo Vision: Vehicle Annotations from High-Altitude BeV Drone Imagery in a Smart City, v2](https://doi.org/10.5281/zenodo.21728430). Zenodo. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Related work by the dataset authors includes [Advanced computer vision for
extracting georeferenced vehicle trajectories from drone imagery](https://doi.org/10.1016/j.trc.2025.105205),
Transportation Research Part C, 178, 105205 (2025).

| Archive | Frames | Published MD5 |
|---|---:|---|
| [train.zip](https://zenodo.org/records/21728430/files/train.zip?download=1) | 4,335 | 521fff93d9a2d0034d1133188cde8fb6 |
| [test.zip](https://zenodo.org/records/21728430/files/test.zip?download=1) | 1,084 | 4a84cebf5accd465e08e01bee6a3524e |

The Songdo study uses only the extracted training archive. Frames come from
video, so even distinct frames can share a viewpoint. The official test
split remained unused. Testing on independent captures is necessary before
drawing conclusions about new locations.

The Paper 01 supplement retains car coordinates for 126 validation and
175 evaluation frames under the Songdo attribution and CC BY 4.0 terms
above. It omits photos and unrelated metadata. The archive adds the
study's proposals, heatmaps, final detections and timing measurements.
The VV-CarMap v2 selector was trained on 108 Songdo frames. The source
checkout includes both files, checksums and a replay guide under
`papers/paper01/`.

The original preparation pipeline uses the following transformations.

- Map the source car category (ID 1, including vans and light vehicles)
  to local ID 0. The pretrained detector uses the COCO car class.
  Buses, trucks and motorcycles remain visible as background.
- Split source frames before cropping. The default training tiles measure
  512 × 512 pixels with a 416-pixel stride. Align the last crop to the edge.
  Keep up to 12 tiles per training frame, reserving about a quarter for
  background when possible. Prefer tiles covering previously unseen whole
  cars. Clip boxes to tile boundaries and save JPEGs. Keep every validation
  tile. The study protocols specify the inference grids separately.
- Retain the source attribution, license link and a description of the
  transformations with any redistributed examples.

The study uses Roboflow’s [RF-DETR Small](https://github.com/roboflow/rf-detr)
with [rfdetr 1.13.2](https://pypi.org/project/rfdetr/1.13.2/). Preserve
applicable attributions and license notices. The detector and VV-CarMap
selector are separate from the VV Field weights.

## VV Field COCO-80 model provenance

### VV Field v0.6.0

The weights of the [Research Preview](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.6.0)
continue epoch 60 of the v0.4.0 training described below and keep its
architecture. They are the average of nine sets: that epoch with
normalization statistics recomputed on 1,024 COCO train2017 images, three
branches of 6,000 steps and the ends of five cycles of 6,000 steps. All
parameters were trained, and the normalization statistics stayed fixed.

- The five cycles mixed 110,633 COCO train2017 images with 95,984
  COCO unlabeled2017 images. The threshold estimation pool had 96,000
  images before the exclusion of 16 near copies. Two of the branches used 48,000 labeled
  images and the third 48,000 unlabeled ones.
- D-FINE-L, trained by its authors on COCO, predicted the boxes for the
  unlabeled images. One branch also followed its feature maps. These
  weights therefore depend on another detector, unlike v0.4.0 and v0.5.0.
  The training record identifies the [D-FINE-L checkpoint](https://huggingface.co/ustc-community/dfine-large-coco/tree/aa8f8211545e4cff5adf52ea512f9ac74a9824ec)
  from a later comparison of the local model.safetensors digest with the
  upstream file. The revision was reconstructed after training.
- Near copies of evaluation images were removed from the unlabeled images of
  the cycles. The unlabeled branch came earlier, and four of its images are
  near copies of val2017 images. Four others are close to three images
  in the cutoff calibration and check sets.

The terms of ImageNet and COCO, described under v0.4.0, apply in the same
way. The unlabeled2017 images are also under their Flickr terms. The
SHA-256 of `VV-Field-v0.6.0.pt` is
`e7f576aafe66c36573584e6db442c03fce9556a310557c1a1b180e931a0aec24`.
The weights are distributed under Apache-2.0, which covers the author's
rights and does not clear these dataset terms. D-FINE and its COCO
weights are published by their authors under Apache-2.0.

### VV Field v0.5.0

The [Research Preview](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0)
starts from the [v0.4.0 checkpoint](#vv-field-v040) below. Both use the
same HGNetv2-B1 feature extractor and four detection heads. Fine-tuning
updated 815,728 of 5,903,772 parameters for eight epochs. The feature
extractor and normalization statistics stayed fixed. The release contains
the exponential moving average of the weights.

The training comparison (E14 in `docs/research/preview.md`) divided 110,607
COCO train2017 images into 102,415 for fitting, 4,096 for calibration and
4,096 for checking threshold transfer. All 110,607 images belong to the
115,753 images used to train v0.4.0. The calibration and transfer panels
are held out from the v0.5.0 fine-tuning only, not from the parent model,
so cutoffs fixed on them are probably optimistic. Each fitting image appeared four
times at original contrast
and four times at half contrast. The frozen parent on the original image
supplied additional class and localization targets.

Both released checkpoints were evaluated on the same 5,000 val2017
images using fixed weights and thresholds. This benchmark has been scored
repeatedly in earlier research, including the selection of earlier
releases, and no untouched test set exists for this comparison. See the
[paired comparison](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0-comparison.csv)
and [external checks](#additional-evaluation-data). The v0.5.0 code and
weights use Apache-2.0. See the [release notice](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/NOTICE) and the original
[COCO terms](https://cocodataset.org/dataset/termsofuse.htm). The
license covers the author's rights. The terms of ImageNet and COCO,
described under v0.4.0, apply to this checkpoint in the same way.
The SHA-256 of `VV-Field-v0.5.0.pt` is
`86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698`.

### VV Field v0.4.0

The detector uses [HGNetv2-B1](https://huggingface.co/timm/hgnetv2_b1.ssld_stage2_ft_in1k/tree/ec7014d7f1d0dd1ea2bf3012bc51dc95c5919fd2)
initialized from classification weights that timm publishes under
Apache-2.0. The upstream card lists ImageNet-1k and ImageNet-22k.
According to the [PaddleClas documentation](https://github.com/PaddlePaddle/PaddleClas/blob/release/2.6/docs/zh_CN/models/ImageNet1k/PP-HGNetV2.md),
the weights were trained with SSLD distillation on ImageNet-1k plus images
mined from ImageNet-22k and then fine-tuned on ImageNet-1k. The teacher
is not documented. ImageNet is provided for non-commercial research and
educational use. Projects such as timm and torchvision advise checking
whether dataset terms affect your use of pretrained weights.

Detection training used 115,753
[COCO train2017](https://cocodataset.org/#download) images for 100 epochs
and no other detection data. COCO annotations are under CC BY 4.0, and the
images remain under their Flickr terms.
The [released checkpoint](https://huggingface.co/yuravolokitin/vv-field-coco80/tree/f362238c60880c22f2bf9c29e63ff21e7066fb7a)
contains the final exponential moving average. Its SHA-256 is
`04769bcb49dfffccb0081fcc6a8f95f6abd0e635fd5ff35c2c791886eb8b0ec8`.

Evaluation uses the 5,000 original COCO val2017 images. The separate
4K and 8K development sample combines UAVid, SeaDronesSee and four
Overlai images. See the label limitations below. Apache-2.0 applies to
the v0.4.0 code and weights. See the [release notice](https://huggingface.co/yuravolokitin/vv-field-coco80/blob/f362238c60880c22f2bf9c29e63ff21e7066fb7a/VV-Field-v0.4.0-NOTICE.txt)
and the [COCO terms](https://cocodataset.org/dataset/termsofuse.htm).

### E60 and Origin research data

The local E60 preview started from HGNetv2-B2 with the timm weights
`hgnetv2_b2.ssld_stage2_ft_in1k`, which have the same ImageNet-1k and
ImageNet-22k distillation history as the B1 weights above.
The checkpoint comparison used one 100-epoch COCO run and selected the
epoch-60 weights after normalization and refinement. The source repository
identifies the backbone in `NOTICE`. The weight license for
v0.4.0 and v0.5.0 excludes E60. E60 weights and image partitions remain
outside this distribution.

VV Origin studies random initialization. The 5,000-image COCO validation
benchmark, a closed training-set reserve and a development panel drawn
later from train2017 serve different purposes. Prior models may have seen
the training photographs used for the later panel.

The revision 3 split (O15) starts
from 110,607 IDs. Removing 5,000 dev22 images and 1,270 further exclusions
leaves 104,337 train22 images. Origin 693 (O18)
trained on those images, then used the original 768-image dev panel.
No dev22 AP was measured. Group relatives by scene before splitting and
audit the sources of any teacher, cached features and normalization data.

The K09 windows study uses person labels on VisDrone DET training images
with ignore handling. Swimmer labels on SeaDronesSee provide a separate
transfer check. The synthetic 8K mosaics measure timing only. The research
index in the source repository covers checkpoint selection (F17), the
new split (O15) and window selection (V06–V08). K10 (V09)
reused 384 clean calibration images and 4,116 VisDrone B images, plus
297 SeaDronesSee frames. Its six pilots overlap the full evaluations.
The aggregate results in `docs/research/k10-results.csv` contain no
image identifiers. The image groups do not establish independent flights.
The local CPU checks in the source checkout use synthetic box coordinates
and optionally the repository banner or up to 32 local JPEG or PNG
photos. Paired checks compare detections before and after contrast,
blur and compression changes. They use no labels. Reports store content
hashes, counts and timings. Keep them outside version control and
review them for sensitive metadata before sharing. No dataset download
is required.

### VV Field v0.1.0 and v0.2.0

The [four v0.1.0 COCO Lab variants](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.1.0) share a trunk initialized
from [TorchVision ResNet-50 ImageNet-1K V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html).
After VisDrone2019-DET, the parent trained for 44,000 updates on [COCO train2017](https://cocodataset.org/#download).
Each variant continued for 150,000 COCO updates. [VV Field v0.2.0](https://huggingface.co/yuravolokitin/vv-field-coco80/tree/784f196475916919d8131a6404f648b3e171dfcf)
continued from v0.1.0 Wide-Rank for another 120,000 updates on 118,253
train2017 images. The release uses the highest-scoring of four continuations
on val2017. This selection makes the score exploratory.
Evaluation used the 5,000 val2017 images and original COCO instance annotations.

No separate license was published for these earlier weights. Their
[release note](https://huggingface.co/yuravolokitin/vv-field-coco80/blob/784f196475916919d8131a6404f648b3e171dfcf/README.md)
applies Apache-2.0 to the code and makes no general statement for the
weights. The Hugging Face repository that hosts them carries a repository-level
`apache-2.0` tag, and no statement says whether it extends to these weights.
No license was found at the official VisDrone source. Review the
[TorchVision weight notice](https://docs.pytorch.org/vision/stable/models.html),
[VisDrone release](https://github.com/VisDrone/VisDrone-Dataset) and
[COCO terms](https://cocodataset.org/dataset/termsofuse.htm) for your intended use.

## Additional evaluation data

The table lists uses and limits. It does not state the license of each
source, and some sources restrict commercial use. Check the terms at each
link before you use or redistribute the data.

| Source | Use and limits |
|---|---|
| [COCO-O Weather](https://github.com/alibaba/easyrobust/blob/b8175b02dd50345cd016835bdac5c3c266d82a3f/benchmarks/coco_o/README.md) | The v0.5.0 comparison used 530 of 961 images after filtering. The subset contains labels for 35 classes, 38 objects with both sides 20–30 px and no empty frames. Unmatched predictions can include unlabeled objects. |
| [Channel Islands Camera Traps](https://lila.science/datasets/channel-islands-camera-traps/) | The Nature Conservancy of California. Automated screening selected 23 possible background images, one per location. The [model card](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/MODEL-CARD.md) reports how many images triggered predictions. Confirm all classes are absent before estimating false alarms. |
| [UAVid](https://uavid.nl/) and [SAR-Tiny boxes](https://github.com/MingshuoXu/SAR-Tiny/tree/3adad0a42999bde360b9b668c6b9f5642361b2a5) | Two validation locations, 32 frames. Of 406 small boxes, 179 lack supporting human-mask pixels. Review disagreements before interpreting errors. |
| [SeaDronesSee OD v2](https://github.com/Ben93kie/SeaDronesSee) and [mirror](https://huggingface.co/datasets/dronefreak/SeaDronesSee/tree/234db521d5be5f2509f55bf67a1200885f4cb103) | Swimmers serve as a proxy for people on 45 frames. Other people can remain unlabeled. Check the original terms before redistributing. |
| [Overlai 8K](https://huggingface.co/datasets/Overlaiai/8K-Resolution/tree/9acdfe44b5612d4ec137d6b73c2ba58d1d6ebcfb/8K) | Four native 7680 × 4320 images. Local person labels are preliminary. Two Griffith Observatory frames share people and account for 190 of 192 labels. |
| [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) | The first 32,000 updates of the v0.1.0 parent used these data. The 548 validation images served as an outside check of v0.4.0, v0.5.0 and v0.6.0, which did not train on VisDrone. Retain the original categories and ignore regions for evaluation. |
| [UVG-VCM](https://ultravideo.fi/UVG-VCM/index.html), Tampere University | The FloorballGame regression uses RGB frames and v1.1 normalized boxes projected to source pixels. The upstream data are distributed under CC BY 4.0. |
| PASCAL VOC 2007 | An outside check with a paired bootstrap in the Panther Lake series, `experiments/ptl01` in the source repository. |
| [D-FINE](https://github.com/Peterande/D-FINE) | D-FINE-S serves as a reference detector in the same series. D-FINE-L supplied boxes for unlabeled images and a training-only feature target, also for v0.6.0. Code and COCO weights are under Apache-2.0 by their authors. |

## Okutama-Action sample audit

[Okutama-Action](https://github.com/miquelmarti/Okutama-Action/blob/b26c09d08326fde766811d526783d5ed345509e5/index.md)
is distributed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
Restrict this source to noncommercial diagnosis, keep it separate from
redistributable model training and contact the authors for other terms.
Use 4K videos. The separate frames archive is 1280 × 720.

The official sample ZIP has SHA-256
`9937ff33c1c95e6f0dc3643e48a4cec8e48e6d7004daca1d75d89b3a724581f6`.
With the legacy extra installed, run the following command from the checkout.

```bash
python tools/audit_okutama.py /path/to/1.1.1.mov /path/to/1.1.1.txt --ignore-editlist
```

The audit hashes the video and labels, reports areas in source pixels and
counts visible, in-bounds box pairs at IoU ≥ 0.90 within the same frame.
Review these pairs before treating them as duplicate annotations. The
script cannot establish alignment of the annotation content with people.

- The MOV has 2,272 indexed frames at 3840 × 2160. The default local FFmpeg
  and OpenCV decoders returned only 2,250 images. With the edit list ignored
  all 2,272 decoded. We visually checked alignment on zero-based frames 0,
  600, 1200, 1880 and 2260. Check alignment for each video before evaluation.
- There were 17,548 unique (track, frame) pairs. Excluding 2,014 lost rows
  leaves 15,534 targets, including 1,004 occluded and 13,927 interpolated.
  2,636 visible rows list multiple actions. Count each person once.
  The visible box for track 82 in frame 1880 extends to x=3845. Record a
  clipping correction to 3840 before COCO conversion.
- Every sample frame has visible labels. A five-frame spot check cannot
  establish exhaustive coverage across all 43 videos. Inspect bystanders,
  occlusion and clipping separately. Use one label variant per video.
  Group cameras by the last two components of the video name to prevent
  leakage from simultaneous recordings and preserve official splits.
