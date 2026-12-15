# Источники данных и весов

## Songdo Vision v2

Robert Fonod, Haechan Cho, Hwasoo Yeo, Nikolas Geroliminis (2026). [Songdo Vision: Vehicle Annotations from High-Altitude BeV Drone Imagery in a Smart City, v2](https://doi.org/10.5281/zenodo.21728430). Zenodo. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Связанная работа авторов — [Advanced computer vision for extracting georeferenced vehicle trajectories from drone imagery](https://doi.org/10.1016/j.trc.2025.105205), Transportation Research Part C, 178, 105205 (2025).

| Файл | Кадры | MD5 по каталогу |
| --- | ---: | --- |
| [train.zip](https://zenodo.org/records/21728430/files/train.zip?download=1) | 4 335 | 521fff93d9a2d0034d1133188cde8fb6 |
| [test.zip](https://zenodo.org/records/21728430/files/test.zip?download=1) | 1 084 | 4a84cebf5accd465e08e01bee6a3524e |

Команда подготовки читает только train.zip после извлечения. Официальное разбиение случайное, исходники взяты из видео. При работе с тестом учитывай сходство ракурсов. Для оценки обобщения нужна независимая съёмка.

Изменения данных при запуске кода

- Берём COCO-рамки car, включая фургоны и лёгкие автомобили по определению авторов. В исходнике id 1, в локальной выборке id 0. Для стартовой модели до обучения используется класс car из COCO.
- Исключаем bus, truck, motorcycle из целевых классов. Их изображения остаются в качестве фона для задачи car.
- Разделяем исходные кадры на train и valid. По умолчанию используем окна 512×512 и шаг 416, последнее окно выравниваем по краю. Берём до 12 окон для каждого обучающего кадра, примерно четверть по возможности отводим под фон. Остальные выбираем по числу новых целых машин. Все пересекающие окно рамки обрезаем по его границам. Кадры сохраняем в JPEG. В valid оставляем все окна.
- При распространении изображений, фрагментов или примеров разметки сохрани авторство, ссылку на источник и лицензию, а также укажи изменения. Приложи эти сведения к распространяемым файлам.

## Модель

[RF-DETR](https://github.com/roboflow/rf-detr) от Roboflow. В проекте используется [rfdetr 1.13.2](https://pypi.org/project/rfdetr/1.13.2/), вариант Small, Apache 2.0. Перед распространением сохрани применимые сведения об авторстве, LICENSE и NOTICE. У других вариантов могут быть иные лицензии.

- [Предобученные варианты](https://rfdetr.roboflow.com/latest/learn/pretrained/)
- [Обучение](https://rfdetr.roboflow.com/latest/learn/train/) и [запуск на нескольких GPU](https://rfdetr.roboflow.com/latest/learn/train/advanced/)
- [Core ML](https://rfdetr.roboflow.com/latest/exports/coreml/), [LiteRT](https://rfdetr.roboflow.com/latest/exports/litert/), [ONNX](https://rfdetr.roboflow.com/latest/exports/onnx/)

В архив проекта не входят чужие веса и датасеты. Для кода проекта выбрана [Apache-2.0](LICENSE). Условия использования данных и сторонних весов проверяются отдельно.

## Additional high-resolution datasets

Source and use review, 13 December 2026. Project code uses [Apache-2.0](LICENSE).
Keep separate provenance and use restrictions for each external asset.

| Source | Use and limits |
| --- | --- |
| [UVG-VCM](https://ultravideo.fi/UVG-VCM/index.html), Tampere University | CC BY 4.0. Native video frames decoded to RGB with v1.1 normalized boxes projected to source pixels. The CUDA check includes attributed conversions, a repeated-frame mosaic and height-derived class IDs for a training check. |
| [Overlai 8K](https://huggingface.co/datasets/Overlaiai/8K-Resolution) | The card states CC BY 4.0. Select 7680 × 4320 native original-source entries. Local person boxes are preliminary manual labels. The source supplies no exhaustive detection ground truth. |
| [SeaDronesSee OD v2](https://seadronessee.cs.uni-tuebingen.de/dataset), [mirror](https://huggingface.co/datasets/dronefreak/SeaDronesSee/tree/234db521d5be5f2509f55bf67a1200885f4cb103) | The mirror lists CC0-1.0. Check the original release before redistributing. We treat swimmer as a proxy for person. Other people can remain unlabeled. |
| [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) | Used for research training and evaluation, including the first 32,000 updates of the VV Field COCO-80 parent. The upstream README does not specify a license for trained weights. Keep the official categories and ignore regions. |
| [STAR](https://huggingface.co/datasets/wliafe/STAR) | Large-image architectural comparison with eight classes. Verify the exact release and its terms before use. No STAR data or weights are distributed here. |
| [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) | A small subset of COCO train2017. [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) list CC BY 4.0 for the original annotations. Image rights vary by photographer. Check any packaging or conversion terms separately. Compositions are pipeline checks with potential pretraining overlap. |

## VV Field COCO-80 model provenance

The [four v0.1.0 COCO Lab variants](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.1.0) share a trunk initialized
from [TorchVision ResNet-50 ImageNet-1K V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html).
After VisDrone2019-DET, the parent trained for 44,000 updates on COCO train2017.
Each variant continued for 150,000 COCO updates. [VV Field v0.2.0](https://huggingface.co/yuravolokitin/vv-field-coco80/tree/784f196475916919d8131a6404f648b3e171dfcf)
continued from v0.1.0 Wide-Rank for another 120,000 updates on 118,253
train2017 images. The release uses the highest-scoring of four continuations
on val2017. This selection makes the score exploratory.
The model bundles include no images, annotations or optimizer state.

Apache-2.0 covers the project code. This research preview makes no blanket
commercial licensing claim for the weights. Review the
[TorchVision weight notice](https://docs.pytorch.org/vision/stable/models.html),
[VisDrone release](https://github.com/VisDrone/VisDrone-Dataset) and
[COCO terms](https://cocodataset.org/dataset/termsofuse.htm) for your intended use.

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
