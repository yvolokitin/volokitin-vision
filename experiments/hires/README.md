# Engineering checks · 13 December 2026

These checks exercise code paths. The scenes are far too few to rank
architectures. No image, annotation, trained weight or paper draft is stored
here. Source measurements use RF-DETR Small 1.13.2, PyTorch 2.15.0, FP32
on Apple Silicon MPS, score > 0.25 and matching IoU ≥ 0.5.

| Source | Whole 512 | Grid 1024, overlap 192, batch 4 |
| --- | --- | --- |
| [UVG-VCM](https://ultravideo.fi/UVG-VCM/index.html), FloorballGame frame 1, 3840 × 2160, v1.1 labels | 5 person TP, 0 FP, 0 FN | 5 TP, 7 FP, 0 FN |
| [Overlai 8K](https://huggingface.co/datasets/Overlaiai/8K-Resolution), Oregon beach hiker, first frame at 7680 × 4320 | No person predictions | Four predictions. Two visually confirmed people, two apparent rock false positives. No official detection GT. |
| [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) photos on a 4K background | 3 TP, 7 FP, 7 FN | 7 TP, 6 FP, 3 FN |
| Different COCO128 photos on an 8K background | 1 TP, 7 FP, 15 FN | 12 TP, 9 FP, 4 FN |

The compositions use native-sized photographs placed on uniform backgrounds.
They test geometry and small targets without claiming real 8K acquisition.
CPU and MPS returned the same counts. The 8K grid missed all three annotated
bicycles. At 4K the grid found a bicycle and car alongside people.

## Reproduction details

Use the [CLI](../../README.md) or [collector](../../benchmarks/README.md).
Base SHA-256 is `d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33`.
UVG-VCM frame 1 uses the first 49,766,400 bytes of the YUV444 16-bit stream,
decoded with a limited-range BT.709 assumption. The Overlai input is
`Slow-Motion-Aerial-Drone-Shot-of-Female-Hiker-Walking-on-the-Beach-on-the-Oregon-Coast-at-Sunset-8K.mp4`,
SHA-256 `008729745f0d2fbcbcf6f924d1115c10a68336c5dc45f123b30ac83050b61535`.
Both examples are credited to the respective datasets under CC BY 4.0.

COCO128 source IDs and top-left placements in pixels on RGB (102,111,118),
saved with JPEG quality 98, are

- 4K — 74 (180,160), 260 (1850,1210), 86 (3020,280), 36 (510,1370).
- 8K — 531 (230,150), 419 (5240,2630), 61 (7020,3530), 136 (1720,2100), 151 (3360,720).

A short sparse-ID check relabeled people as `scene_actor` (7) and bicycles,
cars, motorcycles, buses and trucks as `road_transport` (42). A separate 25
image training split produced 52 updates in four epochs. On the two full
compositions the final wheel returned 13 TP / 11 FP / 13 FN and 1 TP / 2 FP /
9 FN respectively. The training photos are distinct from these compositions.
The COCO starting model may already have seen these images. At a diagnostic
floor of 0.01 all 2,612 post-merge 8K predictions matched exactly after a
fresh-process reload. This demonstrates persistence. The second class still
has low recall. No conclusions about unseen domains follow from this check.
