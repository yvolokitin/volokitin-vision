# Engineering checks · 13 December 2026

These checks exercise code paths. The scenes are far too few to rank
architectures. No image, annotation, trained weight or paper draft is stored
here. Source measurements use RF-DETR Small 1.13.2, PyTorch 2.15.0, FP32
on Apple Silicon MPS, score > 0.25 and matching IoU ≥ 0.5.

## Review regression checks

The updated default grid compares only the region visible to both tiles.
On FloorballGame frame 1 the original class NMS yielded **5 TP / 7 FP / 0 FN**.
The updated merge yielded **5 / 0 / 0** on CPU and MPS, including reconstruction
of a close-up player from two opposite cuts. On the Oregon frame both visible
people and both apparent rock false positives remained. In a separate CPU
check, four copies of FloorballGame on a 7680 × 4320 canvas yielded 20 / 25 / 0
with the old merge and 20 / 8 / 0 with the new one. The rule is a heuristic.
The repeated copies provide a stress test and no additional independent scenes.

To repeat the [opt-in check](../../tests/test_review_inference.py), set
`VV_FLOORBALL` to a directory with `frame1.png` and
`FloorballGame_annotations.json`, `VV_WEIGHTS` to the Small COCO weights
and `VV_DEVICE` to the device name. Run
`python -m unittest discover -s tests -p test_review_inference.py -v`.

We also replayed [Pilot 05](../../benchmarks/pilot05.md) grid-1024 candidates
from the same frames, thresholded **before** merging at score >0.25.
The following results are development diagnostics. The operating point was
chosen on known data. The original measurements below remain unchanged.

| Frames | Previous TP / FP / FN | Updated TP / FP / FN |
| --- | --- | --- |
| 4 UVG-VCM 4K | 29 / 32 / 1 | 29 / 25 / 1 |
| 5 Overlai 8K, provisional labels | 3 / 19 / 0 | 3 / 16 / 0 |
| 45 SeaDronesSee 4K, swimmer labels | 123 / 233 / 49 | 123 / 224 / 49 |
| 11 derived 8K mosaics of sea frames | 112 / 208 / 55 | 112 / 203 / 55 |

The swimmer track can count people outside the water as false positives.
The native 8K group has no annotated person below 1024 px². No recall
claim for that stratum is possible.

## Protocol execution check

On the four UVG-VCM validation frames (30 people, one small) we ran
[the frozen diagnostic](../../benchmarks/decision.md), SHA-256
`aa935b1c8fe1d2103f078ea75ca6b7514a8cc0ea80c9f471aad7930e111ccd44`,
on M4 Max MPS. The grid in this diagnostic preserves the earlier NMS
policy. The score floor was zero. AP uses repeat one. Timings are local
instrument checks with 10 warmups and 20 measured requests per method,
excluding decode. Other work was running.

| Method | AP | p95, ms |
| --- | ---: | ---: |
| Whole 512 | 0.483 | 29.1 |
| Whole 960 | 0.738 | 55.5 |
| Whole 1536 | 0.760 | 148.0 |
| Whole 2048 | 0.770 | 354.7 |
| Grid 1024 | 0.650 | 210.2 |

The outcome was `INCONCLUSIVE` because only one group had small labels.
MPS does not establish a CUDA memory budget. An independent comparison
of the evaluator with COCOeval on 16 earlier one-class record sets agreed
to within 1e-12 on AP, AP50, small AP and small AP50, including empty strata.

## Original grid at commit 2254778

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

## Reproduction details for the original checks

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
