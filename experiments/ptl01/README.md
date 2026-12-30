# Panther Lake series 01

Local measurements of VV Field v0.4.0 on an Intel Core Ultra 9 386H with an
integrated GPU and an NPU, December 2026. The Field rows below use v0.4.0
or the explicitly named modification. The [v0.5.0 release comparison](../../docs/releases/field-0.5.0/MODEL-CARD.md)
used an RTX 3090 and the unmodified v0.4.0 control. This series provides
no v0.5.0 timing or accuracy measurement on Panther Lake.

For the [Windows CPU lab](../../docs/ptl-windows.md), the PTL runner
checks the published v0.4.0 digest. To compare the public checkpoints on
one image use the [separate CLI example](../../docs/ptl-windows.md#compare-public-checkpoints-on-one-photo).

The tools read COCO from `../vision-data` or from `VV_DATA`. They never write
into the checkout.

## Results so far

All rows use COCO val2017, one 640 pass and at most 100 boxes per image.

| Detector | AP | AP75 | Small AP | AR100 |
|---|---:|---:|---:|---:|
| v0.4.0 as released, FP32 | 40.773 | 43.165 | 20.800 | 56.396 |
| v0.4.0 with coordinate voting | 41.045 | 43.533 | 21.031 | 56.985 |
| D-FINE-S, COCO only | 48.300 | 52.346 | 28.956 | 66.444 |

FP16 on the integrated GPU scored 40.775 AP with v0.4.0, within 0.002
points of the FP32 measurement at the precision shown.

### Where the objects are lost

Share of val2017 objects with a box of the right class, averaged over IoU
0.50 to 0.95. The measure ignores score order. It is a ceiling.

| Stage | v0.4.0 | D-FINE-S |
|---|---:|---:|
| All candidates | 68.2 | 68.3 |
| Final list, at most 100 boxes | 57.0 | 64.9 |

The dense candidates already cover as much as D-FINE-S. The final list does not.
A label-assisted choice inside each group overstates what a selector could gain,
because the best of many shifted boxes improves by chance.

| Objects matched at IoU 0.50 | Mean over IoU |
|---|---:|
| The winning box | 68.9 |
| Best box in the winner's own group | 80.5 |
| Best box after applying the shifts of an unrelated group | 74.7 |

Half of the apparent 11.5-point reserve comes from unrelated shifts. Report this
shuffled control beside every label-assisted ceiling.

### Familiar and new images

D-FINE-S scored 59.99 AP on 2,500 of its own training images and 48.30 on val2017.
This 11.69-point gap describes one detector and two image sets. Its size alone
cannot establish whether more training images would help.

### Execution

Network time only, FP16, batch one. JPEG decoding and suppression are excluded.

| Graph | GPU p50 | GPU images/s | NPU p50 | NPU images/s |
|---|---:|---:|---:|---:|
| v0.4.0, all maps returned | 18.6 ms | 82 | 17.6 ms | 118 |
| v0.4.0, 800 candidates selected in the graph | 11.8 ms | 86 | driver hang | |
| D-FINE-S | 8.6 ms | 120 | 88 ms | 13 |

- `fast.Slim` selects the candidates inside the graph. In FP32 it returned the
  same final boxes on all 200 images checked. It hung NPU driver 32.0.100.5600.
- `fast.FiniteStem` replaces the infinite padding and the overlapping 2 × 2
  maximum in the HGNetv2 stem. The output is bit-exact on the CPU. Without it the
  NPU returned non-finite values in FP16.
- The machine reset once while the NPU was under load. The cause is unproven.

## Tools

| Module | Purpose |
|---|---|
| `splits`, `fetch` | Image lists derived from hashes, and their download |
| `lab` | Cached inputs, weight averages, BatchNorm refresh, COCO scoring |
| `fast` | OpenVINO graphs with full maps or in-graph selection |
| `validate`, `compare` | One val2017 pass and a paired image bootstrap |
| `ladder`, `luck` | Coverage by stage and its shuffled control |
| `gap` | Moves boxes, scores or detections from one detector to another |
| `teacher`, `distill`, `train` | Paired continuation with a detector teacher, new images or learning rate cycles, resumable |
| `feature` | Training-only pull toward the encoder maps of D-FINE-L |
| `setrank` | A late scoring head trained on familiar or on unseen images |
| `overlap` | Near copies between training and evaluation images |
| `voc` | PASCAL VOC 2007 as an outside check with a paired bootstrap |
| `int8` | Post-training quantization of the slim graph |
| `stats` | Fast paired bootstrap over images, also averaged over seeds |

Data-free checks are in [`tests/test_ptl01.py`](../../tests/test_ptl01.py).
D-FINE is by its [authors](https://github.com/Peterande/D-FINE) under Apache-2.0.
It is used here as a reference and a teacher. Its weights are not redistributed.
