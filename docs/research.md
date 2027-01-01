<a id="vv-field-research-roadmap"></a>

# VV Field and VV Origin research

[Use the public model](../README.md#quick-start) · [Experiment index](research/index.md) · [History by question](hypotheses.md) · [Methods and reproduction](research/protocol.md)

**30 December 2026.** VV Field is the detector available
in this repository. VV Origin is a parallel effort to train a compact
detector from scratch. Our two main tests ask how accurately one model
can detect 80 categories in a single pass and how well it can find a
person just 24 pixels tall in aerial imagery.

The [Field v0.6.0 research preview](releases/field-0.6.0/README.md) is
the most accurate public checkpoint. On 5,000 validation images it
scored 43.810 AP, 2.881 above v0.5.0, with the same network. It has its
own default cutoff of 0.283 and returned more boxes on images without
annotations. Part of its training boxes came from D-FINE-L.

The [Field v0.5.0 research preview](releases/field-0.5.0/README.md)
is available for explicit selection. On the same images it
gained 0.156 AP over v0.4.0. Its scores run slightly lower, so at the
unchanged score > 0.25 it produced 5,485 fewer false boxes and 328 fewer
true detections. v0.4.0 at score > 0.267653 returns the same number of
false boxes and 19 more true detections, within noise.
The Field downloader still selects v0.4.0 by default. All three models
cost 20.7 GFLOPs at 640 × 640, and [other detectors at this compute
cost](../README.md#how-vv-field-compares) report higher AP.

New to the project? The [agent guide](agent-guide.md) maps questions to
source code, controls and reproducible checks. Search all 295 entries
from a checkout with `python -m tools.research find "small objects"`.

## Where we stand

All rows use the full **5,000-image COCO val2017** benchmark. Box AP
averages ten IoU thresholds from 0.50 to 0.95 across 80 categories on
a 0–100 scale. The models return at most 100 detections per image.
Training and smaller development studies have their own tables.

| Detector | Box AP | Parameters | Computation and availability |
|---|---:|---:|---|
| [VV Field v0.4.0](../README.md#how-the-detector-works) | 40.773 | 5,903,772 | Default download, one 640 × 640 pass |
| [VV Field v0.5.0](releases/field-0.5.0/README.md) | 40.929 | 5,903,772 | Optional research preview, same architecture and input |
| [VV Field v0.6.0](releases/field-0.6.0/README.md) | 43.810 | 5,903,772 | Optional research preview, same architecture and input. Also trained on unlabeled images with boxes from D-FINE-L |
| [M68](research/foundations.md#f11) | 43.90 | 5,960,575 | Internal, one pass with partial stretch, voting and two refinement heads |
| [S313](research/transfer.md#t18) | 44.18 | 6,096,624 | Internal, repeats early layers and fine heads |
| [E60](research/preview.md#e01) | **44.82** | 9,959,669 | Separate, larger research model and not a pre-release of v0.5.0. One 640 × 640 pass, weights unavailable publicly |

The rows of v0.4.0 and v0.5.0 come from [Field54](research/preview.md#e02),
a paired comparison on one RTX 3090. The v0.6.0 row was measured on the
[Panther Lake computer](../experiments/ptl01/README.md), where v0.5.0
reads 40.930. In an earlier CUDA comparison E60 gained
**4.05 AP** over v0.4.0 and **0.92 AP** over M68.
It remains **6.18 AP** short of the 1.0 target. S313 uses
[3.40 times M68's dense arithmetic](research/transfer.md#t19), so it
sits outside the single-pass comparison. The [public evaluation
command](../README.md#reproduce-the-coco-evaluation) accepts the public
checkpoints. Internal results summarize measurements whose original
inputs, weights or prediction files are unavailable in this checkout.

<a id="what-is-holding-it-back"></a>

## Which results changed the plan?

| Question | Strongest evidence | Decision |
|---|---|---|
| Should v0.5.0 replace v0.4.0 by default? | [Eleven of twelve point estimates rose](releases/field-0.5.0/README.md), and two changes survive a correction for twelve comparisons. At an equal number of false boxes near the default cutoff the totals of true detections differ within noise, while about 300 objects are exchanged in each direction. COCO AP of the boxes above 0.25 is 39.630 against 39.684 for v0.4.0, a difference within noise. | Keep the choice explicit. [Both transferred cutoffs](research/preview.md#e02) exceeded their false-positive budgets. |
| Can E60 replace v0.4.0? | [All 12 summary metrics improved](research/preview.md#e02), but at 0.25 E60 lost 108 formerly detected 20–30 px targets and added 49. | Keep E60 separate. [Optimized E60](research/preview.md#e13) missed all nine speed checks. |
| Can extra training fix false alarms? | [Field48](research/preview.md#e06) cut false detections on technical backgrounds. In [Field49](research/preview.md#e07) all 45 evaluated configurations exceeded both transferred FP budgets on dev. | End these variants. [CUDA throughput](research/preview.md#e08) also fell beyond the 25% allowance. |
| Can we keep the v0.4.0 graph? | [M50-A](research/preview.md#e11) lost 0.138 AP on dev. [Field51](research/preview.md#e14) improved low-contrast matches at 768 false boxes and lost matches at 76 versus the augmentation control. | Field51 stopped when thresholds failed to transfer. The preselected file passed all nine Field53 speed checks and went to Field54. |
| Does increasing input size help? | At 1,024, [v0.4.0 gained 6.35 small AP and lost 11.69 large AP](research/controls.md#a07) versus 640. | Measure both sizes and the cost per original frame. |
| Which detector changes work? | [Processing 300 candidates before selecting 100](research/selection.md#d12) helped AP on familiar images but added errors. [Query interaction](research/selection.md#d16) helped dev AP in seven pairs and reduced mean small-object recall. | [Full M68](research/selection.md#d18) still beat the new decoder in all 14 fits. Measure which targets are lost. |
| What can we learn without pretrained weights? | [Origin 626](research/origin.md#o02) gained 0.451 AP in two long pairs. One pair supplied 98.76% of that gain. | [Origin 693](research/origin.md#o18) favored the wider model trained at 640. Compare [two schedules at equal input pixel count](research/origin.md#o31). |
| Which aerial views deserve computation? | [K09](research/views.md#v06) found 840 short people from an enlarged overview crop and 1,301 from the same source region, with a higher FP rate. [Recalibrating a new merger](research/views.md#v08) helped four-window recall. | In [K10](research/views.md#v09), changing the batch size from one to four preserved the same matches on clean B and reduced p95 from 219.1 to 199.3 ms. Changing the merger raised background errors. [K11](research/views.md#v10) is testing a larger input at a similar pixel budget. |

### Why continue with Origin L?

The eight [693 fits](research/origin.md#o18) used two seeds and 16 epochs
on train22. All four variants ran inference at 640 on the same 768 dev
images. The wider L model trained at 640 averaged 25.759 AP. At that
training size L gained 5.50 AP over S. Within L, training at 640 instead
of 512 gained 1.15 AP at 54.3% higher time per epoch. This separates
the two effects. It leaves the best use of an equal compute budget open.
The 20–30 px slice at one false positive per frame changed by +3 and −1
targets across seeds. A gain in overall AP alone cannot answer the aerial
question. [Origin 717](research/origin.md#o30) returned no verified score.

## How a detection is made

The [released detector](../src/volokitin_vision/detectors/field/v04/model.py)
starts from an [HGNetv2-B1](../DATASETS.md#vv-field-v040) feature
extractor whose public weights were distilled on ImageNet-1k and images
mined from ImageNet-22k. VV Field adds a path for fine RGB contrast, shares
scene information among four scales and sends features in both directions
through the pyramid. Each location predicts class scores and a distribution
of distances to each of four box edges.

At 640 there are 34,000 locations. Each location and class competes for
[800 places](../src/volokitin_vision/detectors/field/v04/learn.py).
Overlapping boxes compete again before the final 100. M68 lets discarded
neighbors [vote on the survivors](research/foundations.md#f05) and reads
features along their sides. M68 uses an average of two checkpoints.
For the larger B2 model [one earlier checkpoint](research/foundations.md#f17)
won the selection test by a narrow margin. These choices can affect both
box placement and the scores users rely on.

## Why test 4K and 8K separately?

A proportional resize of a 7,680 × 4,320 image to width 640 turns
**24 pixels into two**. At 1,024 the same person is still only 3.2
pixels tall. Cropping from the original preserves more detail but
can remove context or count someone twice. From v0.2.0 to v0.4.0,
[COCO AP rose by 5.36](../README.md#coco-results) while [tiled person
AP fell from 19.84 to 16.88](research/releases.md#c15) on 81 development
images. Both models used tiles in that comparison.

At [1024 on the internal panel](research/origin.md#o26), the extra
small-target sensitivity came with larger losses elsewhere. The
[training source audit](research/origin.md#o32) found no clean train22
image with a recorded longer side above 640. Natural high-resolution
photographs still require a separate measurement. The [local grid
check](ptl-windows.md) measures coverage before any detector runs.

The [K11 engineering check](research/views.md#v10) reuses the K10 panels.
A subsequent test on new flights should compare larger whole frames,
regular grids and selected native regions at a matched latency budget.
Separate natural 4K and 8K scenes, group by
flight before cropping and measure end-to-end time, memory, AP and
recall at a fixed false-positive budget. A square 1,024 input has
2.56 times the pixels of a 640 square. A 1,024 × 576 video input has
1.44 times as many. Neither ratio predicts FPS by itself.

<a id="what-we-are-building"></a>

## Goals and evidence required

- **Field v0.6.0** is the most accurate public checkpoint. Its
  [model card](releases/field-0.6.0/MODEL-CARD.md#limitations) leaves empty
  scenes, native 4K and 8K frames and fine-tuning open. A CUDA repeat
  on an RTX 3090 gave 43.810047 AP on the 5,000 COCO val2017 images.
- **Field v0.5.0** is an explicit whole-frame option alongside v0.4.0.
  The [release decision](research/preview.md#decision-for-v05) leaves
  calibration on new scenes, verified empty backgrounds, tiled accuracy
  and weak-target recall open.
- **1.0** aims for **51+ COCO box AP** with a single model, one
  640 × 640 pass and a target of at most 10 million parameters.
  Other resolutions, repeated passes, ensembles and higher output
  limits belong in separate comparisons.
- **Aerial detection** targets objects measuring 20–30 px in the
  original 4K or 8K frame. Report height, both sides and COCO small
  separately under the [drone protocol](research/protocol.md#drone-detection).
- **2.0** is a long-term ambition and not a plan with a date: to lead
  general object detection at 65–70 AP. The best released model scores 43.8.
  Leadership would require a current
  [matched comparison](research/protocol.md#comparing-detectors)
  and an independent test.

See the [experiment register](hypotheses.md) for negative results,
uncertainty and the checks that could change each decision.
