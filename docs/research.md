# VV Field research roadmap

Can a small detector recognize everyday objects and still find a person
24 pixels tall in an aerial image? Fit a 7,680 × 4,320 frame into a
640 × 640 square while preserving proportions. The scale is 640 / 7,680,
so **24 pixels become two**. A crop preserves evidence that the full
frame loses. It also removes context and can generate several detections
of the same person.

That tension has already changed the design. From v0.2.0 to v0.4.0,
[COCO box AP rose by 5.36 points](../README.md#coco-results) while
[tiled person AP fell from 19.84 to 16.88](research/releases.md#c15)
on a small 4K and 8K sample. Both versions used tiles in the second test.
It takes a separate [whole-frame control](research/other-tests.md#x06)
to measure the effect of tiling.

[Read the history](hypotheses.md) · [Find a specific experiment](research/index.md) ·
[How we measure progress](research/protocol.md) · [Reproduce the release](../README.md#reproduce-the-coco-evaluation)

## Where we stand

**19 December 2026, 22:16 UTC.** All scores in this table use the full
5,000-image COCO val2017 set, 80 classes and at most 100 detections per
image. Box AP averages ten overlap thresholds from 0.50 to 0.95 and
uses a 0–100 scale. The two prototypes have internal reports only.
Their weights and predictions are unavailable here.

| Detector | Box AP | Parameters | What runs on each image |
|---|---:|---:|---|
| [v0.4.0, public release](../README.md#how-the-detector-works) | 40.77 | 5,903,772 | One 640 × 640 pass |
| [M68, research control](research/foundations.md#f11) | 43.90 | 5,960,575 | One 640 × 640 pass, with a different resize and box refinement |
| [S313, extra computation](research/transfer.md#t18) | 44.18 | 6,096,624 | One image, repeated early layers and fine heads |

M68 gained [3.126 AP on the same evaluation platform](research/foundations.md#what-each-step-added-to-v040)
over the release. It still needs **7.10 AP** to reach 51. S313 kept
M68's scores and changed box coordinates. Its extra 0.283 AP cost
[3.40 times the total dense arithmetic](research/transfer.md#t19).
That ratio measures multiply–accumulate operations. Wall time needs
its own test. We keep S313 outside the single-pass comparison.

## What we are building

- **VV Field 1.0** aims for **51.0+ COCO box AP** under the conditions
  above, with one model, one 640 × 640 pass and a target of at most
  10 million parameters. We report other resolutions, extra passes,
  ensembles, tiled inference and larger output limits separately.
- **Drone detection** runs in parallel between 1.0 and 2.0. The aim is
  to lead on aerial objects measuring **20–30 pixels in the source image**.
  Compare full frames, grids and adaptive windows at the same cost per
  frame on [unseen flights and scenes](research/protocol.md#drone-detection).
- **VV Field 2.0** aims to lead general object detection. **65–70 AP**
  is a long-term target. Leadership would require a
  [dated comparison with the strongest available detectors](research/protocol.md#comparing-detectors)
  and an independent test.

## How a detection is made

The [released detector](../src/volokitin_vision/detectors/field/v04/model.py)
starts from an [ImageNet-trained HGNetv2-B1](../DATASETS.md#vv-field-v040)
feature extractor. VV Field adds a path for fine RGB contrast, shares
scene information among four scales and sends features in both directions
through the pyramid. Each location predicts class scores and a distribution
of distances to each of four box edges.

At 640 there are 34,000 locations. A good box can lose even when it
knows the right class. Its score must compete with other locations
and classes for [800 places](../src/volokitin_vision/detectors/field/v04/learn.py).
Overlapping boxes compete again before the final 100. M68 lets discarded
neighbors [vote on the survivors](research/foundations.md#f05) and reads
features along their sides. A surprising improvement came from
[averaging two checkpoints](research/foundations.md#f11) after a longer
training run made the detector worse.

## What is holding it back?

- **Finding a box and placing it precisely are different problems.**
  In a [small-object study](research/transfer.md#t30), selection cost
  more matches at loose overlap. At strict overlap many required boxes
  never existed. [Raising the output cap](research/ranking.md#r03)
  recovered little AP on development images.
- **Extra training can explain an apparent architecture gain.**
  [Three new branches](research/controls.md#matched-development-results)
  all improved on a frozen detector. Two lost to ordinary fine-tuning.
  The third failed to show a reliable advantage.
- **A better label may still fail to improve the model.**
  [Clipping the visible shape](research/targets.md#m03) removed most
  large target errors in a crop study. [The training comparison](research/targets.md#m05)
  was still open at the cutoff.

The [hypothesis register](hypotheses.md) connects these decisions to
their controls, negative results and tests that could change them.
