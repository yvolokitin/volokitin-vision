# VV-HiRes research plan

See [Pilots 05 and 06](../benchmarks/pilot05.md) for executable window selection,
the experimental native-resolution detector and the first negative results.

The long-term goal is a fine-tunable detector for small objects in very large
images with a reproducible training recipe and redistributable pretrained
weights. State of the art is an empirical claim requiring a fresh comparison.
The [current VV Field release](../benchmarks/fieldnext.md#results) reached
35.42 box AP at 9.84M parameters. The package also supports
[RF-DETR Small](https://github.com/roboflow/rf-detr) 1.13.2 as its default
adapter. Volokitin Vision provides the image pipeline, class mapping, training
loop, checkpoint format and measurement tools. The separately trained
[CarMap CNN](legacy.md) predicts car-centre priorities on Songdo only.

## VV Field and the next architecture experiments

The next milestone is **at least 51.0 COCO box AP** on all 5,000 val2017
images across 80 categories at IoU 0.50–0.95. Use one exported detector
with about 10M parameters, one image scale and one forward pass. Report
input resolution, pretraining, parameter count and measured latency.
Track 65–70 AP as a later research goal once 51 has been demonstrated.
The [fixed-box analysis and quality head](../benchmarks/field51.md) test
how much can be recovered by learning to rank existing detections.

Keep a separate 4K and 8K evaluation. A single COCO score cannot establish
accuracy or runtime on large photographs. Compare local refinement against
a whole-frame pass, uniform coverage and a fixed number of selected windows
with matched full-frame latency. Count the cost of the global pass and
every local pass. Hold back new scenes before selecting a routing policy.

[VV Field](../benchmarks/field32.md) is the independent detector in the
current checkout. It trains its own classification, localization and quality
heads. The [COCO diagnostics](../benchmarks/field32-coco.md) led to
VV Field Wide. Its stride-32 level learns long boxes while the stride-4
path retains fine detail. [COCO Lab](../benchmarks/cocolab.md) tests the
extra level and the weighting of positive examples independently. Next,
evaluate a global feature map aligned with local detail and a training-only
teacher for single-view deployment.
Test each change separately. Track the cost of the global pass, the number
of high-resolution blocks, missed tiny objects and full-image latency.
The [Field Lab](../benchmarks/fieldlab.md#verified-results) search improved
the ten-class model by 3.89 AP at one scale and 4.10 AP at three scales
without changing the deployed inference graph. At original resolution
person AP fell on both 4K datasets. This makes cross-domain transfer and
false positives separate checks for future training recipes. The
80-category COCO results are tracked [independently](../benchmarks/field32-coco.csv).

## Local detail and ranking

[Pilot 09](../benchmarks/pilot09.md) established a one-frame learning control.
The [RTX 3090 return](../benchmarks/rtx09.md) confirmed both training gates.
At input 768, fine-tuning RF-DETR improved small AP by 5.99 points on
swimmers and reduced it by 0.53 on UAVid averaged over three seeds.
The higher-resolution pretrained grid found 175 of 192 labels on four
native 8K frames, up from 163 at input 512, at 3.74 times the mean latency.
All eight additional small matches came from one frame.

On the same UAVid development split, [Pilot 10](../benchmarks/pilot10.md)
found frequent overlaps with horizontally shifted labels before filtering.
Track that control alongside recall whenever changing grid density or anchor
sizes. Improving a learned score failed to transfer to both locations.
Horizontal reflection improved small AP at both locations but retained just
one small match at the pooled error budget and needs two forward passes.

[Pilot 11](../benchmarks/pilot11.md) compared a height-conditioned regressor
with two matched controls over three initializations. It reduced the size
error for figures below 12 pixels in only one pair out of three at each
location relative to the original detector. Keep the one-pass baseline.

[Pilot 12](../benchmarks/pilot12.md) recovered all 2,240 ideal boxes across
4K and 8K geometry controls. On real 4K images, shifting the input within
one stride changed which people were matched. Of 127 short labels, two
matched in every phase and 97 in none. The local scale effect differed by
site.

[Pilot 13](../benchmarks/pilot13.md) tested a paired translation loss.
Across the 127 short labels, mean two-position success fell from 5.70%
to 5.33% and five more people were missed at every position on average.
The controlled 16-pixel crops improved against the paired sampler, but
the earlier independent-crop reference still scored higher. Keep that
reference. On RTX, at most 75 of 406 small UAVid labels had a matching
candidate in the detail model's saved top 500 per frame after 3,000 steps.

## Development update · 14 December 2026

[Pilots 14–16](../benchmarks/pilot14.md) rejected a denser head, gated
multiscale context and image-based routing under the locked development
criteria. [VV Spatial](../benchmarks/pilot17.md) is a trainable multiclass
reference with two pixel streams. Its initialization, class mapping and
training are independent of RF-DETR. [The frozen controls](../benchmarks/baselines18.md)
measure RF-DETR Small, ECDet-S and H2-DETR-S on the same 81 native images.

[Pilots 21 and 22](../benchmarks/pilot21.md) test a separate hypothesis.
A shared set of edge weights and a quality correction may improve five-view
detections over NMS and score-weighted voting. The second version improved
VisDrone validation AP by 0.94 points over NMS on identical proposals.
The 5,826 trainable parameters belong to the VV head. The image detector
and its checkpoint belong to H2-DETR. This validation gain does not establish
an end-to-end VV detector lead, a speed gain or a result on unseen 8K scenes.

The [alternative peak filter](../benchmarks/peaks23.md) did not recover
adjacent objects. [Pilots 24–28](../benchmarks/pilot24.md) found that
the vote head transferred to frozen RF-DETR on the native development
sets at equal view count. Feedback from neighboring crops improved
small AP. A separate [COCO check](../benchmarks/coco26.md) lost overall
AP. An adaptive quarter-window route saved 58.67% of network inputs
versus five views everywhere. Its recall at the false-positive budget
was inconsistent. Keep it experimental. Preserve the stronger grid
and single-pass controls for [single-GPU verification](../benchmarks/cuda29.md).

[Pilot 30](../benchmarks/pilot30.md) separated window coverage from
candidate generation and scoring. The proposed exploration reserve
failed the fixed-budget quality criteria in all three development domains.
On MPS, 230 of the 353 small people inside selected UAVid windows lacked
a suitable candidate before merging. Increasing local resolution from
640 to 1024 recovered more candidates but left small matches at eight
under the false-positive ceiling. The [RTX 3090 run](../benchmarks/cuda30.md)
passed the time and memory limits but failed the deployment comparison
on all three sets. A single changed window lost seven matches on 8K.
On both devices all twelve methods missed all 127 people below 12 pixels
in height at the false-positive ceiling. Keep the current defaults.

[Pilot 31](../benchmarks/pilot31.md) compared H2-DETR-S alone and with VV
on VisDrone validation. The density control beat both learned selectors.
Vote added 0.616 AP points on the same three views. Keep the five-view
control, which still gave the highest AP. Examine proposal ranking for
pedestrians below 12 pixels and add an independent detector under the
[VisDrone DET protocol](../benchmarks/vismetric17.md). Evaluate Dome-DETR-S
if compatible weights are available.
For the VV design, test whether reusing spatial features can improve
very short person proposals. Test sensitivity to small changes in preview
evidence at the last budgeted crop. Measure score calibration separately on
held-out groups. Record the cost of obtaining those features and keep
the full grid, equal-budget and high-resolution single pass controls.

Future comparisons must preserve a strong high-resolution single pass,
equal-view controls, native pixels and identical post-processing. Separate
candidate generation from calibration. Charge backbone, window extraction,
selection, device transfers and fusion. Freeze training and held-out group
identities and verify transfer on independent locations before making
performance claims. Keep the official VisDrone test separate from development.

## Model boundary

A [FrameDetector](../src/volokitin_vision/detectors/__init__.py) receives one
EXIF-oriented RGB frame in original pixels. It owns routing, feature fusion,
decoding and suppression. The [runner](../src/volokitin_vision/inference/__init__.py)
only validates the boxes, maps classes and records measurements on this path.
A [test](../tests/test_hires_api.py) checks the last pixel of a 7680 × 4320 input
and forbids a second merge. BatchDetector remains available for whole-image
and external grid baselines. Both return absolute xyxy and share serialization
and evaluation. Add model-specific losses, weight loading and telemetry for
internal passes at the adapter boundary. Preserve the output contract.

## Comparisons to reproduce

Literature and code checked on 13 December 2026. All numbers below are author
reports. They use different data, training and latency conventions.

| Reference | Comparison and limits |
| --- | --- |
| [UHR-DETR](https://arxiv.org/pdf/2604.21435), [code](https://github.com/Li-JingFang/UHR-DETR) | Learned region selection with global and local features. Table I gives 34.9 mAP at IoU 0.5, 357 ms mean on one RTX 3090. Reproduce the eight-class STAR preparation, cropped and padded to 8192², separately. SODA-A includes artificial enlargement. Neither figure estimates 8K pedestrian AP. |
| [RF-DETR](https://github.com/roboflow/rf-detr), [EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter), [H2-DETR](https://arxiv.org/abs/2612.14489) | Start with Small, ECDet-S and H2-S, then budget-matched larger variants. Separate COCO-only detection training from extra pretraining, backbone distillation and Objects365. ECDet-S at 640 reports 51.7 COCO AP versus 53.6 with O365. Re-time locally. |
| [SAHI](https://arxiv.org/abs/2202.06934), [SCAHI](https://arxiv.org/abs/2611.12657) | Compare a tuned grid and a higher-resolution single pass first. SCAHI fuses dense outputs. Use a compatible dense model for this control. RF-DETR query boxes cannot implement that fusion directly. |
| [GRAIN](https://arxiv.org/abs/2611.30770), [DenseScout](https://arxiv.org/abs/2604.25300) | Separate collection-level call budgets from per-frame latency. Compare admission, edge handling and proxy ranking. Charge proposal costs and feature transfers. |
| [VGTok](https://arxiv.org/abs/2608.28706) | Training-free local structure controls token granularity before encoding. Compare to reduced resolution at equal cost. Its large Co-DETR model and additional pretraining require a separate track. |
| [QueryDet](https://openaccess.thecvf.com/content/CVPR2022/papers/Yang_QueryDet_Cascaded_Sparse_Query_for_Accelerating_High-Resolution_Small_Object_Detection_CVPR_2022_paper.pdf), [Dynamic Zoom-in](https://openaccess.thecvf.com/content_cvpr_2018/papers/Gao_Dynamic_Zoom-In_Network_CVPR_2018_paper.pdf) | Sparse queries and predicted zoom gains have prior art. A residual gain target alone cannot establish novelty. |

## What could distinguish the design

Test whether the **conditional change in full-frame matches** predicts the
next useful window better than independent window scores, under the same
time, memory and false-positive budgets. Condition on previously processed
neighbors. Include recovered and displaced true positives, new duplicates
and the measured marginal cost of each window. Exclude GT from inference.
Audit isolated tiny people missed in the coarse image separately. This is
a hypothesis. The independent single-window targets in Pilot 05 do not
establish novelty or settle this question.

| Control and artifact status checked on 13 December 2026 | Change one factor | Evidence against the proposed change |
| --- | --- | --- |
| [UHR-DETR preprint, region target code](https://github.com/Li-JingFang/UHR-DETR/blob/7191833a4a2d87d6541c606282326a0c7d39e175/UHR_DETR/models/uhr_detr.py#L800-L874). Full detector weights unconfirmed | Train on covered object fractions versus the conditional post-merge outcome with the same candidates | Coverage alone matches small AP at equal cost or better preserves isolated people |
| [QueryDet, CVPR 2022, code](https://github.com/Small-Object-Detection/QueryDet/tree/afc2a9f5aa89a6b4dd2bb6f5d2da9bab1dc46f6b). Public weights unconfirmed | Retain the same refinement budget and compare a center target and a gain target | Center supervision recovers as many coarse misses with less work |
| [Dynamic Zoom-in, CVPR 2018](https://arxiv.org/abs/1711.05187). Official weights and code unconfirmed | Predict gains on coarse hypotheses, then add a stream that sees native pixels | Additional recoveries vanish once the cost of reading those pixels is charged |
| [Uzkent et al., WACV 2020, reward code](https://github.com/uzkent/EfficientObjectDetection/blob/40ea24d78ae6718eae7ed70c47e57c9aa4e4cb3f/utils/utils.py#L89-L105). Final weights unconfirmed | Compare independent zoom rewards and gains conditioned on selected neighbors | Independent rewards give equivalent recall at equal FP/frame and lower latency |
| [GRAIN preprint](https://arxiv.org/abs/2611.30770). Public implementation unconfirmed | Measure collection-wide allocation and fixed per-frame budgets separately | An apparent improvement depends on borrowing calls from other frames |

The search found code and published weights for [RF-DETR Small, ICLR 2026](https://github.com/roboflow/rf-detr)
and [EdgeCrafter ECDet-S, TMLR 2026](https://github.com/capsule2077/edgecrafter/releases).
Keep extra pretraining and the [research restrictions](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/544de39d684e97aa1ff7eae1402fd21eb45b43cc/LICENSE.md)
visible. [H2-DETR](https://github.com/capsule2077/H2-DETR/releases) has preprint
status and released checkpoints. The [SCAHI preprint implementation](https://github.com/beckerio/scahi/tree/e30796121b7b0fc8ee736c7c6632a2427c8ee098)
needs dense detector outputs. Published model artifacts for that comparison
were unconfirmed. [DenseScout, ACM Multimedia 2026](https://github.com/zhouer-bear/DenseScout/tree/af8d48c6a4f1337dae426ead28a571256c173c35)
has code, with paper weights unconfirmed. For VGTok only the preprint was
confirmed. Recheck versions and availability before making a comparison.

## First decision

Run the [pinned development diagnostic](../benchmarks/decision.md) on
scene-disjoint validation material using `configs/diagnostic.json`. Run
`python -m benchmarks.decide` on those records. The
[v3 decision rule](../configs/research-decision-v3.json) binds the
[collection receipt](../configs/research-protocol.json) to the rule implementation.
Compare the label-guided route at 25% of windows with the best of three routes
at that budget and four whole-frame passes up to 2048. Evaluate both a fixed
score and a common FP/frame ceiling. Also report the contrast against the
three routes alone. These replays cannot determine latency. Select thresholds
on development data only. Inspect dense and sparse scenes separately, with
the decision based on pooled counts. Keep the GT-guided replay separate
from deployable systems. The [first execution check](../experiments/hires/README.md)
was inconclusive. Record new receipts before changing limits, splits or rules.

If justified, stream overlapping native blocks through a shallow branch,
retain compact fine-scale features and combine them with global context.
Use one learned detection head with a cheap path outside selected regions.
Compare density targets with incremental recoveries **after** fusion, counting
losses and FP. Generate any teacher targets from training data only and
account for their cost. Ablate the local path, objective, context, tile size,
batching, overlap and tile training individually. Check low contrast, seams,
dense crowds and sparse backgrounds. No route guarantees perfect recall.

## Evidence required

- Use [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) with
  its [official evaluator](https://github.com/VisDrone/VisDrone2018-DET-toolkit).
  Preserve pedestrian and people as separate classes. Apply its ignored-region
  rules and submit score-sorted results for the 500-detection cap. Tune on
  validation, reserve test-dev for final reporting. Keep STAR independent.
- Maintain separate native 4K and 8K cohorts. See the [Okutama sample audit](../DATASETS.md)
  for simultaneous actions, label issues and use restrictions. Group
  cameras and related frames by event. [UVG-VCM](https://ultravideo.fi/UVG-VCM/index.html)
  supplies annotated 4K examples. [Overlai](https://huggingface.co/datasets/Overlaiai/8K-Resolution)
  distinguishes original 8K from synthetic 4K. Its video metadata lacks
  detection GT. Commission independent labels before claiming 8K quality.
  Report crops, padded images, mosaics and resampled inputs separately.
- Before opening held-out results, freeze scene IDs, preprocessing, evaluator,
  weights, software, budgets and selection criteria by hash. On one RTX 3090
  use best tuned validation baselines to lock full-frame p95 and peak memory.
  Synchronize, warm up, interleave and repeat. Separate decoding, framework,
  precision and pretraining. Compare small AP within both limits. Also publish
  overall and per-class AP, person height strata, recall at equal FP/frame,
  scene variation and edge misses. Use equal training budgets and several
  scene draws for 2, 10 and 50 annotated images. Repeat finalist training.
- Full-frame AP and fixed-IoU counts are implemented. The [VisDrone DET
  scorer](../benchmarks/vismetric17.md) has been checked against the
  reference toolkit on validation. Independent product evaluation and
  held-out benchmark scoring remain future work. Report a loss or unresolved
  uncertainty when warranted. A win under a private budget applies only to
  the tested alternatives. Refresh leaders, release recipes and verify on
  held-out data before a public state-of-the-art claim.
