# VV-HiRes research plan

See [Pilots 05 and 06](../benchmarks/pilot05.md) for executable window selection,
the experimental native-resolution detector and the first negative results.

The long-term goal is a fine-tunable detector for small objects in very large
images with a reproducible training recipe and redistributable pretrained
weights. State of the art is an empirical claim requiring a fresh comparison.
Our shipped detector is [RF-DETR Small](https://github.com/roboflow/rf-detr)
1.13.2. Volokitin Vision provides the image pipeline, class mapping, training
loop, checkpoint format and measurement tools. The separately trained
[CarMap CNN](legacy.md) predicts car-centre priorities on Songdo only.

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

## First decision

Run the [collector](../benchmarks/README.md) with [this config](../configs/hires.json)
on training and validation scenes. Then [replay the routes](../benchmarks/routing.md).

```bash
python -m benchmarks.collect --dataset "$DATASET" --config configs/hires.json \
  --weights "$WEIGHTS" --device mps --output runs/valid
python -m benchmarks.routing --records runs/valid --dataset "$DATASET" --output runs/routes.json
shasum -a 256 configs/hires.json configs/research-protocol.json
```

Record recovered and lost people, FP churn, and missed full-grid hits outside
selected regions. Compare uniform, coarse confidence, coarse plus local detail,
and a greedy GT diagnostic at four budgets. These are engineering proxies. The
GT policy is unavailable at deployment and provides no exact bound. The
[decision rule](../configs/research-protocol.json) asks whether enough
small-person recall remains recoverable at a 25% budget and equal FP/frame.
If it fails, revisit scale, features or head before investing in a router.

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
- Maintain separate native 4K and 8K cohorts. Audit [Okutama-Action](https://arxiv.org/abs/1706.03038)
  for simultaneous actions, missing persons and license restrictions. Group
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
- Current smoke metrics are fixed-IoU counts. Product AP and official
  benchmark scoring remain future validation. Report a loss or unresolved
  uncertainty when warranted. A win under a private budget applies only to
  the tested alternatives. Refresh leaders, release recipes and verify on
  held-out data before a public state-of-the-art claim.
