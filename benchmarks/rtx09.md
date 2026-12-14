# Pilot 09 on four RTX 3090s

The [frozen protocol](pilot09.md) completed 37/37 jobs on 13 December 2026.
The status interval was 23 min 12 s. One GPU ran the isolated latency test
first. The rest of the queue used up to four GPUs, one per job. The timing
applies to a single GPU on development data.

**Decision.** Keep pretrained RF-DETR Small as the public baseline. The
higher-resolution grid finds more labels but takes about 3.7 times as long.
Fine-tuning at input 768 improved small AP on swimmers in every seed and
reduced it on UAVid in every seed. The local detail model still loses
most small people at a low error budget.

## Reproduction

From a source checkout with the base dependencies and pycocotools
(checked with 2.0.11), run the [recount](rtx09.py) against both private
archives. It invokes [verification](../tools/verify09.py) first, requires
a complete return, reads data without extracting or executing the ZIPs and
writes JSON to stdout. Choose a new output file.

```bash
PYTHONPATH=src python -m benchmarks.rtx09 --kit "$RUN/VV-Pilot09.zip" \
  --results "$RUN/VV-Pilot09-results.zip" > "$OUT/recount.json"
```

| Private input | SHA-256 |
| --- | --- |
| Complete kit ZIP | `9e44679b11deae15df6eadd1c5a68c589125c65d1fc985aef6caddb9072d5b46` |
| Kit identity, canonical manifest | `4ccf03bf3cac755d8d168d822a9895599cd05294c113a3cdf1a90ed997721944` |
| Returned ZIP | `84c9832583269c964a5e7a363f094e5d7f68dd144b2c77eb04845ef27184153d` |

All 37 project Python files in the kit matched the checkout. All receipts
reported Linux, Python 3.12.16, RF-DETR 1.13.2, torch 2.14.1+cu126,
torchvision 0.29.1+cu126, CUDA 12.6 and driver 580.126.09. All 32 training
jobs reported distinct checkpoint hashes. Model bytes stayed on the
workstation. The two training-frame gates both found 23/23, with 5 and 1
unmatched predictions for base and detail. These are excluded below.

## Isolated reference on GPU 2

FP32, eager, 10 warmups per shape and method by protocol, five shuffled
repeats, 720 measured requests. Timing starts with decoded RGB and ends at
synchronized merged top 500. The table shows milliseconds and peak PyTorch
allocated MiB. Only repeat zero retained coordinates and contributes counts.
All counts use greedy one-to-one matching at IoU ≥ 0.50 and score > 0.25.
FP means unmatched with the supplied labels. Small means area < 1,024 px².
The grid uses 1,024 px source windows, 192 px overlap and batches up to four.
The suffix indicates network input size. Context adds a full-image pass.

| Cohort | Method | Mean | p50 | p95 | MiB | TP / FP / FN | Small TP / GT |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 4K | whole-2048 | 319.9 | 320.7 | 325.0 | 812 | 27 / 53 / 380 | 27 / 406 |
| 4K | grid-512 | 122.0 | 122.0 | 123.1 | 341 | 70 / 206 / 337 | 69 / 406 |
| 4K | grid-1024 | 450.4 | 450.5 | 452.7 | 812 | 122 / 271 / 285 | 122 / 406 |
| 4K | context-512 | 155.1 | 156.0 | 160.6 | 341 | 70 / 206 / 337 | 69 / 406 |
| 8K | whole-2048 | 392.9 | 392.9 | 405.7 | 816 | 37 / 5 / 155 | 0 / 40 |
| 8K | grid-512 | 364.9 | 364.5 | 367.7 | 345 | 163 / 52 / 29 | 25 / 40 |
| 8K | grid-1024 | 1362.9 | 1362.3 | 1367.3 | 816 | 175 / 44 / 17 | 33 / 40 |
| 8K | context-512 | 469.8 | 470.2 | 484.0 | 662 | 163 / 52 / 29 | 25 / 40 |

- All 36 first-pass context outputs exactly matched grid-512. Mean time
  increased by 27% on 4K and 29% on 8K. Other scenes may benefit.
- Moving from 512 to 1024 gained 60 labels and lost 8 on UAVid. TP / FP
  went from 32 / 96 to 49 / 92 at Lakeside and 38 / 110 to 73 / 179
  at Residential. Among the 355 labels below 256 px², matches rose from
  40 to 88. There were no such labels in the 8K cohort.
- On four native 8K frames the larger input gained 17 labels and lost 5.
  All 40 small labels came from the Griffith clip and the entire net gain
  of eight small matches came from one frame. Labels are provisional.
  Oregon had two labels in total. Both grids found both. Repeated timing
  samples do not increase the number of independent scenes.
- On the same frames, Mac Pilot 08 recorded 124 / 259 and 175 / 45 TP / FP
  for grid-1024 on 4K and 8K. The grid-512 matched label IDs were identical
  across platforms. Timing protocols and software versions differ. The
  RTX reference only exports scores above 0.25, so it cannot establish AP.

## Full-frame validation after training

UAVid has 32 frames across two locations (407 labels, 406 small). Training
used five frames from a separate location. SeaDronesSee has 45 frames from
15 videos (172 swimmer labels, 59 small), with 58 training frames. COCO is
the original Small model. RF fine-tunes it with new classifiers and a frozen
backbone for 304 steps on UAVid and 654 on swimmers. The numbers after base
and detail are training steps. COCO and RF suffixes indicate input size.

Values separated by slashes within **each column** follow seeds 17, 42, 91.
COCO has one observation. AP is in points (100 × JSON fraction) at IoU
0.50–0.95 and maxDets 500. TP, FP and FN are for all sizes at score > 0.25.
The last column counts small matches at a separate, exploratory threshold
calculated on each entire validation split (≤16 unmatched on UAVid, ≤22
on swimmers). This is an upper budget, with strict score ties.

| Data | Model | Small AP | TP | FP | FN | Small TP at budget |
| --- | --- | --- | --- | --- | --- | --- |
| UAVid | base-500 | 0.0039 / 0.0033 / 0.0055 | 21 / 26 / 27 | 11874 / 14850 / 12284 | 386 / 381 / 380 | 0 / 0 / 0 |
| UAVid | base-3000 | 0.0103 / 0.0306 / 0.0286 | 14 / 20 / 25 | 2807 / 3630 / 2803 | 393 / 387 / 382 | 0 / 0 / 0 |
| UAVid | detail-500 | 0.0064 / 0.0273 / 0.0248 | 30 / 44 / 35 | 14048 / 8179 / 9754 | 377 / 363 / 372 | 0 / 0 / 0 |
| UAVid | detail-3000 | 0.0592 / 0.1296 / 0.0616 | 19 / 39 / 32 | 1527 / 1759 / 1730 | 388 / 368 / 375 | 1 / 0 / 0 |
| UAVid | COCO-512 | 2.8298 | 70 | 206 | 337 | 10 |
| UAVid | COCO-768 | 4.1686 | 104 | 236 | 303 | 8 |
| UAVid | RF-512 | 1.0279 / 1.8722 / 2.0890 | 33 / 49 / 44 | 87 / 193 / 153 | 374 / 358 / 363 | 9 / 14 / 16 |
| UAVid | RF-768 | 3.6762 / 3.4299 / 3.8109 | 82 / 85 / 79 | 155 / 129 / 146 | 325 / 322 / 328 | 24 / 20 / 20 |
| Sea | base-3000 | 2.4591 / 0.6869 / 0.8042 | 43 / 51 / 45 | 5344 / 5554 / 5418 | 129 / 121 / 127 | 0 / 0 / 0 |
| Sea | detail-3000 | 1.1417 / 1.0213 / 0.4025 | 41 / 49 / 39 | 5310 / 6180 / 6061 | 131 / 123 / 133 | 0 / 0 / 0 |
| Sea | COCO-512 | 14.9024 | 124 | 228 | 48 | 7 |
| Sea | COCO-768 | 16.3332 | 129 | 201 | 43 | 6 |
| Sea | RF-512 | 19.5946 / 14.8245 / 13.1001 | 132 / 131 / 127 | 170 / 119 / 93 | 40 / 41 / 45 | 21 / 20 / 19 |
| Sea | RF-768 | 19.8930 / 26.5550 / 20.5075 | 142 / 140 / 141 | 146 / 102 / 97 | 30 / 32 / 31 | 26 / 35 / 32 |

## Interpretation and follow-up

- Relative to COCO-768, RF-768 changed small AP by +5.99 ± 3.68 points on
  swimmers and −0.53 ± 0.19 on UAVid (mean ± sample SD across three seeds).
  All three swimmer runs kept their gain when omitting any one video.
  However, 43 of 59 small labels came from Friday. Omitting that entire
  day reversed the effect for seed 17. On UAVid both locations lost AP
  even though the count of small matches at the pooled budget improved
  at 768. These measures answer different questions.
- In an exploratory leave-one-video-out threshold check on swimmers, using
  the other 14 videos to set each threshold produced 25, 26, 24 unmatched
  predictions for RF-768. All exceeded 22. We need separate calibration
  data before shipping an operating point.
- For UAVid detail-3000, the small AP gain over base was +0.060 ± 0.034
  points. The direction held at both sites and for both training schedules.
  It did not transfer consistently to swimmers. The variants also differ
  in parameter count (46,277 vs 40,805). On Mac the three-seed detail
  reference averaged 0.0804 small AP points and 32 matches on UAVid.
  CUDA averaged 0.0835 points and 30 matches. Neither run establishes
  accuracy on additional scenes.
- Before applying the score cutoff, at most 46, 75 and 64 of 406 small
  labels on UAVid had even one detail-3000 proposal with IoU ≥ 0.50 among
  the saved top 500 per frame. COCO-768 covered 149 by this test. Counts
  allow the same prediction to cover multiple labels. Raising or lowering
  the final threshold cannot recover the missing candidates.
- On UAVid, rectangles around Human mask components of at least 16 pixels
  entirely outside annotated boxes overlapped 111 of 430 unmatched
  RF-768 predictions at IoU ≥ 0.50 across seeds. For detail-3000 the count
  was 19 of 5,016. This flags cases for human review. Keep the original
  labels and counts until independently adjudicated.

Next, use the [Pilot 13](pilot13.md) independent-crop reference and
compare a denser head with a capacity-matched control. Record candidate
coverage before pruning, sham overlaps on shifted labels, fixed-budget
matches, per-site AP and full-frame cost. Keep swimmers and independently
labelled 8K scenes as separate transfer checks. Do not select deployment
defaults on these development frames.
