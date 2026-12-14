# Pilot 31 · Source detail and proposal support

The 21-job CUDA packet combines the [detector controls](rf31.md) and
[Lab training](lab31.md). It is a development experiment, separate from the Mac
VisDrone validation study. Keep the 81 existing Pilot 09 frames strictly
for evaluation. No model selection, threshold updates or timing claims
from concurrent jobs. There are two 4K domains and one 8K domain. The 40
small 8K labels all come from Griffith Observatory. Incomplete labels and
reuse of these scenes limit generalisation.

## Questions fixed before the station run

1. Does a denser source grid produce more candidate support for the 127
   UAVid people shorter than 12 pixels? Compare 512 vs 1024 source windows
   first at RF-DETR Small input 1024. Include 768 and 384 as diagnostics.
   Check the same 512 and 1024 crops after a 1280-wide bottleneck. Report
   the cost in windows and the fate of larger objects on 8K. Compare full
   refinement to two quarter-budget selectors on top of the 1024 grid.
2. On the same VisDrone train examples, what does the input signal add at
   output strides 4 and 8? Compare native minus reduced at each stride,
   and stride 4 minus stride 8 within each source, paired by 42, 17, 91.
   Use 12,942 steps per job. Report actual assignment collisions.
   No transfer-set annotations enter the updates. Do not equate merged
   VisDrone people and pedestrian training with the official ten-class
   metric. Record losses, crop, target, initial and final weight hashes.
3. For each domain report proposal coverage (any IoU ≥ 0.50) separately
   from one-to-one matches. Primary descriptive outcome on UAVid is the
   number of people shorter than 12 px matched at ≤0.5 FP per image.
   Report fixed score >0.25, overall and small AP (area <1024 px²),
   and the same ceiling on all objects. The ceiling uses a retrospective
   threshold separately for each run and domain. It cannot certify a
   deployed operating point. No best-seed substitution. Defer promotion
   until new scenes, a calibrated threshold and isolated timing.

## Return

Use the trusted kit's SHA-256 to pin both rules and implementation. Each
job sends all three domains in order native8, uav, sea and uses the COCO
image order within each. The binary starts with ASCII VV31 and byte 1.
All frame headers come first, each little-endian uint32 ID and uint16 count ≤500.
For each final person box store x1,y1,x2,y2 as uint24 little-endian in
units of 1/2048 source pixel, nearest with ties to even. Give a collapsed
positive interval one quantum including its left endpoint. Score is
little-endian float32. Store the resulting 16-byte rows one byte column at
a time, across all frames, for lossless ZIP compression. Recompute final
metrics on that representation.
RF pre-cap masks refer to source calculations. Preserve the larger raw
caches and weights on the station. A verified packet may still show no
quality improvement. Add portable tensors in complete four-model groups
in the fixed order 42, 17, 91 while the return fits within 15 MiB. All
predictions take priority. Never choose which weights to send by quality.
