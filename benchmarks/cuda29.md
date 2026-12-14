# Pilot 29 · Single-card RF-DETR and VV timing

Repeat the [Pilot 28 protocol](pilot24.md) on one idle RTX 3090.
The three methods share the same RF-DETR Small instance, device and
RGB input API. For each of 81 development images run three repetitions
in shuffled order per pass. Use the same frozen quarter-window policy,
seed 42 and single-view controls, with a total of 729 measured requests.
The CUDA gate adds one condition per domain to the Pilot 28 rule. Peak
allocated CUDA bytes across requests of the adaptive method must be no
higher than the grid-1024 peak. Reserved peaks also include the shared
allocator cache. They are reported separately. A pass in all three domains
would establish a result only within these controls and development images.

## RTX 3090 return · 14 December 2026

**Verified 729/729 requests. The combined CUDA criterion failed.** The
adaptive RF-DETR Small + VV Vote route passed on native 8K. It lost one
small match at the false-positive ceiling on UAVid and 1.356 small AP
points on SeaDronesSee compared with Grid 1024. This repeats the direction
of both failures on [MPS](pilot24.md). Keep the user-facing defaults.

The same 81 development frames were reused. The table measures a single
decoded RGB request at a time, excluding disk reads and decoding. Peak is
the largest PyTorch CUDA allocation in MiB across requests for each method.
AP is in points at IoU 0.50–0.95 with up to 500 detections and small area
strictly below 1,024 original pixels². Counts at 0.25 use IoU 0.50. The
small TP column uses a separate threshold per method and domain, selected
on these same data at ≤0.5 unmatched predictions per frame.

| Domain | Method | p50 ms | p95 ms | Peak MiB | AP | Small AP | Small TP at ceiling | TP / FP / FN above 0.25 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 8K | Whole 2048 | 431.1 | 449.6 | 803.1 | 26.947 | 9.362 | 0 | 37 / 5 / 155 |
| 8K | Grid 1024 | 1457.6 | 1487.7 | 803.5 | 54.702 | 29.720 | 1 | 175 / 44 / 17 |
| 8K | Priority ¼ | 1303.8 | 1441.5 | 421.5 | 58.518 | 33.119 | 3 | 163 / 41 / 29 |
| UAVid | Whole 2048 | 323.2 | 324.8 | 819.8 | 1.755 | 1.860 | 5 | 27 / 53 / 380 |
| UAVid | Grid 1024 | 475.5 | 479.3 | 820.2 | 4.898 | 5.102 | 9 | 122 / 271 / 285 |
| UAVid | Priority ¼ | 388.5 | 400.3 | 438.2 | 6.049 | 6.195 | 8 | 117 / 149 / 290 |
| Sea | Whole 2048 | 323.7 | 325.2 | 819.8 | 19.688 | 17.105 | 11 | 129 / 159 / 43 |
| Sea | Grid 1024 | 479.2 | 492.1 | 820.2 | 21.488 | 19.294 | 7 | 127 / 213 / 45 |
| Sea | Priority ¼ | 411.2 | 453.9 | 438.2 | 21.947 | 17.938 | 8 | 122 / 170 / 50 |

Relative to Grid 1024, p95 fell by 3.1%, 16.5% and 7.8% in table order.
The peak allocated reduction was 46.6–47.5%. The shared allocator reserved
the same peaks across methods in each domain. Whole 2048 was fastest on
every set. At a fixed score above 0.25, Priority ¼ found fewer people than
the grid in every domain. In 8K the p95 is the maximum of 12 observations
and all 40 small targets come from one clip. More independent scenes are
needed before making a general claim.

The receipt spans 09:22:13–09:28:46 UTC. It reports driver 580.126.09,
CUDA 12.6, Python 3.12.16, torch 2.14.1+cu126, torchvision 0.29.1+cu126
and RF-DETR 1.13.2. All 53 copied Python sources match checkout
`f251f145a688341e89eb7edffd79740e2a427e69`. Use the original private kit
to replay the recorded implementation. Later seam changes are separate.

| Private artifact | SHA-256 |
|---|---|
| VV-Pilot29.zip | `f376b014f3b099e1f4a7375cea682fafced8f900a5049b4d5f22664c19820a38` |
| VV-Pilot29-results.zip | `bc8bddfa59465f776bc938c3b011c8c2099624b3911719bd85b747e21e81c3d0` |

Each method returned the same detections on all three repetitions of a
given frame. A second calculation from the source COCO boxes and raw
predictions using pycocotools 2.0.11 matched all nine operating counts,
AP, AP50 and both small metrics within 2 × 10⁻¹⁶ in fractional AP units.
The independent timing, allocated memory and decision checks agreed.

## Prepare a private kit

The [builder](../tools/pack29.py) accepts the pinned private VV Vote head.
The ZIP carries source, the head and the project license. It reuses the
unmodified extracted Pilot 09 kit with its RGB images, labels and
RF-DETR weights. Keep the existing environment with CUDA PyTorch,
torchvision, NumPy, Pillow and RF-DETR 1.13.2 on the workstation. There is
no network fetch or installation step. Do not redistribute private weights.

```bash
PYTHONPATH=src python -m tools.pack29 --checkpoint "$HEAD_PATH" --output "$RUN/VV-Pilot29.zip"
```

Copy only the verified ZIP to the Linux home directory. Leave
`~/vv-pilot09/kit` intact. The launcher checks its original digests.
Use `--kit09` to point to a relocated extracted kit. Keep all other
GPU jobs idle for this measurement.

```bash
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot29.zip
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot29.zip status
tail -f ~/vv-pilot29/run.log
```

The [launcher](../tools/launch29.py) defaults to a background run on
one idle RTX 3090. Wait for the preflight and `Started PID` before
disconnecting. The host must stay awake. A preflight alone uses `check`.
`--gpu 0` selects physical index zero if eligible. Use a fresh `--work`
directory for another completed run. An interrupted measurement starts
over. The resource check runs before measurement, so subsequent
interference by other workloads remains possible.

Return `~/vv-pilot29/VV-Pilot29-results.zip`. For archives above 15 MiB,
status also prints a directory with `parts.json` and ordered binary parts
of at most 15 MiB each. Transfer every part and the JSON. Reassemble
using the local trusted kit and a new destination on the receiving side.

```bash
python -I VV-Pilot29.zip join --parts "$PARTS" --output VV-Pilot29-results.zip
```

## Verify the return on the Mac

Keep the original local `VV-Pilot29.zip` and the SHA-256 printed at packaging.
Run from the repository root in the project environment with Python 3.12,
PyTorch, NumPy and Pillow. Use the original Pilot 09 `data` directory with
its three unchanged validation subsets. Substitute the recorded digest in
`KIT_SHA256`. The verifier reads the ZIP files as data and never imports
their contents.

```sh
export PYTHONPATH="$PWD/src:$PWD"
D=/path/to/private-results
DATA=/path/to/pilot09/data
KIT_SHA256='replace-with-the-recorded-64-hexadecimal-digits'
python -m tools.verify29 --kit "$D/VV-Pilot29.zip" --kit-sha256 "$KIT_SHA256" \
  --results "$D/VV-Pilot29-results.zip" \
  --data "$DATA"
```

The digest option is optional when using a trusted local copy of the kit.
The verifier checks the receipt, GPU, versions, weight digests, frame pixels,
seeded request order, timing consistency, geometry, limits and memory records.
It recomputes all summaries from the 729 requests and the original labels.
Exit code 0 means the evidence passed these checks. A failed research
criterion still produces a valid return. Check `cuda_gate` for each domain
and `all_cuda_gates` for the combined decision. A nonzero exit indicates
invalid evidence or a verification error.

These checks establish internal consistency with the trusted inputs.
The result archive has no hardware attestation. It cannot prove the physical
GPU, elapsed time or authenticity of records rewritten consistently with
new checksums.
