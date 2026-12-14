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
