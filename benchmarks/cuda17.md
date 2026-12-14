# Pilot 17 · Paired VisDrone training on RTX 3090

The [builder](../tools/pack17.py) packages the [VV Spatial training
and evaluation code](vision17.py), the [reader](data17.py), the
[VisDrone scoring implementation](vismetric17.md), VV library sources,
a license, a pinned plan and the offline supervisor. No images, pretrained
parameters, credentials, installed modules or previous results are included.

## Protocol

Compare appearance and detail from scratch, each with seeds 42, 17 and
91. Each fit uses 20,000 AdamW updates with 12 crops per step, in groups of
four from each of three source images. A pair must have identical
training input hashes. Use all 6,471 train images and evaluate in a fresh
process on all 548 validation images. Each worker sees one CUDA device.
The supervisor can occupy up to four idle RTX 3090 cards concurrently.
Timings collected during this queue reflect concurrent work and must stay
separate from isolated inference comparisons.

Use the original train and val ZIPs from the [VisDrone DET
release](https://github.com/VisDrone/VisDrone-Dataset) mirrored in
[Ultralytics assets](https://github.com/ultralytics/assets/releases/tag/v0.0.0).
Their SHA-256 values are pinned in the [supervisor](../tools/launch17.py).
Retain ignored regions and the two distinct human categories. Keep
test-dev sealed. Use the images only under their original terms.

## Source machine

Build at a fresh path inside a private directory. Record the printed hash
and transfer only `VV-Pilot17.zip` to the workstation's home directory.

```bash
python -m tools.pack17 --output "$RUN/VV-Pilot17.zip"
```

## Linux workstation

Place `VisDrone2019-DET-train.zip` and `VisDrone2019-DET-val.zip` in
`~/vv-datasets/`. The source archives stay untouched. Allow about 5 GiB
of additional free space for the extracted data, checkpoints and exports.
Use the Pilot 01 Python environment with CUDA PyTorch, NumPy and Pillow.
No pip installation, internet access or COCO data is required.

Compare the following hash with the builder output before launching.

```bash
sha256sum ~/VV-Pilot17.zip
```

Start the queue with one command.

```bash
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot17.zip
```

The supervisor validates all input files, probes the devices with a small
training step and detaches on Linux. Wait for `Started PID` before closing
a normal SSH session. If the host terminates user processes on logout,
use `run` in a persistent session. The default work directory is
`~/vv-pilot17`. Use `--work NEW_DIR` for a different source kit and
`--data RAW_ZIP_DIR` to change input location. Pass `--gpus 0,1,2,3` to
require those exact idle nvidia-smi indices. Automatic selection honors
CUDA visibility and skips busy GPUs or cards with under 16 GiB free.

```bash
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot17.zip status
tail -f ~/vv-pilot17/run.log
```

The main log lists per-attempt logs under `attempts/`. Interrupting
`tail` only ends the log view. To drain active jobs and stop taking new
jobs, create `~/vv-pilot17/STOP`. Remove that marker before resuming.
Repeat the launch command to recheck and resume. A verified fit survives
an interrupted evaluation. An incomplete fit restarts at step zero.
Existing completed jobs and received ZIPs are verified against their
hashes. If interrupted, the `pack` command can export a partial snapshot
without starting workers. `check` runs only preflight. `check --cpu-check`
checks archives and dependencies on a CPU machine.

## Return and verify

- A complete launch ends at `PASS 6/6`. The small
  `~/vv-pilot17/VV-Pilot17-summary.zip` contains reports, receipts and
  summary tables. Use this file for quick inspection.
- For independent rescoring transfer `VV-Pilot17-results.zip` as well.
  If larger than 15 MiB, `status` prints a directory of numbered binary
  parts and `parts.json`. Send each part separately and include the JSON.
  Use the latest export path. Keep the weights under
  `~/vv-pilot17/jobs/<name>/fit/model.pt` with the reports.
- A `PARTIAL` result documents only successful jobs. Resolve failures
  using the private logs before rerunning. The full verifier requires all
  six jobs.

For a split transfer, gather the parts and manifest in one local folder.
The original zipapp can reassemble a new file without unpacking the
results. Compare the printed digest with the workstation's `exports.json`.

```bash
python -I "$RUN/VV-Pilot17.zip" join --parts "$PARTS" \
    --output "$RUN/VV-Pilot17-results.zip"
```

In the source checkout, use the same local raw validation split under
`$DATA/VisDrone2019-DET-val/{images,annotations}`. Both archives are read
as data. The command checks identity, completeness, matched batches,
image hashes and the recalculated scores, including those for individual
classes. Verification uses the local evaluation code and needs no GPU.
Weights retained on the workstation can only be verified directly there.

```bash
PYTHONPATH=src python -m tools.pack17 --kit "$RUN/VV-Pilot17.zip" \
    --results "$RUN/VV-Pilot17-results.zip" --root "$DATA"
```
