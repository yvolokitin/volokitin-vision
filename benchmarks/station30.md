# Pilot 30 · Offline RTX 3090 run

This kit measures [protocol B](protocol30.md) with RF-DETR Small and the
frozen VV Vote head. It reuses the Pilot 09 installation on Linux. Keep
`~/vv-pilot09/kit` intact. Only the original validation files, manifest
and RF weights are needed. No download or package installation is required.

## On the workstation

Copy the trusted application to `~/VV-Pilot30.zip`. Compare its SHA-256
with the digest recorded at build time **before** running it.

```sh
sha256sum ~/VV-Pilot30.zip
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot30.zip
```

Wait for `PASS preflight` and `Started PID` before closing the terminal.
Keep the machine awake and leave the chosen GPU idle for the run. The
launcher selects one idle physical RTX 3090 for all 2,916 timed requests.
Use `--gpu 0` to require physical index 0. For a different input location
pass `--kit09 /path/to/kit`. To request another run use a new empty
`--work` outside Pilot 09 and repeat that flag on status queries.

```sh
~/vv-3090-pilot01/.venv/bin/python -I ~/VV-Pilot30.zip status
tail -f ~/vv-pilot30/run.log
```

`check` runs only the preflight. `check --cpu-check` tests imports, the
Vote head, NMS and input hashes without a GPU. `run` stays in the foreground.
If a run failed or was interrupted, examine the log and rerun the startup
command. Completed runs are preserved.

## Return and verify

`PASS` means the records were packaged. The selector and deployment
criteria have separate outcomes, `all_cuda_gates` and `all_deployment_gates`.
Return the result even if either is false.

Send `~/vv-pilot30/VV-Pilot30-results.zip` if it fits. Above 15 MiB,
`status` also prints a directory. Send its `parts.json` and all
`pilot30-*.part` files, one binary part per message. On the receiving
machine place these together in `$PARTS` and use the original trusted
application with Python 3.11 or newer. The output path must be unused.

```sh
python -I "$KIT" join --parts "$PARTS" --output "$RESULT"
```

From the source checkout, point `$KIT` to the original application,
`$EXPECTED` to its recorded SHA-256, `$RESULT` to the returned ZIP and
`$DATA` to Pilot 09's `kit/data` directory. The verifier reads both archives
as data. Do not execute the result ZIP.

```sh
PYTHONPATH="$PWD/src:$PWD" python -m tools.verify30 \
  --kit "$KIT" --kit-sha256 "$EXPECTED" --results "$RESULT" --data "$DATA"
```

To reproduce the application from the same sources and frozen
`VV-Vote-22.vvpt`, build to a fresh path and retain the printed digest.

```sh
PYTHONPATH="$PWD/src:$PWD" python -m tools.pack30 \
  --checkpoint "$CHECKPOINT" --output "$OUT/VV-Pilot30.zip"
```
