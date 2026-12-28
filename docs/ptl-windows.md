# Windows 11 CPU lab on a Panther Lake NUC

[Commands](commands.md) · [Research handoff](agent-guide.md) · [High-resolution evidence](research/views.md)

Run these PowerShell commands on the NUC from the **source checkout root**
containing `pyproject.toml`. The same Python module also runs on macOS and
Linux. All work is local. There are no SSH sessions, background services or
scheduled tasks. The machine needs network access only to obtain dependencies
and the optional public weights. Keep results and photos outside Git.

**First use CPU.** The current Field device choices are CPU, CUDA and MPS.
Intel GPU, NPU and OpenVINO execution have no adapter in this checkout.
Windows throughput, driver behavior, cooling and sustained power use need
measurements on the actual machine. The checks below have been exercised
on a Mac CPU. They make no performance claim for Panther Lake.

## First run without model weights

Install 64-bit Python 3.12 with the Python launcher if unavailable. Use a
fresh virtual environment for a new checkout. Activation is optional.

```powershell
py -3.12 -m venv .venv
if ($LASTEXITCODE) { throw "venv failed" }
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -e .
if ($LASTEXITCODE) { throw "Base installation failed" }
& $py -m volokitin_vision doctor
& $py -m tools.research check
if ($LASTEXITCODE) { throw "Check the research register" }
& $py -m unittest discover -s tests -p "test_ptl.py" -v
if ($LASTEXITCODE) { throw "Runner checks failed" }
$lab = Join-Path $env:LOCALAPPDATA 'VV-PTL-lab'
& $py -m tools.ptl run --output "$lab\geometry"
if ($LASTEXITCODE) { throw "Grid check failed" }
& $py -m tools.ptl status --output "$lab\geometry"
```

Expect `FINISHED`, `active: false` and one completed cycle on first use.
The [runner](../tools/ptl.py) reads the [production grid](../src/volokitin_vision/tiling/__init__.py)
and checks window bounds, overlap and the Cartesian product of horizontal
and vertical crops. For each integer width and height from 20 to 30,
it checks that every possible integer placement is fully visible in some
detail view, allowing a four-pixel margin on internal edges. It uses
the [v0.4.0 eligibility rules](../src/volokitin_vision/detectors/field/v04/__init__.py)
as geometric constraints. An interval union on each axis gives the exact
count without allocating any images or enumerating billions of boxes.

| Source pixels | 640 crop, overlap 256 | 448 crop, overlap 192 | Integer boxes covered per grid |
|---|---:|---:|---:|
| 3840 × 2160 | 51 views | 121 views | 986,268,096 |
| 7680 × 4320 | 221 views | 511 views | 3,979,711,296 |

The view counts include one overview. A cycle also tests both grids on
one reproducible odd-sized frame selected by cycle number. These are
possible positions, including overlaps among different boxes. Visibility
does not measure recall, false alarms, the merger or AP.

## Measure real Field 0.4.0 on CPU

In the same PowerShell window install the Field extra. Download once, or
point `$weights` at a verified copy of the published checkpoint. The lab
folder already exists after the grid check.

```powershell
& $py -m pip install -e ".[field]"
if ($LASTEXITCODE) { throw "Field installation failed" }
$weights = Join-Path $lab 'field-0.4.0.pt'
if (!(Test-Path -LiteralPath $weights)) {
    & $py -m tools.fetch_field --output $weights
    if ($LASTEXITCODE) { throw "Download or checksum failure" }
}
& $py -m tools.ptl run --checkpoint $weights --threads 2 --output "$lab\whole"
if ($LASTEXITCODE) { throw "Whole-frame check failed" }
& $py -m tools.ptl run --checkpoint $weights --threads 2 --mode tiled --output "$lab\tiled"
if ($LASTEXITCODE) { throw "Tiled check failed" }
```

Each process loads the official weights once, sets the Torch CPU thread
count and warms up once. Each cycle includes the grid check and three
timed `model.predict` calls on the [repository banner](../assets/volokitin-vision-1280x640.jpg)
at score 0.25. Timings include image reading, preprocessing, network and
merging. Serialization and model loading are outside the timer. The output
includes all three times in ms, their median, detection count and a digest
of the ordered COCO rows. Only the digest and count are saved from the
predictions. Different modes can produce different answers.

For a real 4K or 8K photograph add `--image "D:\photos\sample.jpg"`
to **both** commands, and use two fresh output directories. A tiled run can
be expensive. Measure one cycle first. To compare machines use identical
image bytes, weights, mode, precision, threads, package versions and warm-up.
Record the actual CPU and power profile. Exact agreement is checked within
each experiment. Compare cross-device differences numerically before drawing
conclusions. To measure quality, use labeled data and the
[separate evaluation protocol](research/protocol.md#drone-detection).

## Leave a run unattended

After a successful short run, choose one of the following. The example
uses the same whole-frame plan. You may close the launching terminal after
`Start-Process` returns on Windows. The process runs in the current user's
session. Signing out, sleeping or restarting can interrupt work. No setting
on the computer is changed.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$lab = Join-Path $env:LOCALAPPDATA 'VV-PTL-lab'
$weights = Join-Path $lab 'field-0.4.0.pt'
$arguments = "-m tools.ptl run --checkpoint `"$weights`" --threads 2 --output `"$lab\whole`" --hours 24 --interval 300"
Start-Process -FilePath $py -WorkingDirectory (Get-Location).Path -ArgumentList $arguments -PassThru
```

For continuous operation change `--hours 24` to `--forever` before starting.
A cycle already in progress can finish after the time limit. By default
the process waits 300 seconds after each cycle and exits on error. Keep
the first session attended while confirming normal performance. There is
no hardware temperature monitor or forced timeout for a stuck inference.

For a new PowerShell window in the checkout, inspect or stop the run as follows.
Run the last line only when you want to stop.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$lab = Join-Path $env:LOCALAPPDATA 'VV-PTL-lab'
& $py -m tools.ptl status --output "$lab\whole"
& $py -m tools.ptl stop --output "$lab\whole"
```

- One worker holds an OS lock per output folder. Use a local disk and
  avoid starting other workloads during timing tests. The default output
  without `--output` is `%LOCALAPPDATA%\VV-PTL` on Windows.
- `ptl.json` is replaced atomically. It keeps the plan, source and input
  hashes, environment, completion count, first prediction digest and the
  last 100 cycles. For a full time series use a bounded foreground run
  and capture its standard output to a new file.
- `WAITING` means the previous cycle finished. `stop` sets a marker and
  returns. Check for `STOPPED` with `active: false` before restarting.
  `INTERRUPTED` means a live-phase report has no worker holding the lock.
- Running the same plan again continues with the next cycle. Durations
  apply to the new invocation. Changed inputs, sources or dependencies
  need a new output folder. For `FAILED`, preserve the evidence, inspect
  `error` and correct the cause before starting a new directory. A drift
  error indicates a digest difference, without attributing its cause.
- Incrementing a counter on the same image measures repeatability.
  A useful next experiment is a paired whole-frame and tiled evaluation
  on unseen scenes at fixed error budgets. Return the plan, reports,
  missing inputs and limitations using the [handoff format](agent-guide.md#a-portable-handoff).

