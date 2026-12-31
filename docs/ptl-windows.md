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
The [Panther Lake series 01](../experiments/ptl01/README.md) includes
separate OpenVINO experiments with v0.4.0 and D-FINE-S.

## Choose the checkpoint

| Goal | Use |
|---|---|
| Test the [v0.5.0 preview](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0) on one photo | [Compare both public checkpoints](#compare-public-checkpoints-on-one-photo) or follow the [offline wheel example](package/README.md). |
| Run repeated whole-image and tiled comparisons | [PTL.cmd](#quick-start-with-the-windows-launcher) and `tools.ptl` verify the exact v0.4.0 SHA-256 for model runs. |
| Check grid coverage without weights | [Geometry only](#first-run-without-model-weights) needs the base installation. |

Installing package 0.5.0 leaves the model choice unchanged. The source
downloader defaults to v0.4.0. Keep the PTL checkpoint and reports
separate from any v0.5.0 work. Changing a filename cannot satisfy PTL's
digest check.

## Compare public checkpoints on one photo

Use the **current checkout** with `tools.fetch_field --version 0.5.0`
support. For a wheel-only installation use the [release bundle](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.5.0/VV-Field-v0.5.0.zip)
and [its instructions](releases/field-0.5.0/RELEASE-NOTES.md). GitHub's
automatic source archives for the release tag contain commit `c77f631`,
which cannot identify v0.5.0.

From the checkout root, use a fresh folder outside Git. Set `$photo`
to your own picture. These commands create an isolated environment,
download two verified checkpoints and save two JSON files. Choose a new
folder for a new comparison.

```powershell
$photo = (Resolve-Path -LiteralPath 'D:\photos\sample.jpg' -ErrorAction Stop).Path
$run = Join-Path $env:LOCALAPPDATA 'VV-Field-compare'
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
py -3.12 -m venv "$run\venv"
if ($LASTEXITCODE) { throw "venv failed" }
$py = Join-Path $run 'venv\Scripts\python.exe'
& $py -m pip install -e ".[field]"
if ($LASTEXITCODE) { throw "Field installation failed" }
& $py -m tools.fetch_field --output "$run\field040.pt"
if ($LASTEXITCODE) { throw "Field 0.4.0 download or checksum failure" }
& $py -m tools.fetch_field --version 0.5.0 --output "$run\field050.pt"
if ($LASTEXITCODE) { throw "Field 0.5.0 download or checksum failure" }
& $py -m volokitin_vision predict $photo --adapter field --device cpu --checkpoint "$run\field040.pt" --json "$run\result040.json"
if ($LASTEXITCODE) { throw "Field 0.4.0 prediction failed" }
& $py -m volokitin_vision predict $photo --adapter field --device cpu --checkpoint "$run\field050.pt" --json "$run\result050.json"
if ($LASTEXITCODE) { throw "Field 0.5.0 prediction failed" }
```

For previously downloaded files, add `--archive PATH` to each fetch
command and specify `--version 0.4.0` on the first. For v0.5.0 supply the
extracted `VV-Field-v0.5.0.pt` with `--version 0.5.0`. Preserve its bytes.
The package identifies it by SHA-256 in the v0.4.0 checkpoint format.
The internal E60 experiment used a different architecture.

Compare classes, scores and coordinates on the original image. Both commands
use a single 640 × 640 view and keep scores strictly above 0.25. On 5,000
COCO val2017 images the [paired AP measurement](releases/field-0.5.0/MODEL-CARD.md)
rose from 40.773 to 40.929 without applying that cutoff. At 0.25 the new
checkpoint had [5,485 fewer false boxes and 328 fewer true detections](releases/field-0.5.0/VV-Field-v0.5.0-points.csv),
because its scores run slightly lower. v0.4.0 at 0.267653 returns the same number of false boxes.
Evaluate misses and affected frames on representative labeled scenes
before switching. The comparison does not establish accuracy on tiles,
after fine-tuning or on native 4K and 8K footage.

## Quick start with the Windows launcher

Use a fresh source directory. The model release bundles and a wheel
installation alone lack [PTL.cmd](../PTL.cmd). Install the Python 3.12
64-bit launcher first. In PowerShell from the repository root run

```powershell
.\PTL.cmd help
.\PTL.cmd setup
```

Setup creates or reuses `.venv`, installs this checkout with the Field
extra, checks the research index and lab tests, obtains the public
v0.4.0 weights if missing and checks their SHA-256. It runs one comparison
on the repository banner. Wait for `PTL ready`. Keep setup separate from
active runs. Setup invokes pip and can need network access even if
the weights are already present.

For offline use **skip setup** if this checkout is already installed
in editable mode in `.venv` with the Field dependencies. Put the verified
checkpoint in `%LOCALAPPDATA%\VV-PTL-lab` and check the banner once.

```powershell
$lab = Join-Path $env:LOCALAPPDATA 'VV-PTL-lab'
.\.venv\Scripts\python.exe -m tools.ptl run --mode compare --checkpoint "$lab\field-0.4.0.pt" --output "$lab\smoke"
if ($LASTEXITCODE) { throw "Check offline prerequisites" }
```

For real measurements, **before the first start**, create the optional
folder `%LOCALAPPDATA%\VV-PTL-lab\photos` and put 1–32 different JPEG or PNG
photos directly inside. Use originals you may process locally. Try one
4K image before a batch of 8K images. With no folder the banner is used.
An empty folder, duplicate bytes, links or unsupported photo content
cause a stop. The input list is frozen by ordered hashes. Do not mix
scenes between calibration and a later evaluation.

```powershell
.\PTL.cmd start
```

This keeps the worker in the foreground with two Torch CPU threads and
a five-second pause after each comparison. In another PowerShell window
in the same directory use `.\PTL.cmd status`. To finish after the current
six calls use `.\PTL.cmd stop`. The next explicit `start` continues that
plan. Wait for `STOPPED` before changing anything. To change the input set,
source code or environment, first archive the **entire** inactive
`%LOCALAPPDATA%\VV-PTL-lab\pairs` directory under another name. Setup
stores its separate banner test in `smoke`. Preserve it similarly before
a new setup with changed code or dependencies, or after a failed test.

**Optional recovery at sign-in.** Create a shortcut to `PTL.cmd` with
the argument `resume` in the current user's Startup folder (open
`shell:startup` from Run). For example, the target can be
`"C:\src\volokitin-vision\PTL.cmd" resume`. Remove the shortcut to opt out.
The launcher never installs a service or changes sleep settings.
`resume` restarts only a previously interrupted continuous plan. It
leaves a stop request, failure or completed run alone. It requires a
logged-in user and cannot recover a hang. If the machine lost power
before a comparison was saved, the next run repeats that comparison.
Only one process can own the report directory.

## Paired photo experiment

The [comparison code](../tools/ptl_compare.py) measures repeatability
under known changes. Its question is whether each method retains its
own clean detections at a fixed score. The methods can start with
different counts, including duplicates and false positives.

| Method | Source views | Network raster |
|---|---|---|
| `whole` | One overview | 640 × 640 |
| `tile640` | Overview and 640 crops with 256 px overlap | 640 × 640 per view |
| `tile448` | Overview and 448 crops with 192 px overlap | 640 × 640 per view |

Each cycle uses one image and one change. All photos receive half
contrast first, then Gaussian blur with radius 2, then JPEG quality
40 with 4:2:0 chroma sampling, always from the clean source. The set
takes **3 × number of images** cycles. Later rounds rotate the three
methods and alternate whether the changed photo runs first. No detector
is trained. Each call uses score 0.25, batch size 1 and the production
merger for that mode. With the longer side at most 640 all three
methods use a single view.

For a bounded run with a different output folder, use this equivalent
Python entry point. The time limit governs the start of each cycle.
Complete the online or offline check first and create the photos directory.

```powershell
$lab = Join-Path $env:LOCALAPPDATA 'VV-PTL-lab'
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m tools.ptl run --mode compare --checkpoint "$lab\field-0.4.0.pt" --image "$lab\photos" --output "$lab\trial" --hours 24 --interval 5
```

For the launcher, copy `%LOCALAPPDATA%\VV-PTL-lab\pairs\ptl.json` after
stopping. `plan.images` records file hashes in sorted path order, with
zero-based indices. `pairs` stores the latest complete record per image
and change. `history` holds up to 100 cycles. `status` shows the most
recent cycle, `pairs_completed` and `pairs_planned`. Check coverage before
averaging. A repeated pair on the same image measures repeatability and
must not increase the number of independent scenes.

- Read `clean`, `changed` and `matched` per method. In descending clean
  score order, match the highest-IoU unused box of the same class at
  IoU ≥ 0.50. Ties use the first changed box. The `_20_30` counts restrict
  both dimensions of the clean prediction to 20–30 original pixels.
  A zero clean count means retention is undefined. These are agreements
  between predictions. They cannot establish true positives or AP.
- `base.ms` and `trial.ms` time a single prediction each, including
  preprocessing, network and merging. Disk reads, synthetic changes, model
  loading and output serialization are excluded. There is one untimed
  whole-frame warm-up per worker. Tiled first calls can still be cold.
  Record machine, thread limit, power settings and order with any comparison.
- A changed ordered prediction digest for the same input and method
  stops the experiment. Keep the report to diagnose the difference. Review
  metadata and errors for private paths before sharing it.
- A geometry cycle still runs before each comparison. A 7680 × 4320 photo will
  require 1,466 individual views across the six calls. For small
  machines try the geometry-only test or `--mode whole` first.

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
& $py -m unittest discover -s tests -p "test_ptl*.py" -v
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

For the two single-mode commands above, each process loads the official weights once, sets the Torch CPU thread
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

