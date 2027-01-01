# Where to find each tool

[Command reference](commands.md) · [Research guide](agent-guide.md) · [Data sources](../DATASETS.md) · [Evaluation protocol](research/protocol.md)

Use the [installed commands](#installed-commands-and-python-api) for detection,
training and evaluation. Use a **full source checkout** for everything else
on this page. The [build configuration](../pyproject.toml) leaves `tools/`,
`benchmarks/`, `vv/`, examples, tests and research notes out of both
the wheel and the source distribution. Model weights and datasets are
separate inputs.

| What do you have? | Where to start |
|---|---|
| A question about an earlier experiment or a Field release file | [First checks](#first-checks-in-a-checkout) |
| A local image or a labeled train/valid dataset | [Installed commands](#installed-commands-and-python-api) |
| COCO annotations or an Okutama video | [Data checks](#data-checks) |
| Stored frame logs or VisDrone predictions | [Benchmarks](#benchmarks) |
| A historical Field result archive | [COCO Lab and Field Next](#coco-lab-and-field-next) |
| Songdo car detections or timing records | [Songdo pilots](#songdo-pilots) |
| A wheel and source archive | [Distribution checks](#distribution-checks) |

## Installed commands and Python API

The wheel installs one command, `volokitin-vision`. Both
`python -m volokitin_vision` and the older `python -m volokitin_vision.cli`
call the [same parser](../src/volokitin_vision/cli.py). See
[installation and extras](commands.md#installation) for the environment.

| Task | Interface and inputs |
|---|---|
| Inspect the environment or class names | [`doctor`](commands.md#doctor) reports dependencies and devices. [`classes`](commands.md#classes) with no options prints the built-in COCO list without weights. |
| Detect objects | [`predict`](commands.md#predict) takes one image. The default adapter is RF-DETR Small and may download weights. Choose `--adapter field` and a trusted local checkpoint for Field. |
| Train or measure a local model | [`train`](commands.md#train) and [`evaluate`](commands.md#evaluate) read both dataset splits. Training writes a new run. Local `--ap` reports fractions. |
| Measure Field on the original 5,000 val2017 images | [`evaluate-coco`](commands.md#evaluate-coco) takes COCO-80 Field v0.4.0, v0.5.0, v0.6.0 or a local E60 checkpoint, JPEGs and original annotations. It reports AP and AR in points out of 100. |

In Python, [`load_model`](../src/volokitin_vision/registry.py) returns a
[`Model`](../src/volokitin_vision/models/hires/__init__.py) with
`categories`, `predict`, `evaluate` and `train`. Support for training depends on
the adapter. `VVHiResSmall` constructs the RF-DETR model. Use
[`register_adapter`](adapters.md#registration) for the current process or
an installed `volokitin_vision.detectors` entry point for CLI use.
Read [people.py](../examples/people.py) and [train.py](../examples/train.py)
before running them. Both execute immediately and use fixed input and
output names in the working directory.

## First checks in a checkout

Run these commands from the repository root with Python 3.11–3.14.
The [`tools.research` register reader](../tools/research.py) uses only the standard library.
It checks the index against the chapter entries and verdict counts. Read
the linked evidence before deciding what you can reproduce.

```sh
python -m tools.research check
python -m tools.research find "1024"
python -m tools.research show O18
```

- [`tools.fetch_field`](../tools/fetch_field.py) verifies a checkpoint and
  saves a new `.pt` file. Downloads default to v0.4.0. Select v0.6.0 with
  `python -m tools.fetch_field --version 0.6.0 --output VV-Field-v0.6.0.pt`.
  For [offline verification](commands.md#fetch-field-weights), specify
  `--version 0.6.0 --archive VV-Field-v0.6.0.pt` and a fresh `--output` path.
  For v0.4.0, v0.5.0 and v0.6.0, `--archive` accepts the original release
  ZIP or the published checkpoint. The v0.2.0 and v0.1.0 ZIP conversions need
  PyTorch. Only v0.1.0 has `--variant` choices.
- Run `python -m unittest discover -s tests -p "test_field0[56]0_release.py" -v`
  with the `field` extra for offline checks of
  [v0.5.0](../tests/test_field050_release.py) and
  [v0.6.0](../tests/test_field060_release.py): the downloader,
  digest-based model identity, default cutoffs and score filtering.
  The tests use synthetic inputs and a simulated download.
- For [`tools.ptl`](../tools/ptl.py), follow the [Windows 11 CPU guide](ptl-windows.md).
  Model runs require the exact v0.4.0 digest. Use the regular
  [prediction command](commands.md#predict) for v0.5.0 and v0.6.0.
  Its [`tools.ptl_compare` helper](../tools/ptl_compare.py) measures detection
  stability on original and degraded images with whole-frame and two tiled
  configurations. It has no separate command.
- For a small offline test of the register, use
  `python -m unittest discover -s tests -p "test_research_index.py" -v`.
  The [research guide](agent-guide.md#what-you-can-run-in-a-clone) lists other focused tests.

For a command module such as `tools.coco_crop_audit`, use
`python -m tools.coco_crop_audit --help` from the checkout root.
**Do not run every file to discover its options.** Some modules
parse arguments at import time, start a workload or write to an existing
directory. Keep original results intact and use new output paths outside
the checkout.

## Data checks

| Command module | Required input and interpretation |
|---|---|
| [`tools.coco_crop_audit`](../tools/coco_crop_audit.py) | A COCO detection JSON file. Uses only Python, with no pixels or weights. Counts fully visible boxes and greedily selects windows using labels. Use training annotations for design. The output measures geometric coverage. |
| [`tools.audit_okutama`](../tools/audit_okutama.py) | A video and its Person labels. Needs OpenCV with FFmpeg. Counts frames, checks indices and flags, reports invalid geometry and file hashes. Inspect label alignment against the pixels separately. |
| [`tools.songdo_overlap`](../tools/songdo_overlap.py) | Prepared Songdo manifests, source JPEGs, OpenCV and NumPy. Writes or checks a CSV of visual matches across splits. A missing match cannot establish scene independence. |

For example, compare two window sizes using only the training labels.
Here `--overlap` is a fraction. The detector CLI takes overlap in pixels.

```sh
python -m tools.coco_crop_audit instances_train.json --category person --tiles 640 1024 --input 640 --overlap 0.2 --budget 12
```

## Benchmarks

The [benchmark guide](../benchmarks/README.md) describes the log format
and timing boundaries. On macOS and Linux, use
`python -m benchmarks.collect --help` for the collector options.
The collector imports the Unix `resource` module, including during
verification. This also affects
`routing`, `decide`, `evidence31` and `field32_coco_native` on native Windows.

| Module under `benchmarks/` | Role and prerequisites |
|---|---|
| [`collect`](../benchmarks/collect.py) | Measures repeated requests from a local dataset, model and configuration. [hires.json](../configs/hires.json) uses RF-DETR geometry. For existing logs, `--verify DIR` checks the manifest and frame records without images or weights. Add `--score 0.25` for operating-point counts on the first repeat. |
| [`routing`](../benchmarks/routing.py) | Compares partial grids using verified whole-frame and tiled records plus the original images and labels. Requires the specific 512-input methods described in the [routing analysis](../benchmarks/routing.md). |
| [`decide`](../benchmarks/decide.py) | Replays the [locked development decision](../benchmarks/decision.md) on matching diagnostic records and a grouped person-only dataset at one resolution. [`protocol`](../benchmarks/protocol.py), [`pilot05`](../benchmarks/pilot05.py) and [`selection`](../benchmarks/selection.py) supply configuration checks, matching and window replacement. |
| [`data17`](../benchmarks/data17.py) and [`vismetric17`](../benchmarks/vismetric17.py) | Import `read_split` for extracted VisDrone2019-DET data and `score` for native ground truth and prediction rows. Follow the [VisDrone evaluator](../benchmarks/vismetric17.md) for ignored regions and detection limits. |
| [`field32_bootstrap`](../benchmarks/field32_bootstrap.py) | Compares two historical COCO-80 runs using paired image resampling. Needs each run's `report.json` and `predictions.jsonl`, original val2017 labels, NumPy, pycocotools and a C11 compiler for the [accumulator](../benchmarks/field32_bootstrap.c) on macOS or Linux. |

Check the report format before trying the bootstrap. Its reader accepts
`checkpoint_sha256` or `packed_sha256`. Current `evaluate-coco` reports use
`weights_sha256` and fail that check.

### Earlier Field models

These modules document the training and evaluation path for older Field
checkpoints. The `native` frame adapter belongs to v0.1.0 and v0.2.0.
For v0.4.0, v0.5.0, v0.6.0 and E60 use the [current COCO evaluator](commands.md#evaluate-coco).

| Module under `benchmarks/` | Role and prerequisites |
|---|---|
| [`field32_coco`](../benchmarks/field32_coco.py) | Scores native COCO-80 or person-only checkpoints on val2017 with pycocotools. |
| [`field32_coco_native`](../benchmarks/field32_coco_native.py) | Scores people after the older multiclass detector's full frame limit. [`evidence31`](../benchmarks/evidence31.py) checks the exact Pilot 31 annotations and decoded image hashes for three cohorts. |
| [`field32_speed`](../benchmarks/field32_speed.py) | Times `predict_frame` on a directory of local images with a loaded native model. Excludes decoding and model load. |
| [`fit_field32`](../benchmarks/fit_field32.py) | Fits the earlier detector from a backbone or detector checkpoint on VisDrone training data with a sequence-based split. |
| [`field32_person`](../benchmarks/field32_person.py) | Runs a transfer schedule using an earlier checkpoint and the data required by its plan. [`field32_all`](../benchmarks/field32_all.py) supplies COCO-80 batches and can rebuild the 50,000-image warm-up manifest from the exact train2017 ZIP. |
| [`cocolab`](../benchmarks/cocolab.py), [`fieldnext_train`](../benchmarks/fieldnext_train.py) and [`fieldnext_loss`](../benchmarks/fieldnext_loss.py) | Trial, training and loss functions imported by the historical kits below. |

## COCO Lab and Field Next

The [COCO Lab](../benchmarks/cocolab.md) and [Field Next](../benchmarks/fieldnext.md)
tables summarize past runs. Recomputing a score requires saved predictions.
The replay commands use the `field,coco` environment and a fresh output directory.

| Replay command module | Inputs and scope |
|---|---|
| [`tools.cocolab_results`](../tools/cocolab_results.py) | Restores one packed prediction stream, checks its contents and scores against val2017 annotations. Writes JSONL and a report. |
| [`tools.verify_cocolab`](../tools/verify_cocolab.py) | Checks a results archive against the original kit digest and val2017 labels. Replays Wide-Rank and supplied prediction streams. Checking portable models also requires the original kit. |
| [`tools.fieldnext_replay`](../tools/fieldnext_replay.py) | Requires the original kit, result and primary model archives, and train2017 and val2017 annotations. Checks selection from reported development scores and recomputes validation metrics for available streams. |

Read `replayed` and `reported_only` separately in the last two reports.
Neither verification repeats training or measures runtime.

| Historical kit source | What it does |
|---|---|
| [`tools.pack_field32`](../tools/pack_field32.py) | Packages a compatible checkpoint, decoder recipe and package wheel with 12-bit convolution weight storage. Also provides the unpacking code for older releases. |
| [`tools.pack_cocolab`](../tools/pack_cocolab.py) | Builds a COCO Lab archive from the pinned parent checkpoint, a package wheel and the matching evaluator wheel. |
| [`tools.fieldnext_kit`](../tools/fieldnext_kit.py) | Builds Field Next from the v0.1.0 Wide-Rank ZIP, package wheel and either the pinned evaluator wheel or original COCO Lab kit. |
| [`tools.fieldnext_split`](../tools/fieldnext_split.py) and [`tools.fieldnext_verify`](../tools/fieldnext_verify.py) | Helpers for the continuation schedule, 2,500-image development partition and validation of result rows and archives. The parent had already seen train2017. |
| [`tools.cocolab_data`](../tools/cocolab_data.py) and [`tools.field_runtime`](../tools/field_runtime.py) | Internal data preparation, file checks, GPU inspection and worker scheduling. Data preparation can download and extract large COCO archives. |
| [`tools.launch_cocolab`](../tools/launch_cocolab.py) and [`tools.fieldnext_launch`](../tools/fieldnext_launch.py) | Linux training supervisors embedded in their respective kits. Leave them unused for local verification. |

## Songdo pilots

The historical [`vv/`](../vv/) package implements the [Songdo car study](legacy.md).
The shell wrapper [`compat/bin/vv`](../compat/bin/vv) forwards to the current
package CLI. The wheel provides neither that wrapper nor the historical
[`CarMap` adapter](../src/volokitin_vision/models/carmap/__init__.py).

For the checked-in records, `python -m papers.paper01.verify` verifies hashes
and recomputes the summary with the standard library. Adding `--replay`
rebuilds the frame records from the bundled supplement using NumPy.
See the [verification code](../papers/paper01/verify.py). Fresh inference
requires the original images, selector and RF-DETR weights.

The [historical paths](../vv/paths.py) use `VV_DATA`, defaulting to
`~/vision-data`. Try `python -m vv.compare --help` in the checkout.
The `legacy` extra adds OpenCV alone. See the
[pilot environment](legacy.md#environment-and-inputs) for model dependencies.

| Module under `vv/` | Role in the historical workflow |
|---|---|
| [`download`](../vv/download.py), [`pilot`](../vv/pilot.py), [`prepare`](../vv/prepare.py), [`holdout`](../vv/holdout.py), [`scenes`](../vv/scenes.py) | Retrieve or reconstruct Songdo data, assign splits and prepare contact sheets. The downloader accesses the network. |
| [`selector`](../vv/selector.py), [`train`](../vv/train.py), [`export`](../vv/export.py) | Fit the window selector, train RF-DETR or export detector weights. |
| [`compare`](../vv/compare.py), [`infer`](../vv/infer.py), [`benchmark`](../vv/benchmark.py), [`report`](../vv/report.py) | Compare detectors, process a 4K frame, measure paired runs and render results. [`dynamic`](../vv/dynamic.py), [`revisit`](../vv/revisit.py) and [`seams`](../vv/seams.py) implement crop planning and postprocessing. |
| [`index03`](../vv/index03.py), [`data03`](../vv/data03.py), [`split03`](../vv/split03.py), [`manifest03`](../vv/manifest03.py) | Reconstruct the JPEG index, images, scene groups and frozen [Pilot 03](../experiments/pilot03/README.md) inputs. |
| [`pilot03`](../vv/pilot03.py), [`gates03`](../vv/gates03.py), [`controls03`](../vv/controls03.py) | Run the main study, the preliminary support experiment or two fixed operating points. |
| [`capture03`](../vv/capture03.py), [`windows03`](../vv/windows03.py), [`oracle03`](../vv/oracle03.py), [`metrics03`](../vv/metrics03.py), [`study03`](../vv/study03.py), [`timing03`](../vv/timing03.py) | Library functions for candidates, window proposals, label-assisted coverage, matching, calibration and timing. |
| [`verify03`](../vv/verify03.py), [`check03`](../vv/check03.py), [`report03`](../vv/report03.py) | Replay earlier operating points, check CSVs or render a local HTML comparison. |
| [`freeze04`](../vv/freeze04.py), [`freeze04b`](../vv/freeze04b.py), [`run04`](../vv/run04.py), [`run04b`](../vv/run04b.py) | Lock inputs and run the [Pilot 04 series](../experiments/pilot04/README.md). These scripts expect an isolated historical run layout. |
| [`inference04`](../vv/inference04.py), [`inference04b`](../vv/inference04b.py), [`audit04`](../vv/audit04.py) | Internal prediction, timing and diagnostic routines for those runs. |
| [`replay04b`](../vv/replay04b.py), [`cross04b`](../vv/cross04b.py) | Replay uses the first stored pass. The crossover study runs a fresh timing comparison. Both expect the staged layout. |
| [`analysis04`](../vv/analysis04.py), [`analysis04b`](../vv/analysis04b.py), [`report04`](../vv/report04.py), [`report04b`](../vv/report04b.py) | Build tables and local HTML reports from saved records, with source imagery for illustrated output. |

For the following checkout tools, keep Python assertions enabled. Use
the original input and run directories for read-only checks. The paper
supplement alone does not provide every pilot archive.

| Source under `tools/` | Inputs and effect |
|---|---|
| [`audit_songdo`](../tools/audit_songdo.py) | Reads the Pilot 03 split, manifest and original RTX result ZIPs to check overlap, counts and timings. `--mac` adds archived Mac measurements. |
| [`verify04`](../tools/verify04.py) and [`verify04b`](../tools/verify04b.py) | Check inputs, detection records and CSVs from the corresponding pilot. `--inputs-only` and `--records-only` narrow the checks. |
| [`replay_check04b`](../tools/replay_check04b.py) | Checks the batch-one replay against Pilot 04 records. `--live` compares with saved live results. |
| [`branches04`](../tools/branches04.py) and [`check_cross04b`](../tools/check_cross04b.py) | Check weak-branch recovery and profiling, or the counterbalanced timing series. [`record_tables04`](../tools/record_tables04.py) compares CSV bytes by default. `--write` replaces tables. `check_cross04b` parses arguments on import. |
| [`package03`](../tools/package03.py) and [`stage04`](../tools/stage04.py) | Create a Pilot 03 kit from frozen inputs and results, or prepare a separate Pilot 04 trial from verified files. The Mac 04b target needs its completed 04 parent. |
| [`rtx03`](../tools/rtx03.py) and [`launch_rtx04.sh`](../tools/launch_rtx04.sh) | Historical environment setup and GPU execution. Skip these and the [RTX benchmark scripts](../experiments/rtx/) for replay. They can install dependencies, download weights or run a benchmark. |

## Distribution checks

The [v0.6.0 release](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.6.0)
includes the [wheel](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/volokitin_vision-0.6.0-py3-none-any.whl)
and [Python source distribution](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/volokitin_vision-0.6.0.tar.gz).
Verify published files against [SHA256SUMS](https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.6.0/SHA256SUMS).
The [v0.5.0 release](https://github.com/yvolokitin/volokitin-vision/releases/tag/vv-field-coco80-v0.5.0) carries the
0.5.0 artifacts in the same way. GitHub's automatic “Source code”
archives of that tag capture an earlier repository revision. Use the
attached Python artifacts and a current checkout for the source tools.

- [`python -m tools.check_dist dist`](../tools/check_dist.py) checks a directory containing
  exactly the matching wheel and source archive against the checkout
  used to build them. A later README or changelog edit can cause a mismatch.
  It reads archive members, metadata and the wheel record without loading
  the package. Requires `packaging` from [the build requirements](../requirements-build.txt).
- [`tools.test_wheel`](../tools/test_wheel.py) checks the installed module
  path, version and command before running the test suite. Use an isolated
  interpreter in a clean wheel environment outside the checkout, as in
  [CPU CI](../.github/workflows/cpu.yml). An editable install fails this
  check by design.
