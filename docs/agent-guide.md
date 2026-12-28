# Researcher and agent handoff

[Model and downloads](../README.md) · [Commands](commands.md) · [Windows 11 CPU lab](ptl-windows.md) · [Research map](research.md) · [Methods](research/protocol.md)

[Обзор на русском](start-ru.md) · [Source tools and older studies](toolbox.md)

**Evidence cutoff · 28 December 2026, including the K10 review.** Begin with the
[local working rules](../AGENTS.md). A clone contains the public code,
tests, selected benchmark data and research summaries. Internal training
kits, review archives, private splits, unreleased checkpoints and machine
access stay with the coordinator. You can reconstruct a decision from a
summary. Reproducing a measurement requires the inputs named in it.

## Five minutes before proposing new work

From the checkout root, with Python 3.11–3.13, the research search needs
only the standard library. The [index](research/index.md) and its linked
Markdown chapters are the database.

```sh
python -m tools.research check
python -m tools.research find "1024"
python -m tools.research find --status Pending
python -m tools.research show O18
python -m tools.research find "calibration" --json
```

1. Read the [release and research table](research.md#where-we-stand).
   Choose one task and its metric. An AP target on full COCO, a recall
   target on small people and a CPU latency target answer different questions.
2. Find an existing comparison by question ID, mechanism, control or study
   number. Read the whole entry, including failures and stopping rules.
   The [register](hypotheses.md) defines all five verdicts. The 295 entries
   group related studies. They do not count independent replications or
   establish priority over published work.
3. Identify the additional evidence your test would produce. Write down
   what result would change the decision before inspecting the answers.
   With no new control, holdout or failure case, prefer reproducing a
   reported number or checking a known defect.
4. Choose a permitted data source and an explicit resource budget.
   If a private input is missing, label that result **unverified locally**.
   A synthetic fixture can test an invariant. Never convert it to measured
   detector accuracy. Record where work stopped.

## Decisions a new experiment has to address

| Area | Evidence to read first | Useful next control |
|---|---|---|
| Public Field | [Release comparisons](research/releases.md) and [path to M68](research/foundations.md) | Verify v0.4.0 with the published hash. Use the same images and global detection cap. |
| Field 0.5 | [E02](research/preview.md#e02), [E06–E08](research/preview.md#e06), [E13–E14](research/preview.md#e13) | E60 improved COCO AP but missed speed and fixed-threshold targets. The compact trial still needs all paired groups. Preserve identities, transferred thresholds, background FP, time and memory. |
| Decoder | [D16](research/selection.md#d16), [D18](research/selection.md#d18), [R03](research/ranking.md#r03) | Query interaction helped its own control. The full M68 detector remained ahead. Record losses before and after the global cutoff. |
| Correctness | [E09](research/preview.md#e09), [E12](research/preview.md#e12) | Reproduce thin-box class-offset collapse and check membership of the final 100, including ordinary cases. A synthetic counterexample says nothing about frequency on released weights. |
| Origin from scratch | [O02](research/origin.md#o02), [O15](research/origin.md#o15), [O18](research/origin.md#o18), [O28–O32](research/origin.md#o28) | Start from the wider L control. Compare the two proposed schedules on the same hardware, data and seeds. Report time alongside pixels. The two-pair result for 626 and the incomplete 717 probe do not settle the mechanism. |
| Small objects | [A07](research/controls.md#a07), [O23–O27](research/origin.md#o23), [V06–V10](research/views.md#v06) | Compare native crops and larger whole frames at matched end-to-end time. Split by flight first. Measure misses and false alarms per source frame. The [334 K10 reports](research/k10-results.csv) cover the completed comparisons. Check the original threshold and the recalibrated one separately before interpreting [K11](research/views.md#v10). |

### Which numbers may be compared?

- **Full val2017** has 5,000 images. Public Field 0.4.0 achieved 40.77
  box AP. The internal E60 preview achieved 44.82. The 1.0 goal is 51 AP
  with one model, a single 640 pass and at most 10M parameters.
- **Origin 693** used 104,337 train22 images, two seeds and four
  configurations at 16 epochs. Its L640 mean of 25.759 AP refers to the
  original 768 dev images. No dev22 result follows from this experiment.
  The original predictions and training checkpoints are unavailable here.
- **Three panels of 5,000** have [distinct roles](research/protocol.md#which-5000-images).
  Keep older model ancestry, teachers, calibration, cached features,
  normalization and duplicates in the split audit. Do not select on a
  held-out panel. A mean over training seeds measures a different source
  of variability from sampling new scenes.
- **20–30 px** can mean both sides of an original box or just person
  height. State the convention. COCO small uses object area. Preserve
  ignored regions. A fixed-score result, a point read off the test curve
  and a transferred threshold must each carry its own label.
- **Units** differ across interfaces. Local `evaluate --ap` reports a
  fraction. `evaluate-coco` reports points on the 0–100 scale. Keep the
  same evaluation mode, preprocessing, IoU, final detection cap and
  score convention when comparing results.

## What you can run in a clone

[Installation](backend.md#install) lists the optional extras. Use
[PowerShell](ptl-windows.md) on Windows or an activated local Python
environment for the commands below.

```sh
python -m pip install -e .
python -m volokitin_vision doctor
python -m unittest discover -s tests -p "test_research_index.py" -v
python -m unittest discover -s tests -p "test_cli_help.py" -v
python -m unittest discover -s tests -p "test_ptl*.py" -v
python -m unittest discover -s tests -p "test_hires_geometry.py" -v
python -m tools.ptl run
```

| Need | Entry point |
|---|---|
| Adapter selection and inputs | [Registry](../src/volokitin_vision/registry.py), [API](backend.md), [adapters](adapters.md) |
| Crop planning, projection and merge | [Tiling](../src/volokitin_vision/tiling/__init__.py) and [Field views](../src/volokitin_vision/detectors/field/v04/__init__.py) |
| Detector, training and validation | [Network](../src/volokitin_vision/detectors/field/v04/model.py), [learning](../src/volokitin_vision/detectors/field/v04/learn.py), [COCO evaluator](../src/volokitin_vision/detectors/field/v04/coco.py) |
| Release quality and dataset licenses | [Benchmark guide](../benchmarks/README.md), [dataset notes](../DATASETS.md), [val2017 command](../README.md#reproduce-the-coco-evaluation) |
| Historical results and their boundaries | [Legacy guide](legacy.md), [register by topic](hypotheses.md), [individual entries](research/index.md) |

On an always-on CPU start with the [paired photo experiment](ptl-windows.md#paired-photo-experiment).
It records the clean and changed detections that still match. An agreement
rate can be high even if both predictions are wrong. For the aerial
study you can independently check the [K10 aggregate counts](research/k10-results.csv)
with `python -m unittest discover -s tests -p "test_k10_results.py" -v`.
The CSV cannot reconstruct per-flight intervals.

Use the [real-model smoke test](ptl-windows.md) after installing the Field
extra. The full suite includes optional fixtures and platform-dependent
tests. List skips by name. A passing help test cannot establish device
support, throughput or prediction quality.

## A portable handoff

Use a fresh folder **outside the checkout**. If the private research board
is available, follow its workflow and record the assignment there. Otherwise
record an offline task ID, author and UTC time for the coordinator.

- `PLAN-RU.md` or `PLAN.md` — linked question IDs, prediction, alternative
  explanation, primary metric, minimum effect, exclusions, seed list,
  budget, allowed inputs, stop rule and what would falsify the prediction.
- `run.log` — commands, source revision and local changes, Python and
  package versions, hashes, device, threads, precision, warm-up, batch,
  image dimensions, start/end UTC and failure messages. Exclude credentials,
  private paths and unrelated machine details from the copy you share.
- `measurements.csv` or `ptl.json` — keep per-pair results, denominators,
  actual sample sizes, timing boundaries, failures and skipped items.
- `REPORT-RU.md` or `REPORT.md` — verdict for the exact comparison,
  observed values, assumptions, unresolved issues and one next decision.
  Include a minimal replay or test and file checksums. Identify what a
  second reviewer checked independently.

For a new entry follow [the update protocol](research/protocol.md#adding-an-experiment),
retain the earlier ID and re-run `python -m tools.research check`. The check
tests document consistency. Independent numerical verification requires
the underlying measurements.

## Brief for a second agent

> Read AGENTS.md, this guide and the relevant register entries. Identify
> the closest prior test and state the one difference that matters. Lock
> your hypothesis, controls and stop rule before opening results. Work
> locally within the agreed budget. Use only inputs you can verify.
> Report measurements, missing evidence and assumptions separately.
> Return the plan, commands, individual results, checksums and a short
> verdict outside the checkout. Do not change remote queues or publish.

