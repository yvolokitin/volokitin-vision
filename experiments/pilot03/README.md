# Pilot 03 · cross-scene checks

[Design and results](../songdo-03.md) · [Config](../pilot03.json) · [Main results](../songdo-03.csv) · [Controls](../songdo-03-controls.csv) · [RTX runbook](../rtx03.md)

The 1,000-image index uses the train archive only. Prior experiments and
training sources are excluded from the validation and evaluation groups.
There are 126 validation images and 175 evaluation images with 6,212 car
annotations. The frozen 0.25 control recovered 5,815 cars for the full
grid and 5,763 for Pilot 02. The separate 73% validation precision target
transferred poorly. The thresholds were frozen before evaluation.

Given the external `pilot03` input tree, verify the existing run without
writing results. Run this from the repository root with `VV_DATA` set.

```bash
V="$VV_DATA/pilot03"
python -m vv.check03 --inputs "$V" --run "$V/m4"
```

For a new measurement, use a new directory and the original manifests,
weights and JPEGs. Use `--lock "$V/m4/thresholds.json"` with `vv.pilot03`
to reuse the stored thresholds.

```bash
python -m vv.data03 --index "$V/index1000.json"
python -m vv.pilot03 --inputs "$V" --device mps --out "$V/repeat"
python -m vv.check03 --inputs "$V" --run "$V/repeat" --export
python -m vv.gates03 --inputs "$V" --run "$V/repeat"
python -m vv.controls03 --inputs "$V" --run "$V/repeat"
```
