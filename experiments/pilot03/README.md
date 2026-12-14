# Pilot 03 · held-out frames at familiar locations

[Design and results](../songdo-03.md) · [Config](../pilot03.json) · [Main results](../songdo-03.csv) · [Controls](../songdo-03-controls.csv) · [RTX runbook](../rtx03.md)

The 1,000-image index uses the train archive only. Previously used IDs
and selector training locations are excluded. Both new splits revisit
earlier evaluation locations. All 175 evaluation frames share visual
components with replication101 and 154 with pilot26, the development
set for Pilot 02. The minimum ID gap to prior evaluation is one.
Validation and evaluation remain disjoint within Pilot 03.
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


## Rebuild and verify the input files

The external `baseline02` snapshot includes the original selector weights,
training IDs, prior frame IDs and comparisons. A frozen copy is also in
`inputs/baseline02` of the historical `VV-Pilot03-RTX.zip`. The archive and
input hashes are in [provenance.json](../rtx/provenance.json).
The original split used OpenCV 5.1.0.95 and the first 1,000 JPEGs in
Songdo train ZIP order. The generator below reads exactly the required
prefix. No official test data are used.

```bash
V="$VV_DATA/pilot03"
NEW="$VV_DATA/rebuilt03"
mkdir "$NEW"
cp -R "$V/baseline02" "$NEW/"
python -m vv.index03 --out "$NEW/index1000.json" "$VV_DATA/songdo-v2/train.zip"
python -m vv.data03 --index "$NEW/index1000.json"
python -m vv.split03 --index "$NEW/index1000.json" --out "$NEW/split"
python -m vv.manifest03 --inputs "$NEW"
cmp "$NEW/index1000.json" "$V/index1000.json"
cmp "$NEW/split/split.json" "$V/split/split.json"
cmp "$NEW/manifest.json" "$V/manifest.json"
```

With the original regional downloads instead of `train.zip` use this
alternative index command. The first file contains extra bytes beyond
the first 619 JPEGs. The continuation chunks start at byte 1,846,328,191.

```bash
python -m vv.index03 --tail-after-619 --out "$NEW/index1000.json" \
  "$VV_DATA/songdo-v2/train.zip.part" "$V"/work/parts/*.chunk
```

The manifest step also needs `songdo-v2/train/coco_annotations.json`.
OpenCV versions can change borderline geometry. Treat a different split
digest as a new split and retain the original one for historical replay.
Run `python -m vv.pilot03` from the checkout root. The release wheel
omits the historical `vv` package and its experiment configurations.
