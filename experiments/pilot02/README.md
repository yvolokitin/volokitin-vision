# Pilot 02 · VV-CarMap and dynamic windows

[Original report and commands](../songdo-02.md) · [Run table](../songdo-02.csv) · [Single-frame inference](../../docs/legacy.md)

The 26,921-parameter CNN in `vv.selector` predicts the relative priority of
car centres. The m4-selector108 checkpoint used 108 images, 6,356 car boxes
and 20 epochs. Its SHA-256 is
`a355ecfd46962edaa782b46b7cb211e1c9a714cafe6fe47df8cfb7d9a0acb8f8`.

The dynamic plan selects 4–8 crops and uses six 1536-pixel fallback windows
for low heat mass. Weak support changes which detections survive filtering.
The strict controls in the report isolate this effect. Use the corrected
`songdo02-portrait` records for the replication cohort. The earlier measurements
remain in the run table.

With the historical prepared `selector108` and `pilot1024` manifests, their
source JPEGs and a fresh run name, reproduce the selector and pilot comparison
from the repository root.

```bash
python -m vv.selector --dataset selector108 --gap 250 --epochs 20 --seed 42 --run repeat02-selector
python -m vv.benchmark --device mps --selector repeat02-selector --subset pilot --run repeat02-pilot
python -m vv.report --adaptive repeat02-pilot
```

The original report lists the full holdout preparation and controls. The 60
holdout and 101 replication images scored 6,085 TP for dynamic windows with
weak support and 6,011 TP for the strict grid. With strict thresholds for
both, the dynamic method trailed the grid in recall by 4.20 percentage points.
