# Pilot 01 · fixed and ranked crops

[Original report and commands](../songdo-01.md) · [Data and attribution](../../DATASETS.md)

Forty Songdo Vision v2 train images came from the beginning of the archive.
The selector trained on 14 frames with 600 cars. Evaluation combined eight
validation images with 18 images held out by an ID buffer. On those 26 frames,
the full 1024 grid recovered 1,174 of 1,258 annotations. Eight ranked crops
recovered 1,137. This pilot used the earlier selector, separate from the
108-frame VV-CarMap weights.

From the repository root, use a fresh `VV_DATA` tree and the original
`coco_annotations.json` in the parent directory. The optional prefix fetch
reads a range of the **train** archive.

```bash
python -m vv.pilot --annotations ../coco_annotations.json --tile 1024 --fetch-prefix
python -m vv.selector --run select-v1 --gap 250
python -m vv.compare --dataset pilot1024 --device cpu --limit 0 --run adaptive-1024 --selector select-v1 --budgets 4 7 8 12 --seams
```

The report covers the remaining tile sizes, control runs and the full set of
inputs required by `vv.report`. Keep the old 40-image manifest in `vv/songdo40.json`.
