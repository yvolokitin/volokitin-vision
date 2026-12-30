# Training crops and annotation coverage

This guide covers RF-DETR. For [VV Field v0.4.0 and v0.5.0](backend.md#train-on-your-own-classes),
train the detection heads on full images and omit crop and visibility
options. Field's experimental `--mode tiled` is an inference setting.
Evaluate it separately from the [v0.5.0 whole-image comparison](releases/field-0.5.0/MODEL-CARD.md#validation).

The RF-DETR adapter prepares the training split before optimization.
For a source box to become a label in a grid window, both visible sides must
meet `min_side` (default 1 source pixel) and the intersection must cover
at least `min_visibility` (default 0.25) of the original box area.
Equality passes both checks. Coordinates refer to the EXIF-oriented frame.
RF training also requires both sides to span at least one pixel after the
square resize. For a crop of width W and height H at input size S, a
visible box of size w × h must satisfy wS ≥ W and hS ≥ H. This is checked
per crop, so a tiny neighbor can stay in a native tile and be masked in
a larger context crop. The source-pixel setting remains independent.

A 2300 × 2200 object can expose at most about 20.7% of its area in a 1024 × 1024
window. When an eligible annotation has no positive grid window, preparation
adds a crop containing its full box. This also handles a small box split
across a seam when the requested visibility is high.

1. Round the box outward to integer pixel edges. Center a square with side
   equal to the larger of the tile size and 125% of the longest rounded
   side, rounded up. Constrain the crop to the image without padding.
2. Consider larger missed objects first. Fully enclosed missed objects share
   a crop. Apply the same visibility and size rules to all other labels.
3. Save native pixels as PNG. Mask rejected intersections with RGB 128
   and restore accepted boxes where masks overlap. Omit a grid window
   with no positive labels if it intersects an object recovered elsewhere
   by this procedure. Keep ordinary background windows and all positive
   grid windows.
4. Normalize labels with the saved width and height of each crop.
   RF-DETR transforms each crop to the configured square input size before
   stacking a batch. A larger crop increases the field of view and may
   reduce small-object detail at the network input. Prediction still uses
   the requested inference grid.

A source box narrower or shorter than `min_side` cannot be recovered.
If even its full context crop has subpixel extent at the network input,
increase the input size or reduce the grid window size.
Preparation warns, records its ID and fails if the training split has no
remaining labels. Inspect the result before training on a new distribution.
If all eligible objects already pass on the grid, no extra windows are added
or removed.

## Inspecting a run

In `tiles/manifest.json` version 4, `splits.train.coverage` counts original
annotations, recovered annotations, exclusions due to `min_side`, added
context windows and omitted negative windows. The same counts appear as
`tile_coverage` in the RF-DETR `report.json`. Count source annotations once,
even if several windows carry their labels. The manifest includes the
square `input_size`, `min_input_pixels`, a separate `excluded_subpixel_input`
count, source `subpixel_input_ids` and per-intersection `subpixel_input`
reasons. Calling `datasets.prepare` without `input_size` retains version 3
source-only checks for adapters that own their own transformations.

Each source records `recovered_annotation_ids`, `fully_excluded_ids` and
`omitted_negative_crops`. Each context window records the IDs it recovered.
Use `crop_xyxy` and the COCO `source_annotation_id` to map local labels to
the full frame. IDs belong to one split. The trainer keeps validation frames
intact for full-frame evaluation and records their provenance without
preparing windows. Calling `datasets.prepare` with `include_valid=True`
also prepares validation crops for inspection.
