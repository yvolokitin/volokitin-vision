# Pilot 31 · VV Lab source and stride experiment

This arm of the [night run](protocol31.md) tests whether a compact local
detector can exploit original pixels and a denser prediction grid. The
[implementation](lab31.py) uses the two streams of [VV Spatial](pilot17.md).
Training starts from random initialization. It uses no pretrained teacher,
learned window policy or mixture of experts. A positive transfer result
would motivate testing the cost of selecting windows in a separate study.

## Paired design

For each of seeds 42, 17 and 91 run all four combinations below. Each model
has 64,837 trainable parameters. Compare the effect of source detail within
a stride and the effect of stride within a source. Report all paired changes
and their mean. The stride comparison also changes assignment density,
head compute, pooling and the receptive field in source pixels.

| Factor | Setting | Change |
|---|---|---|
| Pixels | native | Original RGB crop |
| Pixels | low | 2×2 mean pooling, bilinear interpolation back to the same shape, align_corners=False |
| Head | 4 | VV Spatial features at stride 4 |
| Head | 8 | Additional 2×2 average pooling before both prediction heads |

Both training and inference apply the source transform to each patch.
The low setting always reduces the linear resolution by two. The RF arm
separately tests a 1280-wide whole-image bottleneck. All Lab variants use
the same source windows. They keep the same box priors in source pixels.

## Training

Use the 6,471 official VisDrone2019-DET training pairs from the verified
archive. The module checks the digest of ordered frame names, JPEG hashes
and raw parsed annotation rows. Collapse valid pedestrian (ID 1) and people
(ID 2) boxes into a single person class for transfer. Valid labels of
other classes are background. Mask ignored regions and excluded boxes
from background loss, skip zero-area rows and retain positive assignments
inside otherwise masked cells. This cross-dataset mapping is unsuitable
for official ten-class VisDrone scoring.

Each seed fixes four shuffled passes, two frames per update and eight
240×240 crops per frame with a 40-pixel halo and random horizontal flips.
Sample four centers from people shorter than 12 pixels when present,
otherwise from all people. Draw two more from all people and two uniform
positions. Use uniform positions throughout on frames without people.
Supervise centers in the interior with the full original extents. When
centers collide in one cell, retain the nearest one to the cell center,
breaking ties lexicographically by box coordinates. Report visible and
assigned counts for all people and for those shorter than 12 pixels.
These counts include repeated observations across crops. They measure
training support and are separate from recall.

Use 12,942 FP32 AdamW updates per run, cosine decay from 0.002 towards
0.0002, gradient norm limit 5, and the focal center and smooth L1 geometry
loss from VV Spatial. Check that the input, initialization and RGB crop
hashes agree within each seed. The target hashes must also agree within
each pair at the same stride. Concurrent GPU execution can change floating
point results. These jobs provide no isolated latency comparison.

## Recovery and transfer

Each job writes an atomic `resume.pt` after update one, every 256 updates
and the final update. It includes AdamW state and the progress of the
deterministic crop stream. Reusing the same job directory resumes from
the last completed snapshot. The final `model.pt` omits AdamW state.
The worker reloads it strictly and writes a portable `model.f32` file.
Both PyTorch checkpoints stay on the workstation. The evaluator rebuilds
the model from the exact bytes of `model.f32` before scoring.

For a trusted checkpoint in a fresh process with the same project sources
and PyTorch environment, using an RGB uint8 NumPy array named `pixels`,

```python
from benchmarks import lab31

model, spec = lab31.load("model.pt", device="cpu")
people = lab31.predict(model, spec, pixels)
```

The portable version contains 261,560 bytes of little-endian float32
values in model state order. The nine integer BatchNorm counters are
exactly representable in this range. Their original types are restored
before the tensor hash check. The same parameter layout is used for
all four variants, so take `spec` and the hashes from the corresponding
verified job. For a returned job record `row` and the raw payload `raw`
use the tensor-only loader without pickle.

```python
import hashlib
from benchmarks import lab31

report = row["report"]
if hashlib.sha256(raw).hexdigest() != report["f32_sha256"]:
    raise ValueError("Wrong Lab 31 weight file")
model = lab31.decode_weights(raw, row["spec"], report["model_sha256"])
people = lab31.predict(model, row["spec"], pixels)
```

Use all 81 Pilot 09 development frames. They never enter training. Process
non-overlapping 384×384 cores with 40 pixels of context on each side.
Retain up to 100 scored centers per core, clip predicted boxes to the
frame, apply person NMS at IoU 0.5 and return at most 500 boxes. See the
[protocol](protocol31.md) for transmission precision and operating points.
The optional pair of small-run arguments in the Python API writes a
distinct smoke configuration on the first two training frames. The
production launcher never requests this mode.
