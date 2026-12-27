# What should a cropped object look like?

[Research](../research.md) · [Register](../hypotheses.md) · [Controls](controls.md) · [All questions](index.md#targets)

A mosaic can put four photographs into one training input. Cut through a
bicycle and the rectangle of its visible part may shrink on several sides.
Clipping the old rectangle changes only the sides that cross the cut.
It can leave a region containing road where the missing wheel used to be.
There is a second problem. A nearby grid point can fall in the next
photograph and learn to predict a bicycle from those unrelated pixels.

These are **unpublished training diagnostics** on COCO train2017.
The initial annotation checks date from 19 December. They measure
changes in training targets. [M05](#m05) reports the subsequent
detector results. The method requires no masks at inference.

<a id="m01"></a>

### M01 Does the familiar-image gap stay as large when images shrink?

**Contradicted.** A separate generalization study compared 512 familiar
images and 768 dev images using the v0.4.0 output path, without the
M68 vote and late heads. From epoch 60 to 100 familiar-image AP grew
from 56.4 to 66.6 while dev moved from 44.2 to 43.6. The dev change
was uncertain [−1.8, +0.4]. Averaging the weights and refreshing
normalization gave 61.6 and 46.0. Only the average had this refresh.

With those same averaged weights on a 640 canvas, halving image size
gave 38.7 and 34.3. Packing four reduced images gave 33.7 and 31.1.
The gap shrank while absolute AP fell. Image difficulty and scale change
together, and this single trajectory does not establish memorization as
the sole cause. Test scale variation **during training** against equal
updates and report source-image exposure.

<a id="m02"></a>

### M02 Do mosaics yield more positives for the same source budget?

**Contradicted.** Field 465 sampled 6,144 frames twice for each arm.
All three used 12,288 source draws and 640 inputs. The wide-scale single
and mosaic arms used the same 0.5–2 scale range.

| Training input | Canvases | Positive targets | Per canvas | Per source draw |
|---|---:|---:|---:|---:|
| Single, original scale rule | 12,288 | 82,874 | 6.744 | 6.744 |
| Single, wide scale range | 12,288 | 79,765 | 6.491 | 6.491 |
| Four sources with random crop | 3,072 | 39,181 | 12.754 | 3.189 |

The mosaic packed more into an update while losing 52.72% of positives
per source against the original rule. Among actually clipped, assessable
positive boxes, 13.35% fell below IoU 0.75 with the visible mask box.
Reliability checks excluded 18.17% of small objects. Independent checks
reproduced the exposure counts. Separate target accuracy from the effect
of seeing different photographs.

<a id="m03"></a>

### M03 Does clipping the silhouette fix the visible target?

**Supported.** Field 466 used 6,144 different train images and two draws.
Compare rectangle clipping with polygon clipping against the same
nonempty, reliable raster reference. These counts include **all**
assessable events. They have a different denominator from the clipped-only
rate in M02.

| Events below IoU 0.75 | Events | Rectangle | Corrected polygon |
|---|---:|---:|---:|
| First draw | 18,447 | 755 | 10 |
| Second draw | 18,909 | 670 | 10 |
| Total | 37,356 | 1,425 | 20 |
| Both original sides 20–30 px, subset | 804 | 4 | 0 |

An independent check found that a zero-area segment joining pieces of a
concave polygon could produce a false extreme. Correcting it reduced
26 remaining disagreements to 20. The final reduction versus rectangles
was **3.761 percentage points [3.517, 4.035]**. A separate intersection
calculation checked 676 clipped boxes on a subset. Four original events
cannot establish a reliable 20–30 px effect. Keep the fix for the loader
test where polygon annotations exist.

<a id="m04"></a>

### M04 Is a single valid-area mask sufficient?

**Contradicted.** Field 467 compared a shared canvas, per-photo assignment
with rectangular targets and per-photo assignment with polygon targets
on 3,072 mosaics from 6,144 new train images disjoint from Fields 465
and 466. Of the shared canvases, 484 had at least one misplaced
positive. Separate masks removed all 1,347 and stopped treating padding as
background. Polygon clipping changed pyramid levels for 996 targets.
Among 38,403 targets the numbers without an assignment were four, four
and eight. An independent reconstruction verified 42,887 visible
rows. Reviewers checked records of 192 pixel comparisons without
decoding the images again. A gradient test initially assumed every canvas had an inactive
location. A fully filled canvas disproved the assumption. The corrected
check passed. Keep the source masks in both training arms and monitor
the extra missed assignments.

<a id="m05"></a>

### M05 Will better targets improve an actual detector?

**Inconclusive.** Field 468 started with M68 and two paired seeds. Each fit
has a 2,048-step interim check and a possible 8,192-step endpoint, batch
four. In the first 6,552 updates one slot is a mosaic. That gives 52,424
source draws per completed fit versus 32,768 for plain continuation C.
Both mosaic arms see the same pixels. A clips rectangles and P clips
polygons. P minus A measures the target change including assignment and
ignore handling. A minus C also changes scale, density, color and context.

The input audit checked both target variants for 13,104 planned mosaics.
On 19 December the paired result was pending. At 8,192 steps the two
fits reached mean AP 47.4863 for P, 47.2956 for A and 47.1996 for C
on the 768-image dev set. The matched change in targets improved AP in
both pairs. The full decision required 18 checks and passed 16.

| P minus control | AP change | Paired 95% image interval | Small TP at IoU 0.75, mean change |
|---|---:|---:|---:|
| A, same mosaic pixels | +0.1907 | [+0.0213, +0.3784] | −3.5 |
| C, plain continuation | +0.2867 | [−0.1126, +0.6272] | +0.5 |

The count used 768 false positives across dev. Relative to A, P lost
strict small matches. Relative to C the lower AP bound was negative.
Fields 469 and 471 traced the small-object count changes of −2 and
−5 to four fewer hits on shared targets in each seed plus changes of
+2 and −1 from the different target sets. Across five FP budgets the
mean recall difference on shared targets was −0.038 percentage points
[−0.156, +0.070]. There was no consistent loss across operating points.
Stop before confirmation. A repeat should preserve small-object matches
while separating crop geometry from the number of source images seen.
