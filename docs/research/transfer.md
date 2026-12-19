# Which parts of a denser detector are worth keeping?

[Research](../research.md) · [Register](../hypotheses.md) · [Protocols](protocol.md) · [All questions](index.md#transfer)

**Fields 251–369 · internal evidence.** The most useful change in this series was to let
a second, denser path move the sides of a box while the original detector decided
**what** to report. That separation came from a failure. More precise proposals
sometimes pushed existing detections below the reporting threshold. Later attempts to
remove the extra computation show how much of the gain depended on those proposals.

## How to read these tests

All numerical results here are unpublished study summaries. The Field numbers identify
the source studies. Their weights, outputs and audit files are unavailable in this
repository. Independent checks below describe the scope of the internal checks. They do
not establish external replication.

Unless specified, images come from COCO train2017 at 640 × 640. **Dev** means the same
768 images reused for development, including 2,341 non-crowd small objects. A holdout
within train can be new to an added head and familiar to the base model. **H** is the
four-level detector before the last two heads. **M68** includes Strip for box refinement
and Match for scoring. Their reference dev scores are 46.275 and 46.955 bbox AP,
respectively. **P2** has a stride of four input pixels. Selection keeps the 800 highest
scoring cell and class pairs before suppression and voting. Coverage asks whether a
suitable box exists. It ignores false alarms and can reuse a box unless one-to-one
matching is specified.

AP and AR differences are points. Intervals are paired 95% image resamples unless stated
otherwise. A two-seed mean gives both runs equal weight. These intervals condition on
fitted weights and do not capture training variance or repeated selection on dev. When
only counts or point differences are given, uncertainty across independent runs remains
unknown.

## From extra pixels to a denser path

<a id="t01"></a>

### T01 Preserve the original voters when refining edges

**Inconclusive.** Field 251 reused two pairs of heads from 249 to ask whether changing
suppression groups had hidden the value of directional edge profiles. It averaged the
coordinate changes with the original votes, then applied them after Strip with classes
and scores fixed. Across 76,715 dev detections the directional version beat a symmetric
profile by 0.328 AP75 [0.085, 0.601]. Overall AP versus M68 moved by +0.042 [−0.075,
+0.163], and by −0.034 versus the earlier placement. Recalculation confirmed only 9 of
17 criteria. Keep the original result and test the source of the geometry separately
from how it is applied.

<a id="t02"></a>

### T02 Denser sampling can recover small boxes without new image detail

**Supported.** Fields 252 and 259 doubled the prepared 640 image to 1280 by
interpolation. On dev, geometric coverage at IoU 0.75 rose from 1,646 to 1,948 small
objects. Yet correct-class coverage in the first 800 fell by 361 across sizes, with a
net loss of 438 large objects. Using both passes, H plus the two finest enlarged maps
gained 1.411 AP [0.832, 2.217] over H alone before late refinement. Dropping the
original P2 gave +1.646 [1.010, 2.447]. An independent evaluation recovered the ordering
and metrics. The enlarged path changes both feature scale and competition. Test whether
a single deep path can supply the extra maps.

<a id="t03"></a>

### T03 Four subcell centers should reproduce the dense benefit

**Contradicted.** Fields 253–254 trained four P2 heads for 3,008 updates each on 95,776
assignments, pairing real stride-two samples against their average over four positions.
Keeping class ranks fixed, selecting one of four offsets lost 0.151 AP [−0.254, −0.059]
versus M68 on dev. The advantage over averaged inputs was uncertain at +0.027 [−0.021,
+0.111]. Of 391 misses reachable by an ideal two-pixel shift, 279 and 293 lacked any
good option, while 63 and 55 had one that went unselected. Replayed choices and
independent overlap checks agreed. Improve the candidate set and include a choice to
leave the box alone.

<a id="t04"></a>

### T04 Transfer five teacher positions instead of four

**Contradicted.** Among 312 small targets newly covered by the enlarged input, 200 had a
link to a selected P2 parent at 640. Adding the corresponding coarser teacher position
reached 54 of those 200 that the four children missed. Fields 255–258 built targets on
6,144 training images and compared separate offsets with averaged guidance and no
teacher across two seeds, 18,048 updates total. On dev the separate targets lost 0.149
AP [−0.255, −0.062] to M68 and gained only 0.006 over averaging. Declining a shift saved
and cost one hit per seed at IoU 0.75. Independent replay found five near-tie choice
changes in over a million decisions and identical suppression leaders. Move from
shifting selected boxes to generating new proposals.

<a id="t05"></a>

### T05 Predict the missing context for two fine maps

**Inconclusive.** Fields 260–264 fitted two bridges on 1,792 images for 12 epochs each.
On 256 separate train images, both reduced standardized feature error by over 52% versus
a constant. Substituting real teacher context still recovered 12.25 percentage points of
small-object coverage at IoU 0.50 and score above 0.25. On dev, replacing P2 with two
fine levels beat constant context by 1.329 AP but trailed H by 0.365 [−0.828, +0.008].
Retaining P2 as well gave +0.100 [0.031, 0.176] versus H, below the required +0.30.
Checks covered gradients, both trajectories and output metrics. Test supervision on
detection outputs directly.

<a id="t06"></a>

### T06 Train the bridge through detection errors

**Inconclusive.** Fields 265–267 added teacher classification and distance losses in 64
× 64 regions to feature matching. Four continuations used 2,688 updates in total on the
same fit split as T05. Head error on the 256 held-out images fell 21.60% versus
continued feature matching. Across two seeds the five-level detector gained 0.661 AP
over that control on dev and 1.176 small AP over H. Overall versus H it gained 0.303
[−0.033, +0.622]. Independent evaluation reproduced all 24 decisions. The lower bound
failed the sole remaining requirement. Stop progression and examine which existing
detections the new path displaces.

<a id="t07"></a>

### T07 Concentrate dense computation in a single window

**Supported.** Fields 268–271 found that moving a 64 × 64 supervision window toward
labeled centers still covered only 17 of 105 misses on 256 train images. A different
test let H choose one 128 × 128 region. On dev that captured 40 of 70 and 34 of 64
possible additional strict hits for the two bridges, ahead of random placement. Running
the local path added 0.052 AP [0.019, 0.092] over H, less than retaining full extra maps
in both runs. Independent scoring confirmed 8 of 16 criteria. Stop this version. Compare
two windows against one at matched measured cost including border context before
claiming efficiency.

<a id="t08"></a>

### T08 A confidence correction should restore the lost recall

**Inconclusive.** Fields 272–275 and 278 returned to the T05 replacement. Lowering its
dev threshold from 0.25 to about 0.21 nearly matched H's 7,443 false positives at IoU
0.50 but still left 154 and 157 fewer small hits. Doubling the odds on both fine levels
after voting recovered 77 and 72 of those counts, with an overall change of +23 hits
[−7, +52.5] versus threshold adjustment alone. Independent checks covered the main
counts. Only 11 and 13 new weak targets appeared on the 256 training holdouts. Collect
more positive examples before fitting a selective rescoring rule.

<a id="t09"></a>

### T09 Average boxes when both paths agree

**Inconclusive.** Fields 276–277 replaced the coordinates of mutually best same-class
pairs above score 0.25 and at least 0.50 overlap with their midpoint. Across 1,079 and
1,093 pairs on dev, H gained an average 31 small hits [16.5, 45.5] at IoU 0.75. Yet
overall AP rose by just 0.047 and small AP by 0.135, short of the +0.30 and +0.75
targets. Independent calculations confirmed pair counts and point estimates. AP
intervals were skipped by design. Try learning how far each side should move while
preserving the original score.

## Why an extra head was hard to justify

<a id="t10"></a>

### T10 A compact stride-two head can find additional targets

**Inconclusive.** Fields 279–282 added 33,853 parameters to M68, sharing the trunk. At
step 320 the head localized all eight training crops at IoU 0.75 and none of eight other
64 × 64 crops even at 0.50. With frozen features and 1,536 updates on 2,048 full images,
adding this level to H raised pre-suppression coverage from 274 to 276 of 394 eligible
targets on 512 other train images at IoU 0.50 and score at least 0.25. Both new hits
belonged to one class. Independent recounts confirmed the shortfall. Check whether
borrowing category information helps before full training.

<a id="t11"></a>

### T11 Reuse the parent cell's class distribution

**Contradicted.** Fields 283–288 found the true class ranked first at 1,424 of 1,574
labeled train positions and 590 of 724 eligible dev positions, including 216 of 331
misses. Sharpening logits lowered mean cross-entropy by 0.293 but increased it by 0.166
for the 109 weakest true-class scores. With the T10 head unchanged, substituting
unsharpened P2 logits on its 512 test images lost both new hits at IoU 0.50 and tied at
0.75. Independent ranks and replay agreed. A class at a known location does not tell the
detector where to look. Test geometry and ranking jointly.

<a id="t12"></a>

### T12 Fix width and height first

**Inconclusive.** Fields 289–291 reconstructed 724 dev neighborhoods. For 310 difficult
targets with correct parent class but no precise proposal locally or in the top 800,
perfect sizes alone rescued 66 parent boxes versus 39 for perfect centers. A ridge
regressor fitted on 1,574 train targets reduced mean absolute log-size error from 0.254
to 0.224 across **all** 724 positions. It gained 22 hits at IoU 0.50 and lost 18 at
0.75. Mean IoU changed by +0.0051 [−0.0030, +0.0128]. An independent fit agreed. Reject
this correction and count damage to already good boxes when learning both axes.

<a id="t13"></a>

### T13 Predict which neighboring box should lead the vote

**Inconclusive.** Fields 292–293 and 295 trained on 9,541 positions in 1,289 competing
windows. With target category and 3 × 3 neighborhood known, the learned score raised
strict hits from 136 to 155 on 724 dev targets. Perfect selection could reach 233.
During full H search on dev, changing the voting reference instead moved AP from 46.275
to 46.230. Omitting voting for changed references gave 46.045. Independent checks
reproduced the local choices and reference indices. Stop this substitution. Repeat with
actual competing classes, background and downstream voting in the objective.

<a id="t14"></a>

### T14 Train a single winner among the first 800

**Contradicted.** Fields 294, 296–299 and 303 let 800 proposals attend to one another
and sample nine points per pyramid level. A gradient at exact border contact depended on
the canvas origin. The correction passed 28 checks before comparison. Four heads with
84,677 parameters trained on 1,024 images for three epochs, two seeds per objective.
Relative to frozen M68 on dev, one winner per object lost 0.340 AP and all suitable
matches lost 0.405. Both gained small AP. Their relative order changed with seed.
Recalculation covered all four streams and 12 ablations, none above baseline overall.
Reject the frozen variant. Test whether gradients into the pyramid change that
conclusion.

<a id="t15"></a>

### T15 Higher small AP should mean more small objects found

**Contradicted.** Fields 303–305 applied the single-winner correction only to proposals
below 32² original-image pixels of area. Across the two fitted heads, dev small AP rose
1.886 points versus M68 while small AR fell 0.439. Counting all unmatched detections
regardless of size in an auxiliary metric reversed the AP change to −2.231. At 2,251
false positives and IoU 0.50, small hits fell by 139.5 [−180.0, −101.5]. Independent
replay verified the budget curves. Area filtering matters, though these aggregates
cannot show which boxes crossed the size boundary. Track individual transitions and
require fixed-budget recall in future comparisons.

<a id="t16"></a>

### T16 Joint training may change the result of winner supervision

**Planned.** Fields 297 and 300–302 prepared a two-by-two comparison of single versus
multiple matches and detached versus joint feature gradients. Each of two orders covers
115,753 images once per arm, 14,470 updates each. Compare dev AP with the head enabled
and bypassed on the same weights, plus M68. Independent checks exercised recovery and
synthetic scoring. No completed comparison was available. Require the predefined 42
conditions and paired image intervals before considering longer training.

## Keep the decisions and change the coordinates

<a id="t17"></a>

### T17 Dense features are most useful for precise localization

**Supported.** Fields 306–308 revisited the two T06 runs at equal false-positive
budgets. At 768 false positives across dev they gained 26 hits [3.0, 61.5] over H at IoU
0.75 and changed hits by −0.5 [−39.5, +57.0] at 0.50, using separate thresholds. With
the strict thresholds held fixed, 17 of the net 26 came from objects already found at
0.50 by both paths. Of 44 strict losses common to both runs, 41 had stride-four H
leaders. Independent matching recovered every transition. Preserve H's winners and use
the denser path only as a source of coordinate evidence.

<a id="t18"></a>

### T18 S313 can improve localization while keeping M68's scores

**Supported.** Fields 309–313, 316, 318 and 321 asked whether the denser path could
advise the original detector without competing for its slots. Each fine proposal votes
for its closest same-class H winner by overlap, starting at IoU 0.40. A head can use up
to eight votes and weight them separately for each side or decline a change. M68 still
runs both late heads. When votes are present, S313 replaces the box geometry and keeps
the original scores. The new and old shifts are never added.

Two runs of 16 epochs used 3,072 training images. On 1,024 separate train images, before
late heads, side attention gained 0.352 AP over H versus +0.236 for choosing center or
size actions and −0.099 for averaging votes. Both learned methods passed dev screening.
The plan gave side attention priority. The full comparison followed.

| COCO split | Images | Runs | M68 AP | S313 AP | Paired change and 95% interval |
|---|---:|---:|---:|---:|---:|
| Dev | 768 | 2 | 46.955 | 47.233 and 47.216 | +0.269 [0.107, 0.442] |
| Confirm | 1,732 | 2 | 45.168 | 45.519 and 45.490 | +0.336 [0.254, 0.426] |
| val2017 | 5,000 | 1 | 43.89867 | 44.18180 | +0.28313 [0.23853, 0.33254] |

The first run was fixed for validation before confirm. The confirm audit found no shared
identifiers, JPEG hashes or decoded pixel hashes with the 115,753-image training pool or
calibration images. Confirm had been used for earlier model evaluations. The same
applies to validation. Image intervals omit that history.

**What changed on val2017?** All 499,419 detections kept their class, score and order.
Coordinates changed in 111,530. Small AP rose by 0.584 and AP75 by 0.574. At 5,000 false
positives, small hits rose from 3,016 to 3,163 at IoU 0.75 but only from 5,297 to 5,306
at 0.50. Independent scoring reproduced all 24 metrics and 1,000 resamples. A separate
implementation check ran inference on subsets, including 64 dev images. No independent
retraining was reported. Keep this as evidence for geometry and require a comparable
gain with a single execution of each stage.

<a id="t19"></a>

### T19 Shared parameters should keep the extra path inexpensive

**Contradicted.** Field 323 traced one 640 image. S313 uses one image and one deep path,
yet repeats the stem, two early stages and two fine heads with shared weights.
Increasing unique parameters from 5,960,575 to 6,096,624 raised dense
multiply–accumulate operations from 10.364 to 35.200 billion per image, a factor of
3.396. The bridge itself accounted for only 1.04% of the total. Analytical counts agreed
with the operator trace. Computing regression only at selected positions could save
4.42% on this image. The estimate excludes memory traffic and postprocessing. Keep S313
outside the single-pass comparison and time the full pipeline on matched hardware before
claiming a speedup.

| Dense cost in Field 323 | Parameters | MAC per image |
|---|---:|---:|
| M68 | 5,960,575 | 10,363,987,200 |
| Extra path, including the side head | 136,049 | 24,836,143,296 |
| S313 | 6,096,624 | 35,200,130,496 |

## Can one path learn the same correction?

The following transfer tests reuse the 3,072 / 1,024 train split from T18. Unless stated
otherwise, they average two runs, leave confidence fixed and compare with M68 on the
1,024 images. This repeated use limits generalization.

<a id="t20"></a>

### T20 Distill the final displacement from RGB and existing heads

**Inconclusive.** Fields 314–315 and 317 fitted four small heads for 16 epochs each.
Imitating S313's offsets in addition to learning geometry and when to edit gave +0.018
AP [−0.061, +0.083]. Without imitation the change was −0.074, against +0.415 for the
teacher. With the edit locations held equal, coordinates accounted for 0.356 of the
0.397 AP gap between teacher and student. Replaying all edit decisions and independent
evaluation confirmed the shortfall. Stop this student. Improve the displacement estimate
before spending more effort on when to apply it.

<a id="t21"></a>

### T21 Supply the student with finer local evidence

**Inconclusive.** Field 319 trained for 16 epochs and added the existing Strip shift and
side uncertainty to the T20 student. Across two pairs the added features changed AP by
−0.040 [−0.085, +0.010] against zero inputs. Field 320 sampled five points along each
side on a stride-two map versus its 2 × 2 average, with four heads trained for 16
epochs. The difference was +0.042 [−0.018, +0.086] and changed sign by seed. The
detailed version lost 17 small hits to M68 at IoU 0.75 and 1,024 false positives. Metric
checks passed. Stop these summaries and retain the spatial distribution of individual
votes.

<a id="t22"></a>

### T22 The finest votes should explain most of S313's gain

**Contradicted.** Field 322 removed one source of votes at a time after the dense path's
joint top-800 selection. With both sources the gain was 1.473 small AP. Stride two alone
gave +0.435, or 29.5% of that gain. Stride four alone gave +1.282, or 87.1%. Both seeds
favored stride four. An independent assignment check and COCO scoring agreed. Prioritize
stride four for transfer, then remove the finer path **before** selection to test what
savings are actually possible.

<a id="t23"></a>

### T23 Reuse only the detector's own voters

**Inconclusive.** Field 324 fitted four heads for 2,544 updates each on 20,333 groups.
Adding local distance probabilities and grid position to side attention gave +0.210 AP
[0.046, 0.331] versus M68. The change versus attention alone was +0.065 [−0.002,
+0.112]. Small AP versus M68 moved by +0.208 [−0.337, +0.567]. Independent scoring
reproduced 12 of 16 criteria met. The student missed the required fraction of the
teacher's small-object gain. Stop before dev and test which teacher signals are missing.

<a id="t24"></a>

### T24 The teacher's box coordinates alone should suffice

**Contradicted.** Fields 325–327 and 330 located dense stride-four votes at the original
detector's selected positions. Requiring a shared position and class retained 97.0% of
the stride-four AP gain. Keeping the original scores and using the teacher's coordinates
and 68 distance probabilities per position gained 0.337 AP. Replacing those
probabilities with the original distributions while holding teacher coordinates and
groups fixed retained only 49.3% of the gain. Shifting the distributions to the
teacher's mean retained 61.9%. Replay reproduced both streams. The frozen refiner used
more than the expected distance. Test full distribution transfer.

<a id="t25"></a>

### T25 Predict the missing distributions from a local neighborhood

**Inconclusive.** Fields 328–334 used 3 × 3 stride-four neighborhoods and interpolated
stride-eight features. An audit found incorrect frame dimensions in 21,635 pairs on 419
images. The inference results of 329 and 331 are withdrawn. Their training inputs were
valid. Corrected inference in 332–333 used the original four fits of 2,004 updates each.
Predicted shifts and vote weights changed AP by +0.011 [−0.090, +0.081]. Restoring the
original scores and removing the cutoff gave −0.098 versus M68.

Field 334 then transferred full distributions. The extra divergence loss gained 0.089 AP
[0.037, 0.140] over an equal-size control yet gave −0.096 [−0.252, +0.031] versus M68.
Independent retraining reproduced all 8,016 updates and output metrics. Neither
correction advanced. Compare against both a fitted control and the unchanged detector
when testing a richer context.

## Where scores and geometry diverge

<a id="t26"></a>

### T26 A different weighting of Match can unlock the ranking gain

**Inconclusive.** In Field 335, moving M68 scores one quarter toward actual success
across IoU thresholds gave +8.360 AP on dev. Moving matched boxes one quarter toward the
labels gave +4.385. Doing both gave +13.170. Two checks recovered the altered streams
and metrics. These interventions use answers unavailable during inference, vary in
difficulty and interact. They establish sensitivity only.

Field 336 changed only the weights of existing Match outputs on two other train slices
of 1,024 images each. Emphasizing IoU 0.50 gave −0.025 and −0.020 AP versus M68, both
intervals spanning zero. Removing Match cost 0.807 and 0.693 AP. Independent scoring
checked all ten streams. Keep the current blend and investigate how to distinguish false
alarms from accurate low-score proposals.

<a id="t27"></a>

### T27 More diverse proposals should produce more detections

**Contradicted.** Field 337 selected 800 of 2,048 proposals on 6,144 train images,
discounting duplicates and favoring concentrated distance distributions. At IoU 0.50 the
combination gained 553 small targets and lost 35 before suppression. Only 44 of the 553
new hits reached the first 100 under the new ordering. Net coverage there fell by 68 at
0.50 and 137 at 0.75. Both image intervals excluded zero. Independent checks sampled 384
images. Voting and late heads were absent. Reject the combination. Concentration alone
gained 139 strict hits in the final 100, a post hoc reason to test suppression order on
a fixed list.

<a id="t28"></a>

### T28 Read all four sides jointly

**Inconclusive.** Field 339 let each side use the other three to choose a sampling
location. Four heads fitted on frozen features for six epochs each used 764,540 positive
examples per epoch from 115,753 train images. The whole system gained 0.424 AP over M68
on dev. The joint read itself gained only 0.051 [−0.019, +0.116] over the equal-size
independent-side control and lost 0.012 versus Field 230. Independent checks confirmed
24 of 31 criteria. Stop this modification and measure candidate quality earlier in the
pyramid.

<a id="t29"></a>

### T29 Make the transfer between scales depend on each child

**Inconclusive.** Fields 340 and 343 compared one query per fine cell with a query
shared by four children. Four fits on frozen M68 used two 8,192-image samples and 2,048
updates each. The individual query gave −0.007 AP [−0.029, +0.015] versus shared on dev.
Switching the operation with weights fixed gave −0.003 [−0.017, +0.012]. Only 188 and
229 of 614,400 selected pairs changed in the two individual-query models. Checks covered
training states and a control replay. Stop this variant and measure how much the fine
maps can change geometry before selection.

<a id="t30"></a>

### T30 The bottleneck moves as the required overlap tightens

**Supported.** Fields 345–346 used the first shared-query control from T29, identified
as 4101FF. They computed the **maximum number of one-to-one matches** to 2,341 small
objects in dev. Each stage was optimized separately using labels. The first two columns
of matches ignore class. The third requires a selected pair of the right class.

| Required IoU | All valid cells | Cells in top 800 | Correct class in top 800 | Final correct-class boxes |
|---|---:|---:|---:|---:|
| 0.50 | 2,203 | 1,944 | 1,875 | 1,719 |
| 0.75 | 1,635 | 1,439 | 1,403 | 1,026 |

At 0.50, geometry was missing for 138 and selection cost another 259. At 0.75 the order
reversed. **706** precise matches were unavailable even before selection and **196**
more disappeared at selection. The strict deficit difference was 21.79 percentage points
[18.29, 25.37]. Independent matching confirmed the counts. These are differences between
maxima. They do not trace the same object through every stage. Test earlier regression
for strict overlap and ranking separately for weaker matches.

<a id="t31"></a>

### T31 A stronger size loss should help more than a center loss

**Inconclusive.** In Field 347, 568 small targets on the T30 control had best overlap
between 0.50 and 0.75. Moving halfway to the true dimensions lifted 221 across 0.75,
versus 138 with half the true center correction. Doing both lifted 468. Field 348 then
trained four M68 continuations for 512 updates each on 2,048 images per seed. The size
objective gave −0.0255 AP [−0.1249, +0.1558] versus the center objective on dev and
−0.0358 versus standard continuation. Independent overlap and AP checks agreed. Stop
this loss. Test whether models can predict the benefit of moving both opposite edges
together.

<a id="t32"></a>

### T32 Some excluded candidates already know the class

**Supported.** Fields 349–351 asked whether discarded boxes were misclassified or simply
ranked too low. This time one box could cover several targets. On the T30 control, at
IoU 0.50, 75.68% [68.34%, 82.73%] of the small targets losing all suitable geometry
still had the correct class first within a discarded cell. Of those, 93.37% would also
receive a positive assignment to that target. Dev labels identified losses and
reconstructed assignments without updating weights.

Field 349 also measured one-to-one capacity. At 0.50, keeping only the leading class at
each selected location reduced possible matches from 1,875 to 1,807. Adding the first
class of every excluded location to the original 800 allowed 2,083 matches, including
2,045 achievable with just the extra P2 locations. Those additions have no list budget
or false-positive cost in this calculation. A high within-cell rank alone does not
justify removing alternative classes.

On **original M68**, Field 351 checked 18,041 small targets on 6,144 train images. At
IoU 0.50 the corresponding shares were 81.62% [78.68%, 84.44%] and 92.13% [90.14%,
94.01%]. Independent code reproduced all 86,016 frame counters. These counts establish a
training signal. Next check whether increasing these scores also promotes false
detections.

| Source and control | IoU | Lost at selection | Correct class first | Also assigned to target |
|---|---:|---:|---:|---:|
| Fields 349–350, dev 4101FF | 0.50 | 259 | 196 | 183 |
| Fields 349–350, dev 4101FF | 0.75 | 196 | 147 | 141 |
| Field 351, train M68 | 0.50 | 1,012 | 826 | 761 |
| Field 351, train M68 | 0.75 | 1,047 | 871 | 767 |

<a id="t33"></a>

### T33 Focus the positive loss on objects missing from the first 800

**Inconclusive.** Field 352 compared boosting weak, accurate P2 positives only for
objects with no qualifying assignment above the cutoff against boosting all eligible
weak positives. The extra absolute gradient on logits was matched per image. The
training approximation used assigned boxes before clipping. Four runs used two orders of
2,048 images, 512 updates each. On dev the selective objective gave −0.0121 AP [−0.1833,
+0.0693] versus the broader loss and −0.0236 versus ordinary continuation. At IoU 0.50
and score above 0.25 it added 1.5 true and 9 false positives versus the broader loss.
Independent scoring confirmed 6 of 19 conditions. Stop this approach and test direct
competition against background.

| Field 352 on dev | AP, seed 1 | AP, seed 2 | True positives by seed | False positives by seed |
|---|---:|---:|---:|---:|
| Standard continuation | 46.86014 | 46.74889 | 3,539 / 3,519 | 1,892 / 1,777 |
| All eligible positives | 46.86641 | 46.71960 | 3,545 / 3,515 | 1,894 / 1,796 |
| Selective boost | 46.81309 | 46.74868 | 3,542 / 3,521 | 1,906 / 1,802 |

<a id="t34"></a>

### T34 Split classification and regression where gradients disagree

**Inconclusive.** Fields 353 and 356 found a 5.05% first-order advantage for separate
directions across four levels on 256 train images, short of 10%. The prototype passed
gradient tests but full splitting was skipped. The exploratory P5 result repeated on 768
different training images in 357. Its first-order advantage was 11.63%, with a positive
99% interval for the difference from resampling blocks of eight.

Field 358 split only P5 while fine-tuning the detector for 512 updates on 2,048 images
per run. Across two seeds it gave −0.067 dev AP [−0.202, +0.022] versus splitting
channels at equal width and −0.084 [−0.212, −0.020] versus ordinary continuation.
Independent derivative and metric checks confirmed the distinction. Drop this split and
require an actual optimization comparison before interpreting another gradient proxy.

<a id="t35"></a>

### T35 Compare dense geometry with dense geometry plus ranking

**Planned.** Field 359 prepared three matched seeds for M68 continuation, a branch
reading side midpoints before selection, and that branch plus bounded ranking trained
against strong and near-cutoff negatives. The two additions in the last arm must be
interpreted together. The design uses 115,753 training images, batch eight and equal
updates within each stage set by measured throughput. Only the predetermined first seed
could proceed from dev through confirm to validation. Short implementation tests
established no AP result.

Field 362 checked 49,152 negative terms at initialization on 256 training images.
Correct-class boxes reaching IoU 0.50 accounted for 4.64% of negative logit gradient
magnitude. A post hoc block interval of 3.56–5.85% crossed the 5% threshold. Independent
differentiation agreed. The comparison remains unrun in this record. Check conflicts
again after training, especially on strong negatives.

## A reversal after following candidates to the final score

<a id="t36"></a>

### T36 Promoting one well-chosen cell should recover the target

**Inconclusive.** Fields 363–365 searched ranks 801–2,048 on 6,144 train images. Each
intervention used labels to choose one P2 or P3 cell with the right leading class.
Adding two to every logit usually cleared suppression. At IoU 0.50, 89.65% [87.03%,
92.11%] of the promoted candidates retained sufficient overlap after refinement. Only
21.53% [16.36%, 26.97%] of those scored above 0.25 after Match. COCO AP also uses scores
below this operating threshold.

| Fields 363–364 | Eligible | First 100 after suppression | After voting | After Strip | Above 0.25 before Match | Above 0.25 after Match |
|---|---:|---:|---:|---:|---:|---:|
| IoU 0.50 | 570 | 564 | 550 | 511 | 503 | 110 |
| IoU 0.75 | 596 | 538 | 466 | 428 | 421 | 90 |

Boosting all classes in one cell produced one false positive from its other classes
above 0.25 across 1,053 isolated interventions at +2 and 142 at +4. Independent replay
checked suppression, late outputs and error counts. These separate label-assisted cases
cannot be summed into a detector gain. Keep the smaller range and compare equally
promoted false candidates.

<a id="t37"></a>

### T37 Match should also hurt ordinary detections

**Contradicted.** In Field 366, among 350 matched pairs of artificially promoted true
and false boxes, Match reduced correct ordering from 209 to 171, down 10.86 percentage
points [−18.35, −3.29]. Field 367 then held geometry fixed on 613,745 natural M68
outputs from 6,144 train images. At one false positive per image on average, Match
raised total hits at IoU 0.50 from 31,186 to 31,997. For 19,689 weak small boxes with a
single vote, the change at their own 1,968 false-positive budget was −1 [−7, +4].

Field 368 repeated the comparison on two further train slices of 6,144 images. At one
false positive per image, small hits rose by 179 and 154 at 0.50, and by 290 and 242 at
0.75. Independent matching reproduced the budgets and assignments. Keep Match. Recheck
under naturally learned promotions with separate calibration, including the low-score
tail.

<a id="t38"></a>

### T38 Reordering the final hundred and making small edits should suffice

**Contradicted.** On the two Field 368 slices, 17,111 of 24,804 missed small targets at
IoU 0.75 lacked any suitable same-class box among M68's final detections. At 0.50 the
fraction was only 5,791 of 17,297. Field 369 allowed each remaining false detection to
recover at most one target by moving each edge up to two input pixels toward the labels.
Holding the original thresholds fixed admitted 2,163 of the 17,111 misses, or 12.64%,
below the 20% requirement. Removing the score threshold admitted 8,318 but also allowed
more errors. Independent graph matching agreed. Test geometry and confidence together
against the same refinement with scores frozen.

| Fields 368–369 on train at IoU 0.75 | Small hits before → after Match | Missed after Match | No suitable box | Recoverable at fixed threshold | Recoverable without threshold |
|---|---:|---:|---:|---:|---:|
| First 6,144 images | 5,436 → 5,726 | 12,247 | 8,461 | 1,095 | 4,204 |
| Second 6,144 images | 5,607 → 5,849 | 12,557 | 8,650 | 1,068 | 4,114 |

## Transfer across source window sizes

The following two pilots used the same two approximately annotated high-resolution
images in both transfer directions. Their findings apply only to that exercise. They
supply no evidence of accuracy on drone flights.

<a id="t39"></a>

### T39 Align the source crop during training and evaluation

**Inconclusive.** Fields 338 and 344 found many more unmatched outputs when shrinking
1,024-pixel source windows to 640 only at inference. The model input remained 640
square. Field 354 found that changing the training window also changed which targets
were present and how heavily background counted. Field 355 therefore equalized target
composition and fitted eight models, two seeds per direction and training scale, 320
updates each. Evaluation used 77 windows per image.

At 640-pixel evaluation windows, matching the training size reduced unmatched detections
by 124 and 108 relative to 1,024-pixel training at score above 0.25 and IoU 0.50. Hits
rose by one and five. Independent stitching checks agreed, but only 11 of 12 quality
conditions passed. Keep the matched setup for diagnosis and test independently annotated
scenes under a strict error budget.

<a id="t40"></a>

### T40 Hard-background training should improve the low-error operating point

**Inconclusive.** Fields 360–361 changed 496 classifier weights of the T39 heads. After
32 updates the pairwise training loss fell in every run, yet relative to the unchanged
heads the two seeds added 2 and 45 unmatched detections at score above 0.25 without
gaining hits. Uniform negatives and an independent binary objective gave no reason to
favor the pairwise variant. Constraining background scores also reduced positive scores.
At most four false positives per image, hits changed from 9 to 10 and 5 to 4.
Independent replay confirmed the decisions. Retain the original heads and test whether a
constraint preserving positive responses transfers to more scenes.


## Two further attempts to improve scores

<a id="t41"></a>

### T41 A teacher with sharper texture should improve classification

**Inconclusive.** Field 341 trained an M68 student with reduced high-frequency contrast
and compared a clean teacher, a teacher seeing the same degradation and no teacher. Six
runs used 2,048 updates each on two 8,192-image samples. The clean view gained 0.018 AP
[−0.116, +0.146] over the degraded view and 0.082 [−0.075, +0.245] over no teacher on
dev. Independent scoring confirmed 13 of 19 conditions. Stop this version and isolate
the objects whose class evidence actually changes with texture.

<a id="t42"></a>

### T42 Concentrated distance predictions should signal more reliable boxes

**Contradicted.** After T27, a Field 337 follow-up held the 800 proposals fixed on 1,024
train images. Reordering suppression by distance concentration gave +0.058 AP [−0.082,
+0.173] before voting and late heads, with −0.256 small AP. A post hoc variant also
changing final scores gave +0.188. Field 342 tested concentration after Match on a
different 1,024 images. Score adjustment alone gave +0.323 AP [−0.149, +0.881] versus
M68, and changing the geometry within the voting group as well gave +0.343 [−0.147,
+0.920].

On 12,288 further train images the isolated score change instead lost 0.047 AP [−0.088,
−0.018]. At one false positive per image it lost 298 small hits at IoU 0.50. Independent
checks reproduced the error groups and compared COCO metrics on a 1,024-image subset.
Reject this rule and test calibration separately by class before changing the final
score again.
