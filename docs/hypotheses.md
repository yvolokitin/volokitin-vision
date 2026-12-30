<a id="vv-field-hypothesis-register"></a>

# VV Field and Origin hypothesis register

[Research roadmap](research.md) · [All 295 questions](research/index.md) · [Methods and reproduction](research/protocol.md)

**Through 30 December 2026.** Start with the [Field v0.5.0 comparison](releases/field-0.5.0/README.md)
or look up an ID in the [complete index](research/index.md). Each entry
describes what changed, the control, the evidence, the decision and what
would justify revisiting it. Study numbers identify the original work.
One study can answer several questions. One answer can take many studies.

## Read by question

| If you want to understand… | Start here | Then look at… |
|---|---|---|
| Why is v0.5.0 optional? | [Field54 at the default cutoff](research/preview.md#e02) | [Low contrast and transferred thresholds](research/preview.md#e14) and [the release decision](research/preview.md#decision-for-v05) |
| What kept E60 separate? | [E60 accuracy](research/preview.md#e01) | [Transferred thresholds](research/preview.md#e07) and [CUDA speed](research/preview.md#e13) |
| What did the larger input actually buy? | [640–1280 on the same weights](research/controls.md#a07) | [Enlarging the overview](research/views.md#v01) and [reading the source](research/views.md#v06) |
| Can a different decoder improve selection? | [When to keep the final 100](research/selection.md#d12) | [Interaction among queries](research/selection.md#d16) |
| What has Origin learned from scratch? | [Detail versus smoothing](research/origin.md#o02) | [Width and training resolution](research/origin.md#o18) |
| What does training on the new split mean? | [Three sets of 5,000](research/protocol.md#which-5000-images) | [Reproduction and resume](research/origin.md#o15) |
| Why build a detector after trying to select windows? | [The early pilots](research/pilots.md) | [A larger first-stage search still missed short people](research/pilots.md#p17) |
| Why add another feature scale? | [From VisDrone to COCO](research/releases.md#c01) | [A ranking loss improved overall AP and hurt small objects](research/releases.md#c02) |
| What changed between v0.4.0 and M68? | [The measured steps to M68](research/foundations.md#what-each-step-added-to-v040) | [Why the earlier checkpoint mattered](research/foundations.md#f04) |
| Where does a good proposal disappear? | [Following individual boxes](research/localization.md) | [What suppression really removed](research/localization.md#l22) and [the final cap](research/ranking.md#r03) |
| Could a more expensive detector teach a cheaper one? | [How S313 borrowed coordinates](research/transfer.md#t18) | [Attempts to keep the gain in one pass](research/transfer.md#t20) |
| Would reading RGB at the edges improve localization? | [Choosing neighbors and finding boundaries](research/geometry.md) | [Why the silhouette result failed to predict the RGB result](research/geometry.md#g16) |
| Which changes beat more training? | [Three matched controls](research/controls.md) | [The case for checking individual seeds](research/controls.md#a03) |
| Can confidence rescue accurate boxes? | [Before and after the first cut](research/ranking.md) | [A perfect quality signal](research/ranking.md#r15) and [the learned substitute](research/ranking.md#r16) |
| What happens when training crops cut an object? | [From rectangles to visible shapes](research/targets.md) | [The paired detector test](research/targets.md#m05) |
| How do we keep tiny objects without flooding the frame with errors? | [Tiling and calibration](research/localization.md#l48) | [The cost of a complete grid](research/other-tests.md#x08) and [the flight-level test](research/protocol.md#drone-detection) |

## How to read a verdict

| Status | Count | Meaning for the named comparison |
|---|---:|---|
| Supported | 62 | The predicted effect was observed under the stated conditions. This can be a narrow diagnostic result. |
| Contradicted | 103 | The observation ran against the prediction or supplied a counterexample to a specific claim. A reversal in one fit need not generalize. |
| Inconclusive | 121 | The controls, uncertainty, sample, implementation or mixed results leave the question open. |
| Pending | 2 | Work began or partial evidence arrived. The required evaluation was incomplete at the cutoff. |
| Planned | 7 | A comparison was specified. Preparation or a technical check may exist without a measured test of the prediction. |

**A decision to stop is separate.** A design can work and cost too much.
A small positive change may miss a predeclared minimum. An interval
crossing zero leaves both directions possible. A failed data reader
says nothing about an architecture. The [methods](research/protocol.md)
explain the distinction between an internal check and public reproduction.

## The turning points

The pilots and the first VisDrone fits led into the COCO comparisons
of 14–16 December. The new base and its first refinements followed
on 16–17 December. Most of the box-level diagnoses and dense-path tests
ran on 17–18 December. The matched training controls, later ranking
studies and target audits followed on 19 December. The 20–27 December
results added the B2 checkpoint comparison, release trials, the first
Origin fits and tests of aerial windows. On 28 December we checked all
eight Origin 693 reports, updated Q300 and separated the two Field51
decisions. On 29–30 December the compact trial stopped at its
threshold transfer check. Its preselected checkpoint then underwent
separate calibration, timing and full benchmark checks.
The sequence below follows the decisions they informed.

1. **Start with windows.** Work on cars asked where to spend a second
   pass. On people the [full grid](research/pilots.md#p01) found more
   small swimmers but lost AP. The first detector could miss a person
   completely, leaving the window selector little reason to look again.
   This led to [learning local detail](research/pilots.md#p11) and
   [generating proposals in VV Field](research/pilots.md#p15).
2. **Make room for large objects.** A detector built around aerial
   scales struggled with long boxes on COCO. Adding a coarser level
   helped twice in the [v0.1.0 factorial](research/releases.md#c01).
   The [v0.2.0 choice](research/releases.md#c11) was exploratory.
   The recipe chosen on development data differed from the one shipped.
3. **Change the base.** By the [local v0.3.0 candidate](research/releases.md#c13),
   refinement had consumed nearly the whole parameter budget. A new
   [jointly trained base](research/releases.md#c14) left room to experiment.
   The [tiled person comparison](research/releases.md#c15) made clear
   why the aerial problem needs a separate scorecard.
4. **Keep the controls that won.** Voting let suppressed boxes contribute
   evidence. [A gentler resize and new normalization statistics](research/foundations.md#f09)
   held up against fine-tuning. An [early and late weight average](research/foundations.md#f11)
   then became M68. A [backward-pass error](research/foundations.md#f13)
   limits what we can infer from some earlier local training trials.
5. **Follow the winning box.** Improving the average proposal could hurt
   the final list. S313 kept the old leaders and their scores, taking
   coordinates from a denser path. It gained AP, yet [sharing weights
   concealed repeated computation](research/transfer.md#t19). Even the
   [finest additional level](research/transfer.md#t22) explained less
   than expected in a fixed-selection ablation.
6. **Move upstream.** At strict overlap the largest loss in a
   [one-to-one diagnostic](research/transfer.md#t30) preceded ranking.
   Other candidates [already knew the class](research/transfer.md#t32)
   and still lost. [Boosting them](research/transfer.md#t33) did not
   beat ordinary continuation. [Reopening selection](research/ranking.md#r14)
   revealed how few apparent recoveries survived a vote.
7. **Check the targets themselves.** In a mosaic, clipping a rectangle
   can leave background inside the target and [a positive cell in
   another photograph](research/targets.md#m04). Correcting both is
   possible. [Correcting the labels](research/targets.md#m05) improved AP
   relative to clipping rectangles but lost strict small-object matches.
8. **Separate benchmark gains from release decisions.** The
   [B2 comparison](research/foundations.md#f17) selected epoch 60.
   [E60](research/preview.md#e01) gained 4.05 AP over v0.4.0.
   [Paired backgrounds](research/preview.md#e06) suppressed many false
   alarms. The [next trial](research/preview.md#e07) still lost targets
   and exceeded the calibrated false-positive budget.
9. **Return to the input.** [The same region from the source](research/views.md#v06)
   recovered short people that enlarging the overview missed. [Assigning
   overlap to one window](research/views.md#v08) only helped after
   recalibration. [Origin](research/origin.md) tests whether the network
   can learn useful detail from scratch.
10. **Check the cost of fewer false detections.** On 5,000 val2017
    images the [compact v0.5.0 checkpoint](research/preview.md#e14)
    gained 0.156 AP. At the [default cutoff](research/preview.md#e02)
    it removed 5,485 false boxes and lost 328 matches on balance.
    We published it for explicit selection and kept v0.4.0 as the default.

## What would change the next decision?

- **Default model.** Before changing the [current choice](research/preview.md#decision-for-v05),
  test frozen cutoffs on independently annotated backgrounds and weak
  targets. Compare object IDs, affected frames and false boxes. Measure
  the installed package on the target hardware under matched conditions.
- **Architecture.** The [head and pyramid](research/controls.md#a05)
  failed on dev. [Larger training views and a teacher](research/controls.md#a06)
  lost their advantage on confirm. [Origin 693](research/origin.md#o18) favored
  width at 640. Compare [training schedules](research/origin.md#o31)
  with the same input pixel count. Keep the [larger teacher](research/selection.md#d17)
  as a separate question.
- **Ranking or geometry.** [Label-assisted edits](research/ranking.md#r02)
  show room for improvement in both. The [combined test](research/transfer.md#t35)
  would have to beat a geometry-only arm with the same training budget.
  Check survival through voting, suppression and the final cutoff.
- **Aerial detection.** Compare [larger inputs and native windows](research/views.md#v10)
  on unseen flights. Include the cost of choosing windows, processing
  the overview and merging detections into a single output.

## Scope of the record

The chronology starts with the [routing background](legacy.md#songdo).
The 19 December edition covered 219 questions through Field 468.
The 27 December edition added 58 questions and revisited five decisions.
The 28 December edition added 18 questions through study 723 and updated the evidence
for [O18](research/origin.md#o18), [D16](research/selection.md#d16)
and [V09](research/views.md#v09). The 30 December update retains all
295 questions. It revisits [E02](research/preview.md#e02) and
[E14](research/preview.md#e14), adds related evidence on
[candidate scores](research/origin.md#o06) and [shared weights](research/origin.md#o14),
and records progress on [Origin 721](research/origin.md#o31) and
[K11](research/views.md#v10).
The internal inventory through study 695 contains 686 standalone
numbered records and 17 related composite or service records. These
counts describe the earlier inventory and include preparation and diagnosis. Some studies share one
record or produce several checks of a single prediction. The first
two fits occur inside [Pilot 32](research/pilots.md#p15), Fields 03–05
in [early training and release work](research/releases.md#c12), and
Field 12 [inside Field 11](research/foundations.md#f24). The early
[Wide50 rescoring study](research/releases.md#c03) is distinct from
the later numbered Field 51.

Engineering retries, packaging and purely synthetic acceptance checks
have no accuracy verdict. The [additional studies](research/other-tests.md)
include partial returns, [synthetic seam tests](research/other-tests.md#x09)
and proposals outside the numbered sequence.
The index links the principal evidence for each question. Historical
reports and release tables are linked where public. Unreleased results
are transcribed as limited research observations. Their inputs and
original audit records cannot be independently inspected from this
checkout. Follow the [update rules](research/protocol.md#adding-an-experiment)
to extend the history.
