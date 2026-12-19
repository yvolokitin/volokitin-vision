# VV Field hypothesis register

[Research roadmap](research.md) · [All 219 questions](research/index.md) · [Methods and reproduction](research/protocol.md)

**Through 19 December 2026, 22:16 UTC.** Start with a question below
or look up an ID in the [complete index](research/index.md). Each entry
describes what changed, the control, the evidence, the decision and what
would justify revisiting it. Study numbers identify the original work.
One study can answer several questions. One answer can take many studies.

## Read by question

| If you want to understand… | Start here | Then look at… |
|---|---|---|
| Why build a detector after trying to select windows? | [The early pilots](research/pilots.md) | [A larger first-stage search still missed short people](research/pilots.md#p17) |
| Why add another feature scale? | [From VisDrone to COCO](research/releases.md#c01) | [A ranking loss improved overall AP and hurt small objects](research/releases.md#c02) |
| What changed between the release and the research model? | [The measured steps to M68](research/foundations.md#what-each-step-added-to-v040) | [Why the earlier checkpoint mattered](research/foundations.md#f04) |
| Where does a good proposal disappear? | [Following individual boxes](research/localization.md) | [What suppression really removed](research/localization.md#l22) and [the final cap](research/ranking.md#r03) |
| Could a more expensive detector teach a cheaper one? | [How S313 borrowed coordinates](research/transfer.md#t18) | [Attempts to keep the gain in one pass](research/transfer.md#t20) |
| Would reading RGB at the edges improve localization? | [Choosing neighbors and finding boundaries](research/geometry.md) | [Why the silhouette result failed to predict the RGB result](research/geometry.md#g16) |
| Which changes beat more training? | [Three matched controls](research/controls.md) | [The case for checking individual seeds](research/controls.md#a03) |
| Can confidence rescue accurate boxes? | [Before and after the first cut](research/ranking.md) | [A perfect quality signal](research/ranking.md#r15) and [the learned substitute](research/ranking.md#r16) |
| What happens when training crops cut an object? | [From rectangles to visible shapes](research/targets.md) | [The unresolved training test](research/targets.md#m05) |
| How do we keep tiny objects without flooding the frame with errors? | [Tiling and calibration](research/localization.md#l48) | [The cost of a complete grid](research/other-tests.md#x08) and [the flight-level test](research/protocol.md#drone-detection) |

## How to read a verdict

| Status | Count | Meaning for the named comparison |
|---|---:|---|
| Supported | 46 | The predicted effect was observed under the stated conditions. This can be a narrow diagnostic result. |
| Contradicted | 65 | The observation ran against the prediction or supplied a counterexample to a specific claim. A reversal in one fit need not generalize. |
| Inconclusive | 97 | The controls, uncertainty, sample, implementation or mixed results leave the question open. |
| Pending | 4 | Work began or partial evidence arrived. The required evaluation was incomplete at the cutoff. |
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
studies and target audits followed on 19 December 2026. Studies overlapped.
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
   possible. The question is whether the detector learns from the change.

## What would change the next decision?

- **Architecture.** Finish paired comparisons of [early quality](research/foundations.md#f07),
  [detail and edge heads](research/controls.md#a05) and
  [training scale and teacher supervision](research/controls.md#a06).
  The last two have no complete, checked results here. Compare to
  ordinary continuation before taking a winner to confirmation.
- **Ranking or geometry.** [Label-assisted edits](research/ranking.md#r02)
  show room for improvement in both. The [combined test](research/transfer.md#t35)
  would have to beat a geometry-only arm with the same training budget.
  Counting only boxes before suppression would miss the failure in
  [the alternative-candidate test](research/geometry.md#g14).
- **Generalization.** [Changing image scale](research/targets.md#m01)
  narrowed the familiar-image gap while lowering absolute AP. Compare
  [the same mosaic pixels with two target rules](research/targets.md#m05)
  to separate a label improvement from the added source exposure.
- **Drone detection.** [Smaller windows](research/localization.md#l48)
  gained person AP and more than doubled detector calls. A [shared
  overview](research/other-tests.md#x07) would need to improve recall
  on unseen flights at a fixed false-positive rate and frame budget.

## Scope of the record

The chronology starts with the [routing background](legacy.md#songdo)
and follows the pilots through the last available study, Field 468.
The inventory found 462 standalone numbered records, 17 related composite
or service records and 30 other run directories, including early pilots.
Each count includes work other than training. The first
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
