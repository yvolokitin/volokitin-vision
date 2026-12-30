# All questions

[Research overview](../research.md) · [Read by topic](../hypotheses.md) · [Status definitions](../hypotheses.md#how-to-read-a-verdict) · [Methods](protocol.md)

**295 questions through 30 December 2026.** [Field v0.5.0 results](../releases/field-0.5.0/README.md) · [Release decisions](#preview) · [Candidate studies](#selection) · [Origin](#origin) · [Larger inputs](controls.md#a07) · [Aerial imagery](#views)

Each link opens the evidence for one prediction. The last column lists
the main source studies. Bare numbers refer to Field studies. They
include preparation, diagnosis and verification as well as experiments.
Use the ID for a stable citation even if a title changes. Where several
studies address a question, the status applies to the specific claim in
the entry. It does not rate every experiment in the series.

[Choosing views and learning a detector](#pilots) · [The public COCO models](#releases) · [From v0.4.0 to M68](#foundations) · [Localization and ranking](#localization) · [Dense computation and transfer](#transfer) · [Evidence for accurate edges](#geometry) · [Training controls](#controls) · [Candidate selection](#ranking) · [Training targets](#targets) · [Further tests and proposals](#other-tests)

<a id="pilots"></a>

## Choosing views and learning a detector

[Pilots 05–32 and the first VisDrone fits](pilots.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| P01 | [The full grid should beat a resized overview](pilots.md#p01) | Contradicted | Pilot 05–06 |
| P02 | [Overview context should resolve cut objects](pilots.md#p02) | Supported | Pilot 07 |
| P03 | [More input pixels should help at a fixed false-positive budget](pilots.md#p03) | Inconclusive | Pilot 08 |
| P04 | [Prioritize uncertain windows for extra views](pilots.md#p04) | Inconclusive | Pilot 27–29 |
| P05 | [Reserving views should make selection reliable](pilots.md#p05) | Contradicted | Pilot 30–31 |
| P06 | [Local RGB residuals should preserve evidence lost by pooling](pilots.md#p06) | Supported | Pilot 09 |
| P07 | [Most overlaps lost to pruning should be recoverable](pilots.md#p07) | Contradicted | Pilot 10 |
| P08 | [Predicting a height group should improve box size](pilots.md#p08) | Contradicted | Pilot 11 |
| P09 | [Grid phase causes misses that paired shifts can prevent](pilots.md#p09) | Inconclusive | Pilot 12–13 |
| P10 | [Denser centers or more context should improve small AP without losing short hits](pilots.md#p10) | Contradicted | Pilot 14–16 |
| P11 | [Detail should still help at the same parameter count](pilots.md#p11) | Supported | Pilot 17–20 |
| P12 | [A geometry exception to local peak filtering should save neighbors](pilots.md#p12) | Contradicted | Pilot 23 |
| P13 | [Other views can tell us which side of a box to trust](pilots.md#p13) | Supported | Pilot 21–22 |
| P14 | [A learned voting rule should transfer between domains](pilots.md#p14) | Inconclusive | Pilot 24–26 |
| P17 | [Smaller source windows should recover short people at low error](pilots.md#p17) | Contradicted | Pilot 31 |
| P18 | [A local RGB head can improve AP on frozen proposals](pilots.md#p18) | Supported | Pilot 32, Rank |
| P15 | [A trained pyramid can supply its own proposals](pilots.md#p15) | Supported | Pilot 32, Field 1–2 |
| P16 | [Training alone can improve the same deployed R50](pilots.md#p16) | Supported | Pilot 32, Field Lab |
| P19 | [Longer training on wider crops should transfer to native people](pilots.md#p19) | Contradicted | Pilot 32, Context |
| P20 | [Can more views replace training on the target domain?](pilots.md#p20) | Contradicted | Pilot 32, transfer |

<a id="releases"></a>

## The public COCO models

[Early COCO development, model releases and the local v0.3.0 candidate](releases.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| C01 | [A coarser fourth level should help large objects](releases.md#c01) | Supported | Wide |
| C02 | [Giving good cells more weight should also help small objects](releases.md#c02) | Contradicted | Rank |
| C03 | [Reordering can buy AP even at fixed recall](releases.md#c03) | Supported | Wide50 |
| C04 | [Removing empty borders should preserve quality](releases.md#c04) | Supported | Compact |
| C05 | [Moving selected edges should improve localization at fixed scores](releases.md#c05) | Supported | Edge |
| C16 | [Recovering proposals before suppression should improve small AP](releases.md#c16) | Contradicted | Edge |
| C06 | [Teacher features should help a short continuation](releases.md#c06) | Contradicted | Teacher |
| C17 | [Fresh normalization statistics should repair the short fits](releases.md#c17) | Contradicted | Normalization |
| C07 | [An extra decoder head earns its cost at equal depth](releases.md#c07) | Contradicted | Relay |
| C08 | [More positive support should help the screen](releases.md#c08) | Contradicted | Screen |
| C09 | [Continuing the parent should be a strong control](releases.md#c09) | Supported | Control |
| C10 | [Mosaics should improve on continuation alone](releases.md#c10) | Supported | Mosaic |
| C11 | [The released recipe should beat the prespecified winner](releases.md#c11) | Inconclusive | v0.2.0 |
| C12 | [Further ranking and side losses should beat a longer baseline](releases.md#c12) | Inconclusive | 3 |
| C13 | [Add refinement without running four networks per image](releases.md#c13) | Supported | 4 and 6 |
| C14 | [A smaller, jointly trained detector can beat that stack](releases.md#c14) | Supported | 5 |
| C15 | [Overall COCO gains should transfer to tiled people](releases.md#c15) | Contradicted | Tiled releases |

<a id="foundations"></a>

## From v0.4.0 to M68

[Endpoint choice, input geometry, late heads, teachers and aerial transfer](foundations.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| F01 | [Can local refinement still help a nearly full model?](foundations.md#f01) | Supported | 6 |
| F02 | [Can rescoring the final boxes recover most misses?](foundations.md#f02) | Contradicted | 7 |
| F03 | [Does exposing more positives rescue a short training run?](foundations.md#f03) | Inconclusive | 7 |
| F04 | [Will sixteen more epochs beat the last checkpoint?](foundations.md#f04) | Contradicted | 8, 27, 47, 70 |
| F05 | [Can suppressed neighbors improve the winners?](foundations.md#f05) | Supported | 9 |
| F06 | [Can a narrow strip along each side improve both box and score?](foundations.md#f06) | Supported | 10, matched fits |
| F07 | [Will moving the quality signal before selection help more?](foundations.md#f07) | Inconclusive | 9–11 |
| F08 | [Is the apparent benefit of ending augmentation really a change in weights?](foundations.md#f08) | Contradicted | 13, 14, 29 |
| F09 | [Can the model use space that would otherwise be padding?](foundations.md#f09) | Inconclusive | 40, 41, 52, 59, 63, 65, 67 |
| F10 | [Should the heads learn under the geometry they will see?](foundations.md#f10) | Supported | 15, 17, 68, 71 |
| F11 | [Can an early and a late checkpoint make one better detector?](foundations.md#f11) | Supported | 50, 70, 85, 100 |
| F12 | [Should the midpoint itself be learned?](foundations.md#f12) | Inconclusive | 87, 92 |
| F13 | [Did the early local training path compute the intended gradients?](foundations.md#f13) | Contradicted | 48 |
| F14 | [Is extra capacity useful immediately?](foundations.md#f14) | Inconclusive | 19, 21 |
| F15 | [Can a smaller trained detector accelerate B2 adaptation?](foundations.md#f15) | Supported | 20, 22, 26, 30, 49, 55 |
| F16 | [Do object-preserving crop positions improve B2?](foundations.md#f16) | Inconclusive | 58, 60, 88 |
| F17 | [Will the midpoint recipe transfer to a fully trained B2?](foundations.md#f17) | Inconclusive | 20, 94, 502 |
| F18 | [Would a compact transformer adapt faster?](foundations.md#f18) | Inconclusive | 43–46 |
| F19 | [Can external features distinguish similarly scored boxes?](foundations.md#f19) | Supported | 28, 33, 39 |
| F20 | [Can the compact model retain the teacher's advantage?](foundations.md#f20) | Inconclusive | 32, 35, 37, 42 |
| F21 | [Can B2 teach M68 what it missed?](foundations.md#f21) | Inconclusive | 101, 102 |
| F22 | [Is competition for training cells the main source of localization loss?](foundations.md#f22) | Contradicted | 24, 54, 83, 84 |
| F23 | [Will twice the grid density recover the smallest objects?](foundations.md#f23) | Inconclusive | 16, 61, 62, 64, 66, 69 |
| F24 | [Should detection heads exchange more information across scales?](foundations.md#f24) | Inconclusive | 11, 12, 56, 106, 108 |
| F25 | [Can unused padding provide a second training scale?](foundations.md#f25) | Inconclusive | 14, 53 |
| F26 | [Can more measurements along a side improve localization?](foundations.md#f26) | Inconclusive | 23, 31, 38, 57, 76, 109 |
| F27 | [Can a detector learn to select an entire box from a voting group?](foundations.md#f27) | Inconclusive | 72, 77–81 |
| F28 | [Should confidence be trained as a conditional or pairwise decision?](foundations.md#f28) | Inconclusive | 73, 74 |
| F29 | [Do nearby boxes and other classes improve confidence?](foundations.md#f29) | Inconclusive | 11, 15, 51, 82, 89, 118 |
| F30 | [Can the scorer use evidence hidden in localization and classification channels?](foundations.md#f30) | Inconclusive | 23, 105, 119 |
| F31 | [Does a one-pixel shift matter more than a much larger one?](foundations.md#f31) | Supported | 111, 114, 115 |
| F32 | [Does zooming in on a known small target make it a reliable teacher?](foundations.md#f32) | Inconclusive | 95 |
| F33 | [Can constant fill compete with real objects?](foundations.md#f33) | Supported | 96, 97 |
| F34 | [Does the COCO refinement help aerial categories broadly?](foundations.md#f34) | Contradicted | 18 |
| F35 | [Does higher COCO AP predict better tiled person detection?](foundations.md#f35) | Contradicted | 9–11, 75, 99 |
| F36 | [Can fewer views retain the dense grid's recall?](foundations.md#f36) | Inconclusive | 25, 34, 36, 107 |
| F37 | [Does better memorization of tiled examples predict transfer?](foundations.md#f37) | Inconclusive | 86, 90, 91, 93, 98, 103, 104, 110, 112, 113, 116, 117 |

<a id="localization"></a>

## Localization and ranking

[Proposal survival, supervision, localization and whole frames](localization.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| L01 | [Most strict misses have a localization component](localization.md#l01) | Supported | 120, 157, 169 |
| L02 | [A systematic size error should admit a simple correction](localization.md#l02) | Inconclusive | 126, 128 |
| L03 | [More data should improve the two final heads](localization.md#l03) | Inconclusive | 125, 129, 130, 138 |
| L04 | [Generalization losses should be concentrated in rare classes](localization.md#l04) | Inconclusive | 133, 229 |
| L05 | [The source of the recall gap depends on the IoU threshold](localization.md#l05) | Supported | 239, 240 |
| L06 | [Harder or unseen examples should calibrate Match](localization.md#l06) | Inconclusive | 134, 135 |
| L07 | [The larger B2 model only needs its own heads](localization.md#l07) | Contradicted | 218 |
| L08 | [Optimizing the voted box should beat losses on its members](localization.md#l08) | Contradicted | 121, 155 |
| L09 | [Opposite sides should constrain the center](localization.md#l09) | Inconclusive | 123, 141, 145 |
| L10 | [Category and error direction should predict side bias](localization.md#l10) | Inconclusive | 127, 140 |
| L11 | [Training on displaced crops should make corrections robust](localization.md#l11) | Contradicted | 132, 136, 139, 142 |
| L12 | [Padding and interpolation need different normalization](localization.md#l12) | Inconclusive | 143, 147 |
| L13 | [Local edge evidence should help before decoding](localization.md#l13) | Contradicted | 137, 168 |
| L14 | [A better average proposal should produce a better winner](localization.md#l14) | Contradicted | 150–154 |
| L15 | [Silhouette supervision should improve dense geometry](localization.md#l15) | Inconclusive | 195, 196 |
| L16 | [More spatial detail should improve confidence at fixed boxes](localization.md#l16) | Inconclusive | 156, 193, 194, 216, 217 |
| L17 | [Raw distance distributions should identify better voters](localization.md#l17) | Inconclusive | 144, 146, 158, 191, 192 |
| L18 | [Neighboring cell distributions should repair a weak center](localization.md#l18) | Inconclusive | 197, 198, 200 |
| L19 | [Better within-object ordering should help before NMS](localization.md#l19) | Inconclusive | 159, 170 |
| L20 | [Reordering detections within a class should capture ranking headroom](localization.md#l20) | Inconclusive | 157, 160, 161 |
| L21 | [Comparing a proposal with its strongest neighbor should select better boxes](localization.md#l21) | Contradicted | 148, 184–187, 190 |
| L22 | [NMS mainly loses neighboring objects](localization.md#l22) | Contradicted | 199, 233 |
| L23 | [Relieving background penalties should rescue good neighbors](localization.md#l23) | Inconclusive | 228, 231 |
| L24 | [Match targets should decrease monotonically as IoU increases](localization.md#l24) | Contradicted | 235, 236 |
| L25 | [Predicting competition separately should recover the missing rank signal](localization.md#l25) | Inconclusive | 237, 238 |
| L26 | [Expanding the first shortlist should recover many small objects as final leaders](localization.md#l26) | Contradicted | 241, 244, 246 |
| L27 | [A confident class margin or neighbor agreement should guide early selection](localization.md#l27) | Inconclusive | 242, 243, 245, 247 |
| L28 | [Color contrast should identify the best edge in a vote](localization.md#l28) | Inconclusive | 162, 163, 167 |
| L29 | [A color profile can improve a distribution over side locations](localization.md#l29) | Supported | 164–166 |
| L30 | [Raw subcell detail should improve small-box geometry](localization.md#l30) | Inconclusive | 149, 182, 183 |
| L31 | [Fine features survive suppression on the original P2 leaders](localization.md#l31) | Supported | 210–212 |
| L32 | [Early features can refine the final small boxes](localization.md#l32) | Supported | 213–215 |
| L33 | [Color and early features carry complementary edge information](localization.md#l33) | Supported | 219 |
| L34 | [Coupling opposite sides should improve boxes and estimate their quality](localization.md#l34) | Inconclusive | 230, 234 |
| L35 | [Edge orientation should matter before suppression](localization.md#l35) | Supported | 248–250 |
| L36 | [Tiny objects benefit only from extra source pixels](localization.md#l36) | Contradicted | 171–173 |
| L37 | [A high-resolution feature target should teach a more accurate P2 correction](localization.md#l37) | Inconclusive | 174–176, 179, 180 |
| L38 | [Shared weights make a second dense feature path inexpensive](localization.md#l38) | Contradicted | 177, 178 |
| L39 | [Orientation or grid phase should explain a substantial share of error](localization.md#l39) | Inconclusive | 181, 204 |
| L40 | [Small pasted objects should improve short adaptation](localization.md#l40) | Contradicted | 188, 189 |
| L41 | [Conflicting regression gradients are a major bottleneck](localization.md#l41) | Inconclusive | 202, 203 |
| L42 | [Local features should predict how far to look](localization.md#l42) | Inconclusive | 220, 223 |
| L43 | [Perturbing the mix of pyramid levels should improve robustness](localization.md#l43) | Inconclusive | 225 |
| L44 | [Cross-scale instance pairing should improve recognition at known positions](localization.md#l44) | Contradicted | 221, 222, 224 |
| L45 | [Features lost at the lateral projection should improve final classification](localization.md#l45) | Inconclusive | 226, 227, 232 |
| L46 | [Another window can validate a detection outside its assigned region](localization.md#l46) | Inconclusive | 122, 124 |
| L47 | [Overlapping tiles should improve final coordinates](localization.md#l47) | Inconclusive | 201 |
| L48 | [Narrower tiles can raise person AP on 4K](localization.md#l48) | Supported | 205, 206 |
| L49 | [A single threshold should contain the extra false alarms](localization.md#l49) | Contradicted | 207–209 |

<a id="transfer"></a>

## Dense computation and transfer

[S313, attempts to recover its gain and the first 800 pairs](transfer.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| T01 | [Preserve the original voters when refining edges](transfer.md#t01) | Inconclusive | 251 |
| T02 | [Denser sampling can recover small boxes without new image detail](transfer.md#t02) | Supported | 252, 259 |
| T03 | [Four subcell centers should reproduce the dense benefit](transfer.md#t03) | Contradicted | 253, 254 |
| T04 | [Transfer five teacher positions instead of four](transfer.md#t04) | Contradicted | 255–258 |
| T05 | [Predict the missing context for two fine maps](transfer.md#t05) | Inconclusive | 260–264 |
| T06 | [Train the bridge through detection errors](transfer.md#t06) | Inconclusive | 265–267 |
| T07 | [Concentrate dense computation in a single window](transfer.md#t07) | Supported | 268–271 |
| T08 | [A confidence correction should restore the lost recall](transfer.md#t08) | Inconclusive | 272–275, 278 |
| T09 | [Average boxes when both paths agree](transfer.md#t09) | Inconclusive | 276, 277 |
| T10 | [A compact stride-two head can find additional targets](transfer.md#t10) | Inconclusive | 279–282 |
| T11 | [Reuse the parent cell's class distribution](transfer.md#t11) | Contradicted | 283–288 |
| T12 | [Fix width and height first](transfer.md#t12) | Inconclusive | 289–291 |
| T13 | [Predict which neighboring box should lead the vote](transfer.md#t13) | Inconclusive | 292, 293, 295 |
| T14 | [Train a single winner among the first 800](transfer.md#t14) | Contradicted | 294, 296–299 |
| T15 | [Higher small AP should mean more small objects found](transfer.md#t15) | Contradicted | 303–305 |
| T16 | [Joint training may change the result of winner supervision](transfer.md#t16) | Planned | 300–302 |
| T17 | [Dense features are most useful for precise localization](transfer.md#t17) | Supported | 306–308 |
| T18 | [S313 can improve localization while keeping M68's scores](transfer.md#t18) | Supported | 309–313, 316, 318, 321 |
| T19 | [Shared parameters should keep the extra path inexpensive](transfer.md#t19) | Contradicted | 323 |
| T20 | [Distill the final displacement from RGB and existing heads](transfer.md#t20) | Inconclusive | 314, 315, 317 |
| T21 | [Supply the student with finer local evidence](transfer.md#t21) | Inconclusive | 319, 320 |
| T22 | [The finest votes should explain most of S313's gain](transfer.md#t22) | Contradicted | 322 |
| T23 | [Reuse only the detector's own voters](transfer.md#t23) | Inconclusive | 324 |
| T24 | [The teacher's box coordinates alone should suffice](transfer.md#t24) | Contradicted | 325–327, 330 |
| T25 | [Predict the missing distributions from a local neighborhood](transfer.md#t25) | Inconclusive | 328, 329, 331–334 |
| T26 | [A different weighting of Match can unlock the ranking gain](transfer.md#t26) | Inconclusive | 335, 336 |
| T27 | [More diverse proposals should produce more detections](transfer.md#t27) | Contradicted | 337 |
| T28 | [Read all four sides jointly](transfer.md#t28) | Inconclusive | 339 |
| T29 | [Make the transfer between scales depend on each child](transfer.md#t29) | Inconclusive | 340, 343 |
| T30 | [The bottleneck moves as the required overlap tightens](transfer.md#t30) | Supported | 345, 346 |
| T31 | [A stronger size loss should help more than a center loss](transfer.md#t31) | Inconclusive | 347, 348 |
| T32 | [Some excluded candidates already know the class](transfer.md#t32) | Supported | 349–351 |
| T33 | [Focus the positive loss on objects missing from the first 800](transfer.md#t33) | Inconclusive | 352 |
| T34 | [Split classification and regression where gradients disagree](transfer.md#t34) | Inconclusive | 353, 356–358 |
| T35 | [Compare dense geometry with dense geometry plus ranking](transfer.md#t35) | Planned | 359, 362 |
| T36 | [Promoting one well-chosen cell should recover the target](transfer.md#t36) | Inconclusive | 363–365 |
| T37 | [Match should also hurt ordinary detections](transfer.md#t37) | Contradicted | 366–368 |
| T38 | [Reordering the final hundred and making small edits should suffice](transfer.md#t38) | Contradicted | 369 |
| T39 | [Align the source crop during training and evaluation](transfer.md#t39) | Inconclusive | 338, 344, 354, 355 |
| T40 | [Hard-background training should improve the low-error operating point](transfer.md#t40) | Inconclusive | 360, 361 |
| T41 | [A teacher with sharper texture should improve classification](transfer.md#t41) | Inconclusive | 341 |
| T42 | [Concentrated distance predictions should signal more reliable boxes](transfer.md#t42) | Contradicted | 342 |

<a id="geometry"></a>

## Evidence for accurate edges

[Geometry, group membership, suppression and precision](geometry.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| G01 | [Can precise neighbors identify the same object?](geometry.md#g01) | Inconclusive | 377, 383 |
| G02 | [Can the model learn to average the right boxes?](geometry.md#g02) | Inconclusive | 378–381 |
| G03 | [Does better mean center error imply more strict matches?](geometry.md#g03) | Contradicted | 382, 384 |
| G04 | [Can a learned selector replace the leader of a group?](geometry.md#g04) | Inconclusive | 385–387 |
| G05 | [Are corners or coupled sides worth modeling jointly?](geometry.md#g05) | Inconclusive | 376, 388, 390 |
| G06 | [Can box corrections be ranked by their expected benefit?](geometry.md#g06) | Inconclusive | 374 |
| G07 | [Does the position within the stride explain the residual?](geometry.md#g07) | Contradicted | 393 |
| G08 | [Does the shape of an edge distribution carry usable information?](geometry.md#g08) | Supported | 394 |
| G09 | [Fixed pairs should capture the entire gain from refining boxes](geometry.md#g09) | Contradicted | 395, 396 |
| G10 | [Is width and height the main source of localization error?](geometry.md#g10) | Inconclusive | 397–399 |
| G11 | [Can a head select a useful joint action?](geometry.md#g11) | Inconclusive | 400, 401 |
| G12 | [Can one cell supply the horizontal sides and another the vertical ones?](geometry.md#g12) | Supported | 403 |
| G13 | [Can a duplicate safely donate its slot?](geometry.md#g13) | Inconclusive | 404–407 |
| G14 | [Do better proposals remain better after suppression?](geometry.md#g14) | Contradicted | 408–411 |
| G15 | [Should sampling follow the predicted object scale?](geometry.md#g15) | Supported | 413–415 |
| G16 | [Does that silhouette result predict RGB regression?](geometry.md#g16) | Contradicted | 416–418 |
| G17 | [Can a one-pixel student keep the extra-pass gain?](geometry.md#g17) | Inconclusive | 445, 446 |

<a id="controls"></a>

## Training controls

[Ordinary continuation, attention and the two unfinished training screens](controls.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| A01 | [Should nearby cells communicate through their predicted center?](controls.md#a01) | Inconclusive | 375, 389, 391 |
| A02 | [Should each distance bin look at the corresponding image location?](controls.md#a02) | Inconclusive | 412, 419, 442, 443 |
| A03 | [Should P4 request scene context by content?](controls.md#a03) | Inconclusive | 431, 432, 440 |
| A04 | [Does a higher-resolution teacher always supply a useful direction?](controls.md#a04) | Inconclusive | 373, 441 |
| A05 | [Can fine detail and quality-aware heads reinforce each other?](controls.md#a05) | Inconclusive | 370, 371, 392, 424 |
| A06 | [Can a larger training view help at a fixed 640 input?](controls.md#a06) | Inconclusive | 372, 392, 423 |
| A07 | [Does a larger inference input help all object sizes?](controls.md#a07) | Contradicted | 372, frozen v0.4.0 |

<a id="ranking"></a>

## Candidate selection

[Class competition, background, output limits and voting](ranking.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| R01 | [Is the final scorer alone responsible for the train-to-dev gap?](ranking.md#r01) | Contradicted | 402 |
| R02 | [Is there more scope in background rejection than box refinement?](ranking.md#r02) | Inconclusive | Label replay |
| R03 | [Is the global limit of 100 hiding several points of AP?](ranking.md#r03) | Contradicted | 451 |
| R04 | [Can 300 distinct queries replace 800 pairs?](ranking.md#r04) | Inconclusive | 420, 421 |
| R05 | [Should neighboring queries compete for local evidence?](ranking.md#r05) | Contradicted | 422, 425–427 |
| R06 | [Will matching targets to eventual detections repair refinement?](ranking.md#r06) | Contradicted | 428–430 |
| R07 | [Will good object–background discrimination lift AP?](ranking.md#r07) | Inconclusive | 433, 434, 437 |
| R08 | [Does a hard-pair loss improve the order before selection?](ranking.md#r08) | Inconclusive | 435, 436, 438, 439 |
| R09 | [Should the loss penalize an entire cluster?](ranking.md#r09) | Inconclusive | 444, 447, 448 |
| R10 | [Is the context branch learning image-specific distinctions?](ranking.md#r10) | Contradicted | 449, 450, 452 |
| R11 | [Does reading the center suffice to distinguish pairs?](ranking.md#r11) | Supported | 453, 454 |
| R12 | [Can a bounded correction avoid a full second scoring pass?](ranking.md#r12) | Supported | 455 |
| R13 | [Does the center advantage survive full decoding?](ranking.md#r13) | Inconclusive | 456–459 |
| R14 | [Should a background penalty return missing small objects?](ranking.md#r14) | Contradicted | 460, 461 |
| R15 | [Is one quality value per location sufficient with perfect information?](ranking.md#r15) | Supported | 462 |
| R16 | [Can a small head learn that quality value?](ranking.md#r16) | Inconclusive | 463, 464 |

<a id="targets"></a>

## Training targets

[Scale, mosaic crops, polygons and assignment](targets.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| M01 | [Does the familiar-image gap stay as large when images shrink?](targets.md#m01) | Contradicted | Scale check |
| M02 | [Do mosaics yield more positives for the same source budget?](targets.md#m02) | Contradicted | 465 |
| M03 | [Does clipping the silhouette fix the visible target?](targets.md#m03) | Supported | 466 |
| M04 | [Is a single valid-area mask sufficient?](targets.md#m04) | Contradicted | 467 |
| M05 | [Will better targets improve an actual detector?](targets.md#m05) | Inconclusive | 468, 469, 471 |

<a id="other-tests"></a>

## Further tests and proposals

[Unnumbered studies and plans](other-tests.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| X01 | [Does a smoother distance measure help tiny boxes?](other-tests.md#x01) | Inconclusive | Distance |
| X02 | [Can a new query bank preserve the old detector at initialization?](other-tests.md#x02) | Contradicted | Queries |
| X03 | [Do box boundaries offer more than an equal-cost grid?](other-tests.md#x03) | Planned | Proposed |
| X04 | [Is a floor on the positive target hiding an assignment effect?](other-tests.md#x04) | Planned | Proposed |
| X05 | [Can a deeper context branch generalize better?](other-tests.md#x05) | Planned | Proposed |
| X06 | [Is the merger the main constraint on 4K recall?](other-tests.md#x06) | Inconclusive | 99 replay |
| X07 | [Can native crops use scene context without giving up detail?](other-tests.md#x07) | Planned | Proposed |
| X08 | [Can a cheap overview safely skip windows?](other-tests.md#x08) | Inconclusive | Window grid |
| X09 | [Removing boxes cut by internal seams should help small targets](other-tests.md#x09) | Supported | Canvas seams |
| X10 | [Handcrafted trust in each edge should improve small-object recall](other-tests.md#x10) | Contradicted | Side weights |

<a id="preview"></a>

## Field v0.5.0 and the separate E60 experiments

[Read the chapter](preview.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| E01 | [Does the selected B2 checkpoint improve full-set AP?](preview.md#e01) | Supported | 502, 506 |
| E02 | [Does higher AP preserve the objects found at the old score threshold?](preview.md#e02) | Contradicted | 580 (E60), Field54 (v0.5.0) |
| E03 | [Is checking uniform pixels enough to suppress background errors?](preview.md#e03) | Contradicted | 470, 491–494, 504–505, 508, 511–513, 579, 582 |
| E04 | [Can a second pass or a simple contrast rule remove the remaining errors?](preview.md#e04) | Contradicted | 539–548, 575–578, 583–584, 603–612 |
| E05 | [Can direct penalties for empty scenes preserve weak targets?](preview.md#e05) | Contradicted | 507, 552–557 |
| E06 | [Do paired empty and weak images improve general detection?](preview.md#e06) | Inconclusive | Field48 |
| E07 | [Can protecting positive scores preserve recall after calibration?](preview.md#e07) | Contradicted | Field49 |
| E08 | [Does E60 retain at least 75% of release throughput?](preview.md#e08) | Contradicted | 581, 591–602, Field49 |
| E09 | [Does class-wise suppression preserve every thin box?](preview.md#e09) | Contradicted | CPU boundary tests |
| E10 | [Does E60 guidance improve M68 with the v0.4.0 decoder?](preview.md#e10) | Inconclusive | M50 |
| E11 | [Does the improvement from a v0.4.0 start survive on dev?](preview.md#e11) | Contradicted | M50-A |
| E12 | [Does recomputing NMS for collapsed boxes preserve the top 100?](preview.md#e12) | Contradicted | CPU boundary tests, round 2 |
| E13 | [Can faster preprocessing and box handling bring E60 within the speed limit?](preview.md#e13) | Contradicted | Field51, throughput |
| E14 | [Can supervision from clean images protect a compact detector at low contrast?](preview.md#e14) | Inconclusive | Field51–53, compact model |

<a id="selection"></a>

## Selection, transfer and query decoders

[Read the chapter](selection.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| D01 | [Can a better local feature loss predict better final detections?](selection.md#d01) | Contradicted | 472–476 |
| D02 | [Can the most confident neighbor replace the winning box?](selection.md#d02) | Contradicted | 477–483 |
| D03 | [Can a detector use context sensitivity to identify false alarms?](selection.md#d03) | Inconclusive | 484–488 |
| D04 | [Does preserving local contrast beat matched continuation?](selection.md#d04) | Inconclusive | 489–490, 501, 503 |
| D05 | [Does a cross-category direction solve object versus background ranking?](selection.md#d05) | Inconclusive | 495–500 |
| D06 | [Do new classifier targets beat ordinary continuation consistently?](selection.md#d06) | Inconclusive | 509–510, 537–538 |
| D07 | [Can E60 absorb the extra information in M68 scores?](selection.md#d07) | Contradicted | 514–520 |
| D08 | [Would a higher score solve most strict localization failures?](selection.md#d08) | Contradicted | 515, 521–531 |
| D09 | [Does separate calibration rescue a new scoring head?](selection.md#d09) | Inconclusive | 532–536, 549–551 |
| D10 | [Can suppression losses be repaired by moving boxes alone?](selection.md#d10) | Contradicted | 558–568 |
| D11 | [Do edge features recover the precision available with true labels?](selection.md#d11) | Contradicted | 569–572, 587–590 |
| D12 | [Does choosing the final 100 after Match improve the operating point?](selection.md#d12) | Inconclusive | Rank21, 585–586, 613–617 |
| D13 | [Would retaining the higher of the raw and refined scores restore recall?](selection.md#d13) | Contradicted | 620 |
| D14 | [Does reading the predicted region beat a fixed window before selection?](selection.md#d14) | Contradicted | 618–619 |
| D15 | [Does an external teacher add local ranking information?](selection.md#d15) | Inconclusive | D280-E0 |
| D16 | [Does communication among 300 queries improve the decoder?](selection.md#d16) | Supported | Q300, 10 and 30 epochs |
| D17 | [Can a larger in-house teacher improve a compact student trained from scratch?](selection.md#d17) | Planned | DR22 proposal |
| D18 | [Does the Q300 decoder beat the full M68 detector?](selection.md#d18) | Contradicted | Q300, 370, 372 |

<a id="origin"></a>

## VV Origin from scratch

[Read the chapter](origin.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| O01 | [Can one prediction head serve four scales?](origin.md#o01) | Supported | 624–625 |
| O02 | [Does direct access to fine detail improve detection?](origin.md#o02) | Inconclusive | 626, 683–685 |
| O03 | [Can a learned window selector beat a density heuristic?](origin.md#o03) | Inconclusive | 627–629 |
| O04 | [Can exact candidate selection cut batch latency?](origin.md#o04) | Supported | 630–633 |
| O05 | [Does jitter by one pixel prevent misses after a shift?](origin.md#o05) | Inconclusive | 634–636, 641 |
| O06 | [Should more locations compete for the same 800 slots?](origin.md#o06) | Contradicted | 637–640, 771 |
| O07 | [Can extra class supervision protect accurate boxes?](origin.md#o07) | Contradicted | 643–648, 656–658, 668 |
| O08 | [Can suppressed neighbors repair the winning box?](origin.md#o08) | Inconclusive | 642, 649–651, 661 |
| O09 | [Can more training positions cover both competing boxes?](origin.md#o09) | Contradicted | 652–655 |
| O10 | [Does separating classification and localization protect people?](origin.md#o10) | Contradicted | 659–660, 662–667 |
| O11 | [Should both losses update the shared features?](origin.md#o11) | Supported | 669–673 |
| O12 | [Does a weaker regression gradient generalize?](origin.md#o12) | Inconclusive | 674–677, 679 |
| O13 | [Can training recover the benefit of perfect within-object ordering?](origin.md#o13) | Inconclusive | 678, 680–682 |
| O14 | [Does sharing convolutions across cycles beat a narrow control?](origin.md#o14) | Inconclusive | 687–690, 751 |
| O15 | [Can we reproduce training and resume on a new split?](origin.md#o15) | Supported | dev22 r3, 686, F0.1 |
| O16 | [Can finer labels recover objects without a denser prediction grid?](origin.md#o16) | Supported | 691–692 |
| O17 | [Can reduced precision alone spoil an ideal small box?](origin.md#o17) | Supported | 694–695 |
| O18 | [How much do width and training resolution each contribute?](origin.md#o18) | Supported | 693, 715, 720 |
| O19 | [Can local box coordinates survive BF16 rounding?](origin.md#o19) | Supported | 696 |
| O20 | [Can shifting crops reliably rescue a quarter of rarely seen targets?](origin.md#o20) | Contradicted | 697–700 |
| O21 | [Does S at 1024 match the latency of L at 640?](origin.md#o21) | Contradicted | 701–702 |
| O22 | [Can skipping padding during candidate selection save time?](origin.md#o22) | Supported | 703–704 |
| O23 | [Does a 1024 input make tiny 8K objects consistently assignable?](origin.md#o23) | Contradicted | 705–707 |
| O24 | [Could same-class NMS conflicts involve 1% of the narrow group?](origin.md#o24) | Contradicted | 708 |
| O25 | [Does 1024 preserve a usable local cue at simulated 8K scale?](origin.md#o25) | Supported | 709–710 |
| O26 | [Does 1024 improve overall detection at one FP50 per image?](origin.md#o26) | Contradicted | 711–712 |
| O27 | [Can a size correction to scores recover the losses at 1024?](origin.md#o27) | Contradicted | 713–714 |
| O28 | [Does training resolution also change which levels learn each box?](origin.md#o28) | Supported | 716 |
| O29 | [Does weighting negatives by pixel count align the first update?](origin.md#o29) | Contradicted | 718–719 |
| O30 | [Does matching level thresholds close the gap after 64 epochs?](origin.md#o30) | Inconclusive | 717, 722 |
| O31 | [Can more 512 training followed by 640 beat 640 at equal pixel count?](origin.md#o31) | Pending | 721 |
| O32 | [Can 1024 retain more source samples on unaugmented train22?](origin.md#o32) | Contradicted | 723 |

<a id="views"></a>

## Resolution and aerial windows

[Read the chapter](views.md) · [Top](#all-questions)

| ID | Question or prediction | Status | Study |
|---|---|---|---|
| V01 | [A larger raster should recover small targets with frozen E60](views.md#v01) | Contradicted | 573, Transfer21 |
| V02 | [A more accurate 960 prediction should guide box correction better than the label](views.md#v02) | Contradicted | Transfer21 |
| V03 | [Higher crop resolution should buy more hits under a false-positive limit](views.md#v03) | Contradicted | Pilot 30 |
| V11 | [Is retaining a visible pixel difference enough to create a proposal?](views.md#v11) | Contradicted | 513–514 |
| V04 | [Requiring both sides in the size range should capture most short people](views.md#v04) | Contradicted | K01–K02, size audit |
| V05 | [Smaller source windows should improve recall within the same time budget](views.md#v05) | Contradicted | K03–K08 |
| V06 | [Reading the source should beat enlarging the same overview region](views.md#v06) | Supported | K09 |
| V07 | [Detection density should pick better windows than a regular grid](views.md#v07) | Inconclusive | K09 |
| V08 | [Assigning each location to one view and recalibrating should improve recall](views.md#v08) | Supported | K09 replay |
| V09 | [Can batching retain the merger gain within 400 ms at p95?](views.md#v09) | Supported | K10 |
| V10 | [Will a wider whole-frame input beat selective crops at the same cost?](views.md#v10) | Pending | K11 |
