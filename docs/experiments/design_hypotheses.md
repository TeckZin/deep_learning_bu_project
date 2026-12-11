# Design and training decisions as hypotheses (2026-12-07; final decision updated 2026-12-10)

> **Final decision (12-09):** the presented model is **C, the LITL Refiner** = U-Net SPADE + T2 + imglr3 (row P below; 2-seed EMA 61.25, K4−K1 +1.06). The slide-ready version of these claims is [slide_kit/README.md](slide_kit/README.md).

For the talk structure the TA asked for: architecture with motivated components → qualitative evidence → metrics.
Each decision: hypothesis, evidence (fold 0), strength, caveats. Seed spread is about ±0.3-0.4, so gains below ~0.4 are within noise.
Sources: [architecture_timeline.md](architecture_timeline.md), [attempt10_results.md](attempt10_results.md) (ablations, z examples),
[outstanding_diagnostics.md](outstanding_diagnostics.md) §E (ablations E1-E5), [loop_architecture_review.md](DatedDevelopmentPlans/loop_architecture_review.md),
[image_cnn_focus.md](DatedDevelopmentPlans/image_cnn_focus.md), [cldice_pinholes.md](cldice_pinholes.md), [presentation_plan.md](DatedDevelopmentPlans/presentation_plan.md).

| # | Decision | Hypothesis (short) | Key evidence (fold 0): comparison, then result | Strength |
|---|---|---|---|---|
| H0 | Recurrent refinement with feedback | The loop improves over K using y and z, without weakening K1 | T2-e80: K1 60.55 → K4 61.23 (+0.69); K8 = K4. Test loop checks: 7/12 (2nd entry) → 10/12 (a10) → 12/12 (K2b) | strong (one-step control: loop worth ~2.0 at matched params) |
| 1 | Encoder (self-attention) instead of decoder | One token per patch (x, y, z) lets each patch revise its answer against its evidence | a7 decoder vs a10 encoder, same recipe: K4−K1 −0.07 vs +0.27 | moderate |
| 2 | 2D RoPE | Relative position supports road continuity across steps | Additive position instead of RoPE (a10): score −0.94; K4−K1 +0.27 → −0.02 | moderate |
| 3 | Full-res image CNN feeding the loop | Patch tokens cannot place edges; the CNN supplies them (BIoU) | Remove the CNN: a10 score −1.47; K2b (2 seeds) BIoU 16.22 → 14.03 | **strong** |
| 4 | Spatial memory z (stride 4) | z carries sub-patch state (uncertainty, history) y cannot hold | Reset z every step: −2.0 to −2.9 (50 rural tiles). z at stride 16 instead of 4: −0.36. Per tile: z helps 321, hurts 59 | moderate-strong |
| 5 | Random-strength damage of y0 (K2b) | Mildly damaged step-1 inputs look like what later steps receive; the shared step() learns small corrections | B0 → K2b (s0 / s1): K4−K1 +0.42 / +0.13 → +0.52 / +0.51; loop checks 10 / 9 → 11 / 12 of 12; score +0.26 | **strong** (loop gain) |
| 6 | Loss: no clDice, edge×4 BCE + 0.25 Dice | Soft clDice rewards 1-px pinholes, cuts BIoU and the loop gain | Head C (with clDice) → B0: pinholes at K1 123,741 → 1,109; BIoU 12.73 → 16.20; K4−K1 +0.07 → +0.28 (score −0.44) | **strong** (mechanism) |
| 7a | 80 epochs | The model was underfit at 40 | K2b 40 → 80 epochs: score +0.85, the largest single gain | strong (budget, not design) |
| 7b | T2: 6 supervised steps + step weights + EMA | Supervising past K4 stops drift and stabilizes the loop | K2b-e80 → T2 (s0 / s1): K4−K1 +0.41 / +0.81 → +0.70 / +0.67; K8 = K4 | weak-moderate |
| 8 | Image lr ×3 | The from-scratch image trunk is gradient-starved | T2 → imglr3 (s0, EMA): score +0.19 (within noise); K4−K1 +0.72 → +0.94; image gradient went down | weak (configuration) |
| P | State-conditioned CNN (U-Net SPADE) → **C** | Later steps stall because x and E are identical every step | U-Net SPADE 61.20 (2 seeds); + T2 + imglr3 = **C 61.25**, K4−K1 +1.06; freezing the SPADE state at step 1: −2.20 / −1.58 at K4 | moderate (CNN is in the loop; score ties imglr3) |

## H0. The loop: recurrent refinement with feedback

**Hypothesis.** Refining with feedback of the answer y_t and memory z_t improves the mask from K1 to K4, and the gain is not bought with a weaker first step.

**Evidence.**
- T2-e80: K1 60.55 → K4 61.23 (+0.69), K8 = K4. K1 itself rose +1.2 over attempt10.
- Both state paths are used (K2b, 50 rural tiles): K4 64.50 plain, 62.53 with z reset each step, 61.06 with y0 fed instead of y_t.
- Test loop checks: 7/12 (2nd submission) → 10/12 (attempt10) → 12/12 (K2b).

**Caveats.** Most of the gain is K1→K2 (+0.55 of +0.69). The one-step control (same params, `--steps 1`, B2 in outstanding_diagnostics) is done: EMA K1 59.30 vs T2-e80 K4 61.29, so the loop is worth ~2.0 at matched params; looping the one-step model past K1 hurts (K4 55.3). Full-set reset/no-feedback numbers: [k_tables.md](k_tables.md) §2.

## 1. Encoder (self-attention over one patch grid) instead of a cross-attention decoder

**Hypothesis.** x, y and z live on the same patch grid. Concatenating them into one token per patch and self-attending lets every patch reason jointly over its features, its current answer and its memory, and over its neighbours. A decoder that cross-attends from the answer to the features separates the answer from the evidence and does not learn to revise.

**Evidence.** The attempt7 decoder retrained on the attempt10 recipe (control): K4 57.73, K4−K1 −0.07 (no loop gain). attempt10: K4 59.86, K4−K1 +0.27. 4 layers equal 6 (59.91 vs 59.86), so the gain is design, not size.

**Caveats.** One seed, 40 epochs. a7 → a10 also adds RoPE and the CNN in the loop; without the CNN, attempt10 still beats the decoder by +0.66 (58.39 vs 57.73).

## 2. 2D RoPE

**Hypothesis.** Roads are defined by relative layout (continuity, direction). Relative position inside attention lets a patch relate to its neighbours the same way at every step; an absolute additive code does not.

**Evidence.** Additive position instead of RoPE: K4 −0.94 (58.92), and K4−K1 drops from +0.27 to −0.02. The loop gain disappears without RoPE, which ties RoPE to the loop story, not just the score.

**Caveats.** One seed, 40 epochs, attempt10 recipe.

## 3. Lightweight full-resolution image CNN feeding the loop (for BIoU)

**Hypothesis.** 16-px patch tokens cannot localize boundaries. A full-resolution CNN supplies pixel-level edge detail to the output head, which is what fixes BIoU.

**Evidence (two eras agree).**
- attempt10 without the CNN: −1.47, BIoU 10.55 → 9.43.
- K2b, 2 seeds: noimg BIoU 16.22 → 14.03, score −0.95; nohead −1.13; notok −0.59. The head path carries most of it.

**Caveats.** The CNN runs inside every `step()` (TA ruling: allowed inside the loop, not after it), but its output E is the same every step, since it sees only the image. So the claim is "the CNN fixes boundaries", not "the CNN is recurrent". Conditioning E on the state (concat, flat SPADE) gave no gain at 40 epochs; see P below.

## 4. Spatial memory z (16 channels at stride 4)

**Hypothesis.** z carries per-pixel state below patch size (uncertainty, what earlier steps tried) that a near-binary y cannot hold, so later steps do not undo good edits.

**Evidence.**
- Resetting z before each step costs 2.9 (attempt10) and 2.0 (K2b), on 50 rural tiles.
- Per tile (attempt10): z helps 321 tiles, hurts 59. Example urban/3868: with z reset the model adds false road on bare ground (57.2 → 39.7).
- z on the patch grid (stride 16) instead of stride 4: −0.36, so the fine resolution matters.

**Caveats.** Reset diagnostics are on 50 rural tiles until the EMA ksweep. z contracts by about half per step (memory fades toward a fixed point). "z helps most" example ids come from C2 (plain − reset at K4).

## 5. Damage of y0 at random strength (K2b)

**What is damaged, where and when (code: `train.py` training loop, `data.degrade_logits_offgrid`).**
- *What:* y0, the H0 logits handed to the refiner as its starting answer (the refiner's input only). Labels, image and ViT features are untouched, and the loss is on the model's own outputs y1..yK.
- *When:* training only, once per batch, after the random 512 crop and before step 1. Each tile is damaged with probability 0.5 (`y0_aug`); the rest start from clean y0, as at inference. Fresh damage every iteration.
- *How:* one kind per damaged tile, drawn uniformly from six structured (not Gaussian) kinds, placed off the 16-px grid: `coarse` (blur on a 32/64-px grid at a random offset), `unsure` (10-25% of the tile in blobs fades to ~0.1× confidence), `flip` (3-10% in blobs gets the wrong sign), `gaps` (2-6 discs of radius 6-20 px cut from true road and made confident non-road), `strokes` (1-3 false road polylines 3-10 px wide, off the true road), `temp` (whole tile scaled ×0.3-1.5).
- *K2b's change:* before K2b (B0) every damaged tile got the full damage. K2b blends `y0 + s·(damaged − y0)` with `s ~ U(0.25, 1)` per tile (`--damage-strength 0.25,1`), so step 1 also sees inputs that are only slightly wrong.
- *Not damaged:* the y_t fed into steps 2..K. That option exists (`--yt-aug`) but is off in K2b and in the main line after it (T2, ViT-L, imglr3). Damaging later inputs was tried twice: at full strength it was unstable (`attempt11-loop`, loss spikes), and on K2b with a cap (`k2cap3yt`, 0.25) it was stable but gave no gain.

**Hypothesis.** At inference, steps 2-4 receive inputs that are already nearly right. With full-strength damage only, step 1 practised on badly broken or clean inputs and never on "nearly right". Mild damage fills that gap, and because step() shares weights across steps, the small-correction skill learned at step 1 is used at steps 2-4, so the K1→K4 gain grows.

**Evidence (ablation E1, B0 → K2b, one-evaluator re-eval).** K4−K1 +0.42 / +0.13 → +0.52 / +0.51; loop checks 10, 9 → 11, 12 of 12; score 59.42 / 59.51 → 59.70 / 59.77.

**Caveats.** Score gain is small (+0.26); present it on the loop gain. The transfer to later steps is inferred (the damage only hits step 1), not measured directly. Flips for s1 missing.

## 6. Loss: remove soft clDice (edge×4 BCE + 0.25 Dice)

**Hypothesis.** Soft clDice's precision term rewards 1-px holes (pinholes). They inflate clDice, cut BIoU, and give the later steps nothing real to fix.

**Evidence (E3, head C → B0).** Holes at K1 123,741 → 1,109; BIoU 12.73 → 16.20; IoU +0.7; K4−K1 +0.07 → +0.28. The TA agreed the effect exists. Example: [urban/3663 zoom](cldice_pinholes/urban_3663_zoom.png).

**Cost (say it).** Fold-0 score 59.91 → 59.47 and clDice −5; test clDice −5.6 vs attempt10.

**Caveats.** Two factors changed (clDice 0.2 → 0 and Dice 1.0 → 0.25; edge weight unchanged): present as "loss recipe".

## 7. Training length and supervising past K4

Two separate hypotheses.

**7a. 80 epochs.** *Hypothesis:* the model was underfit at 40 epochs. *Evidence:* every 40-epoch run peaked at its last epoch; train loss still fell 9% from epoch 30 to 40; gradient clipping fired on < 1% of iterations. K2b → K2b-e80: +0.85, the largest single gain; K4−K1 +0.51 → +0.61. A budget choice, not a design.

**7b. T2: 6 supervised steps, step weights 1, 1, .4, 2, .3, .3, EMA.** *Hypothesis:* supervising steps 5-6 keeps the loop from drifting past K4 and stabilizes K4−K1. *Evidence (E4):* K4−K1 +0.41 / +0.81 → +0.70 / +0.67 (consistent across seeds); K8 = K4. *Caveats:* score +0.36 is mostly seed 0 (s1 +0.06); K8−K4 0.00 / −0.34 → −0.04 / −0.13 is mixed; steps and weights are bundled. Present as stability, not as a score win.

## 8. Image lr ×3 (configuration)

**Hypothesis.** The image trunk trains from scratch next to a strong frozen ViT, so it is gradient-starved early; a higher lr lets it contribute to later steps.

**Evidence (E5).** s0 EMA 61.04 → 61.23 (within noise), K4−K1 +0.72 → +0.94. Final, 2 seeds: EMA 61.25 vs T2 61.00, K4−K1 +1.09; beats T2 on both seeds.

**Caveats.** The measured image gradient went down, not up, so the stated mechanism is not confirmed. One line at most, unless s1 confirms the K4−K1 gain.

## P. State-conditioned CNN (U-Net SPADE) → presented model C

**Hypothesis.** Later steps stall because x and E are identical every step; ~10 loop mechanisms failed for this shared reason, and z contracts to a fixed point. Conditioning E on the state (p_t, uncertainty, z_t) gives each step new information.

**Evidence so far.** Flat SPADE (40 ep) lost 0.3 but had the best BIoU. unetmid (more CNN capacity) tied T2 (60.96 vs 61.00) and did not stack with it (60.42).

**Result (final, 2 seeds, EMA).** U-Net SPADE 61.20 (K4−K1 +0.85). Stacked on it: + imglr3 (A) 60.75, + T2 (B) 61.16, + T2 + imglr3 (**C**) 61.25, tying imglr3 with K4−K1 +1.06. Ablation on C: freezing the SPADE state at step 1 costs −2.20 / −1.58 at K4 and the loop goes backwards, so the CNN is inside the loop.

**Use.** C was chosen as the presented model on 12-09 (main story; slide kit section P2).

## Suggested order for the talk

H0 (the loop) → 1-2 (how tokens interact) → 3-4 (pixel-level pathways: edges and memory) → 5-6 (training signal: damage and loss) → 7 (budget and stability).
5 and 6 tie most directly to K1→K4. Everything from attempt10 (1, 2, the a10 ablations) is single-seed at 40 epochs: say so on the slide.
