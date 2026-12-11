# Architectures and training recipes: timeline (final, 2026-12-10)

One row per configuration. All runs: fold 0 (839 val tiles), H0 (K0) = 55.64 on ViT-S (58.09 on ViT-L).
Numbers come from `runs/<run>/fold0/history.csv` on the SCC, collected with
[`project_a/cli/diag/runs_table.py`](../../project_a/cli/diag/runs_table.py).

## 0. Final setup (what we present and ship)

| | Presented model: **C = LITL Refiner** (decided 12-09) | Leaderboard entries (12-09, blind, no TTA) |
|---|---|---|
| Run | **C** = U-Net SPADE + T2 + imglr3 (`attempt11-k2b-t2-unetmid-spade-imglr3-e80`, row 28) | C s0, **ViT-L T2-e80** s0 (row 22), **ViT-L + imglr3** s1 (row 25) |
| Encoder + H0 | frozen DINOv2 ViT-S/14, K0 55.64 | ViT-S (C) / ViT-L/14 with its own H0, K0 58.09 |
| Refiner | attempt11 architecture: d 256, patch 16, split tokenizer (concat, uncertainty input), spatial memory z (32 × 16 ch, stride 4), **4-layer self-attention core with 2D RoPE**, spatial head with bilinear coarse path (head C); **image CNN = mid U-Net (16,32,48,64) conditioned on the loop state (p, 4p(1−p), z) by SPADE**; total 4.29M | ViT-L runs: flat image CNN (32/64/96/128), 4.20M |
| Loss | BCE with edge weight 4 + 0.25 Dice, **no clDice** (B0) | same |
| Damage | off-grid y0 damage (p 0.5), random strength 0.25-1 (K2b) | same |
| Recursion | **T2**: 6 training steps, step weights `1,1,0.4,2,0.3,0.3`, y detached between steps; inference K = 4 | same |
| Optimizer | AdamW lr 3e-4, **image CNN ×3 (9e-4)**, wd 0.05, warmup 500, cosine, batch 8, crop 512, **80 epochs** | ViT-L: image ×1; ViT-L + imglr3: ×3 |
| Shipped weights | `refiner_ema.safetensors` (EMA 0.999, final epoch, no checkpoint selection; [EMA decision](outstanding_diagnostics.md)) | same |
| Fold 0, final EMA, 2 seeds | **61.25** (K4−K1 +1.06); SPADE state frozen at step 1: −2.20 / −1.58 at K4 | ViT-L 62.16 (+0.48), ViT-L + imglr3 62.17 (+0.38) |

C tells the loop story (large K1→K4 gain, image CNN inside the loop, matched one-step control). ViT-L scores highest but has the smallest loop gain. See the [slide kit](slide_kit/README.md), [k_tables](k_tables.md) and [TA feedback](../TAFeedbackPresentation.md).

- **Score** = 0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4, taken at the best validated epoch (val every 10 epochs, or 5 on attempt10). Two seeds are shown as `mean (s0/s1)`. Seed spread is about ±0.3-0.4.
- **IoU / clDice / BIoU** are measured at K4 on the ordinary set, as seed means.
- **Training state:** **U** = undertrained (best epoch = last epoch, K4 still rising; k2b-e80 showed 40 ep leaves about +0.8 on the table), **P** = plateaued (K4 flat over the last 10 epochs, EMA ≈ raw), **X** = unstable.
- **Status:** done / *planned* (never launched). All runs have finished.
- Flip, seam and uncertainty outputs live on the SCC in `runs/<run>/fold0/{flips,seams,unc}/`. The docs linked below summarize them.

## 1. Timeline: what changed and why

| # | Date | ID (run name) | Change vs parent | Why (paper) | Ep | State | Status | Analysis |
|---|---|---|---|---|---|---|---|---|
| 0 | ≤11/19 | attempt7 arch (`attempt10-arch7`) | cross-attention decoder (prehistory), retrained on the attempt10 recipe | control: separates design from recipe | 40 | U | done | [attempt7](attempt7.md), [a10 results "Control"](attempt10_results.md) |
| 1 | 11/20-25 | **attempt10** (`attempt10`) | encoder core (6 layers, self-attention), 2D RoPE, image CNN inside the loop, memory z; loss BCE edge×4 + Dice + 0.2 soft clDice | x, y and z share one patch grid, so concat beats cross-attention (ViT, AIAYN); image CNN for BIoU (TA ruling) | 40 | U | done, **best test entry** | [design](attempt10_design.md), [results](attempt10_results.md), [curves](attempt10_curves/), [examples](attempt10_examples/), [seams](attempt10_patch_seams.md), [pinholes](cldice_pinholes.md) |
| 1a | 11/29 | a10 ablations (`a10-l4`, `-zpatch`, `-addpos`, `-noimg`) | 4 layers; z stride 16; additive position instead of RoPE; no image CNN | interpretation | 40 | U | done | [a10 results "Ablations"](attempt10_results.md) |
| 2 | 11/25-26 | **attempt11 head C** (`attempt11`) | 4 layers, bilinear coarse head (C), off-grid y0 damage | 4 = 6 layers; remove the 16-px "seams" (later shown to be pinholes) | 40 | U | done | [design §1-3](../historical/attempt11_design.md), [results](attempt11_results.md), [examples](attempt11_examples/) |
| 2a | 11/25-26 | head D (`attempt11-overlap`) | overlapping coarse head | alternative to C | 40 | U | done, C chosen | same |
| 3 | 11/27 | `attempt11-loop` | `--yt-aug 0.5` + rising step weights | force later steps to work | 40 | **X** (loss spikes ~5e6) | done, dropped | [results "Round 2"](attempt11_results.md) |
| 4 | 11/27-29 | loss ladder R0-R2 (`bce`, `dice`, `nocl`), dice sweep (`d0`, `d05`) | drop clDice, sweep Dice | **clDice pinhole exploit** (clDice paper): soft clDice teaches 1-px holes | 40 | U | done | [pinholes](cldice_pinholes.md), [next steps "Loss ladder"](DatedDevelopmentPlans/next_steps_loss_and_iteration.md) |
| 5 | 11/30 | **B0** (`attempt11-d025`) | edge×4 BCE + 0.25 Dice, no clDice | best calibrated loss, no pinholes | 40 | U | done (baseline) | [design "Current recipe"](../historical/attempt11_design.md), [curves](attempt11_b0_curves/), [examples](attempt11_b0_examples/) |
| 6 | 11/30 | **K2b** (`b0-k2str`) | B0 + damage of random strength `0.25,1` | each step should see varied error levels | 40 | U | done, base of all later runs | [results](attempt11_results.md), [curves](attempt11_k2b_curves/), [examples](attempt11_k2b_examples/), [K2b/cap2/B0 compare](attempt11_k2b_cap2_b0_compare/) |
| 6a | 11/30 | B0 round (`cap4`, `cap2`, `gamma05`, `k2edge`, `stress`) | step-size caps, step weights, edge-shift damage, stress aug | force later-step gains | 40 | U | done, all ≤ K2b | [next steps "B0 round"](DatedDevelopmentPlans/next_steps_loss_and_iteration.md), [cap2 curves](attempt11_cap2_curves/) / [examples](attempt11_cap2_examples/) |
| 6b | 12/01 | `k2cap3`, `k2cap3yt` | K2b + cap 3 (+ yt-aug) | combine the two best | 40 | U | done, ≤ K2b | [results "On top of K2b"](attempt11_results.md) |
| 7 | 12/02 | loop round 1: K3 (`b0-k3`), `b0-noharm`, K7 (`b0-k7`) | no-grad warm-up steps; no-harm loss; late point head | TRM deep supervision ([RecursiveNetworks](../Papers/RecursiveNetworks.pdf)); PointRend ([PointRend](../Papers/PointRend.pdf), [notes](../Papers/pointrend_cascadepsp_notes.md)) | 40 | U | done, all lose | [loop plan "Round 1" + "Diagnostics" (flips)](DatedDevelopmentPlans/loop_improvement_plan.md) |
| 7a | 12/03-05 | K7e / K7el (Sam: `samc-…-k7e`, `-k7el`) | point reader early (into tokens) / both | read uncertain pixels before the core | 40 | U | done, lose; diags queued | [loop plan "K7 placement"](DatedDevelopmentPlans/loop_improvement_plan.md) |
| 8 | 12/03 | image cond: `b0-cnncat`, `b0-spade` | CNN sees [p, 4p(1-p), z] by concat / SPADE γ,β | the CNN saw only the image, so E was identical every step ([FiLM](../Papers/FiLM.pdf), [SPADE](../Papers/SPADE.pdf)) | 40 | U | done, ≤ K2b (SPADE best BIoU) | [image CNN focus "Results"](DatedDevelopmentPlans/image_cnn_focus.md) |
| 8a | 12/04 | CNN ablation: `b0-notok`, `-nohead`, `-noimg` | CNN → tokens only / head only / none | where the CNN helps | 40 | U | done | [image CNN focus "Ablation"](DatedDevelopmentPlans/image_cnn_focus.md) |
| 9 | 12/05 | A1 = **attempt12** (`attempt12`, `-unet`) | carry core tokens h between steps (zero-init) | tokens are discarded each step (Huginn, TRM; [RecurrentProcessing](../Papers/RecurrentProcessing.pdf)) | 40 | U; unet unsettled | done, dropped | [loop review "attempt12"](DatedDevelopmentPlans/loop_architecture_review.md), [unet curves](attempt12_unet_curves/), [s1](attempt12_unet_s1_curves/) |
| 10 | 12/05 | T2 (`k2b-t2`) | 6 train steps, weights `1,1,0.4,2,0.3,0.3` + EMA 0.999 | train past K4 so K8 ≥ K4 ([TrainedLoopModelsDoneRight I/II](../Papers/TrainedLoopModelsDoneRightII.pdf)); EMA from TRM | 40 | U | done | [loop review §3](DatedDevelopmentPlans/loop_architecture_review.md) |
| 10a | 12/05 | B1 full U-Net (`k2b-unet`) | U-Net image trunk (+908k) | more image context for BIoU | 40 | U | done | [loop review](DatedDevelopmentPlans/loop_architecture_review.md) (no curve gallery) |
| 11 | 12/05-06 | **K2b-e80** (`k2b-e80`) | 80 epochs | K2b still improving at ep 40 | 80 | P | done | [training horizon](../historical/training_horizon_notes.md), [curves](attempt11_k2b_e80_curves/), [s1](attempt11_k2b_e80_s1_curves/) |
| 12 | 12/05-06 | **T2-e80** (`k2b-t2-e80`) | T2 at 80 epochs | | 80 | P | done, **ViT-S base of the presented model** (recursion recipe set to T2 on 12-06) | [curves](attempt11_k2b_t2_e80_curves/), [s1](attempt11_k2b_t2_e80_s1_curves/) |
| 13 | 12/05-06 | unetmid-e80 (`k2b-unetmid-e80`) | mid U-Net trunk (16,32,48,64; 228k) at 80 ep | U-Net context at lower cost | 80 | P (raw dips mid-run: use EMA) | done, ≈ T2-e80; best K2→K4 and BIoU; deletes some thin roads at K1 | [curves](attempt11_k2b_unetmid_e80_curves/), [s1](attempt11_k2b_unetmid_e80_s1_curves/), [examples](attempt11_k2b_unetmid_e80_examples/), [vs T2 / K2b-e80](compare_e80_t2_k2b_unetmid/) |
| 14 | 12/06 | no-detach (`k2b-nodetach`) | gradient flows through y between steps | detach_y was never ablated; TRM full backprop >> 1-step | 40 | U | done, not a win; diags queued | [recursion gaps](DatedDevelopmentPlans/recursion_gaps.md) |
| 15 | 12/06 | C0 (inference only, on K2b s0) | freeze confident pixels after step 1 | MaskGIT / mask-predict ([MaskPredict](../Papers/MaskPredict_Diffusion.pdf), [SegRefiner](../Papers/SegRefiner_Diffusion.pdf)): K2b churns | – | – | done: neutral at K4 | [confidence-ordered refinement "C0"](DatedDevelopmentPlans/confidence_ordered_refinement.md) |
| 16 | 12/06 | attempt13 A (`attempt13-c12t4`) | commit memory c (τ = 4) in training + EMA | gain must come from training (C0), Diffusion style confident pixels converge and help unconfident | 40 | U | done, **loses** (~97% committed after step 1) | [confidence-ordered refinement](DatedDevelopmentPlans/confidence_ordered_refinement.md) |
| 16a | 12/06 | attempt13 B (`attempt13-c12t4-nodetach`) | A + no-detach | | 40 | U | done, loses (≤ no-detach) | same |
| 17 | 12/06-07 | T2 + unetmid-e80 (`k2b-t2-unetmid-e80`, was P1) | T2-e80 + mid U-Net trunk | unetmid has the best K2→K4 (+0.25); T2 stops drift past K4 | 80 | P | done (s0), **loses**, s1 cancelled: the two changes do not stack (both act on K1; later steps generalize less with the U-Net trunk) | [next round](DatedDevelopmentPlans/next_round_plan.md) |
| 18 | 12/06-07 | skeleton recall (`k2b-t2-skrec-e80`, was P1c / P7 d) | T2-e80 + `--skel-recall-weight 0.1` | the test gap is clDice; skeleton recall cannot be gamed by pinholes | 80 | P | done (s0), **loses** (−0.7, clDice lower too), s1 cancelled | [next round](DatedDevelopmentPlans/next_round_plan.md) |
| 19 | 12/06-07 | R3 error maps (`k2b-t2-maps`, was P1d) | T2 + `maps.use` (skeleton/endpoint/gap maps of y as inputs) | each step gets a different input; aims at breaks | 40 (screen) | U | done (s0), **loses**: K1 = T2, later steps add 0.00 (T2 +0.5); s1 cancelled at ep19 | [next round](DatedDevelopmentPlans/next_round_plan.md), [loop review §5](DatedDevelopmentPlans/loop_architecture_review.md) |
| 20 | 12/06-08 | **image lr ×3** (`k2b-t2-imglr3-e80`, was P1b) | T2-e80 + `--image-lr-mult 3` (image CNN at 9e-4) | the image CNN starts gradient-starved; its head path carries its value | 80 | P | done, 2 seeds: **EMA 61.25, beats T2 on both seeds, K4−K1 +1.09**; ViT-S reference model | [next round](DatedDevelopmentPlans/next_round_plan.md), [outstanding diags E5](outstanding_diagnostics.md) |
| 21 | 12/06 | DINOv2 B/14 and L/14 + H0 (H0 only, was P5) | encoder size curve S→B→L | H0 sets the floor for everything | – | – | done: K0 S 55.64, B 57.18, **L 58.09** | [next round §4](DatedDevelopmentPlans/next_round_plan.md) |
| 22 | 12/06-07 | **ViT-L T2-e80** (`k2b-t2-vitl-e80`, was P5a) | T2-e80 recipe, `--encoder dinov2_vitl14` + ViT-L H0 | H0 +2.45 over ViT-S; does the refiner gain hold on a stronger base? | 80 | s0 U (best = ep80), s1 P | done, 2 seeds: **EMA 62.16**, leaderboard entry (s0). Loop gain smallest (K4−K1 +0.4); holes fall over steps (647→524; T2 rises 1098→1443) | [k_tables](k_tables.md), [curves](attempt11_k2b_t2_vitl_e80_curves/), [s1](attempt11_k2b_t2_vitl_e80_s1_curves/) |
| 23 | 12/07 | **one-step control** (`k2b-onestep-e80`) | K2b recipe with `steps=1` (same 4.03M model, trained for one pass only) | handout control: is it the loop or a good one-pass refiner? | 80 | P | done: K1 59.30 (EMA) vs T2-e80 K4 61.29 → **the loop is worth ~2.0** at matched params; looping it past K1 degrades (K4 55.3) | [final priorities Q1](final_priorities.md), [outstanding diags B2](outstanding_diagnostics.md) |
| 24 | 12/07 | U-Net SPADE (`k2b-unetmid-spade-e80`) | unetmid-e80 + `image.cond=spade` on the U-Net trunk (4.29M) | flat-trunk SPADE had the best BIoU; a deeper normalized trunk should use the mask better | 80 | P | done, 2 seeds: EMA 61.20 (61.47/60.93), K4−K1 +0.85, K8 drifts −0.34; base of rows 26-28 | [curves](attempt11_k2b_unetmid_spade_e80_curves/), [s1](attempt11_k2b_unetmid_spade_e80_s1_curves/), [stacked runs handoff](stacked_spade_runs_handoff.md) |
| 25 | 12/07 | **ViT-L + imglr3** (`k2b-t2-vitl-imglr3-e80`) | ViT-L T2-e80 + `--image-lr-mult 3` | imglr3 was the only image-side change that beat T2 on ViT-S; ViT-L has the weakest loop gain | 80 | P | done, 2 seeds: EMA 62.17 (61.91/62.43) = ViT-L, does not stack; leaderboard entry (s1, best single run) | [curves](attempt11_k2b_t2_vitl_imglr3_e80_curves/), [outstanding diags §F-G](outstanding_diagnostics.md) |
| 26 | 12/08-09 | stacked A (`samc-…-unetmid-spade-imglr3-e80`) | U-Net SPADE + `--image-lr-mult 3` | do imglr3 and T2 stack on U-Net SPADE? | 80 | P | done, 2 seeds: EMA 60.75, **loses** | [stacked runs handoff](stacked_spade_runs_handoff.md) |
| 27 | 12/08-09 | stacked B (`tant1-…-t2-unetmid-spade-e80`) | U-Net SPADE + T2 | same | 80 | P | done, 2 seeds: EMA 61.16, ≈ U-Net SPADE | same |
| 28 | 12/08-09 | **C = LITL Refiner** (`fdzeolla-…-t2-unetmid-spade-imglr3-e80`) | U-Net SPADE + T2 + imglr3 | both | 80 | P | done, 2 seeds: **EMA 61.25, ties imglr3, K4−K1 +1.06; PRESENTED MODEL** (12-09). SPADE ablation: state frozen at step 1 −2.20 / −1.58 at K4 | [curves](attempt11_k2b_t2_unetmid_spade_imglr3_e80_curves/), [s1](attempt11_k2b_t2_unetmid_spade_imglr3_e80_s1_curves/), [examples](attempt11_spade_t2lr3_e80_ema_examples/), [picks](attempt11_spade_t2lr3_e80_ema_picks/), [SPADE ablation](c_spade_ablation_panels/), [slide kit P2](slide_kit/README.md) |
| P2 | – | *K2b + `--step-weights 1,1,0.4,2`* | 4 train steps, T2's step weights | isolates T2's weight cut from its 6 steps | 80 | | *dropped (no time)* | [loop review](DatedDevelopmentPlans/loop_architecture_review.md) |
| P3 | – | *6 core layers* (`core.layers=6`, 4.74M) | capacity at 80 ep | "4 = 6" was measured at 40 ep on the old loss | 80 | | *dropped (no time)* | [training horizon](../historical/training_horizon_notes.md) |
| P4 | – | *final-recipe ablations* | E1 damage (B0→K2b), E2 image CNN paths, RoPE, layers | interpretation; the talk uses existing 40-ep runs instead | 80 | | *not run*; ablation picks in [outstanding diags §E](outstanding_diagnostics.md) | [training horizon §3](../historical/training_horizon_notes.md) |
| P6 | – | *C3 / option 4 glimpses* | loss on uncommitted pixels; glimpses + visited z | only if attempt13 A had won; loop-specific CNN input | 40 | | *dropped* (attempt13 lost) | [confidence-ordered refinement](DatedDevelopmentPlans/confidence_ordered_refinement.md), [image CNN focus "option 4"](DatedDevelopmentPlans/image_cnn_focus.md) |
| P7 | – | *other loss changes on T2-e80* | (a) hole-proof clDice `--cldice-mode recall`, (b) soft BIoU, (c) boundary loss (distance-weighted BCE / CascadePSP Sobel) | test gap vs attempt10 is almost all clDice (−5.6) | 80 | | *not run*; (d) skeleton recall ran as row 18 and lost | [next steps "Track L"](DatedDevelopmentPlans/next_steps_loss_and_iteration.md), [pinholes](cldice_pinholes.md) |
| P8 | – | *ViT-L one-step control* | row 23 on ViT-L | 2×2 encoder × loop (does the loop's value depend on the encoder?) | 80 | | *not run* (C, a ViT-S model, was presented) | [final priorities Q2](final_priorities.md) |

## 2. Metrics (fold 0, best epoch)

attempt10-era runs logged no stress set, so their score column shows K4 only; attempt10's leaderboard-style estimate was 59.66.

| # | ID | Score | K1 | K2 | K4 | K4−K1 | IoU | clDice | BIoU | Stress K4 | EMA score | Test (LB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | attempt7 arch | (K4) 57.73 | 57.80 | 57.76 | 57.73 | −0.07 | 63.38 | 80.74 | 9.08 | – | – | |
| 1 | **attempt10** | (K4) 59.86 | 59.59 | 59.84 | 59.86 | +0.27 | 65.90 | 82.66* | 10.55 | – | – | **46.16** (rank 2) |
| 1a | a10 4 layers | (K4) 59.91 | 59.85 | 59.93 | 59.91 | +0.06 | 66.09 | 82.24* | 10.96 | – | – | |
| 1a | a10 z stride 16 | (K4) 59.50 | 59.30 | 59.55 | 59.50 | +0.20 | 65.43 | 81.95* | 11.00 | – | – | |
| 1a | a10 additive pos | (K4) 58.92 | 58.94 | 59.00 | 58.92 | −0.02 | 65.02 | 81.45* | 9.91 | – | – | |
| 1a | a10 no image CNN | (K4) 58.39 | 58.36 | 58.42 | 58.39 | +0.03 | 64.48 | 80.89* | 9.43 | – | – | |
| 2 | attempt11 head C | 59.91 (60.12/59.70) | 59.99 | 60.09 | 60.06 | +0.07 | 66.33 | 81.16* | 12.73 | 59.34 | – | |
| 2a | head D | 59.36 (59.86/58.87) | 59.42 | 59.53 | 59.56 | +0.14 | 65.91 | 81.94* | 10.12 | 58.75 | – | |
| 3 | attempt11-loop | 58.66 (58.28/59.04) | 58.78 | 58.81 | 58.77 | −0.01 | 64.60 | 80.27* | 11.96 | 58.16 | – | |
| 4 | R0 BCE only | 58.41 (58.90/57.92) | 57.81 | 58.58 | 58.80 | +0.99 | 66.70 | 74.95 | 14.86 | 58.03 | – | |
| 4 | R1 BCE + Dice | 58.01 (58.09/57.92) | 58.19 | 58.15 | 58.16 | −0.03 | 65.55 | 74.86 | 14.61 | 57.37 | – | |
| 4 | R2 edge4 + Dice 1 | 58.88 (58.83/58.94) | 59.02 | 59.09 | 59.03 | +0.02 | 66.50 | 75.68 | 15.41 | 58.26 | – | |
| 4 | dice 0 | 58.44 (58.26/58.62) | 57.99 | 58.70 | 58.76 | +0.77 | 66.01 | 75.11 | 16.11 | 57.99 | – | |
| 4 | dice 0.5 | 59.22 (59.28/59.16) | 59.20 | 59.41 | 59.39 | +0.19 | 66.98 | 75.91 | 15.64 | 58.69 | – | |
| 5 | **B0** (dice 0.25) | 59.47 (59.42/59.51) | 59.35 | 59.64 | 59.62 | +0.28 | 67.03 | 76.22 | 16.23 | 59.08 | – | |
| 6 | **K2b** | 59.73 (59.70/59.77) | 59.48 | 59.86 | 59.99 | +0.51 | 67.55 | 76.57 | 16.22 | 59.36 | – | 44.21 (s1, rank 4) |
| 6a | cap4 | 59.58 (59.69/59.47) | 59.24 | 59.74 | 59.84 | +0.60 | 67.18 | 76.56 | 16.41 | 59.27 | – | |
| 6a | cap2 | 59.48 (59.39/59.56) | 58.64 | 59.67 | 59.93 | +1.29 | 67.17 | 76.74 | 16.61 | 59.20 | – | |
| 6a | gamma05 | 59.36 (59.66/59.07) | 59.08 | 59.53 | 59.54 | +0.46 | 67.09 | 75.89 | 16.16 | 59.12 | – | |
| 6a | K2a edge-shift | 59.24 (59.31/59.17) | 58.89 | 59.38 | 59.46 | +0.57 | 66.83 | 76.03 | 16.17 | 58.99 | – | |
| 6a | L4 stress aug | 59.22 (58.79/59.65) | 59.09 | 59.34 | 59.31 | +0.22 | 66.59 | 76.03 | 16.05 | 59.03 | – | |
| 6b | k2cap3 | 59.59 (59.52/59.65) | 59.16 | 59.75 | 59.82 | +0.66 | 67.10 | 76.63 | 16.39 | 59.39 | – | |
| 6b | k2cap3yt | 59.53 (59.55/59.51) | 59.18 | 59.86 | 59.74 | +0.56 | 67.23 | 76.22 | 16.33 | 59.12 | – | |
| 7 | K3 warm-up | 57.95 (57.55/58.36) | 57.92 | 58.21 | 58.08 | +0.16 | 65.78 | 73.95 | 15.05 | 57.48 | – | |
| 7 | no-harm | 58.56 (58.71/58.42) | 58.67 | 58.70 | 58.69 | +0.02 | 66.32 | 75.34 | 14.64 | 58.08 | – | |
| 7 | K7 late | 58.77 (58.89/58.66) | 59.09 | 59.06 | 58.76 | −0.33 | 66.72 | 74.53 | 15.18 | 58.21 | – | |
| 7a | K7e early | 58.76 (58.52/59.00) | 58.47 | 58.97 | 59.00 | +0.53 | 66.73 | 75.16 | 15.45 | 58.34 | – | |
| 7a | K7el both | 58.47 (58.68/58.25) | 58.50 | 58.83 | 58.61 | +0.11 | 66.04 | 75.03 | 15.39 | 57.77 | – | |
| 8 | cnncat | 59.47 (59.73/59.20) | 59.25 | 59.54 | 59.66 | +0.41 | 67.16 | 76.28 | 15.98 | 59.20 | – | |
| 8 | SPADE | 59.43 (59.45/59.41) | 59.27 | 59.57 | 59.66 | +0.39 | 66.86 | 76.35 | 16.58 | 59.00 | – | |
| 8a | notok | 59.15 (59.25/59.05) | 59.21 | 59.28 | 59.29 | +0.08 | 66.94 | 75.49 | 15.86 | 58.68 | – | |
| 8a | nohead | 58.60 (58.73/58.48) | 58.59 | 58.80 | 58.80 | +0.20 | 66.64 | 75.39 | 14.27 | 58.02 | – | |
| 8a | noimg | 58.78 (58.36/59.21) | 58.53 | 58.89 | 58.95 | +0.41 | 66.91 | 75.62 | 14.02 | 58.61 | – | |
| 9 | attempt12 (A1) | 59.03 (59.40/58.67) | 58.91 | 59.22 | 59.23 | +0.32 | 66.75 | 75.62 | 15.89 | 58.57 | – | |
| 9 | attempt12 + U-Net | 58.78 (58.53/59.02) | 58.62 | 58.98 | 58.95 | +0.33 | 66.53 | 75.11 | 15.79 | 58.37 | 59.13 | |
| 10 | T2 (40 ep) | 59.83 (59.55/60.10) | 59.61 | 59.98 | 60.02 | +0.42 | 67.45 | 76.72 | 16.41 | 59.50 | 60.00 | |
| 10a | B1 full U-Net | 59.33 (59.47/59.19) | 59.20 | 59.51 | 59.52 | +0.32 | 66.94 | 76.00 | 16.27 | 58.91 | 59.28 | |
| 11 | **K2b-e80** | 60.58 (60.31/60.84) | 60.22 | 60.72 | 60.83 | +0.61 | 68.20 | 77.53 | 17.33 | 60.27 | 60.58 | |
| 12 | **T2-e80** | 60.94 (60.98/60.90) | 60.55 | 61.10 | 61.23 | +0.69 | 68.74 | 77.80 | 17.61 | 60.61 | 61.00 | |
| 13 | unetmid-e80 | 60.96 (60.69/61.22) | 60.54 | 61.11 | 61.32 | +0.78 | 68.84 | 77.87 | 17.71 | 60.50 | 60.91 | |
| 14 | no-detach | 59.59 (59.93/59.24) | 59.21 | 59.80 | 59.84 | +0.64 | 67.32 | 76.44 | 16.26 | 59.24 | 59.66 | |
| 15 | C0 freeze τ 4 (K2b s0) | 59.69 (free 59.70) | | | | | | | | | | |
| 16 | attempt13 A | 58.83 (58.97/58.68) | 58.70 | 59.03 | 59.05 | +0.35 | 66.54 | 75.39 | 15.81 | 58.32 | 58.93 | |
| 16a | attempt13 B | 59.32 (59.29/59.35) | 58.80 | 59.54 | 59.63 | +0.83 | 67.13 | 76.28 | 15.91 | 59.02 | 59.30 | |
| 17 | T2 + unetmid (s0) | 60.42 | 60.07 | 60.56 | 60.70 | +0.63 | 67.94 | 77.50 | 17.37 | 60.08 | 60.51 | |
| 18 | skeleton recall (s0) | 60.30 | 60.20 | 60.49 | 60.42 | +0.22 | 68.23 | 76.43 | 16.90 | 59.98 | 59.86 | |
| 19 | R3 maps (s0, 40 ep; vs row 10) | 59.48 | 59.70 | 59.68 | 59.70 | +0.00 | 67.14 | 76.45 | 15.99 | 58.64 | 59.36 | |
| 20 | **T2 + imglr3** | 61.28 (61.28/61.28) | 60.64 | 61.37 | 61.63 | +0.99 | 69.13 | 78.31 | 17.87 | 61.12 | 61.28 | |
| 22 | **ViT-L T2-e80** (K0 58.09) | **62.05** (62.15/61.95) | 61.77 | 62.20 | 62.27 | +0.51 | 69.84 | 79.03 | 18.20 | 61.73 | 62.16 | entry 12-09 (s0) |
| 23 | one-step control | (K1) 59.35 | 59.35 | 58.04 | 55.32 | −4.03 | 63.76‡ | 69.13‡ | 13.50‡ | 54.63 | 56.53 | |
| 24 | U-Net SPADE | 61.14 (61.40/60.88) | 60.63 | 61.22 | 61.47 | +0.84 | 68.91 | 78.28 | 17.70 | 60.89 | 61.20 | |
| 25 | **ViT-L + imglr3** (K0 58.09) | **62.09** (61.89/62.28) | 61.98 | 62.29 | 62.30 | +0.32 | 69.85 | 79.10 | 18.24 | 61.55 | 62.16 | entry 12-09 (s1) |
| 26 | stacked A: SPADE + imglr3 | 60.73 (60.74/60.73) | 60.30 | 60.84 | 61.13 | +0.83 | 68.57 | 77.89 | 17.39 | 60.29 | 60.75 | |
| 27 | stacked B: SPADE + T2 | 61.17 (61.27/61.07) | 60.78 | 61.36 | 61.48 | +0.70 | 68.97 | 78.32 | 17.46 | 60.78 | 61.16 | |
| 28 | **C: SPADE + T2 + imglr3** | **61.25** (61.24/61.25) | 60.67 | 61.33 | 61.62 | +0.95 | 69.18 | 78.32 | 17.65 | 61.01 | 61.25 | entry 12-09 (s0) |

\* clDice inflated by pinholes (the soft clDice loss was on). Compare only runs from row 4 onward, where it is off.
‡ The one-step model is trained for one pass, so its output is K1; looping it further makes it worse. Its K1 IoU / clDice / BIoU (EMA) are 66.94 / 75.50 / 15.89.

Leaderboard detail: attempt10 has test IoU 49.62, clDice 66.57, BIoU 7.47 and 10/12 loop checks. K2b s1 has 48.93, 60.93, 8.47 and 12/12. The gap is almost all clDice ([leaderboard screenshot](LeaderboardAsOfAttempt11K2b.png)).

## 2b. Shipped weights: final-epoch EMA (80-epoch runs)

We present and submit `refiner_ema` at the final epoch, so these are the numbers to quote. On every ViT-S run the final EMA is within ±0.06 of the best raw epoch (column "Score" above).

| ID | Epoch | Score | K1 | K2 | K4 | K4−K1 | IoU | clDice | BIoU | Stress K4 |
|---|---|---|---|---|---|---|---|---|---|---|
| K2b-e80 | 80/80 | 60.59 (60.35/60.83) | 60.19 | 60.73 | 60.88 | +0.69 | 68.24 | 77.61 | 17.38 | 60.29 |
| **T2-e80** | 80/80 | **61.00** (61.04/60.95) | 60.57 | 61.17 | 61.29 | +0.72 | 68.82 | 77.84 | 17.62 | 60.67 |
| unetmid-e80 | 80/80 | 60.91 (60.63/61.19) | 60.41 | 61.01 | 61.24 | +0.83 | 68.73 | 77.83 | 17.64 | 60.64 |
| T2 + unetmid | 80 | 60.54 | 60.21 | 60.65 | 60.80 | +0.59 | 68.07 | 77.61 | 17.42 | 60.23 |
| skeleton recall | 80 | 60.14 | 59.84 | 60.34 | 60.34 | +0.50 | 67.88 | 76.42 | 17.37 | 59.85 |
| **T2 + imglr3** | 80/80 | **61.25** (61.23/61.28) | 60.56 | 61.35 | 61.65 | **+1.09** | 69.15 | 78.38 | 17.81 | 61.07 |
| **ViT-L T2-e80** | 80/80 | **62.16** (62.18/62.13) | 61.90 | 62.31 | 62.38 | +0.48 | 69.98 | 79.15 | 18.24 | 61.80 |
| **ViT-L + imglr3** | 80/80 | **62.17** (61.91/62.43) | 62.04 | 62.34 | 62.42 | +0.38 | 70.03 | 79.13 | 18.32 | 61.62 |
| U-Net SPADE | 80/80 | 61.20 (61.47/60.93) | 60.70 | 61.28 | 61.55 | +0.85 | 68.95 | 78.38 | 17.81 | 60.92 |
| stacked A: SPADE + imglr3 | 80/80 | 60.75 (60.91/60.60) | 60.33 | 60.87 | 61.17 | +0.84 | 68.58 | 77.96 | 17.48 | 60.22 |
| stacked B: SPADE + T2 | 80/80 | 61.16 (61.27/61.04) | 60.76 | 61.34 | 61.47 | +0.71 | 68.94 | 78.27 | 17.60 | 60.74 |
| **C: SPADE + T2 + imglr3 (presented)** | 80/80 | **61.25** (61.27/61.23) | 60.60 | 61.33 | 61.66 | **+1.06** | 69.23 | 78.38 | 17.67 | 60.99 |
| one-step control | 80 | (K1) 59.30 | 59.30 | 57.99 | 55.34 | – | 66.94‡ | 75.50‡ | 15.89‡ | 54.65 |

## 3. Reading

- **Training length mattered more than any architecture change.** Every 40-ep run peaks at its last epoch. K2b → K2b-e80 adds +0.84, more than any single change at 40 ep. Treat all 40-ep comparisons as screening only.
- **Loop goal (K4−K1 clearly > +0.5 with K1 held): met at 80 epochs, modestly.** Final EMA K4−K1 (2 seeds): T2-e80 +0.72, unetmid-e80 +0.83, U-Net SPADE +0.85, C +1.06, T2 + imglr3 +1.09. At 40 epochs, runs that grew K4−K1 (BCE only, cap2, dice 0) paid for it in K1.
- **One-step control (row 23): the loop is worth about 2.0 points at matched parameters.** The same 4.03M model trained for one pass reaches K1 59.30 vs T2-e80 K4 61.29 (EMA). About 1.3 of that is a better first pass (T2's K1 is 60.57), and about 0.7 comes from steps 2-4. Looping the one-step model past K1 hurts (K4 55.3), so the later steps only help when they are trained.
- **Encoder (rows 21-22):** ViT-L lifts H0 by +2.45 (K0 58.09) and the final model by +1.2 (EMA 62.16 vs 61.00). The refiner gain over H0 shrinks (K4−K0 +4.3 vs +5.6), and so does the loop gain (+0.48 vs +0.72). Holes fall over the steps on ViT-L (647→524) but rise on T2 (1098→1443). ViT-L models are two of the three leaderboard entries; C (ViT-S) is presented for the loop story.
- **Per metric:** dropping clDice traded about 5 clDice for +4-6 BIoU and +1 IoU on fold 0. The pinholes are removed but test clDice drops (−5.6). BIoU climbs steadily: 10.6 (A10) → 16.2 (K2b) → 17.6 (T2-e80) → 17.8 (imglr3) → 18.2 (ViT-L). Skeleton recall (row 18) did not recover clDice.
- **Image CNN:** removing it costs about 1 point (both eras). The head path carries most of it (nohead ≈ noimg, BIoU −2). Conditioning it on p (concat/SPADE) gives no gain at 40 ep. At 80 ep, a 3× image lr beats T2 on both seeds (61.25 vs 61.00 EMA). A flat-SPADE U-Net trunk does not stack with T2 (row 17); U-Net SPADE reaches 61.20, and with T2 + imglr3 (C, row 28) ties imglr3 at 61.25 while its CNN is shown to be in the loop (freezing the SPADE state costs −2.20 / −1.58 at K4).
- **The 12-06/07 round on the T2-e80 base:** T2 + unetmid, skeleton recall and R3 error maps all lost and were stopped after seed 0. imglr3 and ViT-L were the only wins, and their combination (row 25, 62.17) does not stack beyond ViT-L (62.16).
- **Diagnostics:** K2b churns late (fixes ≈ breaks at K2→K4, K8 < K4). K2b-e80 settles into a fixed point after step 3. T2-e80 keeps K8 = K4. Hole counts K1/K4: H0 41, B0 1115/1549, K2b 915/1637, cap2 959/982. Sources: [loop plan "Diagnostics"](DatedDevelopmentPlans/loop_improvement_plan.md), [loop review](DatedDevelopmentPlans/loop_architecture_review.md), [pinholes](cldice_pinholes.md).
- **Fold 0 does not predict test rank across loss recipes** (K2b ≈ attempt10 on fold 0, −2 on test). Weigh clDice explicitly before submitting a candidate.

## 4. Final status (2026-12-10)

- All trainings and EMA diagnostics are finished (ViT-L + imglr3 has no EMA K-sweep). Presented model: C (row 28). Leaderboard entries submitted 12-09: C s0, ViT-L s0, ViT-L + imglr3 s1.
- Rows 20-28 of table 2 refreshed on 12-10 with `runs_table.py` (local mirror of `runs/`); table 2b final-EMA rows taken from [k_tables.md](k_tables.md).
