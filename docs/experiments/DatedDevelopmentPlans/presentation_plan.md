# Presentation plan: what works and why (as of 2026-12-07 ~09:30)

> **Historical: dated plan.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../../README.md) and [architecture_timeline.md](../architecture_timeline.md).


Format: research style. For each step: baseline → change → gain → explanatory example.
All numbers are fold 0 (839 val tiles). Score = .2 K1 + .2 K2 + .4 K4 + .2 stress K4, as a 2-seed mean unless noted.
Seed spread is about ±0.3-0.4, so call any gain under ~0.4 "within noise" on the slide.
Sources: [architecture_timeline.md](../architecture_timeline.md) and `diag/runs_table.py` (rerun today on the SCC).

## 1. Storyline: one slide per step

| # | Step (baseline → change) | Gain | Why it works (evidence we have) | Example we have | Gap |
|---|---|---|---|---|---|
| 0 | **Task and baseline.** Frozen DINOv2 ViT-S + linear H0 = K0 | K0 **55.64** | – | [H0 column in any gallery](../attempt11_k2b_t2_e80_examples/) | – |
| 1 | **Loop design.** Cross-attention decoder (attempt7) → encoder core on one shared patch grid (x, y, z concat) + 2D RoPE + image CNN inside the loop (attempt10) | K4 57.73 → **59.86** (+2.1), same recipe (control) | Ablations (a10, 1 seed): additive pos instead of RoPE −0.94, no image CNN −1.47, 4 layers = 6. Image CNN confirmed on K2b (2 seeds): −0.95, and the head path carries it (no head −1.13, BIoU −2) | [attempt10 examples](../attempt10_examples/), [architecture svg](../slide_kit/attempt11_architecture.svg), [transformer core](../../transformer_core.png) | a7 vs a10 same-image panel; one consistent metric (a7/a10 have K4 only, no stress) |
| 2 | **Output head.** Patch-wise coarse head → bilinear head C, 4 layers | K4 59.86 → 60.06 (noise level); BIoU 10.6 → 12.7 | removes the 16-px block artifacts | [patch seams](../attempt10_patch_seams.md), [attempt11 examples](../attempt11_examples/) | fold into step 1 or 3; not its own slide |
| 3 | **Loss: the clDice pinhole exploit.** Soft clDice → edge×4 BCE + 0.25 Dice (B0) | IoU +0.7, **BIoU 12.7 → 16.2**, holes gone; score 59.91 → 59.47, fold-0 clDice −5 | soft clDice's precision term teaches 1-px holes that inflate clDice (TA agreed the effect exists). Dice sweep shows 0.25 is the optimum | [pinhole zoom urban/3663](../cldice_pinholes/urban_3663_zoom.png), [pinholes doc](../cldice_pinholes.md), [B0 examples](../attempt11_b0_examples/) | **honest cost:** test clDice −5.6 vs attempt10 ([leaderboard](../LeaderboardAsOfAttempt11K2b.png)). This is the best "insight" slide |
| 4 | **Training signal for the loop.** Random-strength damage of y0 (K2b) | 59.47 → **59.73** (+0.26, both seeds up); K4−K1 +0.28 → +0.51 | each step sees varied error levels | [K2b/cap2/B0 compare](../attempt11_k2b_cap2_b0_compare/) | small; one line, not a slide |
| 5 | **Training length.** 40 → 80 epochs | 59.73 → **60.58** (+0.85, largest single gain) | every 40-ep run peaked at its last epoch | [K2b-e80 curves](../attempt11_k2b_e80_curves/) | a 40 vs 80 overlay chart |
| 6 | **Recursion recipe T2.** 6 train steps, weights 1,1,.4,2,.3,.3, EMA | 60.58 → **60.94** (+0.36, mostly seed 0) | flips: K8 = K4 (no drift past K4); T2-e80 s1 is the only run whose holes go down over the loop (1056 → 900) | [T2-e80 examples](../attempt11_k2b_t2_e80_examples/), [vs K2b-e80 / unetmid](../compare_e80_t2_k2b_unetmid/) | present as stability, not score |
| 7 | **Bigger encoder.** DINOv2 ViT-S → ViT-L (same refiner recipe) | H0 55.64 → 58.09; refiner s0 at ep50: 60.99 raw / **61.75 EMA** (best ever) | refiner gain shrinks on a stronger base (K4−K0 +3.0 vs +5.6): part of what the loop fixed, the encoder now fixes | none yet | **pending:** s0 ends ~13:00, s1 not started; no galleries or diags yet |
| 8 | **What the loop does** (analysis slide) | K0→K1 +4.9, K1→K4 +0.7 | flips: real refinement is at K1→K2, K2→K4 nets tens of ppm; no-feedback diag (y0 fed every step) drops K4 by ~2-11 points depending on the run (K2b ~3; 50 rural tiles), so later steps do use their own output; 37% of K1 errors are confidently wrong and never revisited | flips table in results_since_loop_round1 §3 (file not in the repo), "late" category in galleries | per-step chart (K0/K1/K2/K4/K8 per milestone) |
| 9 | **What did not work** (one table) | – | ten loop mechanisms (TRM warm-up, no-harm, PointRend K7, FiLM/SPADE CNN conditioning, carry tokens, no-detach, MaskGIT commit, U-Net trunk combo, skeleton recall) all ≤ base; common reason: later steps re-read the same x and E and z contracts to a fixed point | [timeline rows 7-16, P1, P1c](../architecture_timeline.md) | – |
| 10 | **Fold 0 vs test** | attempt10 46.16 (rank 2), K2b 44.21 (rank 4) | fold-0 equal, test −2, almost all clDice; K2b wins BIoU and 12/12 loop checks | [leaderboard](../LeaderboardAsOfAttempt11K2b.png) | no test number for T2-e80 or ViT-L |

### The chain with local names and the recursive gain (K1 → K4)

Run folders are `runs/fdzeolla-<run>/fold0`. The score at attempt10 and earlier is K4 only, since no stress set was logged then.

| Step | Local name (run) | Change vs previous | Score | K1 | K2 | K4 | **K4−K1** |
|---|---|---|---|---|---|---|---|
| Baseline | **H0** (`h0/dinov2_vits14_oof`) | frozen DINOv2 ViT-S + linear head, single pass | K0 55.64 | – | – | – | – |
| 0 | **attempt7 decoder** (`attempt10-arch7`) | cross-attention decoder, retrained on the attempt10 recipe (control) | (K4) 57.73 | 57.80 | 57.76 | 57.73 | **−0.07** |
| 1 | **attempt10** (`attempt10`) | self-attention **encoder** (x, y, z concat on one patch grid), 2D RoPE, image CNN in the loop | (K4) 59.86 | 59.59 | 59.84 | 59.86 | +0.27 |
| 2 | **attempt11 / head C** (`attempt11`) | 4 layers, bilinear head, off-grid damage of y0 | 59.91 | 59.99 | 60.09 | 60.06 | +0.07 |
| 3 | **B0** (`attempt11-d025`) | loss: edge×4 BCE + 0.25 Dice, no clDice | 59.47 | 59.35 | 59.64 | 59.62 | +0.28 |
| 4 | **K2b** (`attempt11-b0-k2str`) | damage of y0 at random strength 0.25-1 | 59.73 | 59.48 | 59.86 | 59.99 | +0.51 |
| 5 | **K2b-e80** (`attempt11-k2b-e80`) | 80 epochs | 60.58 | 60.22 | 60.72 | 60.83 | +0.61 |
| 6 | **T2-e80** (`attempt11-k2b-t2-e80`) | 6 train steps, weights 1,1,.4,2,.3,.3, EMA | **60.94** | 60.55 | 61.10 | 61.23 | **+0.69** (K8 = K4) |
| 7 | **ViT-L** (`attempt11-k2b-t2-vitl-e80`) | DINOv2 ViT-L encoder + its own H0 (K0 58.09) | 60.99 raw (s0, ep50, pending) | 60.79 | 61.21 | 61.08 | +0.29 (unsettled) |

Recursive-improvement story: the decoder did not improve with steps (−0.07). The encoder made the loop useful (+0.27). The damage training (K2b), longer training and T2 grew K4−K1 to +0.69 while K1 also rose (+1.2 over attempt10), so the later gain is not bought with a weaker first step. On test the loop checks went from 7/12 (2nd submission) to 10/12 (attempt10) and 12/12 (K2b). Head C's +0.07 is the clDice-loss era; B0 restored the loop gain.
Caveats: most of K4−K1 is K1→K2 (T2: +0.55 of +0.69). ViT-L's loop gain is only +0.29 at ep50, so check it at the end of the run before making ViT-L the headline model.

Suggested headline: "A self-attention refiner over a shared patch grid adds ~5 points over the frozen-encoder baseline; most of it is the first step. Loss and training length mattered more than any loop mechanism. A stronger encoder raises the floor and leaves the loop less to fix."

## 2. Available now (no compute)

- **Tables:** timeline + metrics for every run ([architecture_timeline.md](../architecture_timeline.md)), flips/holes per run (results_since_loop_round1.md §3 (file not in the repo)), CNN ablation ([image_cnn_focus.md](image_cnn_focus.md)), a10 ablations and control ([attempt10_results.md](../attempt10_results.md)).
- **Example galleries** (best / improves / late / no_gain): attempt10, attempt11, B0, K2b, cap2, K2b-e80, T2-e80, unetmid-e80.
- **Same-image compares:** K2b/cap2/B0, T2-e80/K2b-e80/unetmid-e80.
- **Curves:** one folder per run (loss, metrics, loop, optim).
- **Figures:** architecture SVG, transformer core, pipeline JPEG, pinhole zoom, two leaderboard screenshots.

## 3. Can be built locally (no GPU, from `runs_table.py` + `history.csv`)

| Chart | Shows | Slide |
|---|---|---|
| C1 waterfall of the score (H0 → a7 → a10 → B0 → K2b → 80 ep → T2 → ViT-L), with seed ranges | the main result | 1-7 |
| C2 IoU / clDice / BIoU per milestone | the loss trade-off (BIoU up, clDice down) | 3 |
| C3 val K4 vs epoch, K2b 40 vs K2b-e80 vs T2-e80 | training length | 5 |
| C4 score at K0/K1/K2/K4/K8 per milestone | where the loop gains; a7 flat, K2b drifts at K8, T2 holds | 6, 8 |
| C5 fixed vs broken ppm per step transition | "refinement happens at K1→K2" | 8 |
| C6 ablation bars (RoPE, image CNN paths, layers, cross-attention control) | why the design works | 1 |
| C7 fold-0 vs test for the 3 submissions | honesty slide | 10 |

About an hour of work. The waterfall mixes K4-only (a7, a10) and full scores until the re-eval in G1 below.

## 4. What to run (GPU), ranked by value to the presentation

| # | Job | Answers | Cost | Code |
|---|---|---|---|---|
| **G1** | **Unified re-eval** of every waterfall checkpoint (a7-arch, a10, attempt11 C, B0, K2b, K2b-e80, T2-e80, ViT-L; both seeds where they exist): K0/1/2/4/8, stress, holes, the 12 loop checks | one consistent table and waterfall. Today a7/a10 have K4 only and no stress, so slide 1's +2.1 is not on the same metric as later rows | 1 diag job, ~1-2 h | small wrapper around `evaluation.py` (all `refiner_best` files exist on the SCC) |
| **G2** | **Progression panel**: `compare_runs.py` on the same tiles, H0 → a7 → a10 → B0 → K2b → T2-e80 (→ ViT-L) | the "explanatory example" for each step on one image | 1 diag job, ~1 h | works as is for ViT-S runs; ViT-L needs its own H0 row (small change) |
| **G3** | **ViT-L s1** (9139767, queued at −40) + ViT-L examples + seams/flips (9135870/71 held) | the headline model needs 2 seeds and its own galleries | ~13 h train + ~1 h diags | none |
| **G4** | **No-recursion ablation**: T2-e80 recipe with `--steps 1`, 80 ep, s0 | "why a loop at all?". Is T2's K1 (60.55) better because it was trained through 6 steps, and what does a 1-step model do when looped to K4? This is the question the audience will ask, and no run answers it | ~10-13 h, one lane | none (flag exists) |
| G5 | Leaderboard submission of the final model (T2-e80 or ViT-L EMA) | a test number for the model we present | export + upload | none; watch the clDice gap before picking |
| G6 | Oracle test: GT with K1-style damage as y0, run steps 2-4 | whether the limit is the input or the loop (slide 8) | inference only, ~1 h | ~50 lines |
| G7 | Image CNN ablation on the final recipe (T2-e80 `image.use=false`, 80 ep) | confirms the CNN claim at final scale | ~10 h | none; skip unless lanes are free, since two eras already agree |

## 5. Queue changes to free lanes

State at ~09:30: running ViT-L s0 (ep59/80), imglr3 s0 (ep10/80), maps s0 (ep23/40), flips P1 s0. Queued: ViT-L s1, P1 s1, imglr3 s1, maps s1, 7 old diagnostics.

- **Cancel P1 s1** (9133624, diags 9133625/26): s0 lost by 0.5. One seed is enough for the "does not stack" line.
- **Hold imglr3 s1 and maps s1** (9133627, 9133982) until their s0 reads: imglr3 at ep30 vs T2-e80, maps at ep40 vs the 60.1 bar. Neither changes the story unless it wins clearly.
- **Cancel the old diagnostics** 9119226-31 (no-detach, K2b s1): not presentation material. Optionally keep 9119165/66 (unetmid s1 seams/flips).
- **Add:** G1 + G2 in the diag lanes now (ViT-S rows) and again for ViT-L when s0 finishes, then G4 in the next free training lane after ViT-L s1.

## 6. Caveats to say on the slides

- T2 over K2b-e80 (+0.36) is mostly seed 0 (s1 +0.06). Show it as stability (K8 = K4), not as a score win.
- a7 → a10 and the a10 ablations are single-seed.
- Fold 0 does not rank loss recipes the way the test set does (clDice). The pinhole slide explains why.
- ViT-L's EMA vs raw gap at ep50 (61.75 vs 60.99) means the run has not settled. Quote the end-of-run number.

## 7. Launched 2026-12-07 ~09:30 (user go)

| Job | What | Output on SCC (`project_a/cli/weights/...`) |
|---|---|---|
| 9140179 G1a | `diag/reeval.py`, seed 0: a7, a10, headC, B0, K2b, K2b-e80, T2-e80, T2-e80 EMA | `reeval_s0/summary.json`, `table.md`, `<name>/scores.csv` |
| 9140180 G1b | `diag/reeval.py`, seed 1: headC, B0, K2b, K2b-e80, T2-e80 | `reeval_s1/` |
| 9140181 G2 | `diag/compare_runs.py --scores-root weights/reeval_s0 --n 4`: a7 → a10 → B0 → K2b → K2b-e80 → T2-e80 (base a7), starts after G1a | `compare_progression/` |

- Smoke test (1 tile, CPU) loaded all four checkpoint generations (a7, a10, head C, T2-e80).
- Still to add when ViT-L finishes: `reeval.py --out weights/reeval_s0 --runs vitl=fdzeolla-attempt11-k2b-t2-vitl-e80 vitl-ema=...:refiner_ema` (it skips names already done), and a ViT-L row in the progression panel.
- Build the repo gallery locally after copying `compare_progression/`: `python diag/compare_runs.py --share-from <copy> --share ../../docs/experiments/progression_a7_to_t2e80 --title "attempt7 to T2-e80"`.
- Queue: cancelled P1 s1 (9133624-26) and the old diagnostics 9119226, 28-31; held imglr3 s1 (9133627). maps s1 (9133982) had already started, so it was left running.

## 8. Next run after the image-lr runs: mid U-Net conditioned on the loop state (code ready, not launched)

**Motivation.** The image CNN reruns inside every `step()`, but unetmid's U-Net sees only the image. It pays the U-Net cost at every step and returns the same E each time.
Of the loop's inputs, y_t and z_t already enter the tokens and the head every step. The frozen features x and the CNN features E are the only inputs that never change, and x is the frozen encoder by design. So conditioning E is the missing piece.
Flat-trunk SPADE (`b0-spade`, 40 ep) lost 0.3 on score but had the best BIoU. The note in [image_cnn_focus.md](image_cnn_focus.md) "Scaling up the CNN" predicted SPADE pays off on a deeper, normalized trunk: GroupNorm washes out a mask fed as input, and the U-Net's ~100 px receptive field can relate where the mask stops to where the image says the road continues (breaks).

**Change.** `image.cond=spade` now also works with `image.trunk=unet` (`submission/image.py` `ImageUNet`):
- s = [p_t, 4p_t(1−p_t), up(z_t)] → one 3×3 conv (16 ch) → average-pooled to each decoder level.
- Per-pixel γ/β on the bottleneck (stride 8) and after each up-block (strides 4, 2, 1), applied as h·(1+γ)+β.
- The γ/β convs are zero-initialized, so the run starts exactly as unetmid. The encoder half stays image-only.
- Parameter overhead: +49k (image trunk 228k → 277k).
- Old checkpoints load unchanged.
- Tests: `tests/test_unet_spade.py` (starts as none, E depends on state, gradients, odd sizes, staff-runner prefix, size); full suite 187 passed.

**Run.** `attempt11-k2b-unetmid-spade-e80[-s1]` = unetmid-e80 exactly plus `--set image.cond=spade`:
```
qsub -N umidspade jobs/train.sh attempt11 0 --epochs 80 --ema-decay 0.999 --dice-weight 0.25 --cldice-weight 0 \
    --damage-strength 0.25,1 --set image.trunk=unet image.trunk_channels=16,32,48,64 image.cond=spade
```
- **Base:** unetmid-e80 (K2b recipe, 4 steps): 60.96 (60.69/61.22), K4−K1 +0.78, K2→K4 +0.21, BIoU 17.71. Not T2: T2 + unetmid (P1) did not stack, so a T2 base would mix two effects.
- **If image-lr ×3 wins** (score ≥ T2-e80 on raw and EMA, with K1 and BIoU up), add `--image-lr-mult 3` as a second, separately named run. Don't fold it into this one.
- **Win if:** score ≥ 60.96 on raw and EMA, and K2→K4 > +0.21 with K1 held (≥ 60.5). Watch for raw dips, since unetmid already has them, so judge on EMA too.
- **Cost:** unetmid-e80 took 6.4 min/ep on a fast node and ~10-13 min/ep on slow `ece`. Expect +20-30% from the γ/β maps: ~11-13 h fast, 24 h+ on slow nodes (resubmit to resume). Memory ~30 GiB.
- **Diagnostics:** seams + flips chained. In flips, K2→K4 fixed vs broken is the key number.
- **Before launch:** sync `submission/image.py`, `submission/config.py` and `tests/test_unet_spade.py` to the SCC (hash check), and run the tests there. The change is a no-op for every config without `image.cond=spade`, so queued jobs are unaffected.

**Launched 2026-12-07 09:46:** seed 0 `fdzeolla-attempt11-k2b-unetmid-spade-e80`, train 9140276 (priority −45, fast GPU types only, h_rt 24 h), seams 9140277 and flips 9140278 chained.
- Code synced and hash-checked: `submission/image.py` aba5025f, `submission/config.py` d56fec28, tests. 163 tests pass on the SCC.
- Seed 1 waits for the epoch 20-40 read against unetmid-e80 (EMA 58.67/58.38 at ep20). imglr3 s1 (9133627) stays held, likely dropped.

## 9. Handout requirements (project_a/handout/project_a.tex) mapped to evidence

**Limits** ("proposed design targets, pending a staff pilot"; no final caps in the repo):
- ≤ 5M core parameters and ≤ 10M total student trainable parameters.
- Aim for ≤ 32 GiB peak allocated training memory, on one L40S (48 GB).
- Frozen staff/encoder weights are reported separately.
- No training-time or GPU-hours limit is given, but training GPU-hours, latency and training/inference peak memory must be **reported**.
- Ours: core 3.16M; total 3.92M (attempt11 arch), T2-e80 ~4.03M, unetmid 4.24M, + SPADE ~4.29M.
- Training peak memory: unetmid 25 GiB. The full U-Net (34.6) and T2 + unetmid (est. 33-38) exceeded the 32 GiB aim.

| Handout item | Have | Running / to do |
|---|---|---|
| 1. Baseline + **same checkpoint at K = 1, 2, 4, 6, 8**, each metric vs K **and measured time**, say which K were trained | K0/1/2/4/8 for every milestone (G1) | **ksweep** (`diag/ksweep.py`): K0-8, latency per K, inference peak memory, on the nominated checkpoint |
| 2. **State reset / feedback removal** at inference vs the plain model | 50 rural tiles only (training diag columns) | **ksweep**: full ordinary + stress sets, K1-8. A *retrained* no-feedback control is needed only for a strong "learns to use feedback" claim (not planned) |
| 3. **Non-recurrent control**: one-step model, ~matched params (+ untied stack at matched compute if feasible) | – | **G4** `attempt11-k2b-onestep-e80` (9140534): same architecture and params, `--steps 1`, 80 ep. Untied stack: not planned; say so on the slide |
| 4. One hypothesis-driven ablation | loss / pinholes (B0), image-CNN paths, RoPE, cross-attention decoder control | – |
| 5. Failures, urban/rural, stress families, seeds or bootstrap | galleries (best/worst/late/no_gain), 2 seeds | **ksweep**: per-domain and per-stress-family tables, per-image counts for paired bootstrap intervals (2 seeds < the 3 asked: disclose) |
| Report items: parameter table, latency, train/inference peak memory, training GPU-hours | params in run.json; training peak memory and epoch times in the train logs | collect GPU-hours from `logs/*.log` (small script); inference numbers from ksweep |

**Training compute (2026-12-07, `diag/gpu_hours.py`; SGE wall-clock, 1 GPU per job; s0 / s1).** The L40S is the handout's target GPU.

| Run | GPU-hours | GPU | Peak train memory (GiB) |
|---|---|---|---|
| attempt7 decoder (40 ep) | 3.0 | L40S | 16.6 |
| attempt10 (40 ep) | 2.3 | H200 | 20.7 |
| head C (40 ep) | 3.3 / 3.3 | L40S | 19.9 |
| B0 (40 ep) | 3.1 / 4.9 | L40S / A40 | 16.9 |
| K2b (40 ep) | 4.9 / 3.1 | A40 / L40S | 16.9 |
| K2b-e80 | 7.4 / 7.3 | L40S | 16.9 |
| T2-e80 | 8.9 / 9.2 | A100 / L40S | 24.6 |
| unetmid-e80 | 9.2 / 14.4 | L40S / A40 | 25.0 |
| T2 + unetmid (P1) | 11.8 | L40S | 36.7 (over the 32 GiB aim) |

The A40 runs take ~1.5x the L40S time. One L40S epoch at 80 ep costs ~5.5 min (K2b-e80) to ~7 min (T2, unetmid).

**Launched 2026-12-07 ~10:05-10:27:**
- G4 one-step control: train 9140534 (priority −46, fast GPUs), seams 9140535, flips 9140536.
- ksweep on T2-e80 s0 `refiner_best`: 9140712, output `weights/ksweep/T2-e80/{ksweep.json,counts.npz}`.
- Rerun ksweep on the nominated checkpoint once it is chosen (ViT-L / unetmid / T2 EMA).
