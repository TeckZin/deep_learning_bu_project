# Confidence-ordered refinement: commit what the loop is sure of (attempt13, 2026-12-06)

> **Historical: dated plan.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../../README.md) and [architecture_timeline.md](../architecture_timeline.md).


## Motivation

Masked diffusion language models (LLaDA, MDLM) and MaskGIT decode in a few parallel steps: each step predicts every
position, **commits the most confident ones**, and re-predicts the rest conditioned on what is committed. Confident
tokens shape the uncertain ones in between.

Our loop has the opposite behaviour (K2b, [`loop_architecture_review.md`](loop_architecture_review.md)): every step
rewrites every pixel, |dy| stays ~0.65 from step 4 to 8, fixes ~ breaks per step, K8 < K4. For roads, confident
straight segments should shape gaps, junctions and occluded parts, and a pixel the loop is sure of should stop moving.

## Plan (one change per run, K2b recipe, fold 0, **40 epochs** as proof of concept, 2 seeds)

| ID | Change | Status |
|---|---|---|
| **C0** | Inference only on the K2b s0 checkpoint: freeze pixels with \|y\| > tau (tau = 2, 3, 4), from step 1 on (`post1`) and from y0 (`y0`) | job 9121714 (`diag/commit_c0.py`) |
| **C1** | Commit state c in the loop, training and inference: `c_t = c_t-1 \| (\|y_t\| > tau)`, c_0 = 0, committed pixels keep their logit | code ready (`memory.commit`) |
| **C2** | c as an input channel of tok_y and of the dense head (the "[MASK]" signal) | code ready (`memory.commit_input`) |
| C3 | Loss only (or mostly) on uncommitted pixels at each step | not built |
| C4 | Masked-diffusion damage: unknown pixels (H0's uncertain ones + road-shaped blobs, vs random) to fill in | not built |
| C5 | Later steps run the core only on patches with uncommitted pixels | not built |
| C6 | Remasking: release committed pixels the head disagrees with, or dangling endpoints | not built |

C1 + C2 = preset `attempt13` (`experiments/attempt13.json`), launched after C0 picks tau
(`--set memory.commit_tau=T`; tau changes no weights). +66k params (wider tok_y and first head conv), core unchanged.

Design notes:
- **Commit from step 1 on, not from y0.** Step 1 gives most of the gain (+3.9); committing H0's confident pixels would
  freeze H0's confident errors before the refiner sees them. C0's `y0_t*` variants measure that cost.
- **Hard freeze in training and inference.** With `detach_y` (K2b) the fed-back y has no gradient, so a soft gate
  buys nothing and a hard one avoids a train/test mismatch. Committed pixels get zero gradient from later steps.
- Per pixel, not per patch: patch-level freezing would bring back grid seams.
- C1-C4 change what the weights learn (fix the hard pixels given the confident ones), not the compute per pixel;
  only C5 moves compute to the uncertain pixels.

## Interaction with no-detach (`attempt11-k2b-nodetach`, results ~13:00-14:00 Dec 6)

`detach_y` (on in K2b and attempt13) treats the fed-back y as a constant; later losses reach earlier steps only via z.

1. **Committed pixels' later losses.** With detach (as built), a committed pixel's later-step losses give no gradient
   at all; its committing step is graded only on its own step. With no-detach, y passes through committed pixels
   unchanged, so every later loss flows back to the step that committed it: a pixel frozen wrong at step 1 is
   penalized up to K times. That directly punishes confident frozen errors, the main risk C0 measures.
2. **The commit decision.** c comes from the detached y with a hard threshold, so no gradient either way. "A soft
   gate buys nothing" holds only under detach; under no-detach a soft or learnable commit (learned tau) is an option.
3. **Same target.** No-detach may reduce churn by itself; then C1's gain on top may shrink. Separating them needs
   all four: K2b, no-detach, C1+C2, C1+C2 + no-detach.
4. **K1 risk.** No-detach's known risk is a K1 drop; with commit, step 1 also carries later losses on committed
   pixels, which adds to that pressure (direction unknown).
5. **C0 is on a detach-trained model.** If no-detach becomes the base, rerun C0 on the no-detach s0 checkpoint
   (~1 h) before picking tau for it.
6. **Code.** C1+C2 works with detach_y off (the freeze keeps the y gradient path, c stays gradient-free), but only the
   detach path is tested: add a no-detach gradient test. Running both needs `experiments/attempt13_nodetach.json`
   (no CLI flag turns detach_y off, as for `attempt11_nodetach.json`).

**Plan:** C1+C2 launches on the detach base (one change vs K2b 59.74). If no-detach wins (K4 - K1 clearly > +0.5,
K1 within noise), the follow-up is C1+C2 + no-detach, with C0 rerun on its checkpoint. Point 1 suggests the two
may work better together than either alone.

## What C0 reports (`runs/fdzeolla-attempt11-b0-k2str/fold0/commit_c0/commit_c0.json`)

1. Score and K1/K2/K4/K8 metrics per variant (free, post1_t2/3/4, y0_t2/3/4)
2. H0 errors with |y0| > tau (what `y0` freezing locks in), FP / FN
3. H0 errors under `post1`: g1 fixed at step 1; g2 fixable (|y1| <= tau, fixed later); **g3 blocked** (|y1| > tau,
   free run fixes it later); g4 never fixed. Plus exact lost fixes vs breaks avoided at K4 and K8, by region
4. Per step: newly committed pixels that are wrong (FP / FN, edge band / road interior / background), FN on the true
   skeleton (a frozen gap), FP inside label holes (label noise)
5. Per step: 16-px patches fully committed / mixed / none, with and without road (what C5 could skip)

**Decision rule:** freezing helps if breaks avoided > lost fixes at K4 and K8. Pick the tau with the best score and
K8 >= K4; if g3 is large at every tau, go to C3/C4 (train for fill-in) before C1.

**Win for C1 + C2:** K1 within noise of K2b, K4 - K1 clearly above +0.52, fewer breaks, K8 >= K4.
Check in the run: mean |dy| on uncommitted pixels shrinking per step, and the commit share per step
(`commit t1..8` in the loop diagnostics).

## C0 results (job 9121714, 82 min, K2b s0, fold 0, 839 tiles)

| Variant | Score | Quality K1 / K2 / K4 / K8 | Step-1 commit | Wrong among committed | Skeleton frozen as FN | H0 errors frozen |
|---|---|---|---|---|---|---|
| free | **59.70** | 59.42 / 59.87 / **59.94** / 59.39 | - | - | - | - |
| post1 tau 4 | 59.69 | 59.42 / 59.87 / 59.93 / 59.30 | 91.3% | 0.26% | 6.7% | 10.6% |
| post1 tau 3 | 59.68 | 59.42 / 59.87 / 59.91 / 59.22 | 94.2% | 0.44% | 10.3% | 18.1% |
| post1 tau 2 | 59.66 | 59.42 / 59.87 / 59.89 / 59.13 | 96.4% | 0.73% | 14.9% | 30.0% |
| y0 tau 4 / 3 / 2 | 58.95 / 58.62 / 58.09 | K4 58.97 / 58.55 / 58.00 | | | | |

- **Freezing at inference is neutral at K4 (-0.00 to -0.05) and hurts at K8 (-0.09 to -0.27).** It does not cure
  K8 < K4: every variant, free included, loses ~0.5-0.8 from K4 to K8. Stress set and urban/rural agree; rural K8
  is the most sensitive (tau 2: -0.66).
- **g3 ~ 0 at every tau** (g1 34.9%, g2 5.4%, g3 0.0-0.1%, g4 59.7% of H0 errors). K2b never fixes a pixel it was
  confidently wrong about after step 1, so freezing blocks no fixes, and C3/C4 are not a prerequisite for C1.
- Pixel counts favour freezing (tau 3, K4: 375 ppm breaks avoided vs 309 ppm fixes lost), but the avoided breaks are
  mostly background (273) and the lost fixes are road interior and edges (174 + 104). Road pixels count more in
  IoU and clDice, so the net metric effect is slightly negative. The lost fixes are indirect: they are not on frozen
  pixels but on uncertain pixels next to them, whose context changed.
- Conclusion: the churn is in the uncertain pixels, not the confident ones. Inference freezing alone buys nothing, so
  any C1 + C2 gain has to come from training (the commit map input and the gradient concentrated on uncommitted
  pixels). By the decision rule, K8 >= K4 fails at every tau (free included), and **tau 4** has the best score, the
  fewest frozen skeleton gaps and the smallest K8 loss.
- y0 freezing costs 0.7-1.6 score: committing from step 1, not from y0, is confirmed.

## Queue after C0 (2026-12-06; A and B queued 13:07)

No-detach s0 (`fdzeolla-attempt11-k2b-nodetach`) at epoch 40: K1 59.41, K4 60.26 (K4 - K1 +0.84 vs K2b +0.52);
s1 at epoch 35.

| Run | Change vs base | Seeds | Needs |
|---|---|---|---|
| A `fdzeolla-attempt13-c12t4[-s1]` | C1 + C2, tau 4, detach (base K2b) | 0, 1 | **queued** 9123768 / 9123769 (first submit 9122503/04 crashed, see below) |
| B `fdzeolla-attempt13-c12t4-nodetach` | C1 + C2, tau 4 + no-detach (base no-detach) | 0, 1 | **queued** 9126585 / 9126889 (pinned `-l gpu_type=A100|A40|A6000|H200|L40S|L40|RTX6000ada` after 9123770 crashed on a Blackwell node; s1 added 14:45 Dec 6: no-detach seeds differ by 0.7, so one B seed cannot be judged; first submit 9122505 crashed); `experiments/attempt13_nodetach.json`, tests `NoDetach` in `tests/test_commit.py` |
| C0-nd | C0 rerun on the no-detach s0 checkpoint | - | diag, raise priority; check, not a gate for B |
| C3 | loss averaged over uncommitted pixels at steps >= 2 (base: A) | 0 | small loss change; after A's first val (epoch 10) |

Flags (all three): `--cldice-weight 0 --dice-weight 0.25 --damage-strength 0.25,1 --ema-decay 0.999 --set memory.commit_tau=4`;
B uses `jobs/train.sh attempt13_nodetach 0`. No diagnostics chained yet.

First submit (13:07) crashed in all three jobs before epoch 1: `train.py` `history_columns` had no
`diag_commit_t*` columns, so the epoch-0 history write raised `ValueError`. Fixed (column added, regression test
`History` in `tests/test_commit.py`) and resubmitted 14:43 Dec 6 (a 14:18 resubmit stopped on the run-folder guard: the crashed folders, which held only run.json and an empty history, were moved to `*_crashed1`).

No-detach s1 did not confirm s0: score 59.24 vs K2b s1 59.77, K1 59.01 (-0.52), K4 - K1 +0.42. Seed mean 59.59 vs
K2b 59.74 (K4 - K1 +0.63 vs +0.52). B runs anyway on 2 seeds (user decision); compare its seed mean against the no-detach mean (59.59).

## Research backing

- **C1:** Mask-Predict (Ghazvininejad et al. 2019), MaskGIT (Chang et al. 2022), LLaDA low-confidence remasking
  (Nie et al. 2025); **SegRefiner** (Wang et al., NeurIPS 2023: mask refinement as discrete diffusion, per-pixel
  confidence decides which pixels change, closest to our setup); per-position halting: Spatially Adaptive
  Computation Time (Figurnov et al. 2017), Huginn exit on convergence (Geiping et al. 2025).
- **C2:** [MASK] tokens (BERT, MDLM, LLaDA); partial / gated convolutions for inpainting (Liu et al. 2018, Yu et al.
  2019); previous-mask input in interactive segmentation (RITM, Sofiiuk et al. 2022).
- **C3:** masked objectives score only masked positions; PointRend (Kirillov et al. 2020); Deep Layer Cascade
  (Li et al. 2017); OHEM, focal loss.
- **C4:** random mask ratio (MDLM, LLaDA); **Batra et al. CVPR 2019** (delete road segments from GT, learn to restore
  connectivity); CascadePSP, SegRefiner (perturbed masks). MaskGIT trains on random masks yet decodes in confidence
  order, so uncertainty-ordered masking is a hypothesis to ablate (P2 path planning, Peng et al. 2025).
- **C5:** PointRend, Deep Layer Cascade, A-ViT (Yin et al. 2022), DynamicViT (Rao et al. 2021), dynamic token pruning
  for ViT segmentation (Tang et al. 2023).
- **C6:** Mask-Predict, LLaDA, Token-Critic (Lezama et al. 2022), ReMDM (Wang et al. 2025). The endpoint trigger is
  our heuristic.

Caveat: most of this is generation from scratch, not refinement of a good prediction; SegRefiner and Batra et al.
are the close ones. C0 tests the premise on our model before any training.
