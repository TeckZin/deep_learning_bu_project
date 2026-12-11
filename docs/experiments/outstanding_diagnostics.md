# Outstanding diagnostics and examples (2026-12-07, evening)

> **Final log (2026-12-10).** Every job below has finished or was dropped; nothing is outstanding. Presented model: **C, the LITL Refiner** (decided 12-09, §I/§J), not the T2/imglr3 choice described in the intro. Leaderboard entries 12-09: C s0, ViT-L s0, ViT-L + imglr3 s1. Final numbers: [k_tables.md](k_tables.md). This file is kept as the job log.

**Decision: we present and submit EMA weights** (`refiner_ema.safetensors` = EMA, decay 0.999, at the final epoch; no checkpoint selection on fold 0).
Why: on every ViT-S run the final EMA is within ±0.06 of the best raw epoch on the fold-0 leaderboard score (T2 61.04/60.95 vs 60.98/60.90, imglr3 61.23 vs 61.28), with the same K4−K1. Raw weights can dip at the last epoch (unetmid s0: 59.98 raw vs 60.63 EMA). ViT-L s0: EMA 62.18 vs raw 62.15.
Slide wording: "Nominated weights: EMA (0.999) at the final epoch, no validation-based checkpoint selection; recipe choices were made on fold 0."

The handout asks for the **same checkpoint** in the K-sweep, interventions, examples and the leaderboard. So every diagnostic below runs on `refiner_ema`.
The diagnostics that exist today (T2 ksweep/seams/flips/examples) used `refiner_best` (raw) and are superseded.

Presented model (as planned on 12-07): a ViT-S run, T2-e80 or T2 + imglr3. Final: C (see note above).
GPU-hours are measured where we have a past job (qacct), otherwise estimated; one GPU per job.

## A. Prerequisites (code, no GPU)

**Status 12-07 18:10: A1-A3 done.**
- A1: `qsub jobs/seams.sh RUN FOLD [STEM] [flags]`, `jobs/examples.sh RUN FOLD [STEM] [flags]`, `diag/flips.sh RUN [FOLD] [STEM]`. STEM defaults to `refiner_best` (old behaviour); `refiner_ema` writes to `seams_ema/`, `examples_ema/`, `flips_ema/`. A missing weights file fails at job start. Synced to SCC, md5 match.
- A2: `examples.py` new category `random` (`--seed`, default 0; sampled from images with >= `--min-road` road, independent of row order), `--ids a,b` or `--ids FILE` (only those images, category `ids`, in that order), `--tiles` (`<cat>/tiles/<rank>_<id>/`: image, truth, k0/1/2/4 error colors, mask_k*, prob_k*, reset, zdiff, + image_box with `--crop`; native resolution, crops < 512 px enlarged by a whole factor, nearest), `--crop x,y,w,h` (panels and tiles; scores stay whole-image). Tests: `tests/test_examples.py` (10, pass locally and on SCC).
- A3: raw-weight chained diags deleted and resubmitted on `refiner_ema` (`-p 0`, wide gpu list, held on their training):

| Training | seams (EMA) | flips (EMA) | replaced |
|---|---|---|---|
| imglr3 s1 9146472 | 9148541 | 9148542 | 9146473/74 |
| ViT-L s1 9139767 | 9148543 | 9148544 | 9139768/69 |
| one-step 9144746 | 9148545 | 9148546 | 9144749/50 |
| U-Net SPADE s0 9144745 | 9148547 | 9148548 | 9144747/48 |

| # | Task | Effort |
|---|---|---|
| A1 | `jobs/seams.sh`, `jobs/examples.sh`, `diag/flips.sh` hardcode `refiner_best`. Add an optional weights-stem argument (default `refiner_best`, so queued jobs are unaffected) that writes to `seams_ema/`, `flips_ema/`, `examples_ema/`. Sync to SCC + hash check. | ~20 min |
| A2 | `examples.py` random per-tile export (TA request): seeded `random` category, `--tiles` (one uncaptioned PNG per tile per image, incl. K0/K1/K2/K4 masks), `--crop x,y,w,h`, `--ids` for same-image cross-model panels | ~1-1.5 h |
| A3 | Resubmit the chained diagnostics that currently point at raw weights, after A1: imglr3 s1 (9146473/74), ViT-L s1 (9139768/69), one-step (9144749/50), U-Net SPADE (9144747/48). Delete each one and resubmit it on EMA with `-hold_jid` on its training job, `-p 0`, wide gpu list. | ~15 min |

## B. Diagnostics on the presented model (GPU, all on EMA)

**Status 12-07 18:14: B1-B3 submitted** (`-p 0`, wide gpu list; ksweep h_rt 5 h, outputs `weights/ksweep/<name>-ema/`, seams/flips in `seams_ema/`, `flips_ema/`):

| Run (EMA) | ksweep | seams | flips |
|---|---|---|---|
| T2-e80 s0 | 9148601 | 9148595 | 9148596 |
| T2-e80 s1 | 9148603 (-p -1) | 9148597 | 9148598 |
| imglr3 s0 | 9148602 | 9148599 | 9148600 |
| imglr3 s1 (held on 9146472) | 9148690 (was 9148604 at -p -1; resubmitted at -p 0, see G) | 9148541 | 9148542 |
| one-step (held on 9144746) | 9148594 | 9148545 | 9148546 |

B4-B6 wait for the model choice (see below).

| # | Job | Runs | GPU-h each | GPU-h total | Answers |
|---|---|---|---|---|---|
| B1 | `diag/ksweep.py --weights refiner_ema` | T2 s0, T2 s1, imglr3 s0, imglr3 s1 | 2.0 (measured, T2) | 8.0 | Handout 1, 2, 5: K0-8 vs time, latency, inference memory, reset/no-feedback, urban/rural, stress families, `counts.npz` for bootstrap |
| B2 | `ksweep.py` on the one-step control (EMA) | one-step s0 (epoch 69/80 at 18:08, ~3.5 min/ep → done ~18:50) | ~2.0 (same architecture, still looped to K = 8) | 2.0 | Handout 3: one-step vs loop at matched params |
| B3 | seams + flips (EMA) | T2 s0, T2 s1, imglr3 s0, imglr3 s1, one-step | 0.15 + 0.5-0.7 | ~4.0 | K1→K2→K4 fixed vs broken pixels, holes per step |
| B4 | `diag/reeval.py` add `NAME=RUN:refiner_ema` rows (one-evaluator table) | T2 s1, imglr3 s0, imglr3 s1, one-step (T2 s0 EMA done) | 0.3 (measured ~17 min/ckpt) | 1.2 | Waterfall last row, same evaluator as the earlier milestones |
| B5 | `diag/compare_runs.py` progression panel with the presented EMA model as last row (`--scores-root` reads B4's re-eval, so run after B4) | 1 job | 0.1 (measured 4 min) | 0.1 | Same tiles across milestones (a7 → … → presented) |
| B6 | Random examples, per-tile PNGs (after A2) | presented s0 EMA, + T2/K2b on the same `--ids` if we compare across models | ~0.5 | 0.5-1.5 | TA: random successes/failures, intermediate masks, zooms |

**Total B: ~16 GPU-h if both ViT-S candidates get full diagnostics; ~10 GPU-h once we drop one.**
Status 18:08 Dec 7: none of B has run yet. The only chained jobs are raw seams/flips (imglr3 s1, one-step), which A3 swaps to EMA; no ksweep or re-eval is queued.
Order: B2 + one-step B3 as soon as the one-step training ends (~18:50). Then B1 T2 s0 + imglr3 s0, B4, B5. The s1 ksweeps last (imglr3 s1 is at epoch 8, done ~Dec 8 morning).
Lanes: diag jobs (4 slots) start after every queued training (8 slots), so submit them while a training lane is idle, or accept they run after the trainings start.

## C. Local, no GPU

| # | Task | From |
|---|---|---|
| C1 | Paired image bootstrap: K4−K1, T2 vs K2b-e80, imglr3 vs T2 (note spatial correlation; 2 seeds, not the 3 asked) | `counts.npz` (B1) |
| C2 | Example rankings for the slides: "z helps most" (largest plain − reset at K4), "improves most over K" (largest K4−K1); feed the ids to B6 `--ids` | `counts.npz` |
| C3 | Parameter table, training GPU-hours, peak training memory | `run.json`, `diag/gpu_hours.py` |
| C4 | Trace / prefix check on our real checkpoint (same parameter storage at K=2 vs K=4, steps 0-2 of K=4 equal K=2), CPU | small script modelled on `tests/test_interface.py::test_exact_k_and_prefix` |
| C5 | Charts C1-C7 (presentation_plan.md §3) from the above | local |

## D. Leaderboard (3 blind entries, due Wed Dec 9 midnight)

- Export with `diag/export.sh <run>/fold0/refiner_ema.safetensors` (~0.1 GPU-h each): ViT-L s0 EMA, ViT-L s1 EMA (ends ~22:00 tonight), presented ViT-S EMA.
- ViT-L ksweep only if we report its latency (≈2.5-3 GPU-h, estimated: ViT-L encoder at K0, same loop cost).

## E. Ablations (handout item 4; TA: keep them late in the talk, in support of the story)

Pick one or two from finished runs. All are one change against a parent, with 2 seeds, at epoch 40 on the K2b recipe (not the final e80 recipe: disclose).
These runs predate EMA, so **both arms use `refiner_best`**. The selection rule is the same on both sides, so the comparison is fair; the absolute numbers are slightly optimistic.
Numbers: one-evaluator re-eval (`runs/reeval_s{0,1}/table.md`) where available, otherwise `history.csv` 2-seed means.

| # | Ablation (parent → change) | Hypothesis stated before the run | Result (s0 / s1) | Story it supports | Status |
|---|---|---|---|---|---|
| **E1 (recommended)** | **Random-strength y0 damage**: B0 → K2b (`--damage-strength 0.25,1`: damaged y0 blended at s ~ U(0.25, 1) instead of full strength; only y0 is damaged, y_t is not) | Mildly damaged step-1 inputs look like what later steps receive, so the shared step() learns small corrections and the K1→K4 gain grows | K4−K1 +0.42 / +0.13 → **+0.52 / +0.51**; score 59.42 / 59.51 → 59.70 / 59.77; loop checks 10, 9 → 11, 12 of 12 | The loop (K1 → K4), which the TA cares about most | Done, both seeds in re-eval; flips s0 on both, s1 flips missing |
| **E2 (recommended)** | **Image CNN paths**: K2b → noimg / nohead / notok | The CNN gives the pixel-level edge detail the patch tokens lack, so removing it hurts BIoU most | BIoU K4 16.22 → **14.03** (noimg), 14.27 (nohead), 15.86 (notok); score −0.95 / −1.13 / −0.59 (2-seed means) | Component → function: "the CNN is what fixes boundaries" | Done, flips + seams both seeds; not in the one-evaluator re-eval |
| E3 | **clDice loss removed**: head C → B0 | Soft clDice rewards 1-px holes (pinholes) that raise clDice and cut BIoU | Holes K1 123,741 → 1,109; BIoU 12.73 → 16.20; clDice 81.31 → 76.29; score 60.12 / 59.70 → 59.42 / 59.51 | Motivates the loss choice; explains the clDice gap on the leaderboard | Done, re-eval both seeds. **Two factors**: run.json shows clDice 0.2 → 0 *and* dice 1.0 → 0.25 (edge 4 unchanged); disclose, or present as "loss recipe" |
| E4 | **Training past K4**: K2b-e80 → T2-e80 (6 train steps + step weights) | Supervising K5-K6 keeps K6/K8 from drifting | K8−K4 0.00 / −0.34 → −0.04 / −0.13; K4−K1 +0.41 / +0.81 → +0.70 / +0.67 | Stability at K > 4 | Done. Two factors bundled (steps + weights); mixed across seeds |
| E5 | **Image lr ×3**: T2-e80 → imglr3 (final recipe, EMA) | The image trunk is gradient-starved; a higher lr lets it contribute more to later steps | s0 EMA K4−K1 +0.72 → +0.94, score 61.04 → 61.23; s1 lands Dec 8 morning | The last edge, if imglr3 is the presented model | s1 training; diagnostics in B. Note: measured grad_image went down, not up, so the stated mechanism is not confirmed |

Not ablations: the one-step control (handout item 3, section B) and the reset / no-feedback interventions (diagnostics, B1).
Negative results for an "other attempts" slide: no-detach (59.59 vs 59.74), T2 + unetmid (60.42, does not stack), maps, confidence-commit.

**Optional GPU for E1/E2** (cheap, makes the ablation numbers use the same evaluator as the waterfall, with K8, holes and the 12 loop checks):

| Job | GPU-h |
|---|---|
| `reeval.py` rows for noimg, nohead, notok × 2 seeds (6 × ~0.3) | ~1.8 |
| flips on B0 s1 and K2b s1 (E1 second seed) | ~1.2 |
| Final-recipe image ablation (T2-e80 `image.use=false`, 80 ep, s0): only if E2 must hold at the final scale | ~9 (fast) / ~15 (A40) |

## F. ViT-L + imglr3 (launched 12-07 18:27, see G)

ViT-L T2-e80 recipe + `--image-lr-mult 3`, run names `fdzeolla-attempt11-k2b-t2-vitl-imglr3-e80[-s1]`, `-p 0`, fast GPU list (`A100|H200|L40S|L40|RTX6000ada`).
Motivation: imglr3 was the only image-side change that beat T2 on ViT-S (+0.2 EMA, K4−K1 +0.94 vs +0.72). ViT-L has the weakest loop gain (+0.45), so this tests whether the image lr also helps the loop there.

| Job | GPU-h (fast GPU) | GPU-h (A40/A6000, ~1.7×) | Lands if launched ~18:30 Dec 7 |
|---|---|---|---|
| Train s0 (80 ep × ~9.4 min, ViT-L s0 measured) | ~12.5 | ~21 | ~07:00-09:00 Dec 8 (needs a free fast lane; one-step frees one ~21:00 → ~09:30) |
| Train s1 | ~12.5 | ~21 | after ViT-L s1 frees its lane (~22:00) → ~10:30 Dec 8 |
| seams + flips per seed (ViT-L measured 0.16 + 0.49) | 0.65 | ~1.1 | +1 h after each training |
| reeval per seed | ~0.4 | ~0.7 | |
| ksweep per seed (only if it becomes a reported model) | ~2.5-3 | ~4.5 | |
| Export for leaderboard per seed | ~0.1 | | |
| **Total, both seeds, without ksweep** | **~27** | **~46** | |
| **Total, both seeds, with ksweep** | **~33** | **~55** | |

- On slow nodes it misses the Dec 8 run target, so fast GPUs only. Launching after ~11:00 Dec 8 misses it on any GPU.
- It competes for lanes with section B only through the training/diag priority rule (trainings start first).
- Optional companion (final_priorities.md Q2): **ViT-L one-step control** s0, ~10 GPU-h fast (estimate: one step per sample instead of six). Needed only if we present a ViT-L model; otherwise disclose.

## G. Schedule: diagnostics by 14:30 Mon Dec 8 (decided 12-07 18:30)

Target: every talk diagnostic (B1-B3 for T2 s0/s1, imglr3 s0/s1, one-step) done by **14:30 Dec 8**.

Training end times (measured 18:20 from the logs): one-step ~18:45; ViT-L s1 ~21:30 (9.3 min/ep); U-Net SPADE s0 ~00:45 (7.9 min/ep);
imglr3 s1 **~05:30** Dec 8 (9.4 min/ep on A40; earlier estimate 08:00-09:00 was wrong). Diag backlog ~19 GPU-h.

Risk: a waiting fast-only training outranks waiting diags on every fast GPU that frees up (shared a100/l40s lanes, and the fast `ece` node scc-j05).
With both ViT-L + imglr3 seeds waiting, diags could be left with one lane from ~00:45 and a second at ~05:30 (imglr3 s1's A40), finishing ~12:30-14:00 with no slack, and the imglr3 s1 ksweep (-p -1) would have started last.

Actions taken 18:27:
1. ViT-L + imglr3 (ViT-L s1 flags from run.json + `--image-lr-mult 3`, fast list, -p 0, h_rt 24 h):
   s0 `fdzeolla-attempt11-k2b-t2-vitl-imglr3-e80` **9148684** queued now (lands ~07:00-08:00 Dec 8 on a fast GPU);
   s1 `...-e80-s1` **9148685 user-held** (`qsub -h`). **Release with `qrls 9148685` at ~05:30 Dec 8**, once the critical diags have started; lands ~18:00-19:00 Dec 8 (before the Dec 8 midnight run target and the Dec 9 leaderboard deadline).
   EMA seams/flips chained at -p -1: s0 9148686/87, s1 9148688/89.
2. imglr3 s1 ksweep resubmitted at -p 0: **9148690** (held on 9146472; replaces 9148604).
3. Lowered to -p -1 (not needed for the talk): ViT-L s1 seams/flips 9148543/44, U-Net SPADE seams/flips 9148547/48.

Expected worst case after the changes: talk diagnostics done ~10:00-11:00 Dec 8. Check points: ~21:30 (diags started?) and ~05:30 (release s1).

**12-07 20:45 decision: SPADE s0 keeps running to ep80 (ep50 EMA K4 61.34, par with unetmid 61.18/61.31; K4−K1 +0.53 vs +0.73/+0.64), no s1, its diags stay at -p -1.** Earlier note: **U-Net SPADE s0 (9144745) is conditional**: depending on its performance it may be stopped early, will likely get no s1, and may get no diagnostics.
Its EMA seams/flips (9148547/48, -p -1) are chained to it; if it is stopped (`qdel 9144745`), delete them first (deleting the predecessor releases them).

## H. Queue state 12-07 23:00 and Dec 8 to-dos

**Released 22:48:** ViT-L + imglr3 s1 `qrls 9148685` (earlier than the planned ~05:30; user call). Fast GPU list, so it waits for a fast lane together with U-Net SPADE s1 9153640.
**All chained diags now at `-p 0`** (a `-p -1` job loses every -pub GPU to other users' priority-0 jobs): ksweep T2 s1 9153702; seams/flips SPADE s0 9153752/53, ViT-L+imglr3 s0 9153754/55, s1 9153756/57, SPADE s1 9153758/59. Only flips-vitl 9148544 (already running) kept -1.

Queue on Dec 8, after the talk diagnostics (B1-B3) are done or running, all on `refiner_ema`, `-p 0`, wide GPU list:

| Job | When | Purpose |
|---|---|---|
| **ViT-L s0 EMA ksweep** (`ksweep.py --run fdzeolla-attempt11-k2b-t2-vitl-e80 --weights refiner_ema --out weights/ksweep/vitl-e80-ema`, h_rt 5 h, ~3 GPU-h est.) | after the others | **Paper**, not the talk: ViT-L stress K1→K4 (history.csv logs stress only at K4), reset/no-feedback on all tiles (only a 50-tile check today), latency/memory of the submitted encoder; Q2 (loop gain vs encoder) |
| **Per-tile random examples** (B6: `jobs/examples.sh RUN 0 refiner_ema --tiles` with the `random` category) | once the presented ViT-S model is chosen (imglr3 s1 lands ~05:30) | TA: random successes/failures, intermediate masks |
| **Progression panel** (B5: `diag/compare_runs.py`, presented EMA model as last row) | after the re-eval rows (B4) | Same tiles across milestones |
| **Cross-model examples** (`examples.py --ids` on the same images for the presented model vs T2/K2b/ViT-L) | after C2 picks the ids from `counts.npz` | Same-image comparison |

Full tables (normal + stress, quality/IoU/clDice/BIoU by K): [k_tables.md](k_tables.md). Numbers behind the ViT-L ksweep (EMA, final epoch, fold 0): normal K4−K1 ViT-L +0.45 / +0.51 vs T2 +0.72 / +0.72, imglr3 s0 +0.95;
stress K4 − normal K4 ViT-L −0.59 / −0.57 vs T2 −0.49 / −0.73, imglr3 −0.37; stress K4−K1 (ksweep) T2 +0.70, imglr3 +1.07, ViT-L unknown.

## I. Dec 8 morning: presented model = imglr3; queue (submitted 07:40, `-p 0`, wide GPU list)

Results at 07:17 (fold 0, ep80 EMA K4): imglr3 s0/s1 61.54 / 61.76 (mean 61.65) vs T2 61.29, K4−K1 +0.94 / +1.24 → **presented ViT-S = imglr3** (user, Dec 8).
ViT-L s1 62.36 (mean 62.39); ViT-L+imglr3 s0 62.09 (< ViT-L s0 62.41); U-Net SPADE s0 61.76.

| Job | ID | Output |
|---|---|---|
| reeval s0 rows imglr3 / onestep / vitl / spade (EMA) | 9160936 | `weights/reeval_s0` |
| reeval s1 rows T2 / imglr3 / vitl (EMA) | 9160937 | `weights/reeval_s1` |
| B5 progression a7 → a10 → B0 → K2b → K2b-e80 → T2-ema → imglr3-ema (after 9160936) | 9160938 | `weights/compare_progression_ema` |
| ViT-L s0 EMA seams / flips | 9160939 / 9160940 | `seams_ema/`, `flips_ema/` |
| ViT-L s0 EMA ksweep (paper) | 9160941 | `weights/ksweep/vitl-e80-ema` |
| B6 examples imglr3 s0 EMA `--tiles` (incl. `random`) | 9160942 | `examples_ema/` |
| Exports ViT-L s0, ViT-L s1, SPADE s0, imglr3 s0, imglr3 s1 (EMA) | 9160943-47 | `submissions/attempt11_<name>_ema_fold0[.zip]` |

Still to do: cross-model `--ids` examples (after C2 from the imglr3 ksweeps), pick 3 entries, scp bundles to `dist/` + md5. `diag/export.sh` now mirrored in the repo.

09:30 Dec 8: U-Net SPADE s1 done (EMA K4 61.34, stress 60.64; s0 61.76) → SPADE 2-seed score 61.20 vs imglr3 61.25, unetmid 60.91 (K4 61.55 vs 61.65 / 61.24). Done: reeval s0/s1 rows (match history.csv; all 12/12 loop checks except one-step 0/12), imglr3 s1 ksweep, progression panel `weights/compare_progression_ema`. k_tables.md regenerated. SPADE s0 stays the SPADE bundle (better seed).

09:42 Dec 8 (user go): EMA ksweeps to fill the stressed IoU/clDice/BIoU columns of k_tables.md (`-p 0`, wide GPU list, h_rt 5 h): U-Net SPADE s0 9161638 → `weights/ksweep/spade-e80-ema`, SPADE s1 9161639 → `spade-e80-s1-ema`, ViT-L s1 9161640 → `vitl-e80-s1-ema`. Regenerate k_tables.md when they land.

**C2 done (Dec 8, local, `diag/rank_examples.py`).** Per-tile quality from the imglr3 s0/s1 EMA ksweep `counts.npz` (cross-checked against the reeval `scores.csv`: s1 exact, s0 ≤ 0.13 point GPU noise), tiles with ≥ 1 % road, same sign on both seeds required.
Eligible: z helps 339 / hurts 50 tiles; K4 > K1 on 275 / < K1 on 69. Outputs in `weights/c2_rankings/` (`rankings.csv`, `ids_{z_helps,k_gain,z_hurts,k_loss}.txt`).
Cross-model ids (`ids_cross_model.txt`, top 3 per list): z helps rural/81, urban/2333, urban/2364; K gain rural/2708, rural/763; z hurts urban/2039, rural/408, urban/2448; K loss urban/3868.
Next: `examples.py --ids weights/c2_rankings/ids_cross_model.txt --tiles` on SCC for imglr3 s0, T2, K2b-e80, ViT-L s0 (all `refiner_ema`).

13:30 Dec 8: ViT-L + imglr3 s1 done (EMA score 62.43, best single fold-0 checkpoint; 2-seed 62.17 vs ViT-L 62.16). Queued (`-p 0`, wide list): export EMA s1 9166653 → `submissions/attempt11_vitl_imglr3_e80_s1_ema_fold0`; reeval rows `vitl-imglr3-e80-ema` s0 9166654, s1 9166655. No ksweep (ViT-L ksweeps cover the architecture).

## J. Dec 9: presentation material for C (SPADE + T2 + imglr3), kept separate from imglr3

C and imglr3 tie (2-seed score 61.25 each); the presented model is picked at 16:30. Everything for C goes to its own folders, never into imglr3's.
Submitted 10:08 (`-p 0`, wide GPU list, from the fdzeolla checkout; script hashes match the repo):

| Job | ID | Output |
|---|---|---|
| C s0 EMA gallery `--tiles` (random, improves, late, uses_z, worst, best) | 9186226 | `weights/fdzeolla-attempt11-k2b-t2-unetmid-spade-imglr3-e80/fold0/examples_ema/` |
| reeval row `spade-t2lr3-ema` into `reeval_s0` | 9186227 | `weights/reeval_s0/spade-t2lr3-ema/` |
| progression a7 → a10 → B0 → K2b → K2b-e80 → T2-ema → imglr3-ema → spade-t2lr3-ema (after 9186227) | 9186228 | `weights/compare_progression_c_ema` |
| C s0 EMA, C's own picks rural/672, urban/3544, rural/540 (`--ids --tiles`) | 9186243 | `.../fold0/examples_ema_ids/` |

Local (no GPU): `diag/rank_examples.py` on C's s0/s1 ksweep counts → `project_a/cli/weights/c2_rankings_c/` (z helps 343 / hurts 53, K4 > K1 290 / < 69; imglr3 339 / 50, 275 / 69).
"Both help, every step improves, both seeds": 41 tiles for C (imglr3 46); top rural/672, rural/2576, rural/280, rural/741, rural/725, urban/2365, urban/3544, rural/540.
imglr3's picks don't transfer (rural/2708 fails on C s0). Stacked SPADE K-sweeps added to `slide_kit/ksweep_ema.csv`; slide kit section P2.
All 4 jobs exit 0 (10:43). reeval_s0 row spade-t2lr3-ema 61.28, 12/12, holes 720 / 659. Repo galleries built locally (`--share`): `attempt11_spade_t2lr3_e80_ema_examples` (7 MB), `attempt11_spade_t2lr3_e80_ema_picks` (0.6 MB), `progression_a7_to_spade_t2lr3_ema` (47 MB).

**SPADE state ablation (Dec 9, user go 11:20).** Does C's CNN use the loop state? `diag/ksweep.py --kmax 4 --interventions plain spade_frozen spade_off` on C s0/s1 EMA (frozen weights; shows reliance, not necessity):
spade_frozen = the CNN always gets the step-1 state (y0, z0), so E stays at its step-1 value; spade_off = gamma = beta = 0 (C's zero-init start = cond none).
Jobs 9187271 (s0), 9187272 (s1) → `weights/ksweep/spade-t2lr3[-s1]-ema-spadeabl/`. Test: `tests/test_ksweep_spade.py` (passes locally, 210 tests total, and on SCC). ksweep.py synced to SCC `code/fdzeolla/diag` (md5 6e7d4c10; previous = HEAD 4cf6927f).
Reading: a clear K4 drop (> 0.5) → the CNN is really in the loop (argument for presenting C); ~0 → it acts like imglr3's fixed E (present imglr3).
Done 12:55 (exit 0; plain reproduces the ksweep exactly). K4 vs plain, s0 / s1: spade_frozen −2.20 / −1.58 (K4−K1 −1.10 / −0.56: the loop goes backwards), spade_off −0.82 / −1.16 (K4−K1 +1.20 / +1.03 kept, K1 −0.92 / −1.16); BIoU −1.4 to −2.0 in both. → C's CNN is in the loop. Table in slide kit §P2. C one-step control: on hold (user).
SPADE ablation panels (user go 13:10): new `diag/spade_panels.py` (+ `tests/test_spade_panels.py`; synced to SCC, md5 3a12dbc3) draws plain / state frozen / SPADE off rows (K1, K2, K4 errors, K4 probability) plus |E_t − E_1| U-Net change maps. Job 9189110 on C s0 EMA, tiles rural/302, rural/418, urban/2064, rural/63, urban/3520 (both modes hurt on both seeds, loop gains) → `weights/spade_panels_c_s0` → `docs/experiments/c_spade_ablation_panels/` (done 13:05, exit 0, 2.1 MB; per-tile K4 matches the ablation ksweep; U-Net change |E4 − E1| 31–36 % of |E1|).
