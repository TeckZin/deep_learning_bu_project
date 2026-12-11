# Next round (from 2026-12-06 evening): T2 base, combine, image LR, loss, inputs per step, encoder

> **Historical: dated plan.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../../README.md) and [architecture_timeline.md](../architecture_timeline.md).


Background: results_since_loop_round1.md (file not in the repo). The recursion recipe is set to **T2** (6 train
steps, weights 1,1,.4,2,.3,.3, EMA 0.999) at **80 epochs**: T2-e80 scores 60.94 (60.98/60.90) on fold 0, K4−K1 +0.69, K8 = K4.
Every new run below is **one change vs T2-e80**, at 80 epochs with 2 seeds, and is compared at matched epochs, raw and EMA.

## 0. Status 2026-12-06 ~20:30: everything queued, and in what order

Priority (higher runs first; users can only lower it). **Every idea gets a seed-0 read first**, then the seed-1 runs:

| Order | Job | Run | Base / length | Priority |
|---|---|---|---|---|
| 1 | 9133614-16, 9133617 | galleries + same-image compare (T2-e80 / K2b-e80 / unetmid-e80) | – | 0 |
| 1 | 9133972 (L) / 9133985 (B) | **H0 encoder size test**: DINOv2 ViT-L/14 and ViT-B/14 heads (`train_h0.sh 0 oof --encoder ...`) vs ViT-S 55.64 | – | 0 |
| 2 | 9133618 | P1 T2 + unetmid, s0 | T2-e80, 80 ep | −50 |
| 3 | 9133973 | **skeleton recall 0.1** (`--skel-recall-weight 0.1`), s0 | T2-e80, 80 ep | −51 |
| 4 | 9133621 | image lr ×3, s0 | T2-e80, 80 ep | −52 |
| 5 | 9133976 | **R3 error maps** (`--set maps.use=true`), s0 | T2, **40 ep screen** vs T2-40 (59.55/60.10) | −53 |
| 3b | 9135869 | **T2-e80 on DINOv2 ViT-L** (`k2b-t2-vitl-e80`, `--encoder dinov2_vitl14`), s0; H0 test: K0 ViT-S 55.64, ViT-B 57.18, ViT-L 58.09 | T2-e80, 80 ep | −51 |
| 6-9 | 9133624 / 9133979 / 9133627 / 9133982 | the same four, s1 | | −60 / −61 / −62 / −63 |
| last | 9119165-66, 9119226-31 | older diagnostics (no-detach, K2b s1, unetmid s1) | | −200 |

Each training has seams + flips chained (`skrec`: 9133974/75, 80/81; `maps`: 9133977/78, 83/84).

Why this order:
- **P1** first: it is the likeliest new best model and the longest job.
- **Skeleton recall** next: it targets the test gap (clDice), and the loss is orthogonal to the trunk, so a win carries over to P1.
- **Image lr** after: it is a weaker lead, and P1 also changes the trunk.
- **R3** last: it is the most speculative, so it only gets a 40-epoch screen. It is promoted to 80 epochs on the winning base if it beats T2-40 on K2→K4 and clDice with K1 held.
- With 4 GPU lanes the four seed-0 runs start first, so all four ideas have a one-seed read in about a day. 40-ep R3 frees its lane first and pulls the seed-1 runs forward.

Code added this round (synced to the SCC, hash-checked; 180 tests pass locally and on the SCC):
- `losses.py` `skeleton_recall_loss`, `--skel-recall-weight`; `tests/test_skel_recall.py`.
- `submission/maps.py` (skeleton, Zhang-Suen thinned endpoints, closing gaps; zero-init inputs), the config section `maps`; `tests/test_error_maps.py`.
- All of it defaults to off, so the already-queued P1 and image-lr runs are unchanged.

Encoder: we keep DINOv2 (self-supervised, allowed) and test only its size: S/14 (current, 21M) → B/14 (86M) → L/14 (300M). The H0 numbers decide when to switch (§4).

## 1. Launched 2026-12-06 ~20:15

| Run | Change vs T2-e80 | Why | Win if | Train jobs s0 / s1 | Diagnostics |
|---|---|---|---|---|---|
| **P1** `attempt11-k2b-t2-unetmid-e80[-s1]` | mid U-Net image trunk (`image.trunk=unet`, `trunk_channels=16,32,48,64`, +217k params) | unetmid-e80 has the largest late-step gain (K2→K4 +0.25, flips +171 ppm) and best BIoU; T2 stops the drift past K4. The two should stack. | score > 60.94 on raw **and** EMA, K2→K4 > T2's +0.12 | 9133618 / 9133624 | seams 9133619/25, flips 9133620/26 |
| **IMGLR** `attempt11-k2b-t2-imglr3-e80[-s1]` | `--image-lr-mult 3`: image CNN at 3x lr (9e-4), same warmup and cosine | The CNN starts gradient-starved (grad ~0.001 at ep1 vs 0.05-0.08 for tokens/head) and its head path carries its value (nohead −1.1, BIoU −2) | BIoU up and K1 up vs T2-e80, score ≥ 60.94 | 9133621 / 9133627 | seams 9133622/28, flips 9133623/29 |

- Same flags as T2-e80: `jobs/train.sh attempt11 0 --epochs 80 --steps 6 --step-weights 1,1,0.4,2,0.3,0.3 --ema-decay 0.999 --dice-weight 0.25 --cldice-weight 0 --damage-strength 0.25,1`, plus the change.
- `h_rt=24h` (the `ece` queue limit). P1 needs about 13 h on a fast node and 20-25 h on a slow `ece` node. If it hits the limit, resubmit the same command: `train.sh` resumes from `refiner.resume.pt`.
- The four trainings are at priority −50, so the gallery jobs below run first. They still run ahead of the older queued diagnostics (−100/−200).
- IMGLR is applied on the flat trunk (11k params), so it isolates the lr change. If IMGLR wins, and P1 wins too, the combination is P1 + `--image-lr-mult`. Watch for raw-score dips with a higher trunk lr; unetmid already shows them, so judge on EMA as well.
- Code: `train.py` `param_groups()` and `--image-lr-mult` (default 1 = the original two optimizer groups, so older runs are unchanged); `tests/test_image_lr.py`. Synced to the SCC and hash-checked (train.py `39eecbbc`). Tests pass locally and on the SCC.

**Galleries (requested items 1 and 2):** `jobs/examples.sh` for T2-e80 (9133614), K2b-e80 (9133615) and unetmid-e80 (9133616), all seed 0 `refiner_best`. Then a same-image comparison, `diag/compare_runs.py` (9133617; a generic version of `compare.py`; base = T2). It produces categories `unetmid_late`, `unetmid_beats_T2`, `T2_beats_unetmid`, `K2b80_*` and `T2_late`, plus urban/rural splits and "lead already at K1?" counts. To build the repo galleries locally after copying the outputs:
```
python examples.py --out <copied examples dir> --share ../../docs/experiments/attempt11_k2b_t2_e80_examples --title "T2-e80, fold 0"
python diag/compare_runs.py --share-from <copied compare_e80> --share ../../docs/experiments/compare_e80_t2_k2b_unetmid --title "T2-e80 vs K2b-e80 vs unetmid-e80"
```

## 2. Loss change (P7): recommendation

The test gap to attempt10 is almost all clDice (−5.6). We dropped soft clDice because its precision half (Tprec) teaches 1-px pinholes. Options, from [next steps "Track L"](next_steps_loss_and_iteration.md):

| Option | What | Code | For / against |
|---|---|---|---|
| **(a)+(d) skeleton recall** (recommended) | loss = 1 − Tsens = 1 − Σ(skel(GT)·p) / Σ skel(GT), using the GT skeleton only (hard or `soft_skeleton(t)`, no gradient through it) at weight 0.1-0.2. Same idea as Skeleton Recall Loss (Kirchhoff et al., ECCV 2024). | ~20 lines in `losses.py` + `--skel-recall-weight` + unit test (a pinhole in the prediction must not lower the loss) | Targets the exact test gap: road missing along the true centreline, i.e. breaks. It cannot be gamed by holes, because a hole on the GT skeleton raises the loss. It does not penalize false road, but BCE and Dice do. |
| (b) soft BIoU | `--biou-weight 0.1` | none (flag exists) | We already win BIoU on test; this targets the wrong metric. |
| (c) boundary-distance BCE / Sobel | | more code | Also BIoU-oriented. |

Run: `attempt11-k2b-t2-skrec-e80` = T2-e80 + skeleton recall 0.1, 2 seeds, 80 ep. Check holes K1/K4 in `seams.json` and clDice per step. **Not implemented yet: waiting for your go.** Lanes free up when the current 4 trainings finish (about a day).

## 3. From loop_architecture_review §5 (different inputs per step)

The attempt13 and K7e results close two options:

- **R4 commit mask as input:** closed. attempt13 lost; with 97% committed after step 1 the loop has almost nothing left to work on.
- **R5 K7e on uncommitted pixels:** closed. K7e is dropped (s0 stops after step 2; s1 only catches up from a weak K1).
- **R3 fixed error maps of y as inputs (recommended next):** skeleton endpoints, break candidates and small components of (y > 0), added as extra channels of `tok_y` and the head stack.
  - It is the only option that targets the same error as the loss change (broken roads → clDice).
  - It gives each step an input that changes when y changes, which the diagnostics say is what's missing: z contracts, and x and E are constant.
  - Cost: about 0 params. The maps are computed with max-pool morphology on the GPU, detached. Check the speed at 1024 px.
- **R1 y-driven attention bias:** second. Zero-init and cheap, but it changes where the core looks, not what it sees, so it is less targeted than R3.
- **R2 local lookup around y:** after R1, only if R1 shows that reading different places helps.
- **R6 keep-biased z gate:** parked (A1 already showed that more memory does not help).

R3 and the loss change aim at the same metric, so they run as **separate** single changes vs T2-e80, not together. Combine them only if both win.

## 4. When to try the larger encoder (P5)

Two stages:

1. **Now, in parallel (cheap): the H0-only test.** Train H0 on DINOv2 ViT-L/14 (`train_h0.py --encoder dinov2_vitl14`, fold 0) and compare K0 with ViT-S (55.64). This needs no refiner change and uses one GPU job. It tells us how much the floor moves; every refiner so far adds about +5 on top of H0.
2. **The full switch: after this round fixes the recipe (P1 / IMGLR / P7 / R3), and before the final ablations (P4) and the final submission.**
   - The encoder changes `tok_x`'s input size (384 → 1024 channels), H0, the cached features and the epoch time (about 3-4x encoder compute). Every earlier comparison becomes invalid, so switch once, on the final recipe.
   - Then run the ablations on that model, so the interpretation is about the shipped model. The README's strong-vs-weak encoder ablation comes for free from the ViT-S runs.
   - **Exception:** if the H0 test shows a large jump (say K0 +3 or more), move the switch earlier. A much better H0 may leave the loop less to fix and change which loop recipe wins, so the remaining screening should run on the new encoder.
   - Per the TA: encoder params are reported separately, and each piece must fit on one 48 GB GPU. Use a self-supervised backbone (DINOv2/v3), never a segmentation checkpoint.
