# Loop improvement: making K1 -> K2 -> K4 clearly better

Status: plan + first round launched 2026-12-02. Part of track K in `next_steps_loss_and_iteration.md`
(same K-numbers). Baselines: B0 (edge4 + dice 0.25, no clDice) score 59.47, K1->K4 +0.28;
K2b (B0 + `--damage-strength 0.25,1`) score 59.74, K1->K4 +0.52.

## Goal

Passing the 12 loop-correctness checks (K1->K2, K2->K4 x IoU/clDice/BIoU x ordinary/stress) is the minimum.
We want **clear** gains over the loop **without lowering K1** (20% of the score; the handout gives no credit for
weakening an early prediction). So far every way of forcing later steps to work (BCE-only, update caps, gamma
step weights) costs K1 about as much as it adds at K4.

## Why the loop idles

Every step sees the same image, features and resolution, and the core attends globally, so one step has all
the information. Under an absolute per-step loss the best strategy is: solve at step 1, then hold.
Two ways out:

1. **Each step sees something different**, so step 2 has information step 1 did not use.
2. **Training rewards improving on the previous step**, and shows later steps the states they must fix.

## Ideas

**1. Each step sees something different**
- **K7 uncertain-pixel reader** (strongest): y_t picks where the step reads high-res image/CNN features
  (pixels near p = 0.5 and predicted edges, PointRend-style, with a pixel budget). What the step reads now
  depends on y_t. Aims at BIoU, which has the most headroom. Allowed: the image is inside the loop.
- **Error cues as input**: cheap features of y_t (Sobel edges, skeleton endpoints / gaps, uncertainty) that
  tell the step what still looks wrong.
- **Weaker step** (2-3 core layers at K4): one step can't finish, so the work spreads. Probe only, risks K1.
- **Coarse-to-fine across steps** (scale or window per step): needs the step index t (open TA question), or a
  phase counter the model keeps in z.
- **Varied training inputs**: K2b's damage extended to the model's own K1 outputs (replay or an older
  checkpoint); damage of a different kind per step.
- **Per-step loss routing** (training only): region losses at step 1, boundary (L3) / skeleton recall (L1)
  later. Targets attempt10's clDice K2->K4 failure. No clDice (pinholes).

**2. Each step only improves**
- **K3 TRM warm-up / random K**: run some steps without gradient, then train the next ones, so steps learn to
  fix their own mid-loop states. Also trains positions past K4.
- **Gated update**: already in the head (`dy = (coarse + r) * sigmoid(g + 2)`, and the head sees p = sigmoid(y_t)),
  so the model can already learn "leave confident pixels alone". Variants (a confidence prior on the gate, or a
  more closed initial gate) only if the flip diagnostic shows regressions on confident pixels.
- **K5 do-no-harm loss** (per-pixel monotonicity): extra loss only on pixels a step made worse.
- **Train past K4** (random K up to 6-8): covered by K3 (positions up to 8).
- **Detach y between steps**: already on in the recipe (`detach_y`).

## Round 1 (launched 2026-12-02, fold 0, 40 epochs, on K2b, 2 seeds)

| Run | What | Why |
|---|---|---|
| `flips.py` on K2b, B0, attempt11, BCE-only, cap2 | Per transition K0-1-2-3-4-6: pixels fixed vs broken (edge band / road interior / background), true-skeleton coverage gained/lost, share of pixels that move, images whose IoU/clDice/BIoU drop | Tells us whether later steps are **idle** (few pixels move) or **regressing** (fix some, break others), and where. Picks between "see something new" and "only improve" |
| `b0-k3` (`--nograd-steps 4`) | Half of the batches: j ~ U{1..4} steps without gradient, detach, then the usual 4 steps with gradient and loss. Other half: as now | Later steps train on states the model itself produced. Keeps 4-step backprop (TRM: full backprop in the trained stretch beats 1-step) and keeps half the batches starting at y0, to protect K1 |
| `unc.py` on K2b | Per K: what share of wrong pixels the 1/2/5/10% most uncertain pixels (smallest abs logit) cover, the error rate inside that set, vs a predicted-edge band; share of errors that are confidently wrong; how much the uncertain set changes from step to step | K7 go/no-go: an uncertainty budget only helps if the errors sit in it. If most errors are confidently wrong, select by predicted edges instead |
| `b0-k7` (`--set point.use=true`) | Point head (`submission/point_head.py`) called in `step()` after the dense update: the 2% most uncertain pixels (training: PointRend mix, 75% uncertain of 3x candidates + 25% uniform) get an MLP correction from the full core token, DINO features, image-CNN edges, a 5x5 RGB window, z and the logit. Last layer zero-initialized (starts as K2b). +117k params, core unchanged | The dense path sees the image only as per-patch averages (core) and a small local conv stack (head); the point set depends on y_t, so each step works on different pixels and the budget stops step 1 from doing it all |
| `b0-noharm` (`--no-harm-weight 2`) | + 2 x mean relu(BCE(y_t+1) - BCE(y_t)) per step (step weights), y_t = the input the step was handed (constant) | Pixels a step makes worse pay about 3x the usual BCE push back; pixels it improves or leaves alone cost nothing extra. Targets regressions directly, without capping the update (caps cost K1) |

Diagnostic scripts: SCC `code/fdzeolla/diag/flips.py` / `flips.sh RUN [FOLD]` and `unc.py` / `unc.sh`; output
`runs/<run>/fold0/flips/flips.json`, `.../unc/unc.json`. Code: `train.py` (`--nograd-steps`, `--nograd-prob`, `--no-harm-weight`),
`losses.no_harm_loss`; tests in `tests/test_unroll.py`, `tests/test_losses.py`.

**Expected:**
- K3: K1->K4 larger than K2b's +0.52, K1 within seed noise (about ±0.3).
- No-harm: fewer broken pixels and fewer clDice drops at K2->K4. K1->K4 may grow only a little (it stops losses but doesn't add information).
- K7: BIoU up at K2 and K4, with K1->K4 larger than K2b's. If `unc.py` shows the errors are mostly confidently
  wrong, expect little and switch selection to predicted edges.
- Win condition: score ≥ K2b (59.74) **and** clearly larger K4 - K1, with all 12 checks passing.

**Next:** K3 + no-harm combined if both help. If the flip diagnostic says "idle, not regressing", go to K7
(uncertain-pixel reader).

## Does K7 overlap with the loss (edge-weighted BCE)?

- **BCE already focuses the update on wrong pixels**: d loss / d logit = p - y, so the push is largest on
  confidently **wrong** pixels (an uncertain pixel at p = 0.5 gets 0.5, a confidently wrong one about 1). The edge
  weight 4 multiplies this in the boundary band, where most errors are. That is why K4 (uncertainty-weighted loss)
  was dropped: it would mostly re-weight what BCE already weights.
- **K7 changes the input, not the weighting**. The loss decides which parameters move and how much; it can't give
  step 2 information that step 1 didn't have. Strong edge gradient makes step 1 better at edges once, and then
  later steps have nothing new to work with. K7 gives each step new evidence (fine image detail at the pixels
  y_t is unsure about), chosen at inference without labels.
- **Our data suggests information, not motivation, is the limit**: with edge weight 4, about half of road pixels within
  2 px of an edge are still missed, predictions are about 2 px narrow per side, and calibration shows edges are
  *uncertain*, not shifted. The loss is already pushing hard on edges, and the model can't place them with what it
  sees.
- **Confounding**: both target the same pixels (edges ≈ uncertain ≈ wrong), so they may overlap in effect. As long
  as the loss is held fixed (edge 4, dice 0.25) and K7 is the only change, the comparison with K2b is clean. Don't
  change the loss and add K7 in the same run. Expected interaction: synergy (the loss says edges matter, K7 gives the
  means), or diminishing returns if edges are mostly label noise.
- **No-harm vs BCE**: BCE at step t+1 already penalizes a pixel that turned wrong, but only as much as any other wrong
  pixel. No-harm adds an *asymmetric* extra cost relative to the step's own input, so a regression costs more than an
  old error. It is a re-weighting too, so expect a modest effect. It is cheap and directly targets the K2->K4
  clDice failures.

## K7 placement: where the point read can go, and how it can change z

### Current structure (attempt11 + `point.use`, one `step()`)

Before the loop (once): frozen DINOv2 -> features x (1/16 grid); H0 -> y0; image packed into f.
`initialize()`: z0 = tanh(Conv3x3([up(LN(x)), p0])), 16 maps at 1/4 resolution (no core call).

Each `step()`, (z_t, y_t) -> (z_t+1, y_t+1):

| # | Stage | Reads | Writes |
|---|---|---|---|
| 1 | Image CNN (3 conv, 24 ch, full res) | raw image | edges E (same every step) |
| 2 | Tokenizer, one token per 16x16 patch | LN(x) + E **mean-pooled per patch**; y_t as [p, logit/10, 4p(1-p)]; z_t | 256-d tokens |
| 3 | Core, 4 layers: x + Attn(LN x) with 2D RoPE, then x + FFN(LN x); final LN. The only core call | tokens | tokens |
| 4 | Dense head: coarse map (4x4 per token, bilinear) + dilated conv stack (64 ch) at full res | coarse, p_t, 16 token channels, E, up(z_t) | dy = (coarse + r) * sigmoid(g + 2); **z_t+1** (GRU-style, bounded) |
| 5 | y' = y_t + dy | | |
| 6 | **Point head (`b0-k7`)**: the 2% of pixels with smallest abs(y') | full 256-d token, LN(x), E, z_t+1, 5x5 RGB, y' | y_t+1 = y' + delta at those pixels only |

So the current point head is a **late per-pixel correction**, PointRend's placement. That placement was made for
sharpening a one-shot prediction. Its limits for iteration:
- the fine read never reaches the core's reasoning;
- z_t+1 is written in stage 4, before the point head runs, so the memory doesn't record what it checked or changed;
- the next step sees the effect only through a few changed pixels of y, averaged into 16x16 patches.

### Where else it can go

The early read is available with `--set point.pre_use=true`. Use `--set point.use=false` for
**b0-k7e (Early Point Read Refiner)** and `--set point.use=true` for **b0-k7el (Early and Late Points)**.
Compare both on fold 0, seeds 0 and 1, using the same training recipe as K2b (Variable Strength Damage Refiner).

| Placement | What changes | For | Against |
|---|---|---|---|
| **A. Late** (current, `b0-k7`) | Stage 6 as above | Pixel-exact; simplest | Fine detail never informs reasoning or memory; a sharpening step more than an iteration step |
| **B. Early into tokens** (`b0-k7e`) | Before stage 2: pick the 2% most uncertain pixels of **y_t**. Embed each (5x5 RGB, E, LN(x), z_t, y_t, its offset inside the patch) with an MLP, average per patch (+ a count), add to the patch token with a zero-initialized Linear | The core reasons with "what the fine detail looks like where I'm unsure"; the core's input changes with y_t, which is the "each step sees something different" goal | The fine read is compressed to the 16-px token; pixel placement is still up to the dense head |
| **C. Middle, into the dense head** | Between stages 3 and 4: point embeddings (using the core's output token) scattered into a sparse full-res map that is added to the conv stack's input | The dense CNN spreads the fine evidence to nearby pixels; z_t+1 is computed from it (see z2) | The core still doesn't see it |
| **D. Early read + late correction** | B and A together | Both reasoning and pixel precision | Two changes at once: test B alone first |

### How the point read can change z

z is 16 maps at 1/4 resolution, written once per step by the head's GRU update `z' = (1 - u) z + u tanh(c)`.
Each picked pixel falls in one z cell (4x4 pixels).

- **z1. Early write (with B):** before the tokenizer, scatter-average the point embeddings into their z cells and
  apply a gated update there: z_t <- (1 - u) z_t + u tanh(W e) on the touched cells only. The tokenizer (tok_z) and the dense
  head (up(z)) then both see it in this step, and it persists to later steps. A variant of B that sends the fine read
  through memory instead of the token.
- **z2. In the head's z update (with C):** the scattered point map is part of the conv stack's input, so the
  pooled features that compute u and c already include it. No new write path, just a new input.
- **z3. Late write (with A):** after the point head, write delta (what it changed) and the embedding into z_t+1 at
  the touched cells. The next step's memory then knows which pixels were checked and how they moved.
- **z4. A "visited" channel:** one z channel counts or decays where points were read. Selection can then use
  uncertainty minus visited, so later steps read **new** pixels instead of the same uncertain ones (`unc.py` reports
  how much the uncertain set already overlaps between steps). This is the most direct way to make each step look at
  something different.

Constraints: z must stay bounded for any K (keep the tanh and the gate); a few extra z channels or
Linears are small next to the 5M core cap (the core is unchanged by any of these). Everything stays inside `step()`
(TA ruling: the image may be read anywhere inside the loop).

### Order

1. `b0-k7` (A, queued) as the PointRend baseline.
2. `b0-k7e` (B, tokens only): placement is the only change from A.
3. Depending on 1-2 and `unc.py`'s set-overlap numbers: z1 (memory instead of token) or z4 (visited channel), one
   change per run.

## Round 1 results (2026-12-02, fold 0, epoch 40; K2b = 59.70 / 59.77, K4-K1 +0.52 / +0.51)

| Run (seed 0 / 1) | K1 | K4 | Score | K4 - K1 | Note |
|---|---|---|---|---|---|
| `b0-k3` | 57.40 / 58.45 | 57.71 / 58.45 | 57.55 / 58.36 | +0.31 / 0.00 | K1 -1.6, train loss higher at every step (0.170 vs 0.146) |
| `b0-noharm` | 58.80 / 58.54 | 58.83 / 58.55 | 58.71 / 58.42 | +0.03 / +0.01 | **Loop frozen** (K1 = K2 = K4): never changing is the cheapest way never to harm. K1 -0.8 |
| `b0-k7` | (epoch 30) 59.08 | 58.92 | 58.89 | -0.16 | K1 equal to K2b at epoch 30; K4 behind; clDice drops K2->K4. Pending |

**Flip diagnostic, K2b (ordinary; stress the same):**

| Transition | Fixed ppm | Broken ppm | Pixels moved |
|---|---|---|---|
| K0->1 | 7,497 | 4,769 | 5.4% |
| K1->2 | 1,721 | 1,507 | 2.3% |
| K2->3 | 621 | 594 | 0.6% |
| K3->4 | 352 | 366 | 0.2% |
| K4->6 | 663 | 778 | 0.8% |

- Late steps **churn** (fix about as much as they break, at edges and in the interior alike) rather than sit idle.
- Past K4 the loop drifts.
- clDice drops in many more images than IoU or BIoU at late steps.
- B0 has the same pattern; BCE-only is the only run where K1->2 nets clearly positive.

**Takeaways:**
- "Only improve" is a real target.
- No-harm on all steps (step 1 included) at weight 2 kills movement. A retry would be steps >= 2 only, weight about 0.25, and check that "moved %" stays at K2b's level.
- K3 as implemented (prob 0.5, up to 4 warm-up steps) costs K1. If retried: a lower probability or fewer warm-up steps.

**Update (17:20):**

`b0-k7` seed 0 at epoch 40: K1 58.96, K2 59.14, K4 58.98, stress 58.32, **score 58.88** (K2b 59.70), K4 - K1 +0.02.
- BIoU 15.38 / 15.78 / 15.68 at K1 / K2 / K4, below K2b's.
- clDice falls K1 -> K4 (75.09 -> 74.61).
- Seed 1 at epoch 30: 57.32. The late placement (A) doesn't help.

`unc.py` on K2b, ordinary set (stress the same):

| | K0 | K1 | K2 | K3 | K4 |
|---|---|---|---|---|---|
| Errors (% of valid pixels) | 2.15 | 1.87 | 1.85 | 1.85 | 1.85 |
| Confidently wrong (p < 0.1 or > 0.9) | 54% | 34% | 35% | 35% | 35% |
| Errors in the 3-px true edge band | 34% | 35% | 35% | 35% | 35% |
| 2% uncertainty budget: recall / precision | 28 / 30 | 30 / 28 | 30 / 28 | 31 / 28 | 31 / 28 |
| 2% set overlap with the previous K | - | 44% | 79% | 92% | 95% |

- Larger budgets: 5% recalls about 55% of errors, 10% about 75%.
- A predicted-edge band of radius 2 (1.2% of pixels) recalls about 25% of errors. Per pixel that is more efficient than the uncertainty budget (2% -> 30%).

**Readings:**
- About a third of the remaining errors are confidently wrong: no uncertainty budget finds them.
- Two thirds of errors lie more than 3 px from a true edge (missed or false road pieces, not boundary placement).
- **From K2 on, steps re-read nearly the same uncertain pixels** (79-95% overlap). A "visited" signal (z4), or selecting by predicted edges, is needed for later steps to look at something new.

**Flip diagnostic, all five models (ordinary; stress the same).** Fixed / broken in ppm of valid pixels, and the
share of pixels that move:

| Model | K1 -> K4 | K1->2 | K2->3 | K3->4 | K4->6 |
|---|---|---|---|---|---|
| attempt11 (with clDice) | 60.14 -> 60.27 | 983 / 998, 1.2% | 304 / 293, 0.26% | 153 / 177, 0.08% | 512 / 865 |
| K2b | 59.42 -> 59.94 | 1721 / 1507, 2.3% | 621 / 594, 0.58% | 352 / 366, 0.17% | 663 / 778 |
| cap2 | 58.52 -> 59.89 | 2784 / 2337, 3.1% | 1335 / 1323, 1.4% | 704 / 709, 0.58% | 765 / 1007 |

- **attempt11 is idle.** Step 1 does everything; later steps barely move, and what they move cancels out.
- **cap2 is the only model that really iterates.** clDice rises at every step (74.96 -> 76.14 -> 76.52 -> 76.69). Even
  when fixed = broken, late steps fix edges (K2->3: 404 vs 289) and road centrelines (+2.10 / -1.01%) and break interior
  or background pixels. The metrics weight edges and connectivity, so pixel-neutral steps still score positive.
  The cost is K1 (-0.9 vs K2b).
- **All models drift past K4,** mostly with new background false positives.
> **REVIEW THIS TARGET (Francesco, open):**
> 1. **cap2 suppresses K1.** Its later steps may only be finishing work the cap stopped step 1 from doing
>    ("catch-up"), not refining. At K4 it only ties K2b (59.89 vs 59.94), so the iteration bought nothing at the
>    final step. Before copying its late-step behaviour, check whether that behaviour exists without the cap.
>    For example: K2b's late steps restricted to pixels K2b's own K1 already got right / wrong. Or a cap-at-inference-only
>    probe on K2b (loads K2b, caps dy from step 2 on, no training).
> 2. **Pinholes.** Hole counts from `seams.py` (holes at K1 / K4): H0 41; **attempt11 123,750 / 123,661 (pinhole
>    model: its K1 clDice of 81 and "idle loop" reading are unreliable; exclude it from conclusions)**;
>    B0 1,115 / 1,549; K2b 915 / **1,637**; cap2 959 / 982. cap2 and K2b don't use the clDice loss and are not
>    pinhole models, but both sit about 25x above H0. **K2b adds about 700 holes between K1 and K4**, so part of its
>    late clDice / centreline gain could be hole-related. Check clDice with small holes filled (`calib.py`'s "filled"
>    variant) per K before trusting the centreline-gain argument. cap2's hole count stays flat.

- **Target: cap2's late-step behaviour with K2b's step 1.** Ideas (untested):
  - limit updates by input confidence rather than step index (step 1 gets a damaged y0 and can move freely;
    later steps, handed their own confident outputs, make small edge / centreline corrections);
  - a training-only cap or no-harm from step 2 on.
