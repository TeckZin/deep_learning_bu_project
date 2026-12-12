# Loop architecture review: why steps 2-4 idle, and what looped models do differently (2026-12-05)

> **Historical: dated plan.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../../README.md) and [architecture_timeline.md](../architecture_timeline.md).


Follow-up (2026-12-06): gaps in the recursion plan, the detach_y run and the diagnosis step: [`recursion_gaps.md`](recursion_gaps.md).
Added 2026-12-06: [section 5](#5-options-for-refinement-give-each-step-different-inputs-added-2026-12-06), options for giving each step different inputs (R1-R6).

Status (2026-12-05): **A1 = attempt12** running; **T1** (EMA, tracking only) on every new run; **T2** and **B1** (on K2b and on
attempt12) queued. Runs table at the end. T3, T5, A2, A3 not started. Baseline for every comparison: **K2b** (score 59.74, K4 - K1 +0.52).

Sources: K2b and comparison runs on the SCC (`runs/fdzeolla-attempt11-{b0-k2str,b0-k2str-s1,b0-cap2-s1,bce}/fold0/history.csv`),
the code in `project_a/cli/submission/` and `train.py`, and the papers in `docs/Papers/`
(RAFT, TRM = RecursiveNetworks, TrainedLoopModelsDoneRight I/II, RecurrentProcessing, TrainingLoopedTransformerHF),
plus web literature on recurrent/looped vision models (section 4).

## 1. What K2b's logs say

Loop diagnostics (50 fold-0 tiles, epoch 40, both seeds agree):

| | t1 | t2 | t3 | t4 | t5-t8 |
|---|---|---|---|---|---|
| train loss by step (s0) | 0.146 | 0.141 | 0.140 | 0.140 | (not trained) |
| mean abs dy (s0) | 3.84 | 1.92 | 1.07 | 0.77 | 0.70 -> 0.62 |
| mean abs dz (s0) | 0.38 | 0.19 | 0.14 | 0.10 | 0.07 -> 0.04 |

- **Step 2 is the last step that lowers the loss.** Steps 3-4 are flat in training too, not just at validation.
- **y never settles.** dy stays at about 0.65 from step 4 to 8 instead of going to 0, so the model keeps rewriting logits: this is
  the churn seen in the flips (fix ~ break). K8 < K4 (63.98 vs 64.50); only cap2 has K8 >= K4.
- **z contracts by about half per step.** The memory fades toward a fixed point while y does not.
- **Both state paths matter:** K4 with z reset each step 62.53, with no y feedback 61.06 (vs 64.50). So the loop is real; it is just
  front-loaded.
- **Optimization is not the limit:** gradient norm about 0.1 vs clip 1.0 (clipping fires on < 1% of iterations), and train
  loss still fell 9% from epoch 30 to 40 (supports the held 60-epoch run).

## 2. What the architecture carries between steps

```
step t:  tokens = fuse(tok_x(x, pool(E)), tok_y(y_t), tok_z(z_t))      x, E identical every step (image.cond=none)
         tokens = core(tokens)                                          4 layers, d=256, global attention
         dy, z_t+1 = head(tokens, y_t, z_t, E)                          conv stack writes both
         --> the core's 256-d output tokens are not part of the state: step t+1 never sees them
carried: y (1 channel logit, detached) + z (16 channels at H/4, written by the conv head, not by the core)
```

The core's output reaches the next step only through the head: per patch, 16 coarse-dy values (`proj`) and 16 `ctx`
channels go into the full-res conv stack, which writes dy and (pooled) z. So the core's 256 numbers per patch are squeezed
into a 1-channel logit change and a 16-channel z; anything else it worked out is recomputed next step
(`model.py:147-156`, `output_heads.py:163-186`).

- The core re-derives its whole reasoning every step from inputs that barely change (x and E are constant; y moves a little).
  With global attention, step 1 already sees everything, so later steps compute almost the same thing again.
- The only path from the core into z is through the head (coarse dy + 16 `ctx` channels -> conv stack -> pooled -> GRU).
- Parameters: total 4.03M of 10M, **core 3.16M of 5M** (the "4.74M / 5M" figure was attempt10's 6-layer core). The image CNN
  has 11k params and a ~7 px receptive field, yet removing its head path costs 1.1 points.

**What the papers say.** Every model whose extra iterations keep helping carries a full-width state written by the core:
RAFT (ConvGRU h, 128 ch, updates decoded from h; improves past its 12 training steps up to 200), TRM (two D=512 latents),
Huginn / Looped Models Done Right (the full residual stream, input re-injected every loop). The one model built like ours,
RecurrentProcessing (previous prediction + fixed backbone features only), **saturates after 2 loops**, the same shape as K2b
(+3.9 at K1, +0.5 after). The authors ask for "more varied outputs" from the recurrence, which is our problem statement.

## 3. Proposals

One change per run, on K2b flags, fold 0, 40 epochs, 2 seeds. Report score, K4 - K1, per-step deltas, flips, K8 vs K4.

### Architecture

| ID | Change | Why | Expected | Cost |
|---|---|---|---|---|
| **A1** | **Carry the core's tokens.** state = (z, h), h [B, N, d]. Core input = fuse(...) + W_h LN(h_t) (W_h zero-initialized, so it starts as K2b); h_t+1 = core output. h_0 = the step-1 token embedding without h (no core call in `initialize()`). Head unchanged. | The structural difference between models that keep improving (RAFT, TRM, Huginn) and those that saturate (RecurrentProcessing, ours). Steps 2-4 build on step 1's reasoning instead of redoing it; effective depth 4 layers x K. | K4 - K1 clearly above +0.52; K1 unchanged (zero-init). Reset ablation cost grows. | +66k params outside the core; h at 1024 px = 4096 x 256 per tile. `train.py` warm-up detach and `evaluation.py` dz need to handle a tuple state. `predict.py` treats state as opaque. |
| A2 | A1 with **decayed injection**: h_t+1 = core(lambda * h_t + W [x, y, z tokens]), lambda = learned per-channel decay < 1, exit norm kept (core already ends in LayerNorm) | Looped Models Done Right I/II: diagonal decay + exit norm needed for stable loops; orthogonal injection (II, Table 3) a further small gain | Same as A1, more stable for K > 4 | ~0 extra |
| A3 | **Core writes z directly**: add Linear(d -> Cz x (p/s)^2) from core tokens into the GRU candidate | z is the only carried spatial state, but only the conv head writes it | Smaller step; try only if A1 is too heavy | ~66k |
| B1 | **Bigger image-only trunk on the head path** (e.g. 2-3 stages with downsampling, ~0.3-1M params, still image only, inside `step()`) | Head path carries most of the CNN's value; BIoU (~16) has most headroom; 2/3 of errors are missing/false road pieces > 3 px from an edge, beyond a 7 px receptive field | K1 and K4 both up (general gain, not a loop gain), BIoU up | 4x compute (rerun every step); activation memory. **Also try a middle size** (see "B1 size: in-between" below) |

#### A1 design = attempt12

```
initialize(f, y0):  z0 = Memory(x, y0);  h0 = zeros [B, d, h_p, w_p]          # no core call
step(f, (z, h), y): tokens = tok(x, E, y, z) + W_h(LN(h))                     # W_h Linear(256, 256), zero-init
                    tokens = core(tokens, rope)                               # still ONE call
                    dy, z' = head(tokens, y, z, E)
                    return (z', tokens), y + dy                               # core output is the carried h
```

- Zero-init W_h: at init every step equals K2b, so K1 is not put at risk; training adds the h path only if it helps.
- h0 = 0 lets the model tell step 1 from later steps through the state (prefix-consistent, never knows K).
- The core ends in LayerNorm, so h stays bounded for any K (Looped II needed this exit norm).
- h is not detached (full BPTT over 4 steps = 16 layers); y stays detached.
- State becomes a tuple: `predict.py`, `infer.py`, `examples.py` pass it through unchanged; only `train.py` (warm-up detach)
  and `evaluation.py:118` (dz) need tuple handling. Config flag `memory.carry_tokens` (default off, old checkpoints load).
- Tests: W_h = 0 gives K2b's outputs exactly; K2 = first 2 steps of K4; tuple state passes `predict_tensor` (one core
  call per step, reset-state); parameter count.
- Run `b0-tokcarry` = K2b + `--set memory.carry_tokens=true`. Expect `no-mask-feedback` to cost less than in K2b (h also
  carries information); `reset-state` should cost more.

A1 is the main bet. B1 is the main capacity bet and should come after A1, so per-step gains can be attributed.

### Training configuration

| ID | Change | Why | Expected |
|---|---|---|---|
| **T1** | **Weight EMA 0.999**, validate and export the EMA weights | TRM Table 1: 79.9 -> 87.4 with EMA; free; seed spread is ±0.3-0.4 and EMA usually narrows it | Small gain at every K, smaller seed spread |
| **T2** | **Supervise past K4**: `--steps 6`, weights e.g. 1,1,0.5,2,0.5,0.5 (K1, K2, K4 keep their share) | Looped Models Done Right II: "supervising many depths penalizes states that drift"; RAFT trains 12 steps and is stable at 200. K2b drifts after K4 because K4 is the last step it ever saw | K8 >= K4, fewer broken pixels at K3-K4, stress K4 up |
| T3 | **Random training depth with full gradient**: K ~ U{2..6} per batch, loss on every step, K1 weight fixed | II §3.1 / Table 17: sampled depth + gradient window >= 4 ~ full backprop. Our K3 failed because its window was short (TRM: 1-step gradient 56.5 vs full 87.4) and 50% of batches skipped the y0 start | Depth-robust loop without the K3 K1 loss |
| T5 | **Path-independent state**: with prob 0.5 per batch, z_0 = noise or zeros instead of `Memory(x, y_0)` (and h_0 noise with A1) | Anil et al. 2022: mixed initial states + random depth make later steps converge instead of churn; K2b damages y but never z | K8 >= K4, lower dy at t5-t8; small K1 risk (watch it) |
| T4 | **60 epochs** (held) | Train loss still -9% over epochs 30-40; 2 of 3 runs gained ~+0.8 val in the last 10 epochs | K1 and K4 up; watch that it doesn't only help K1 |

Combine later: A1 + T1 + T2 is the candidate recipe if each wins alone.

### Not recommended (from this review)

- More core depth (4 = 6 layers already) or the TRM no-grad warm-up as tried (contradicted by II and TRM's own table for an anytime K1/K2/K4 target).
- Loss-only ways to force later steps (caps, no-harm): every one traded K1 for K4.
- A step-index embedding (HF blog, Looped I's per-iteration experts) only if the TA allows `step()` to know t.

## 4. Web literature (looped / recurrent models on images)

No paper shows a weight-tied looped transformer on segmentation gaining cleanly from more iterations. Image refiners gain
a little and saturate early; RAFT and DEQ-Flow (optical flow) are the exceptions, and both carry a rich hidden state.
Items marked (preprint) are 2026 arXiv only; numbers marked (unverified) were not checked in the full text.

| Work | Carried | Training | Evidence on images |
|---|---|---|---|
| RAFT (ECCV 2020, 2003.12039) | flow + ConvGRU h | sequence loss 0.8^(N-i), flow detached | keeps improving past training depth (unverified numbers) |
| DEQ-Flow (CVPR 2022, 2204.08442) | fixed point of one update | phantom gradient + sparse fixed-point correction loss | beats RAFT at equal compute; notes RAFT GRUs oscillate rather than converge |
| SegRefiner (NeurIPS 2023, 2312.12425) | mask + per-pixel fine/coarse state | T=6, GT mask degraded at a random strength | COCO mask AP 39.8 -> 41.9, boundary AP 27.3 -> 32.6 over 5 steps, then flat |
| Path independence (NeurIPS 2022, 2211.09961) | weight-tied state + input injection | half zero / half noise initial state, random depth | path-independent nets improve with more test steps; others degrade past training depth |
| Deep thinking (NeurIPS 2022, 2202.05826) | state + re-injected input | progressive loss (no-grad prefix, then k grad steps) | 9x9 -> 59x59 maze extrapolation |
| IT³ (ICML 2025, 2410.04201) | own prediction as input | trained toward idempotence | includes **aerial road segmentation**, gains over 5-15 test iterations (loss unverified) |
| Self-conditioning (Analog Bits, ICLR 2023) | previous estimate, stop-grad | 50% of steps fed a zero estimate | protects the first pass while training refinement |
| LoopViT, ViTRM, SR-ViT (preprints) | all tokens / latent tokens | final or deep supervision | small gains that saturate by T=3; SR-ViT: "simply increasing recursion depth does not reliably improve performance" |

**What this adds to section 3:**
- Progressive loss = our K3, which lost K1 -1.6. It targets extrapolation on a final-step-only metric, not anytime K1/K2/K4
  quality, so it doesn't transfer as tried (same conclusion as section 3, T3).
- K2b's random-strength damage is already the SegRefiner / CascadePSP recipe, and it is our only clear win. It covers y but not z: see T5.
- Fixed-point / idempotence penalties are close to our no-harm loss, which froze the loop. Use one only at a low weight
  and only on steps past K4 (T2's extra steps), never on step 1.

## Suggested order

1. T1 (EMA): free, run with everything else.
2. A1 (token latent) vs K2b, and T2 (supervise to 6) vs K2b, in parallel.
3. Winner(s) combined; then B1 (bigger image trunk) on top; then T4 (60 epochs) for the final recipe.

## attempt12 runs (A1, one change vs K2b)

`attempt12` = attempt11 + `memory.carry_tokens=true` (+66,304 params, core unchanged at 3,159,552; total 4,093,314).
`experiments/attempt12.json` = K2b's recipe exactly (edge 4, dice 0.25, no clDice, y0 damage offgrid 0.5 at strength
0.25-1, detach y, lr 3e-4, 40 epochs); only `arch` differs. Older presets and checkpoints load with the flag off and
unchanged keys. Code: `submission/config.py`, `submission/model.py` (`carry`, `state_parts`, `detach_state`), `train.py`
(warm-up detach), `evaluation.py` (`diag_dh_t*`); tests `tests/test_carry_tokens.py` (zero-init attempt12 = attempt11
exactly, prefix consistency, tuple state through `predict_tensor`).

| Run | Train job | Diagnostics | Result |
|---|---|---|---|
| `fdzeolla-attempt12` (seed 0) | 9112290 | seams 9112292, flips 9112293, unc 9112296 | pending |
| `fdzeolla-attempt12-s1` (seed 1) | 9112291 | seams 9112294, flips 9112295 | pending |

On check: diag/final.py with these two + K2b; per-step deltas, flips, `diag_dh_t*`, K8 vs K4, reset / no-feedback ablations,
`grad_carry`. Win: K4 - K1 clearly above +0.52, K1 within noise of 59.48, score >= 59.74.

## Queued after attempt12 (2026-12-05, fold 0, 40 epochs, 2 seeds, all with `--ema-decay 0.999`)

**T1, EMA (tracking only).** `--ema-decay D` keeps an EMA copy of the weights (d = min(D, (1+n)/(10+n))). At each
validation it is scored at K1/K2/K4 plus stress K4 (history `val_ema_*`, `val_ema_score`) and saved as
`refiner_ema.safetensors`. It never touches the loss, the gradients, the optimizer or `refiner_best` selection.
`tests/test_ema.py` checks that the raw weights are bit-identical with and without it. The attempt12 runs started without it
(restarting would have put them behind the queue below).

**T2, supervise past K4.** `--steps 6 --step-weights 1,1,0.4,2,0.3,0.3`: K1, K2 and K4 keep exactly K2b's shares
(0.2 / 0.2 / 0.4); K3, K5 and K6 share the remaining 0.2. About 1.5x the compute of K2b.

**B1, image-only U-Net trunk.** `image.trunk=unet` (`submission/image.py: ImageUNet`): levels at strides 1/2/4/8 with
channels 32/64/96/128, GroupNorm, skips back to full resolution, output 24 channels (same E as the flat CNN, so tokens,
head and point head are unchanged). +908k params (total 4.92M on K2b, 4.99M on attempt12; core unchanged), receptive
field about 100 px vs 7 px. It sees only the image (TA ruling), so E is the same at every step and is recomputed every
step. Old configs load as `trunk=flat`. Tests: `tests/test_image_trunk.py`. B1 on K2b vs K2b isolates the trunk; B1 on
attempt12 vs B1 on K2b isolates the token carry with the bigger trunk.

**B1 size: in-between (to do).** The queued U-Net jumps from 11k to 908k image parameters (82x). Run a middle size too,
so a win or a loss can be read as a size curve rather than one point. No new code: `--set image.trunk=unet
--set image.trunk_channels=...`. Parameter counts are measured; receptive fields are rough estimates:

| `trunk_channels` | Levels | Image params | Receptive field (approx.) |
|---|---|---|---|
| flat (current) | 1 | 11,088 | ~7 px |
| `24,48` | 2 | 58,848 | ~20 px |
| `16,32,64` | 3 | 119,304 | ~45 px |
| `16,32,48,64` | 4 | 228,168 | ~100 px |
| `32,64,96,128` (queued) | 4 | 907,896 | ~100 px |

Suggested: `16,32,48,64` first. It has the same depth and receptive field as the queued U-Net at a quarter of the parameters,
so it separates "more context" from "more capacity". Add `16,32,64` if the full U-Net helps, to find where the receptive
field stops mattering. Run on K2b (or on whichever recipe wins) after the queued B1 results.

| Run | Recipe | Train jobs (s0 / s1) | Diagnostics (s0 / s1) | Result |
|---|---|---|---|---|
| `attempt11-k2b-t2` | K2b + T2 | 9112333 / 9112337 | seams 9112334 / 9112338, flips 9112335 / 9112339, unc 9112336 | pending |
| `attempt11-k2b-unet` | K2b + B1 | 9112340 / 9112344 | seams 9112341 / 9112345, flips 9112342 / 9112346, unc 9112343 | pending |
| `attempt12-unet` | attempt12 + B1 | 9112347 / 9112351 | seams 9112348 / 9112352, flips 9112349 / 9112353, unc 9112350 | pending |

Run folders: `runs/fdzeolla-<run>[-s1]/fold0/`.

**Checks when these runs start / finish:**
1. **B1 memory and epoch time.** The U-Net reruns at every step (4x per batch). Read `peak mem` and the epoch time in the first
   epochs of the log (`logs/unet.<job>.log`, `logs/a12u.<job>.log`) against K2b (about 3h10m for 40 epochs). If an epoch is
   much slower than K2b's or memory is near the GPU limit, the 12 h job limit or 1024 px inference is at risk.
2. **B1 bypass check.** A strong image-only trunk could start segmenting by itself and leave the loop with nothing to do.
   `diag_quality_k4_reset` and `diag_quality_k4_nofeedback` must stay clearly below `diag_quality_k4` (K2b at epoch 40:
   62.5 and 61.1 vs 64.5), and K0 -> K1 should not absorb all of the gain.
3. **T2 cost.** 6 unrolled steps instead of 4 means about 1.5x K2b's compute (estimate about 4.7 h), within the 12 h limit. Check the
   real epoch time and peak memory, and confirm `train_y5` / `train_y6` are logged.
4. Once each run has started: its `run.json` has the intended `arch`, `set`, `steps`, `step_weights`, `ema_decay` and K2b loss
   flags (not checked at queue time, since no run had started).

## 5. Options for refinement: give each step different inputs (added 2026-12-06)

Written on 2026-12-06, after the attempt12 (A1), T2, B1, 80-epoch and no-detach results.

**What the logs show** (last diagnostic row of each run; 50 rural fold-0 tiles, so compare runs with each other, not with full
validation):
- **z converges in every run.** |dz| halves every step (0.4 -> 0.2 -> 0.15 -> 0.1 -> ... -> 0.03 at t8) and the GRU gate stays
  at about 0.4-0.5. No run changed this: T2, the U-Net trunk, no-detach, SPADE and cnncat all have the same profile. A1 only
  lowered the gate, because h took over, and h settled even faster (|dh| 0.62 -> 0.14 -> 0.015).
- **y churns or settles depending on the seed, not the recipe.** |dy| halves until t3, then levels off at 0.35-0.9 in most
  runs. It settles fully only in k2b-e80 s0 (0.03 at t8), t2-e80 s1 (0.12) and attempt12 s0 (0.10).
- **After step 2 the diagnostic loss falls but quality doesn't.** In SPADE, cnncat and no-detach the loss keeps falling to t8
  while K8 < K4. This suggests the late |dy| is mostly logits getting more confident (beyond |y| = 10 the tokenizer cannot even
  see it), not pixels changing class. Not yet measured: |dy| split into confident and uncertain pixels.
- **T2 stops the drift but doesn't add late gains:** K8 ~ K4 on both seeds, K2 -> K4 about +0.12.
- **Conclusion:** later steps stall because their input barely changes (x and E are constant, y moves a little), not because
  the carried state is too small. A1 (more state) and A3 (a direct core -> z path, a subset of A1) don't address this.

**What the literature does.** Refiners that keep improving with more iterations let the current estimate decide what the next
step reads, or feed back an error signal. Models that re-read the same input with a richer latent (TRM, looped transformers,
DEQ) work on reasoning tasks; on images the one built like ours (RecurrentProcessing) stops improving after 2 loops.

| Family | Examples | What changes per step | Fits our rules? |
|---|---|---|---|
| Read the input where the estimate points | RAFT (correlation lookup around the current flow), Cascade R-CNN (re-pool at the refined box), Deformable DETR (sample around the current boxes), Mask2Former (attention limited to the previous mask), PointRend, Mask Transfiner | which features are read | yes: driven by y, no step index |
| Feed back an error signal | Iterative Error Feedback, learned gradient descent / primal-dual, interactive segmentation clicks (RITM, SAM) | an error map of the current estimate | yes, with signals computed from y (no GT at test time) |
| Corrupt or mask the input | diffusion / SegRefiner, MaskGIT / Mask-Predict, self-conditioning, path independence | noise level or mask | diffusion needs t (ruled out); MaskGIT style = attempt13 |
| Change resolution or crop | CascadePSP, coarse-to-fine RAFT / PWC-Net | scale | only if driven by the state (then it becomes the first family) |
| Same input, richer latent | TRM, Huginn / Looped I-II, Deep Thinking, DEQ, RecurrentProcessing | nothing | this is our current loop |

**Options** (none implemented; one change per run on the current base, 2 seeds; ranked by fit):

| ID | Change | Why | Expected | Cost |
|---|---|---|---|---|
| **R1** | **Attention bias driven by y.** Add a per-key bias to the core's attention from tok_y's uncertainty (4p(1-p)) or from the commit mask, so tokens attend more to uncertain or unfrozen patches (Mask2Former-style). Zero-initialized scale, so it starts as the base | The attention pattern changes as y changes, so each step reads differently | K2 -> K4 gain; K1 unchanged (zero-init) | ~0 params; one change in the RoPE layer |
| **R2** | **Local lookup around y.** Sample E (or the raw image) at offsets around road edges and skeleton endpoints of the current y, pool per patch, add to tok_x (RAFT-style) | The features read move with the estimate; aims at the gaps and false pieces that make up ~2/3 of errors | Better clDice / BIoU at K2-K4 | small; `grid_sample` |
| **R3** | **Fixed (not learned) error maps of y as inputs:** skeleton endpoints, break candidates, small components of y > 0, as extra channels of tok_y and of the head stack | Error feedback without GT; these change whenever y changes. tok_y could learn them in principle, but providing them is free | Fewer broken roads at K2-K4 | ~0 params; skeletonize per step (check speed at 1024 px) |
| R4 | **Commit mask as input** (attempt13 `commit_input`, already built and on in the attempt13 runs) | MaskGIT style: later steps know which pixels are still open | judged by the attempt13 runs | built |
| R5 | **K7e reads only unfrozen pixels** (K7e + attempt13) | Combines the first family (re-read points) with the commit mask | gated on the k7e diagnostics | Sam's code + attempt13 |
| R6 | **z gate biased toward keeping**: initialize the bias of the update gate u at -2 (u ~ 0.12 instead of ~0.45), optionally add RAFT's reset gate | Today about half of z is overwritten every step (~17% of z_0 left after 3 steps). The literature gates memory so that it lasts | Small; A1's richer memory gave nothing. First log abs z and the spread of u | ~0 params (reset gate +~12k) |

Not recommended: removing the z gate. Memory in GRUs, LSTMs and RAFT is gated (or residual with a norm, in looped
transformers) so that it can last and stays bounded over K. Without it, z would be fully rewritten every step.

Suggested order: wait for attempt13 (R4) and the k7e diagnostics (R5); then R3 (cheapest, aims at the main error type) and
R1; R2 if R1 shows that reading different places helps.
