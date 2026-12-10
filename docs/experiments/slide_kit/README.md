# Slide kit: hypotheses 1, 3, 4, 5, 6, 7b, P, P2

Presented model: **C** = U-Net SPADE + T2 + image lr ×3 (section P2), final EMA, seed 0 for examples. imglr3 is kept as the reference.

Fold 0, final-epoch EMA weights unless noted. Seed spread ±0.3–0.4: smaller gains are noise.
Score = 0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4. Background for every claim: [design_hypotheses.md](../design_hypotheses.md).

## Where things are

| Need | Location |
|---|---|
| Model diagram, presented model C = LITL Refiner (intro slide) | [litl_refiner_architecture.png](litl_refiner_architecture.png) (source [.svg](litl_refiner_architecture.svg), regenerate with `python3 make_model_diagram.py .`; per-module params from C's run.json) |
| Image CNN of C (U-Net + SPADE, zoom-in of the "Full-Resolution CNN" box) | [unet_spade_cnn.png](unet_spade_cnn.png) (source [.svg](unet_spade_cnn.svg), regenerate with `python3 make_cnn_diagram.py .`; focus on where the carried state enters: SPADE γ/β on the bottleneck and every decoder level; U-Net muted; SPADE 49k params from `ImageUNet`, trunk_channels 16,32,48,64) |
| Model descriptions (what each run changed) | [architecture_timeline.md](../architecture_timeline.md) (one row per run) |
| Scores by K, stress, z-reset / no-feedback, urban/rural | [k_tables.md](../k_tables.md): Compact summary; §2 "Interventions at K4"; §2 "By domain" |
| Older models on one evaluator (a7, a10, headC, B0, K2b) | `project_a/cli/weights/reeval_s0/table.md`, `reeval_s1/table.md` |
| K-sweep data for charts | [ksweep_ema.csv](ksweep_ema.csv) (model, seed, set, mode = plain / reset / no-feedback, group, K, metrics); stacked SPADE runs A/B/C included (section P2); C also has modes `state-frozen` / `spade-off` (SPADE ablation, K0–K4 only) |
| Image → mask examples, presented model (C) | [C gallery](../attempt11_spade_t2lr3_e80_ema_examples/README.md): random, improves, late, uses_z, worst, best; [C picked tiles](../attempt11_spade_t2lr3_e80_ema_picks/README.md) |
| Same image across milestones (a7 → … → T2 → imglr3 → C) | [progression gallery](../progression_a7_to_spade_t2lr3_ema/README.md) |
| Training curves, C | [s0](../attempt11_k2b_t2_unetmid_spade_imglr3_e80_curves/README.md), [s1](../attempt11_k2b_t2_unetmid_spade_imglr3_e80_s1_curves/README.md) |
| Future work slides (6 items, 3-slide layout) | [future_work.md](future_work.md) |
| Reference model imglr3 | [gallery](../attempt11_k2b_t2_imglr3_e80_ema_examples/README.md), [progression](../progression_a7_to_imglr3_ema/README.md) |

Panel colors: white = road hit, red = false road, blue = missed road, black = background.

## Presented model

| Model (2 seeds) | Score | K4−K1 | After K4 | Gallery |
|---|---|---|---|---|
| imglr3 (T2 + image-CNN lr ×3), reference | 61.25 | +1.09 | flat to K8 | yes |
| U-Net SPADE (U-Net CNN conditioned on the loop state, 4 steps) | 61.20 | +0.85 | −0.34 by K8 | no |
| **C: SPADE + T2 + imglr3 (section P2)** | 61.25 | +1.06 | flat to K8 | yes |

Presented: **C** (decided 12-09). It ties imglr3 on score, has the largest K4−K1 on s0, and its CNN is shown to be in the loop (P2 ablation).

---

## 1. Encoder instead of decoder

- **Claim:** one self-attended token per patch (features + answer + memory) lets each patch revise its answer. A cross-attention decoder doesn't learn to revise.
- **Design decision:** attempt10 replaced attempt7's decoder with a single encoder over fused tokens.
  - Prior work: DiT (Fig. 5) cross-attention lost to adaLN-Zero at ~15% more FLOPs; RAFT concatenates context into every update; SAM adds its dense mask prompt to the image embedding. Cross-attention is for tokens not aligned with the image (text, queries). It would also cost a second N×N attention (N = 4096) and ~0.26M params per layer.
- **Comparable models:** a7 = decoder, retrained on the a10 recipe; a10 = encoder. Both 40 epochs, seed 0. See architecture_timeline rows 0–1 and [attempt10_results.md](../attempt10_results.md).
- **Scores** (reeval_s0):

  | Model | Score | K1 | K4 | K4−K1 | Loop checks |
  |---|---|---|---|---|---|
  | a7 decoder | 57.64 | 57.80 | 57.73 | −0.07 | 4/12 |
  | a10 encoder | 59.66 | 59.59 | 59.85 | +0.27 | 9/12 |

  - **Matched size (strongest point):** 4-layer a10 (~4.1M params) K4 59.91 vs a7 (4.02M) 57.73 → +2.2 at the same size and recipe (training eval, [attempt10_results.md](../attempt10_results.md)).
  - Gain in every metric at K4: IoU +2.43, clDice +2.22, BIoU +1.36.
  - Loop settles better: |dy| at t=8 0.48 (a7) vs 0.13 (a10).
  - a7 plateaus (best epoch 35, +0.2 after epoch 25); a10 still rising at epoch 40. Train loss y4 0.463 vs 0.391.

- **Examples:** progression gallery, `a10_beats_a7` (urban/2378, rural/2697): compare rows a7 and a10. `a7_late` shows the decoder not changing after K1.
- **Caveats:** single seed, 40 epochs. a7 → a10 also added RoPE and the CNN (without the CNN, a10 still beats a7: 58.39 vs 57.73). Without RoPE (additive position), a10 still beats a7: 58.92 vs 57.73. No single run removes both RoPE and the CNN, and the minimal swap (`attempt10-xattn`) was never run, so claim "encoder design + its parts", anchored on the matched-size result.

## 3. Full-resolution image CNN inside the loop

- **Claim:** 16-px patch tokens can't place road edges. A light full-resolution CNN supplies them to every step, mainly through the output head.
- **Design decision:** an image CNN inside step(). Its output E feeds the tokens and the full-resolution head.
- **Comparable models:** K2b with the CNN removed from both paths, from the head only, or from the tokens only. 40 epochs, 2 seeds. See architecture_timeline row 8a and [outstanding_diagnostics.md](../outstanding_diagnostics.md) §E (E2).
- **Scores:**

  | Variant | Score | K4−K1 | BIoU K4 |
  |---|---|---|---|
  | K2b (tokens + head) | 59.74 | +0.52 | 16.22 |
  | head only (`notok`) | 59.15 | +0.08 | 15.86 |
  | tokens only (`nohead`) | 58.60 | +0.20 | 14.27 |
  | no CNN (`noimg`) | 58.78 | +0.41 | 14.03 |

- **Examples:** C gallery `improves/` (urban/2378, rural/3023). Row 3, the probability maps, shows sharp edges from K1 on vs H0's blobs. No gallery exists for the no-CNN model (SCC job, see end).
- **Caveats:**
  - In imglr3, E sees only the image, so it is identical at every step. In C it is conditioned on the loop state (P2).
  - Image lr ×3 raises K4−K1 (+0.72 → +1.09), but the image-CNN gradient went down, so don't claim it fixed gradient starvation.
- **If asked "then the CNN isn't really in the loop":** in C it is. Its U-Net is conditioned on (p, 4p(1−p), z) every step; freezing that state at step 1 costs −2.20 / −1.58 at K4 and the loop goes backwards (P2, panel urban/2064).

## 4. Spatial memory z (stride 4)

- **Claim:** z carries per-pixel state below patch size (uncertainty, earlier edits) that the near-binary y can't, so later steps don't undo good edits.
- **Design decision:** 16-channel memory at stride 4, carried across steps.
- **Comparable models:**
  - Interventions at inference on the same model: z reset before every step; no feedback (every step gets y0 instead of y_t). Not retrained.
  - One-step control: same parameters, trained for 1 step.
  - a10 with z at stride 16 (40 epochs).
- **Scores:** k_tables §2 "Interventions at K4".

  | Model | K4 | z reset | no feedback |
  |---|---|---|---|
  | imglr3 s0 / s1 | 61.54 / 61.76 | −2.43 / −2.91 | −2.38 / −1.98 |
  | U-Net SPADE s0 / s1 | 61.77 / 61.33 | −2.36 / −2.06 | −2.06 / −1.59 |
  | **C s0 / s1** | 61.71 / 61.62 | −3.26 / −2.33 | −2.39 / −3.01 |
  | one-step | 55.34 | +1.24 | +0.43 |

  Per tile (both seeds agree): z helps 343 tiles, hurts 53 for C (imglr3: 339 / 50). z at stride 16 instead of 4: −0.36 (a10).
- **Examples:**
  - C gallery `uses_z/` (urban/1678, urban/3868): row 2 shows K4 vs K4 with z reset, and where they differ. C picks rural/672: z reset 68.2 → 57.8.
  - [attempt10 gallery](../attempt10_examples/README.md) `uses_z/01_urban_3868.jpg`: with z reset, false road appears on bare ground.
  - Ranked tile ids for a custom figure: `project_a/cli/weights/c2_rankings_c/ids_z_helps.txt`.
  - Chart: ksweep_ema.csv, set=ordinary, group=all, quality vs K for each mode.
- **Caveats:** these are inference-time interventions, not retrained controls: they show the model uses z, not that training without z would be worse. z shrinks by about half per step.

## 5. Random-strength damage of y0 (K2b)

- **Claim:** later steps receive almost-right answers. Training step 1 on mildly damaged y0 teaches small corrections, and the shared weights reuse that skill at steps 2–4.
- **Design decision:** during training only, half the tiles get one of six structured damages applied to y0 (blur, unsure blobs, sign flips, gaps, false strokes, temperature), blended at strength s ~ U(0.25, 1). Full description: design_hypotheses §5.
- **Comparable models:** B0 = same recipe with full-strength damage only; K2b = random strength. 40 epochs, 2 seeds. See architecture_timeline and outstanding_diagnostics §E (E1).
- **Scores** (reeval):

  | | Score s0 / s1 | K4−K1 s0 / s1 | Loop checks s0 / s1 |
  |---|---|---|---|
  | B0 | 59.42 / 59.51 | +0.42 / +0.13 | 10 / 9 of 12 |
  | K2b | 59.70 / 59.77 | +0.52 / +0.51 | 11 / 12 of 12 |

- **Examples:**
  - [B0 vs K2b same-tile gallery](../attempt11_k2b_cap2_b0_compare/README.md), `k2b_beats_b0/` (rural/2697, rural/3023).
  - Progression gallery, rows B0 and K2b.
- **Caveats:**
  - The score gain (+0.26) is noise: present the loop gain.
  - Only y0 is damaged, so the transfer to steps 2–4 is inferred, not measured.
  - Damaging later steps' inputs (y_t) too was unstable or gave no gain.

## 6. Loss without soft clDice

- **Claim:** soft clDice rewards 1-px holes inside predicted roads. They inflate clDice, hurt BIoU, and leave the later steps nothing real to fix.
- **Design decision:** loss = BCE with edge pixels weighted ×4, plus 0.25 Dice, no clDice.
- **Comparable models:** head C = with clDice 0.2 and Dice 1.0; B0 = without clDice. 40 epochs, 2 seeds. See [cldice_pinholes.md](../cldice_pinholes.md) and outstanding_diagnostics §E (E3).
- **Scores** (reeval, s0 / s1):

  | | Score | clDice K4 | BIoU K4 | K4−K1 | Holes K1 (s0) |
  |---|---|---|---|---|---|
  | head C | 60.12 / 59.70 | 81.3 / 81.0 | 12.7 / 12.7 | +0.14 / +0.01 | 123,741 |
  | B0 | 59.42 / 59.51 | 76.3 / 76.2 | 16.2 / 16.3 | +0.42 / +0.13 | 1,109 |
  | C (presented) | 61.28 / 61.23 | 78.7 / 78.0 | 17.8 / 17.5 | +1.11 / +1.02 | 720 |

- **Examples:**
  - **Ready slide:** [pinhole_slide.png](pinhole_slide.png) (16:9), figure only [pinhole_skeleton_strip.png](pinhole_skeleton_strip.png): same crop as the TA example, with the Zhang skeleton in red (8,486 px with holes vs 2,355 filled). Regenerate: `project_a/cli/.venv/bin/python make_pinhole_slide.py`.
  - [cldice_pinholes/urban_3663_zoom.png](../cldice_pinholes/urban_3663_zoom.png): the TA's own example.
  - [head C gallery](../attempt11_examples/README.md): speckled roads at full-tile scale.
- **Caveats:**
  - Two settings changed together (clDice 0.2 → 0 and Dice 1.0 → 0.25), so present it as a "loss recipe".
  - The score went down 0.44, and test clDice −5.6 vs attempt10. Say we traded the metric for real boundaries and a working loop.

## 7b. T2: supervise 6 steps, weighted, with EMA

- **Claim:** supervising beyond K4 (steps 5–6) keeps the loop from drifting after K4 and makes the K1→K4 gain stable across seeds.
- **Design decision:** train with 6 steps instead of 4, per-step loss weights 1, 1, 0.4, 2, 0.3, 0.3 (largest on K4), and EMA weights (decay 0.999). Every later model (imglr3, C, ViT-L) builds on T2.
- **Comparable models:** K2b-e80 = K2b trained for 80 epochs (4 steps, equal weights); T2-e80 = same plus the T2 recipe. 2 seeds. See architecture_timeline (T2 rows) and outstanding_diagnostics §E (E4).
- **Scores** (EMA, k_tables §1; K8 from reeval raw weights):

  | Model | Score (2 seeds) | K4 s0 / s1 | K4−K1 s0 / s1 | K8 − K4 s0 / s1 |
  |---|---|---|---|---|
  | K2b-e80 | 60.59 | 60.55 / 61.21 | +0.40 / +0.97 | 0.00 / −0.34 |
  | T2 | 60.99 | 61.31 / 61.26 | **+0.72 / +0.72** | −0.04 / −0.13 |
  | imglr3 (built on T2) | 61.25 | 61.54 / 61.76 | +0.95 / +1.24 | −0.05 / −0.09 (EMA) |
  | C (built on T2) | 61.25 | 61.71 / 61.62 | +1.11 / +1.02 | −0.06 / −0.06 (EMA) |

  Full K0–K8 curves for T2, imglr3 and C: ksweep_ema.csv (no K-sweep for K2b-e80). T2 is also what keeps the SPADE stacks flat after K4 (P2: B, C vs A).
- **Examples:** [K2b-e80 vs T2 same-tile gallery](../compare_e80_t2_k2b_unetmid/README.md):
  - `T2_beats_K2b80/` (urban/3951, rural/3046);
  - `T2_late/` (rural/275, urban/2440): T2 still improving at steps 2–4;
  - `K2b80_beats_T2/` for the counter-examples.
  
  Per image, T2 is +0.30 better on average: better on urban (+1.09), worse on rural (−0.82).
- **Caveats:**
  - Steps, weights and EMA are bundled: no separate ablation of each.
  - The score gain (+0.40) comes mostly from seed 0 (s1 +0.06).
  - Present it as stability (the same K4−K1 on both seeds, little drift after K4), not as a score win.
  - The step weights were picked on fold 0, so they are slightly optimistic.
  - Most per-image wins already show at K1, so part of the gain is a better first step, not later steps.

## P. CNN conditioned on the loop state (U-Net SPADE)

- **Claim:** later steps stall because their inputs (x, E) are the same every step. A CNN that also sees the state (p, uncertainty, z) would give each step new information.
- **Design decision:** U-Net image CNN whose features are modulated by SPADE γ/β computed from (p, 4p(1−p), z).
- **Comparable models:**
  - unetmid = the same U-Net without the conditioning, 80 epochs.
  - b0-cnncat / b0-spade = flat CNN with the state concatenated / SPADE-conditioned, 40 epochs.
  - C = SPADE + T2 + imglr3, the presented model (P2).
  - See architecture_timeline rows 8, 23, 24 and k_tables.
- **Scores** (2-seed means; steps 2→4 = K4 − K2):

  | Model | Epochs | Score | K4−K1 | Steps 2→4 | Pixels changed K3→K4 |
  |---|---|---|---|---|---|
  | b0-cnncat | 40 | 59.47 | – | – | – |
  | b0-spade | 40 | 59.43 | +0.39 | – | – |
  | unetmid | 80 | 60.91 | +0.83 | +0.23 | 0.22 % (raw weights) |
  | **U-Net SPADE** | 80 | 61.20 | +0.85 | +0.27 | 0.31 % |
  | imglr3 | 80 | 61.25 | +1.09 | +0.30 | 0.26 % |
  | **C** (SPADE + T2 + imglr3) | 80 | 61.25 | +1.06 | +0.33 | – |

  K-sweep: ksweep_ema.csv. SPADE peaks at K4 and drops 0.34 by K8; imglr3 stays flat.
- **Examples:** use C's (P2). Chart: quality vs K for U-Net SPADE vs C vs T2 (ksweep_ema.csv).
- **Caveats:**
  - +0.29 over unetmid is noise.
  - SPADE changes slightly more pixels late, but past K4 those changes break more than they fix (trained for 4 steps, not T2's 6).
  - SPADE + T2 / + lr ×3 runs: done, see section P2.


## P2. Stacked SPADE: + T2 and / or + image-CNN lr ×3 (A, B, C)

- **Claim:** SPADE (CNN sees the state), T2 (6 supervised steps) and imglr3 (image CNN lr ×3) fix different things, so stacking them should add up.
- **Design decision:** three 80-epoch, 2-seed runs on U-Net SPADE: A = + imglr3, B = + T2, C = + T2 + imglr3. Same evaluator and diags as the other candidates ([handoff](../stacked_spade_runs_handoff.md)).
- **Comparable models:** U-Net SPADE (base, section P), imglr3 (reference). **C is the presented model.** Run names in the handoff; K-sweeps in ksweep_ema.csv as `SPADE+imglr3 (A)`, `SPADE+T2 (B)`, `SPADE+T2+imglr3 (C)`.
- **Scores** (EMA, ksweep; s0 / s1, 2-seed mean in brackets):

  | Model | Score | K4 | K4−K1 | Steps 2→4 | K8−K4 | BIoU K4 | Loop checks |
  |---|---|---|---|---|---|---|---|
  | U-Net SPADE | 61.48 / 60.93 (61.20) | 61.77 / 61.33 | +0.71 / +0.98 | +0.27 | −0.54 / −0.15 | 17.81 | 12/12 |
  | A: + imglr3 | 60.91 / 60.60 (60.75) | 61.26 / 61.09 | +0.68 / +1.00 | +0.30 | −0.94 / −0.34 | 17.47 | – |
  | B: + T2 | 61.27 / 61.04 (61.16) | 61.65 / 61.29 | +0.82 / +0.59 | +0.13 | −0.05 / −0.06 | 17.60 | – |
  | **C: + T2 + imglr3** | 61.28 / 61.23 (61.25) | 61.71 / 61.62 | +1.11 / +1.02 | +0.33 | −0.06 / −0.06 | 17.67 | 12/12 |
  | imglr3 | 61.23 / 61.28 (61.25) | 61.54 / 61.76 | +0.95 / +1.24 | +0.31 | −0.05 / −0.09 | 17.81 | 12/12 |

  Gain per step (quality, all tiles, s0 / s1):

  | Model | K0→1 | K1→2 | K2→3 | K3→4 | K4→8 |
  |---|---|---|---|---|---|
  | U-Net SPADE | +5.42 / +4.70 | +0.52 / +0.63 | +0.15 / +0.25 | +0.04 / +0.10 | −0.54 / −0.15 |
  | A | +4.93 / +4.45 | +0.47 / +0.60 | +0.19 / +0.32 | +0.02 / +0.08 | −0.94 / −0.34 |
  | B | +5.19 / +5.05 | +0.70 / +0.46 | +0.11 / +0.13 | +0.02 / −0.00 | −0.05 / −0.06 |
  | C | +4.97 / +4.95 | +0.69 / +0.78 | +0.30 / +0.21 | +0.12 / +0.03 | −0.06 / −0.06 |
  | imglr3 | +4.96 / +4.88 | +0.70 / +0.88 | +0.19 / +0.27 | +0.06 / +0.09 | −0.05 / −0.09 |

  Interventions at K4 (vs plain K4, s0 / s1): C z reset −3.26 / −2.33, no feedback −2.39 / −3.01 (imglr3 −2.43 / −2.91, −2.38 / −1.98).
  Per tile (C, both seeds agree, ≥ 1 % road): z helps 343 tiles, hurts 53; K4 > K1 on 290, < K1 on 69 (imglr3: 339 / 50, 275 / 69).
  Holes at K4 (reeval): C 657 / 1153 vs imglr3 1452 / 1654.

  SPADE state ablation (C, frozen EMA weights, ordinary tiles, s0 / s1; `weights/ksweep/spade-t2lr3[-s1]-ema-spadeabl`):

  | C inference | K1 | K4 | K4−K1 | ΔK4 vs plain | BIoU K4 | Stress ΔK4 |
  |---|---|---|---|---|---|---|
  | plain | 60.61 / 60.59 | 61.71 / 61.62 | +1.11 / +1.02 | – | 17.81 / 17.54 | – |
  | CNN state frozen at step 1 (E fixed) | 60.61 / 60.59 | 59.51 / 60.04 | **−1.10 / −0.56** | **−2.20 / −1.58** | 16.17 / 16.15 | −2.46 / −1.84 |
  | SPADE off (γ = β = 0) | 59.69 / 59.43 | 60.89 / 60.46 | +1.20 / +1.03 | −0.82 / −1.16 | 16.18 / 15.52 | −0.83 / −1.27 |

  Panels: [c_spade_ablation_panels](../c_spade_ablation_panels/README.md) (rows plain / state frozen / SPADE off, plus maps of how much the U-Net output changes per step). Best for a slide: **urban/2064** (plain 52.2 → 68.8 → 71.4 → 71.4; state frozen breaks the right road up by K4, 68.3; SPADE off never recovers the ramp, 65.7). rural/302: state frozen 45.0 vs 56.0, but plain K1 is below H0 there.
  Reading: C's CNN uses the current loop state. A stale state (E fixed at step 1, as in imglr3) makes the loop go backwards after K1; removing the conditioning keeps the loop gain but costs ~1 point from K1 on and ~1.5 BIoU.
- **Examples:**
  - [C gallery](../attempt11_spade_t2lr3_e80_ema_examples/README.md): random, improves, late, uses_z, worst, best (C s0, EMA). Separate from the imglr3 gallery.
  - [C picked tiles](../attempt11_spade_t2lr3_e80_ema_picks/README.md): rural/672, urban/3544, rural/540, with z-reset row. rural/672: 52.9 → 60.7 → 63.0 → 68.2 (K0, K1, K2, K4), z reset 57.8.
  - [Progression a7 → … → imglr3 → C](../progression_a7_to_spade_t2lr3_ema/README.md). Per-image means, s0: C K4 59.98 vs imglr3 59.61, K2→K4 +0.42 vs +0.31, BIoU 18.47 vs 18.43, losses > 1 vs a7 105 vs 114.
  - Tile ranking for C: `project_a/cli/weights/c2_rankings_c/` (same rules as imglr3's C2). Proposed "z and K both help, every step improves, both seeds": **rural/672** (H0 52.9 → K4 68.2 / 71.2; z +10.4 / +10.5), **urban/3544** (26.5 → 59.0 / 66.5), **rural/540** (23.5 → 66.1 / 65.6, biggest jump).
  - Don't reuse imglr3's picks for C: rural/2708 fails on C s0 (K1 16.2, K4 17.4, z hurts −23); urban/4062 and rural/418 gain far less.
- **Caveats:**
  - C ties imglr3 on score (61.25 both) and beats U-Net SPADE by +0.05: noise. The components overlap rather than add.
  - imglr3 on top of SPADE halves the image-CNN gradient norm (0.06–0.07 vs 0.09–0.12 at ep80; SPADE's CNN isn't grad-starved like T2's) and A is the worst run; adding T2 (C) cancels that.
  - T2 is what makes the stacks flat after K4 (B, C: −0.05 to −0.06 vs SPADE / A −0.15 to −0.94).
  - C has +0.27M parameters over imglr3 (4.29M vs ~4.03M core).
  - C answers "the CNN isn't really in the loop" directly: its CNN is conditioned on (p, 4p(1−p), z) at every step, and the ablation shows the model relies on that (frozen state −2.20 / −1.58 at K4).
  - The ablation is inference-time on frozen weights: it shows reliance, not that training without the conditioning is worse (retrained: U-Net SPADE vs unetmid +0.29, noise).
  - One-step control is the T2 recipe at 4.03M parameters; C has 4.29M. Gap ~2.4 at K4 vs ~0.3 from the extra U-Net SPADE capacity elsewhere.

---

## Missing examples (SCC jobs, not sent)

| Example | Command (team `project_a/cli`) |
|---|---|
| U-Net SPADE gallery (optional; C is presented) | `qsub -p 0 jobs/examples.sh fdzeolla-attempt11-k2b-unetmid-spade-e80 0 refiner_ema --tiles` |
| Same tiles: T2 vs imglr3 vs SPADE | `$DIAG/run_diag.sh compare_runs.py --scores-root weights/reeval_s0 --n 4 --runs T2-e80-ema=fdzeolla-attempt11-k2b-t2-e80:refiner_ema imglr3-e80-ema=fdzeolla-attempt11-k2b-t2-imglr3-e80:refiner_ema spade-e80-ema=fdzeolla-attempt11-k2b-unetmid-spade-e80:refiner_ema --out weights/compare_spade_ema` |
| No-CNN panels (slide 3) | `qsub -p 0 jobs/examples.sh fdzeolla-attempt11-b0-noimg 0` |

Build a repo gallery from the output without a GPU:
- examples: `python examples.py --out <dir>/examples_ema --share ../../docs/experiments/<name>`
- comparisons: `python diag/compare_runs.py --share-from <dir> --share ../../docs/experiments/<name>`

Avoid urban/1595 as an example: its K1 is below H0 on seed 1.
