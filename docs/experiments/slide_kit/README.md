# Slide kit: hypotheses 1, 3, 4, 5, 6, 7b, P

Fold 0, final-epoch EMA weights unless noted. Seed spread ±0.3–0.4: smaller gains are noise.
Score = 0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4. Background for every claim: [design_hypotheses.md](../design_hypotheses.md).

## Where things are

| Need | Location |
|---|---|
| Model descriptions (what each run changed) | [architecture_timeline.md](../architecture_timeline.md) (one row per run) |
| Scores by K, stress, z-reset / no-feedback, urban/rural | [k_tables.md](../k_tables.md): Compact summary; §2 "Interventions at K4"; §2 "By domain" |
| Older models on one evaluator (a7, a10, headC, B0, K2b) | `project_a/cli/weights/reeval_s0/table.md`, `reeval_s1/table.md` |
| K-sweep data for charts | [ksweep_ema.csv](ksweep_ema.csv) (model, seed, set, mode = plain / reset / no-feedback, group, K, metrics) |
| Image → mask examples, presented model (imglr3) | [imglr3 gallery](../attempt11_k2b_t2_imglr3_e80_ema_examples/README.md): random, improves, late, uses_z, worst, best |
| Same image across milestones (a7 → a10 → B0 → K2b → K2b-e80 → T2 → imglr3) | [progression gallery](../progression_a7_to_imglr3_ema/README.md) |

Panel colors: white = road hit, red = false road, blue = missed road, black = background.

## Presented model

| Model (2 seeds) | Score | K4−K1 | After K4 | Gallery |
|---|---|---|---|---|
| **imglr3** (T2 + image-CNN lr ×3) | 61.25 | +1.09 | flat to K8 | yes |
| U-Net SPADE (U-Net CNN conditioned on the loop state, 4 steps) | 61.20 | +0.85 | −0.34 by K8 | **no** (SCC job, see end) |

Recommendation: imglr3. SPADE goes on slide P.

---

## 1. Encoder instead of decoder

- **Claim:** one self-attended token per patch (features + answer + memory) lets each patch revise its answer. A cross-attention decoder doesn't learn to revise.
- **Design decision:** attempt10 replaced attempt7's decoder with a single encoder over fused tokens.
- **Comparable models:** a7 = decoder, retrained on the a10 recipe; a10 = encoder. Both 40 epochs, seed 0. See architecture_timeline rows 0–1 and [attempt10_results.md](../attempt10_results.md).
- **Scores** (reeval_s0):

  | Model | Score | K1 | K4 | K4−K1 | Loop checks |
  |---|---|---|---|---|---|
  | a7 decoder | 57.64 | 57.80 | 57.73 | −0.07 | 4/12 |
  | a10 encoder | 59.66 | 59.59 | 59.85 | +0.27 | 9/12 |

- **Examples:** progression gallery, `a10_beats_a7` (urban/2378, rural/2697): compare rows a7 and a10. `a7_late` shows the decoder not changing after K1.
- **Caveats:** single seed, 40 epochs. a7 → a10 also added RoPE and the CNN (without the CNN, a10 still beats a7: 58.39 vs 57.73). 4 layers = 6 layers, so the gain is not from size.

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

- **Examples:** imglr3 gallery `improves/` (rural/2708, urban/2378). Row 3, the probability maps, shows sharp edges from K1 on vs H0's blobs. No gallery exists for the no-CNN model (SCC job, see end).
- **Caveats:**
  - In imglr3, E sees only the image, so it is identical at every step. The claim is "the CNN gives the edges", not "the CNN is recurrent".
  - Image lr ×3 raises K4−K1 (+0.72 → +1.09), but the image-CNN gradient went down, so don't claim it fixed gradient starvation.
- **If asked "then the CNN isn't really in the loop":**
  - Agree: E is fixed per image, like the ViT features x.
  - Each step still uses it: its correction is placed at full resolution from [E, p_t, z_t].
  - The CNN that does see the loop state (SPADE) scores the same (see P).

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
  | one-step | 55.34 | +1.24 | +0.43 |

  Per tile (imglr3, both seeds agree): z helps 339 tiles, hurts 50. z at stride 16 instead of 4: −0.36 (a10).
- **Examples:**
  - imglr3 gallery `uses_z/` (urban/1827): row 2 shows K4 vs K4 with z reset, and where they differ.
  - [attempt10 gallery](../attempt10_examples/README.md) `uses_z/01_urban_3868.jpg`: with z reset, false road appears on bare ground.
  - Ranked tile ids for a custom figure: `project_a/cli/weights/c2_rankings/ids_z_helps.txt`.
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
  | imglr3 (today) | 61.23 / 61.28 | 78.2 / 78.6 | 17.8 / 17.8 | +0.95 / +1.24 | 942 |

- **Examples:**
  - [cldice_pinholes/urban_3663_zoom.png](../cldice_pinholes/urban_3663_zoom.png): the TA's own example.
  - [head C gallery](../attempt11_examples/README.md): speckled roads at full-tile scale.
- **Caveats:**
  - Two settings changed together (clDice 0.2 → 0 and Dice 1.0 → 0.25), so present it as a "loss recipe".
  - The score went down 0.44, and test clDice −5.6 vs attempt10. Say we traded the metric for real boundaries and a working loop.

## 7b. T2: supervise 6 steps, weighted, with EMA

- **Claim:** supervising beyond K4 (steps 5–6) keeps the loop from drifting after K4 and makes the K1→K4 gain stable across seeds.
- **Design decision:** train with 6 steps instead of 4, per-step loss weights 1, 1, 0.4, 2, 0.3, 0.3 (largest on K4), and EMA weights (decay 0.999). Every later model (imglr3, ViT-L) builds on T2.
- **Comparable models:** K2b-e80 = K2b trained for 80 epochs (4 steps, equal weights); T2-e80 = same plus the T2 recipe. 2 seeds. See architecture_timeline (T2 rows) and outstanding_diagnostics §E (E4).
- **Scores** (EMA, k_tables §1; K8 from reeval raw weights):

  | Model | Score (2 seeds) | K4 s0 / s1 | K4−K1 s0 / s1 | K8 − K4 s0 / s1 |
  |---|---|---|---|---|
  | K2b-e80 | 60.59 | 60.55 / 61.21 | +0.40 / +0.97 | 0.00 / −0.34 |
  | T2 | 60.99 | 61.31 / 61.26 | **+0.72 / +0.72** | −0.04 / −0.13 |
  | imglr3 (built on T2) | 61.25 | 61.54 / 61.76 | +0.95 / +1.24 | −0.05 / −0.09 (EMA) |

  Full K0–K8 curves for T2 and imglr3: ksweep_ema.csv (no K-sweep for K2b-e80).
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
  - imglr3 = reference.
  - See architecture_timeline rows 8, 23, 24 and k_tables.
- **Scores** (2-seed means; steps 2→4 = K4 − K2):

  | Model | Epochs | Score | K4−K1 | Steps 2→4 | Pixels changed K3→K4 |
  |---|---|---|---|---|---|
  | b0-cnncat | 40 | 59.47 | – | – | – |
  | b0-spade | 40 | 59.43 | +0.39 | – | – |
  | unetmid | 80 | 60.91 | +0.83 | +0.23 | 0.22 % (raw weights) |
  | **U-Net SPADE** | 80 | 61.20 | +0.85 | +0.27 | 0.31 % |
  | imglr3 | 80 | 61.25 | +1.09 | +0.30 | 0.26 % |

  K-sweep: ksweep_ema.csv. SPADE peaks at K4 and drops 0.34 by K8; imglr3 stays flat.
- **Examples:** none for SPADE yet (SCC job, see end). Use the table plus a quality-vs-K chart (imglr3 vs SPADE vs T2).
- **Caveats:**
  - +0.29 over unetmid is noise.
  - SPADE changes slightly more pixels late, but past K4 those changes break more than they fix (trained for 4 steps, not T2's 6).
  - SPADE + T2 / + lr ×3 runs ([handoff](../stacked_spade_runs_handoff.md)) were still running when this was written.

---

## Missing examples (SCC jobs, not sent)

| Example | Command (team `project_a/cli`) |
|---|---|
| SPADE gallery (needed if SPADE is presented) | `qsub -p 0 jobs/examples.sh fdzeolla-attempt11-k2b-unetmid-spade-e80 0 refiner_ema --tiles` |
| Same tiles: T2 vs imglr3 vs SPADE | `$DIAG/run_diag.sh compare_runs.py --scores-root weights/reeval_s0 --n 4 --runs T2-e80-ema=fdzeolla-attempt11-k2b-t2-e80:refiner_ema imglr3-e80-ema=fdzeolla-attempt11-k2b-t2-imglr3-e80:refiner_ema spade-e80-ema=fdzeolla-attempt11-k2b-unetmid-spade-e80:refiner_ema --out weights/compare_spade_ema` |
| No-CNN panels (slide 3) | `qsub -p 0 jobs/examples.sh fdzeolla-attempt11-b0-noimg 0` |

Build a repo gallery from the output without a GPU:
- examples: `python examples.py --out <dir>/examples_ema --share ../../docs/experiments/<name>`
- comparisons: `python diag/compare_runs.py --share-from <dir> --share ../../docs/experiments/<name>`

Avoid urban/1595 as an example: its K1 is below H0 on seed 1.
