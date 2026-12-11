# Final priorities (2026-12-07; decisions updated 2026-12-10)

> **Final decisions (12-09):** presented model = **C, the LITL Refiner** (U-Net SPADE + T2 + imglr3, ViT-S, EMA 61.25, K4−K1 +1.06). Leaderboard entries (blind, no TTA): C s0, ViT-L s0, ViT-L + imglr3 s1. All runs and diagnostics below finished; §3 and §5 are the 12-07 plan, kept as a record.

**Deadlines:** runs by Dec 8 midnight · submission + slides + 3 leaderboard entries by Dec 9 midnight · paper Dec 10 midnight.
**Leaderboard (TA ruling 12-07):** up to 3 new entries, all in before Dec 9 midnight; staff run **one blind round** Wednesday night and post scores Dec 10.
No test feedback before the slides. Old entries stay and the best one counts, so attempt10 (46.16) is the floor.
All scores are fold 0. "±0.3–0.4" is the seed spread. **Weights everywhere = final-epoch EMA** (`refiner_ema.safetensors`, decided 12-07 ~18:00).
Job IDs and the diagnostics schedule: [outstanding_diagnostics.md](outstanding_diagnostics.md) §B, §D, §G.

## 0. Decisions so far

- **Presented model: C = LITL Refiner** (decided 12-09; ViT-S). It ties imglr3 (61.25), keeps a large loop gain, and its image CNN is in the loop (SPADE state frozen at step 1: −2.20 / −1.58 at K4). The TA cares most about the K1→K4 gain:
  2-seed EMA K4−K1 is ViT-L +0.48, T2 +0.72, C +1.06, imglr3 +1.09.
- **ViT-L = leaderboard only** (best fold-0 score, small loop gain): ViT-L s0 and ViT-L + imglr3 s1 were entered.
- Talk order (TA): architecture + motivations → qualitative proof (random per-tile examples) → metrics → ablations only if supportive → other attempts / next steps.
- Ablations: E1 B0→K2b damaged feedback, E2 K2b image-CNN removal (both from earlier runs; B0 bundles clDice 0.2→0 with dice 1.0→0.25: disclose).
- TTA: not used in any entry.

## 1. Questions the storyline will raise

| # | Question | Answered by |
|---|---|---|
| Q1 | Is it the loop, or just a good one-pass refiner? | **Done.** One-step control (same 4.03M params, `--steps 1`): EMA K1 59.30 vs T2 s0 EMA K1 ~60.5 / K4 ~61.3 → loop +~2.0 at matched params; T2's own K1 is also ~1.2 higher (loop training improves the first pass). One-step collapses when iterated (K4 55.3): quote K1 only. |
| Q2 | Does the loop's value depend on the encoder? (K1−K0: ViT-S 4.9, ViT-L 3.6) | No ViT-L one-step (dropped). Report K4−K1 by encoder (ViT-S +0.72, ViT-L +0.45 / s1 ep60 +0.37) and disclose. |
| Q3 | Does it use its own output, or only its hidden state? | ksweep reset/no-feedback (diagnostic; ViT-L s1 50-tile check: reset −1.4, no-feedback −2.4). Retrained no-feedback control **not run**: disclose. |
| Q4 | Why not stack the improvements? | P1 (T2 + unetmid) 60.42 < either parent: they don't stack (done, 1 seed) |
| Q5 | Are the small gains (+0.36, +0.38) real? | Paired image bootstrap from re-eval `scores.csv`; 2 seeds (TA: 2 seeds OK) |
| Q6 | Same compute without weight sharing (untied stack)? | 4 untied copies = 12.6M core > 5M cap: disclose as infeasible |
| Q7 | What does it score on test? | Not known before the slides (blind round, scores Dec 10): paper only |

Node status below is as of 12-07; final values are in the run tree above.

## 2. Run tree (each edge = one change; read as an ablation of that factor)

```
K2b (40 ep, 4 steps)               59.73
└─ K2b-e80  +40 ep, EMA            60.58  +0.85
   ├─ T2-e80  6 steps + weights    60.94  +0.36
   │  ├─ one-step  control         K1 59.30
   │  ├─ imglr3                    61.25  (EMA)
   │  └─ ViT-L                     62.16  (EMA)
   │     └─ ViT-L + imglr3         62.17  (EMA, no stack)
   ├─ unetmid  mid U-Net trunk     60.96  +0.38
   │  └─ U-Net SPADE               61.20  (EMA)
   │     ├─ A: + imglr3            60.75  (EMA)
   │     ├─ B: + T2                61.16  (EMA)
   │     └─ C: + T2 + imglr3       61.25  (EMA)  ← presented
   └─ P1 = T2 + unetmid            60.42  no stack
```

Scores are 2-seed means (P1 and one-step: 1 seed). Final numbers: [k_tables.md](k_tables.md).

| Node | Change | Status |
|---|---|---|
| T2-e80 | 6 train steps, step weights 1,1,.4,2,.3,.3 | gain mostly seed 0; **candidate** (presented ViT-S, vs imglr3) |
| one-step | `--steps 1`, same 4.03M params | EMA K1; iterated it collapses (K4 55.3) |
| imglr3 | image trunk lr ×3 | s0 ep70 61.56 raw / 61.60 EMA (+0.3 same seed); s1 ends ~05:30 Dec 8; **candidate** (presented ViT-S, vs T2) |
| ViT-L | encoder ViT-S → ViT-L (+own H0, +177k) | s0 62.36 raw / 62.41 EMA; s1 ep60 K4 61.94 (final: fill in); **candidate** (s0, s1) |
| ViT-L + imglr3 | both | s0 ETA ~07:45 Dec 8; s1 held until ~05:30; **candidate** if it beats ViT-L |
| unetmid | flat trunk → mid U-Net (+217k) | done, 2 seeds (60.96 raw-best / 60.91 EMA ep80); **comparison point for U-Net SPADE** (SPADE = unetmid + image.cond=spade, one change) |
| U-Net SPADE | image.cond=spade (+49k) | s0 ep50 EMA K4, par with unetmid; to ep80 ~00:45; s1 9153640 (~11:30 Dec 8); **candidate** |
| P1 | T2 + unetmid | s0 only, below both parents |

- Siblings (T2 vs unetmid, ViT-L vs unetmid) differ in two factors: not ablations of each other.
- Bundled edges: T2 = steps + weights; ViT-L = encoder + H0 + wider input projection.
- Gains are "added on top of the parent", on the path we took. T2's weights and `refiner_best` were picked on fold 0, so they are slightly optimistic (another reason to use final EMA).
- Closed and lost: skrec (P7) 60.30, R3 maps 40-ep screen, P1 s1 cancelled, attempt13 confidence-commit.

## 3. Priorities

| # | Job | Lands | Answers |
|---|---|---|---|
| 1 | **Talk diagnostics on EMA** (B1–B3: ksweep, seams, flips) for T2 s0/s1, imglr3 s0/s1, one-step | **by 14:30 Dec 8** | K-sweep vs time, Q3 diagnostic, urban/rural, stress families, bootstrap |
| 2 | **imglr3 s1** (9146472) → choose T2-e80 vs imglr3 as the presented model | ~05:30 Dec 8 | presented model, 2nd seed |
| 3 | **Release ViT-L+imglr3 s1** (`qrls 9148685`) once the talk diags have started | ~05:30 Dec 8 → lands ~18:00–19:00 | leaderboard candidate |
| 4 | **Examples** on the presented checkpoint (random per-tile, `--tiles`, `--ids`) | Dec 8 after the choice | qualitative proof |
| 5 | **Leaderboard exports** (§4) | Dec 8–9 | entries |
| 6 | U-Net SPADE s0 to ep80 + s1 (9153640); seams/flips at -p 0 (s0 9153752/53, s1 9153758/59) | ~00:45 Dec 8 | motivation slide; candidate (§4) |

**Dropped:** ViT-L one-step (and any further one-step run), retrained no-feedback control (not launched by 14:00: disclose), maps, skrec, P1 s1, ViT-L + U-Net, extra seeds.
**Keep, cheap:** re-eval G1 (done: runs/reeval_s{0,1}), progression panel G2.

## 4. Leaderboard (3 blind entries, due Dec 9 midnight)

- Candidates: ViT-L s0 EMA, ViT-L s1 EMA, presented ViT-S EMA, U-Net SPADE EMA. Unetmid is not an entry, but it is the reference for judging SPADE: compare SPADE s0 ep80 EMA with unetmid s0 EMA (same seed) and the unetmid 2-seed mean 60.91, including clDice (unetmid deleted thin roads at K1). ViT-L+imglr3 (if s0/s1 beat ViT-L on fold 0) can replace a ViT-L entry.
- Export: `diag/export.sh <run>/fold0/refiner_ema.safetensors` (~0.1 GPU-h each).
- Pick on fold 0 only, and watch clDice: fold-0 clDice predicted K2b's test gap (−6.0 fold 0, −5.6 test). ViT-L s0 is −3.5 vs attempt10 on fold 0.
- TTA (8 flips/rotations) undecided.

## 5. Timeline

- **Dec 7 night:** check diags have started (~21:30); SPADE s0 ends ~00:45.
- **Dec 8:** ~05:30 imglr3 s1 lands → `qrls 9148685`, choose the presented model; talk diagnostics by 14:30; examples; ViT-L+imglr3 s0 ~07:45, s1 ~18:00–19:00; runs done by midnight.
- **Dec 9:** charts and tables in the morning, slides, final bundle + run manifest, 3 leaderboard entries by midnight.
- **Dec 10:** paper (test scores posted that day).
