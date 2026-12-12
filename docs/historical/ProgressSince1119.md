# Catching up: progress from 11/19 to 12/03

> **Historical note.** Kept as a record of the decision process; statuses, "current best" claims and next steps here are out of date. Final model: **C, the LITL Refiner**; see the [root README](../../README.md) and [architecture_timeline.md](../experiments/architecture_timeline.md).


Links are in reading order; each doc opens with a short summary.

## Where we are (12/03)

- **Leaderboard:** attempt10 placed **2nd of 12 at 46.16** (1st: 46.28). Highest clDice on the board, lower IoU and BIoU.
- **Submitted next: attempt11 K2b** (12/02). Fold 0 K=4 60.04, score 59.77 (attempt10: 59.86 / 59.66), with much
  better boundaries (BIoU 16.2 vs 10.6) and clDice no longer inflated by pinholes.
- **Open problem:** later loop steps add little (K1 -> K4 about +0.5). Every fix so far has cost K1 as much as
  it gained at K4.

## Timeline

| Date | What happened | Read |
|---|---|---|
| 11/20 | attempt10 built: DINOv2 encoder, 2D RoPE, raw image inside the loop (TA allowed), spatial memory z, Enocder attention architecture | [`experiments/attempt10_design.md`](../experiments/attempt10_design.md) |
| 11/25 | attempt10 trained on fold 0 (K=4 59.86); example panels and training curves | [`experiments/attempt10_results.md`](../experiments/attempt10_results.md) |
| 11/25 | Predicted roads break on the 16-px patch grid ("seams") | [`experiments/attempt10_patch_seams.md`](../experiments/attempt10_patch_seams.md) |
| 11/25 | attempt11 designed: 4 layers, seam-free head, off-grid damage | [`experiments/attempt11_design.md`](attempt11_design.md) (sections 1-3) |
| 11/26 | **Found: soft clDice teaches 1-px holes that inflate the clDice metric.** TA: effect small, avoid a strong clDice loss | [`experiments/cldice_pinholes.md`](../experiments/cldice_pinholes.md) |
| 11/29 | attempt10 ablations: 4 layers match 6, image CNN and RoPE matter most | [`experiments/attempt10_results.md`](../experiments/attempt10_results.md) (end, also the leaderboard result) |
| 11/29-30 | Loss ladder -> **B0** = edge-weighted BCE + 0.25 Dice, no clDice | [`experiments/attempt11_design.md`](attempt11_design.md), "Current recipe" |
| 11/30-12/01 | One change each on B0 -> **K2b** (damage of random strength), the only clear win | same section; [`experiments/attempt11_results.md`](../experiments/attempt11_results.md) |
| 12/02 | K2b exported and submitted; loop experiments round 1 (warm-up, no-harm, point head): none helped | [`experiments/attempt11_results.md`](../experiments/attempt11_results.md), [`experiments/loop_improvement_plan.md`](../experiments/DatedDevelopmentPlans/loop_improvement_plan.md) |
| 12/03 | Curves, example panels and a same-image comparison of B0 / K2b / cap2 | [`experiments/attempt11_k2b_cap2_b0_compare/`](../experiments/attempt11_k2b_cap2_b0_compare/README.md) |

## Docs

1. [`experiments/attempt10_design.md`](../experiments/attempt10_design.md): the architecture we still use (one `step()`, what the core, head and
   memory do).
2. [`experiments/cldice_pinholes.md`](../experiments/cldice_pinholes.md): why clDice numbers before 11/30 are not comparable, and why we dropped the
   clDice loss.
3. [`experiments/attempt11_design.md`](attempt11_design.md): what attempt11 changed, and **"Current recipe: B0 and K2b"** for the
   model we submitted.
4. [`experiments/attempt11_results.md`](../experiments/attempt11_results.md): every attempt11 run in one page, plus links to all curves and galleries.
5. [`experiments/attempt11_k2b_cap2_b0_compare/README.md`](../experiments/attempt11_k2b_cap2_b0_compare/README.md): what the models actually do on the same images
   (look at a few panels).

Optional, for working on what comes next:
- [`experiments/loop_improvement_plan.md`](../experiments/DatedDevelopmentPlans/loop_improvement_plan.md): the open "later steps" problem, diagnostics and candidate fixes.
- [`experiments/next_steps_loss_and_iteration.md`](../experiments/DatedDevelopmentPlans/next_steps_loss_and_iteration.md): full run log and loss ideas (track L) and loop ideas (track K).
- [`Papers/pointrend_cascadepsp_notes.md`](../Papers/pointrend_cascadepsp_notes.md): the two papers behind the damage and point-head ideas.
- [`experiments/attempt11_loss_routing_plan.md`](../experiments/attempt11_loss_routing_plan.md): loss routing, tabled after the pinhole finding.

## Rules that changed what we can build

- **Image in the loop:** any CNN that runs inside `step()` may see the image; nothing may use it after the
  loop ([`ChangingTheArchitecture.md`](../ChangingTheArchitecture.md), "Where the image may go").
- **Score** = 0.2 K1 + 0.2 K2 + 0.4 K4 + 0.2 stress K4, each Q = 0.5 IoU + 0.3 clDice + 0.2 BIoU. K1 counts, and
  weakening an early step earns nothing. 12 loop-correctness checks (every metric improves K1 -> K2 -> K4, on the
  ordinary and the stress set) are the minimum.
- **Parameter caps** (proposed in the handout, checked by [`train.py`](../../project_a/cli/train.py)): 5M for the core, 10M in total. attempt11 uses 3.16M / 4.03M.

## Working with the code

- Code map: [`CodeStructure.md`](../CodeStructure.md). Changing a stage: [`ChangingTheArchitecture.md`](../ChangingTheArchitecture.md). SCC folders, jobs and
  permissions: [`SCC.md`](../SCC.md).
- New training options since 11/19 (all off by default): `--y0-aug-kind offgrid`, `--damage-strength`,
  `--offgrid-kinds`, `--yt-aug`, `--iou-weight`, `--biou-weight`, `--nograd-steps`, `--no-harm-weight`,
  `--set head.coarse=bilinear`, `--set head.dy_cap=N`, `--set point.use=true`. Loss weights such as
  `--dice-weight` and `--cldice-weight` existed before; B0 just sets them differently.
- Train a K2b-style run on the SCC (from `project_a/cli`):
  `qsub jobs/train.sh attempt11 0 --seed 0 --dice-weight 0.25 --cldice-weight 0 --damage-strength 0.25,1 --run <you>-attempt11-<name>`
- After a run: [`curves.py`](../../project_a/cli/curves.py) (training curves) and [`jobs/examples.sh`](../../project_a/cli/jobs/examples.sh) + `examples.py --share` (example panels)
  write markdown galleries for [`docs/experiments/`](../experiments).
