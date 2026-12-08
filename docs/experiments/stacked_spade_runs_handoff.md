# Handoff: three stacked U-Net SPADE runs (2026-12-08)

## Motivation
U-Net SPADE (`image.trunk=unet` + `image.cond=spade`) is a submission candidate (s0 EMA K4 61.76, 2-seed score 61.20).
Two other changes each beat T2 on their own: image-lr ×3 (imglr3, 2-seed 61.25) and the T2 recursion recipe (6 steps, step weights).
These three runs test whether they stack on U-Net SPADE, with 2 seeds each, like the other candidates. Each run goes to a different SCC user, so they run in parallel (per-user GPU limits).

| User | Run (seed 1: add `-s1`) | Change vs U-Net SPADE |
|---|---|---|
| A | `<loginA>-attempt11-k2b-unetmid-spade-imglr3-e80` | `--image-lr-mult 3` |
| B | `<loginB>-attempt11-k2b-t2-unetmid-spade-e80` | T2: `--steps 6 --step-weights 1,1,0.4,2,0.3,0.3` |
| C | `<loginC>-attempt11-k2b-t2-unetmid-spade-imglr3-e80` | both |

## What changes
No code changes. All flags already exist in committed code (`eb4ad4f`). Diffing the `run.json` files of U-Net SPADE s0, imglr3 and T2+unetmid (P1) shows that, apart from seed and run name, they differ only in `steps`, `step_weights`, `image_lr_mult` and the `--set` keys.

Note: `--image-lr-mult` scales every `image.*` parameter. With SPADE that includes the conditioning conv and the γ/β (film) convs, not only the U-Net. Changing that needs an edit to `param_groups` in `project_a/cli/train.py`.

## Before submitting
1. Check that the SCC code matches the repo: md5 of `project_a/cli/train.py` and `project_a/cli/submission/image.py` (team folder vs local).
2. Submit from the team `project_a/cli` folder (shared `weights/`, H0 heads, `jobs/common.sh`).
3. Use a new `--run` name with your own login prefix. If the folder already exists, `train.sh` resumes it.

## Commands (bash on the SCC, seeds 0 and 1)
Each user submits **two trainings (seed 0 and seed 1)**, each with its own chain of five diagnostic jobs: 2 trainings + 10 diags per user.
Seed 0 keeps the plain run name, and seed 1 adds `-s1` to the run name, `--seed 1` and the tag `-s1`. This matches the existing runs (`...-spade-e80` / `...-spade-e80-s1`).

**Step 1: set your variant.** Paste the common part, then only your user's two lines:
```bash
cd /projectnb/ec523kb/projects/CowenZeollaZinTan/<code folder>/project_a/cli
BASE=(--epochs 80 --ema-decay 0.999 --dice-weight 0.25 --cldice-weight 0 --damage-strength 0.25,1
      --set image.trunk=unet --set image.trunk_channels=16,32,48,64 --set image.cond=spade)
T2=(--steps 6 --step-weights 1,1,0.4,2,0.3,0.3)
GPUS=(-l "gpu_type=A100|H200|L40S|L40|RTX6000ada" -l h_rt=24:00:00)
DIAG=/projectnb/ec523kb/projects/CowenZeollaZinTan/code/fdzeolla/diag
WIDE=(-l "gpu_type=A100|A40|A6000|H200|L40S|L40|RTX6000ada")

# User A: lr x3
VARIANT=(--image-lr-mult 3);                 STEM=attempt11-k2b-unetmid-spade-imglr3-e80;    TAG=spade-lr3
# User B: T2 to K=6
VARIANT=("${T2[@]}");                        STEM=attempt11-k2b-t2-unetmid-spade-e80;        TAG=spade-t2
# User C: both
VARIANT=("${T2[@]}" --image-lr-mult 3);      STEM=attempt11-k2b-t2-unetmid-spade-imglr3-e80; TAG=spade-t2lr3
```

**Step 2: submit both seeds with their chains** (same for every user):
```bash
for SEED in 0 1; do
  SUF=$([ $SEED = 0 ] && echo "" || echo "-s$SEED")
  RUN=$USER-$STEM$SUF; NAME=$TAG$SUF
  # Training
  TRAIN=$(qsub -terse -p 0 "${GPUS[@]}" -N $NAME jobs/train.sh attempt11 0 "${BASE[@]}" "${VARIANT[@]}" \
          --seed $SEED --run $RUN)
  H=(-terse -p 0 "${WIDE[@]}" -hold_jid $TRAIN)
  # 1. Seams + holes at inference  -> weights/$RUN/fold0/seams_ema/
  S1=$(qsub "${H[@]}" -N seams-$NAME jobs/seams.sh $RUN 0 refiner_ema)
  # 2. Per-step flips (K1->K2->K4 fixed vs broken, ordinary + stress)  -> weights/$RUN/fold0/flips_ema/
  S2=$(qsub "${H[@]}" -N flips-$NAME $DIAG/flips.sh $RUN 0 refiner_ema)
  # 3. K-sweep (K = 0..8, reset, no-feedback; stress metrics for k_tables.md). Needs 5 h; run_diag.sh's 2 h default is too short.
  S3=$(qsub "${H[@]}" -l h_rt=05:00:00 -N ksweep-$NAME $DIAG/run_diag.sh ksweep.py \
          --run $RUN --weights refiner_ema --out weights/ksweep/$NAME-ema)
  # 4. Re-eval with the common evaluator (waterfall / leaderboard-layout row). Each job writes its own --out:
  #    reeval rewrites summary.json, so concurrent jobs sharing one folder would race.
  S4=$(qsub "${H[@]}" -l h_rt=03:00:00 -N reeval-$NAME $DIAG/run_diag.sh reeval.py \
          --out weights/reeval_$NAME --runs $NAME-ema=$RUN:refiner_ema)
  # 5. Leaderboard bundle from the EMA weights (~0.1 GPU-h)
  S5=$(qsub "${H[@]}" -N export-$NAME $DIAG/export.sh weights/$RUN/fold0/refiner_ema.safetensors \
          /projectnb/ec523kb/projects/CowenZeollaZinTan/submissions/attempt11_${TAG//-/_}_e80${SUF//-/_}_ema_fold0)
  echo "$NAME  run=$RUN  train=$TRAIN  seams=$S1 flips=$S2 ksweep=$S3 reeval=$S4 export=$S5"
done
```
Save the two printed lines, which hold the job ids. You need them to resubmit or delete jobs.

Background:
- All diags use the **EMA** weights (`refiner_ema`), because we present and submit the EMA weights.
- Diags take the wide GPU list, A40/A6000 included; trainings take the fast list.
- This is the same diag set as the other candidates (SPADE s0/s1, imglr3, ViT-L): see `outstanding_diagnostics.md` §G–I.

**Per-user GPUs.** Each user can run 2 ece + 2 shared + 4 -pub GPUs, so both seeds train at the same time, and the diags run on the other GPUs once the trainings finish.

Optional, only if the run wins: example panels for one seed with `qsub -terse -p 0 "${WIDE[@]}" -N ex-$NAME jobs/examples.sh $RUN 0 refiner_ema`, which writes `examples_ema/`.

Notes:
- **Delete in order.** To cancel a run, `qdel` its chained diags first, then the training. Deleting the training releases the held diags, which then fail.
- **A failed training still releases the diags.** SGE releases dependents on any exit code except 100, so after a training crash the diags run on missing weights and exit 1. Resubmit them after the training is resubmitted. Rerunning the loop is wrong here: it would also resubmit the seed that is fine.
- **A time-out at 24 h does the same.** Resubmitting the training resumes it under a new job id, so qdel the old diags and resubmit them with `-hold_jid <new id>`.
- **Check the path.** I assumed the bundle goes under the team `submissions/` folder, like the 12-08 exports. Check the path before submitting.
- **Partial seeds.** If a seed is cancelled or does not finish in time, mark its `k_tables.md` row with † (fewer seeds).

## Gotchas
- **Give each `--set` its own key.** `--set a=1 b=2` crashed at startup on 12-07. The example in `presentation_plan.md` §8 has this bug.
- **Submit at `-p 0` only.** Negative priority puts the job at the back of the whole cluster queue, and `qalter` cannot raise it again.
- **Avoid RTX PRO 6000 Blackwell nodes.** They fail with "no kernel image", so always pass a `gpu_type` list.
- **Resume after a time-out by resubmitting the same command.** If a run crashes instead, move its folder aside first: `train.py` refuses a folder that already has `run.json`.
- **Check the log line after the job starts:** `arch attempt11 + ['image.trunk=unet', 'image.trunk_channels=16,32,48,64', 'image.cond=spade']`. Users A and C should also see `image CNN lr x3`.

## Expected cost
- About 5–8 min/epoch with 4 steps (SPADE s0). The T2 runs (B, C) take about 1.4× that: about 10–15 h for 80 epochs on a fast GPU, and over 20 h on an A40/A6000.
- Total: 6 trainings (3 variants × 2 seeds), about 60–80 GPU-h, plus 30 diag jobs at about 1–5 h each.
- Seed 1 only starts at the same time as seed 0 if the user has a second fast GPU free. Otherwise it waits in the queue and finishes later.
- Memory: about 30 GiB with 4 steps, about 33–38 GiB with 6 steps. Fits on one 48 GB GPU.
- These runs **will not finish by the 12-08 midnight runs deadline**. Expect results on Dec 9, before the 12-09 midnight submission and blind-entry deadline.

## How to judge
Compare final-epoch (ep80) **EMA** seed by seed against U-Net SPADE: s0 EMA K4 61.76 (raw 61.69, K4−K1 +0.72), s1 EMA K4 61.34. Then compare the 2-seed score with SPADE 61.20, imglr3 61.25 and ViT-L 62.16. The U-Net runs have raw-score dips, so use EMA for decisions.

- **Win:** 2-seed EMA score above SPADE (61.20) on both seeds, with K1 held. A gain on only one seed is within seed noise, which has reached ±0.5. For B and C, also a larger K2→K4 / K4−K1 gain.
- **Prior risk:** P1 (T2 + U-Net, no SPADE) did not stack: 60.42, vs T2 s0 60.98 and U-Net s0 60.69. The U-Net trunk already gets 3–4× the flat trunk's gradient, so lr ×3 may destabilise it. Watch `grad_image` and raw dips in `history.csv`.
- Read scores from `runs/<run>/fold0/history.csv` (`val_ema_quality_k1/k2/k4`, `val_ema_stress_quality_k4`), or rerun `project_a/cli/diag/k_tables.py` after adding the runs.
