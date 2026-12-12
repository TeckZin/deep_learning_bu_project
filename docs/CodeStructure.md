# Code structure (Project A)

Start here. This page shows how the code fits together and which file to run or edit.
Final model (C, LITL Refiner) and how to reproduce it: [root README](../README.md). Run-by-run design history: [architecture_timeline.md](experiments/architecture_timeline.md). The original refactor plan is in [historical/ModularRefactorPlan.md](historical/ModularRefactorPlan.md).
Pipeline stages it maps to: [ModulesAndDesignDecisions.md](ModulesAndDesignDecisions.md).
Team space on the SCC (shared runs, logs, env, permissions): [SCC.md](SCC.md).
How to change each pipeline stage (file, config knob, rules): [ChangingTheArchitecture.md](ChangingTheArchitecture.md).
All paths are relative to `project_a/cli/`.

## Entry points

| I want to... | Run | Writes |
|---|---|---|
| Make the CV folds (once, team-wide) | `python splits.py make` | `splits/folds.csv` (commit it) |
| Train H0 heads for a fold | `python train_h0.py --val-fold F` | `weights/h0/<encoder>_<scheme>/foldF/h0_*.safetensors`, `plan.json` |
| Train the refiner on a fold | `python train.py --config experiments/<exp>.json --val-fold F` | `weights/<run>/foldF/refiner*.safetensors`, `run.json` (jobs: run = `<login>-<exp>`) |
| Both, as SCC jobs | `bash jobs/cv.sh <exp> [FOLDS]` | same, logs in `logs/` |
| Build the leaderboard zip | `python export_submission.py --refiner CKPT --zip --check IMAGES` | `dist/submission/`, `dist/submission.zip` |
| Run the leaderboard inference | `python infer.py --input IMAGES --output OUT` | `OUT/k<K>/<id>.png`, `OUT_intermediate/` |
| Fold manifest for staff tools | `python splits.py manifest --fold F --out val_foldF --stress` | `val_foldF/`, `val_foldF_stress/` |
| Check everything still works | `python -m unittest discover -s tests` | (all tests) |
| See presets and their sizes | `python -m submission.model` | (prints) |

`$ROADSEG_DATA` points at the dataset folder (`.../RoadSeg/dataset`, containing `Train/` and `Val/`).

## The whole pipeline

```mermaid
flowchart LR
    data[("Train + Val tiles<br/>$ROADSEG_DATA")] --> splits["splits.py make<br/>5 folds, stratified<br/>urban / rural"]
    splits --> folds[/"splits/folds.csv"/]
    folds --> h0["train_h0.py<br/>H0 heads on frozen DINOv2"]
    h0 --> h0w[/"weights/h0/encoder_scheme/foldF/<br/>h0_*.safetensors + plan.json"/]
    folds --> tr["train.py<br/>refiner"]
    exp[/"experiments/exp.json<br/>+ --arch / --set"/] --> tr
    h0w --> tr
    tr --> rw[/"weights/run/foldF/<br/>refiner_ema.safetensors<br/>(final-epoch EMA, shipped)"/]
    rw --> ex["export_submission.py"]
    h0w --> ex
    ex --> zip[/"dist/submission.zip<br/>infer.py, frozen_encoder.py,<br/>submission/, 1 weights file"/]
    zip --> inf["infer.py<br/>(leaderboard)"]
    inf --> masks[/"OUT/kK/id.png<br/>1 = road, 0 = not"/]
```

## File map

```
project_a/cli/
├── submission/               THE REFINER (shipped in the zip; staff predict.py imports it)
│   ├── config.py             architecture presets (PRESETS, ACTIVE), overrides, metadata round trip
│   ├── model.py              Refiner: initialize() / step(); build_refiner(), load_refiner()
│   ├── tokenizers.py         (f, y_t) → grid tokens          doc stages 5, 7, 8
│   ├── memory.py             grid → z0 (memory initialization)   doc stage 6
│   ├── core.py               the shared transformer (model.core)   doc stages 9-11
│   ├── output_heads.py       grid tokens → dy                 doc stages 12-13
│   ├── image.py              full-resolution image CNN (flat or U-Net trunk; SPADE conditioning on the loop state)
│   ├── maps.py               optional error maps of y as inputs (R3, lost)
│   ├── point_head.py         optional PointRend-style point head (K7, lost)
│   └── pos.py                2D sin/cos position code
├── frozen_encoder.py         frozen encoder + H0 heads → (f, y0)   doc stages 2, 4 (shipped)
├── infer.py                  leaderboard CLI: encode stage + refine stage (shipped)
├── data.py                   tile dataset, augmentation, crops, y0 degradation   doc stage 1
├── splits.py                 CV folds, OOF / halves plan, fold manifests        doc stage 3
├── losses.py                 edge-weighted BCE + Dice (+ clDice, skeleton recall; off in C)
├── evaluation.py             validate at any K; K=0 is the peek-in eval        doc stages 4b, 14
├── train_h0.py               train H0 heads for a fold
├── train.py                  train the refiner for a fold
├── export_submission.py      build dist/submission(.zip), --check runs it from an empty folder
├── experiments/*.json        training recipes (one per experiment; fold_overrides per fold)
├── examples.py, curves.py    image → mask galleries and training-curve galleries (docs/experiments/*)
├── seams.py                  patch-seam and hole measurements
├── diag/                     analysis scripts: ksweep, flips, unc, k_tables, runs_table, compare_runs, export.sh
├── jobs/                     SCC: cv.sh, train_h0.sh, train.sh, examples.sh, seams.sh, common.sh; past/ = old scripts
├── tests/                    our tests (test_project.py + one file per feature)
├── make_manifest.py          manifest from a whole LoveDA split (older; splits.py manifest does it per fold)
└── staff kit, do not edit: predict.py baseline.py common.py metrics.py evaluate.py
    score.py make_stress.py make_demo.py smoke_test.py
    tests/test_interface.py tests/test_metrics.py
```

## Adding a variant

1. **Architecture change** (e.g. a new head): add a class next to the existing one in
   `submission/output_heads.py` and register it in `HEADS`; add any new fields to `HeadConfig` with
   defaults that keep old presets unchanged; add a preset in `PRESETS` that uses it.
   Never edit a preset that has trained weights.
2. **Quick ablation of an existing field**: no code. `--set core.layers=6` on the command line or
   `"set": ["core.layers=6"]` in an experiment file.
3. **Training-recipe change**: copy an `experiments/*.json`, change values, give it a new `"run"`.
4. Run `python -m unittest discover -s tests`: every preset is checked against the staff
   runner's rules and the parameter caps.
5. `infer.py` and `export_submission.py` read the architecture from the weights. `ACTIVE` in
   `submission/config.py` is only the fallback for checkpoints without a stored config (and `train.py`'s default `--arch`).
