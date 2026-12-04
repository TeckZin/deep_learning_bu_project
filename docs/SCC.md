# Team space on the BU SCC

`/projectnb/ec523kb/projects/CowenZeollaZinTan` (below: `$TEAM`). One shared place for the
environment, caches, checkpoints and logs; each member works in their own clone, so several
implementations can be tried in parallel. Code layout inside the repo: [CodeStructure.md](CodeStructure.md).

## Layout

```
$TEAM/
├── README.md                              short version of this page
├── code/<login>/deep_learning_bu_project  your OWN clone, your own branch
├── envs/samc/midway                       shared venv used by everyone for now (envs/dl_env planned)
├── cache/torch                            TORCH_HOME: DINOv2 weights, downloaded once
├── data/                                  derived data only: fold manifests, stress copies
├── runs/                                  ALL training output, shared
│   ├── h0/<encoder>_<scheme>/fold<F>/     H0 heads + plan.json: trained once per fold, reused by all
│   ├── <login>-<run>/fold<F>/             refiner checkpoints + run.json (settings + git commit)
│   └── logs/                              job logs
├── checkpoints/                           promoted results only (team decision); never train into it
└── submissions/<date>_<run>/              exported zips + their --check output
```

- The dataset is **not** copied: it stays in `/projectnb/ec523kb/projects/RoadSeg/dataset`
  (`$ROADSEG_DATA`). `data/` holds fold manifests (symlinks, KB) and stress copies (~1-1.5 GB per fold).
- Fold assignments live in the repo (`project_a/cli/splits/folds.csv`), so every clone uses the same folds.

## How outputs reach the shared folders

In your clone, `project_a/cli/weights` and `project_a/cli/logs` are symlinks (both gitignored):
```bash
cd $TEAM/code/<login>/deep_learning_bu_project
ln -s $TEAM/runs      project_a/cli/weights
ln -s $TEAM/runs/logs project_a/cli/logs
```
Everything the scripts write under `weights/` and `logs/` lands in `runs/`, visible to everyone.

## Conventions

- **Run folders are per person.** `jobs/train.sh` names a run `<login>-<"run" in the experiment file>`
  (or `--run NAME`), so two members never write into the same folder. `train.py` also refuses a run
  folder whose `run.json` has different settings, or an existing run without `--resume`.
- **H0 heads are shared.** `jobs/cv.sh` trains `runs/h0/<encoder>_<scheme>/fold<F>` only if it does not
  exist yet; everyone else reuses it. A different encoder gets its own folder automatically.
- **Promote, don't train into** `checkpoints/` and `submissions/`: copy a result there once the team agrees.
- **Experiments are files** in the repo (`project_a/cli/experiments/*.json`), committed on your branch,
  so `run.json` (which records the git commit) is enough to reproduce any run.

## Permissions

Access is per person (POSIX ACLs), not through the `ec523kb` group (that is the whole class).
Members: `fdzeolla`, `samc`, `tant1` (+ Zin's login, to be added); TAs (`ec523kbta`) can read.

Only a file's owner can change its ACL, so **each member runs this once** over what they own. The
second line sets the *default* ACL, so anything created later by anyone is open to every member:
```bash
TEAM=/projectnb/ec523kb/projects/CowenZeollaZinTan
find $TEAM -user $USER -exec setfacl -m u:fdzeolla:rwX,u:samc:rwX,u:tant1:rwX {} +
find $TEAM -user $USER -type d -exec setfacl -m d:u:fdzeolla:rwx,d:u:samc:rwx,d:u:tant1:rwx {} +
```
Check a folder with `getfacl -p <folder>`: every member should appear in both `user:` and `default:user:` lines.

## First-time setup (per member)

```bash
ssh scc
TEAM=/projectnb/ec523kb/projects/CowenZeollaZinTan
mkdir -p $TEAM/code/$USER && cd $TEAM/code/$USER
git clone https://github.com/TeckZin/deep_learning_bu_project.git && cd deep_learning_bu_project
ln -s $TEAM/runs project_a/cli/weights && ln -s $TEAM/runs/logs project_a/cli/logs
module load python3/3.12.4 && source $TEAM/envs/samc/midway/bin/activate
cd project_a/cli && python -m unittest discover -s tests          # 35 tests
```
Once for the team (done 2026-11-18: DINOv2 is in `cache/torch`), from your clone's `project_a/cli`:
```bash
cd $TEAM/code/$USER/deep_learning_bu_project/project_a/cli
TORCH_HOME=$TEAM/cache/torch python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', trust_repo=True)"
export ROADSEG_DATA=/projectnb/ec523kb/projects/RoadSeg/dataset
python splits.py make        # then commit project_a/cli/splits/folds.csv
```
Batch jobs set `ROADSEG_DATA`, `TORCH_HOME` and the env themselves (`jobs/common.sh`; override with
`TEAM_ROOT`, `ROADSEG_ENV`, `TORCH_HOME`). `jobs/common.sh` accepts a conda env (`conda activate`) or a venv
(`module load python3/3.12.4` + `bin/activate`).

## Environment (current and planned)

- **Now:** `envs/samc/midway`, a venv (`python3 -m venv` from the `python3/3.12.4` module) with the packages
  of `project_a/cli/requirements.txt`. It is owned by samc: install or upgrade packages only after asking.
- **Planned:** a team-owned `envs/dl_env` built the same way, then make it the default in `jobs/common.sh`:
  ```bash
  module load python3/3.12.4
  python3 -m venv $TEAM/envs/dl_env && source $TEAM/envs/dl_env/bin/activate
  pip install -r project_a/cli/requirements.txt
  ``` Training: README section 9 or `bash jobs/cv.sh <experiment> 0`.

## Submitting training runs

From `project_a/cli` in your clone. Recipes and their flags: [`experiments/attempt11_design.md`](experiments/attempt11_design.md)
("Current recipe: B0 and K2b").

```bash
# Several seeds of one recipe. NAME = a short label for what YOU are testing (e.g. lr1e4, nodice),
# new for every experiment: reusing one of your own names resumes that old run instead of starting fresh.
NAME=myexp
for s in 1 2 3; do
  qsub -N $NAME-s$s jobs/train.sh attempt11 0 --seed $s \
    --dice-weight 0.25 --cldice-weight 0 --damage-strength 0.25,1 \
    --run $USER-attempt11-$NAME-s$s
done

qstat -u $USER                      # your queued / running jobs
qgpus                               # free GPUs (jobs can still wait 20-40 min with GPUs free)
tail -f logs/$NAME-s1.<JOBID>.log   # live log
qacct -j <JOBID>                    # wall time and exit status once it ends
```

What each part means:

| Argument | Meaning |
|---|---|
| `qsub -N $NAME-s$s` | Submit a batch job; `-N` is the job name shown by `qstat` and used for the log file `logs/<name>.<JOBID>.log`. GPU, time (12 h) and CPU requests are in the header of `jobs/train.sh`. |
| `jobs/train.sh attempt11 0` | Experiment file `experiments/attempt11.json` (the base settings), validation fold 0. Fold 0 also scores the stress set, i.e. the leaderboard-style score. Every flag after these two is passed to `train.py` and overrides the file. |
| `--seed $s` | Random seed (weights init, data order, augmentations). Same flags + different seeds = how noisy a result is. |
| `--dice-weight 0.25` | Weight of the Dice loss, added to the edge-weighted BCE (the file sets `edge_weight 4`: BCE x4 within 3 px of a road edge). |
| `--cldice-weight 0` | Turns off the soft-clDice loss (the file has 0.2). It teaches 1-px holes that inflate clDice and hurt Boundary IoU. |
| `--damage-strength 0.25,1` | How strongly the refiner's input y0 is damaged in training: each damaged tile becomes `y + s*(damaged - y)` with `s ~ U(0.25, 1)`, so the refiner sees inputs of many qualities. Default `1,1` = always full damage. |
| `--run $USER-attempt11-$NAME-s$s` | Output folder `weights/<run>/fold0/`. Must be unique per seed and per person: if it already has a checkpoint, the job **resumes** it instead of starting fresh. |

These three flags are the current best recipe ("K2b", 59.74 on fold 0). To test your own idea, keep them and add or
change one flag; `python train.py --help` lists them all, and `--set key=value` changes an architecture setting
(e.g. `--set core.layers=6`).

- A job that lands on an RTX PRO 6000 Blackwell node fails with "no kernel image" (the env lacks sm_120): resubmit it.
- Don't edit `train.py` while your jobs are queued: each job reads it when it starts.
- Re-submitting the same line continues from the last epoch; it does not start over.

## Training and validation curves

Each run writes `weights/<run>/fold<F>/history.csv`: one row per epoch with the training loss per step, and on
validation epochs the validation loss and quality / IoU / clDice / BIoU per K, plus loop diagnostics.

```bash
python curves.py --history weights/$USER-attempt11-myexp-s1/fold0/history.csv \
    --out ../../docs/experiments/myexp_s1_curves --title "myexp seed 1, fold 0"
```
`curves.py` writes SVG charts and a README.md for one run. There is no seed-comparison script yet: compare seeds
from the last rows of each `history.csv`, or from their `curves.py` galleries side by side.
