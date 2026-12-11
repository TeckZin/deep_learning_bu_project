# Getting started: setup, data and SCC workflow

Moved from the root README on 2026-12-10. Commands use the final model's base experiment (`attempt11`); the exact flags of the presented model C are in the [root README](../README.md#reproduce-c).

## SCC access (key-based, no stored password)
One-time setup, run in your own terminal (needs password + Duo once):
```
ssh-copy-id -i ~/.ssh/id_ed25519.pub <BU_USER>@scc1.bu.edu
```
Add to `~/.ssh/config`:
```
Host scc
    HostName scc1.bu.edu
    User <BU_USER>
    IdentityFile ~/.ssh/id_ed25519
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 4h
```
Then `ssh scc` and `rsync scc:...` work without a password.

## Data
Dataset (LoveDA layout, 6.1 GB, 4191 tiles) lives on SCC — train there, read it in place:
`/projectnb/ec523kb/projects/RoadSeg/dataset/{Train,Val}/{Urban,Rural}/{images_png,masks_png}`
- Train: 1156 urban + 1366 rural; Val: 677 urban + 992 rural. No test split (staff hold evaluation labels).
- Starter loader: `/projectnb/ec523kb/projects/RoadSeg/code/dataset.py` (7-class; we binarize: 3 = road, 0 = ignore).
- Don't copy data into your SCC home (10 GB quota); use `/projectnb`.

### Local dev slice
For debugging the loop, metrics and visualizations on a laptop, pull a small slice
(requires the `scc` SSH alias above):
```
scripts/fetch_data_slice.sh            # 25 Urban + 25 Rural Val tiles (~70 MB)
scripts/fetch_data_slice.sh 10 Train   # 10 + 10 Train tiles
```
Args: `[N per domain=25] [SPLIT=Val|Train] [HOST=scc]`. It takes the first N tiles
by sorted filename, so everyone running the same command gets the same files.
Output goes to `project_a/data/<SPLIT>/{Urban,Rural}/{images_png,masks_png}/` (gitignored).

**Current shared local slices (Francesco)** — run both so local results are comparable:

| Command | Slice | Size | Use it for |
|---|---|---|---|
| `scripts/fetch_data_slice.sh 10 Train` | first 10 Urban + 10 Rural **Train** tiles (40 files) | 29 MB | Overfit tests and training-loop debugging (gradients, ignore mask, feedback) |
| `scripts/fetch_data_slice.sh` | first 25 Urban + 25 Rural **Val** tiles (100 files) | 69 MB | Evaluation only: metrics, K sweeps, baseline comparison, visualizing masks |

### Visualize raw masks

Raw LoveDA masks store class IDs 0–7, so they look almost black in an image viewer.
Use a fixed color per class and include a legend (requires `numpy`, `Pillow`, and
`matplotlib`; install Matplotlib with `python -m pip install matplotlib` if needed):

```bash
python scripts/visualize_mask.py ../00.png --image ../0.png -o outputs/00_semantic.png
```

Omit `--image` to show only the colorized mask. The inputs stay unchanged, and
the legend marks classes absent from the mask. Uses the raw [LoveDA class IDs](https://github.com/Junjue-Wang/LoveDA#readme), including 0 for ignored pixels.

## Environment
`pip install -r project_a/cli/requirements.txt` (Python 3.12). On a Mac whose default Python is newer:
`cd project_a/cli && uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`.
On SCC, use the shared environment (section 4 below).

## Working on SCC

All commands below run **on SCC** unless marked "on your Mac". Replace `<BU_USER>` with your BU login.

### 1. Where things live
| What | Path |
|---|---|
| Dataset (read in place, never copy) | `/projectnb/ec523kb/projects/RoadSeg/dataset/{Train,Val}/{Urban,Rural}/{images_png,masks_png}` |
| Team space (code, env, outputs) | `/projectnb/ec523kb/projects/CowenZeollaZinTan/` (layout: [`SCC.md`](SCC.md)) |
| Your clone on SCC | `/projectnb/ec523kb/projects/CowenZeollaZinTan/code/<BU_USER>/deep_learning_bu_project` |
| CLI scripts | `.../deep_learning_bu_project/project_a/cli` |

Your SCC home has a 10 GB quota, so keep code, env and outputs in the team space. Each member has their own clone; checkpoints and logs go to the shared `runs/` folder (see [`SCC.md`](SCC.md)).

### 2. Get the code (first time: clone)
```bash
ssh scc
mkdir -p /projectnb/ec523kb/projects/CowenZeollaZinTan/code/<BU_USER> && cd /projectnb/ec523kb/projects/CowenZeollaZinTan/code/<BU_USER>
git clone https://github.com/TeckZin/deep_learning_bu_project.git
cd deep_learning_bu_project
ln -s /projectnb/ec523kb/projects/CowenZeollaZinTan/runs      project_a/cli/weights   # outputs go to the shared runs/ folder
ln -s /projectnb/ec523kb/projects/CowenZeollaZinTan/runs/logs project_a/cli/logs
git config user.name "<GitHub name>"        # this repo only, no --global
git config user.email "<GitHub email>"
```
Pushing over HTTPS needs a GitHub **personal access token** as the password
(GitHub → Settings → Developer settings → Personal access tokens), or switch to SSH:
`git remote set-url origin git@github.com:TeckZin/deep_learning_bu_project.git` after adding an SCC SSH key to GitHub.

### 3. Update the code (every session: pull)
```bash
cd /projectnb/ec523kb/projects/CowenZeollaZinTan/code/<BU_USER>/deep_learning_bu_project
git pull                       # if it complains about local edits: git stash && git pull
```
To send SCC edits back: `git status`, `git add <files>`, `git commit -m "..."`, `git push`.
Always `git pull` before editing, on both Mac and SCC.

### 4. Python environment (shared)
For now everyone uses samc's venv `/projectnb/ec523kb/projects/CowenZeollaZinTan/envs/samc/midway` (Python 3.12.4, matches
`project_a/cli/requirements.txt`, CUDA PyTorch).
Every new shell (including after `qrsh`): `module load python3/3.12.4 && source /projectnb/ec523kb/projects/CowenZeollaZinTan/envs/samc/midway/bin/activate`.
Check: `which python` should contain `envs/samc/midway`. Batch jobs activate it themselves (`jobs/common.sh`).
DINOv2 weights are cached for everyone in `/projectnb/ec523kb/projects/CowenZeollaZinTan/cache/torch`; download once on a login node:
`TORCH_HOME=/projectnb/ec523kb/projects/CowenZeollaZinTan/cache/torch python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', trust_repo=True)"`.

### 5. Get a GPU and check it
Login nodes (`scc1`) have no GPU. Get an interactive GPU shell for testing:
```bash
qrsh -P ec523kb -l gpus=1 -l gpu_c=7.0 -l h_rt=01:00:00
module load python3/3.12.4 && source /projectnb/ec523kb/projects/CowenZeollaZinTan/envs/samc/midway/bin/activate
cd /projectnb/ec523kb/projects/CowenZeollaZinTan/code/<BU_USER>/deep_learning_bu_project/project_a/cli
nvidia-smi                                                        # GPU model + memory
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
The second line should print `True` and the GPU name. Type `exit` to give the GPU back.

### 6. Run the tests
From `project_a/cli` (locally: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`):
```bash
python -m unittest discover -s tests -v        # staff tests + ours (tests/test_project.py)
rm -rf smoke_outputs && python smoke_test.py --output smoke_outputs
```

### 7. How the code is organised
**Start with [`CodeStructure.md`](CodeStructure.md)**: diagrams, entry points and a file map. To change a stage: [`ChangingTheArchitecture.md`](ChangingTheArchitecture.md). Run-by-run design history: [`experiments/architecture_timeline.md`](experiments/architecture_timeline.md). In short (all in `project_a/cli`):

| Stage | File |
|---|---|
| Data, augmentation, crops | `data.py` |
| CV folds; which data trains H0 vs the refiner | `splits.py` → `splits/folds.csv` (committed) |
| Frozen encoder (DINOv2) + H0 head → `(f, y0)` | `frozen_encoder.py`, trained by `train_h0.py` |
| Refiner (shipped): tokenizer, state, core, head | `submission/` (`config.py` holds the architecture presets) |
| Losses / evaluation | `losses.py` / `evaluation.py` |
| Training recipes | `experiments/<name>.json` |
| Leaderboard inference / zip | `infer.py` / `export_submission.py` |

### 8. Cross-validation folds (once for the team)
Train + Val are pooled into 5 folds stratified by urban/rural (the leaderboard is the test set):
```bash
export ROADSEG_DATA=/projectnb/ec523kb/projects/RoadSeg/dataset
python splits.py make                       # writes splits/folds.csv -> commit it
python splits.py manifest --fold 0 --out val_fold0 --stress    # optional: manifest + stress copy for predict.py / evaluate.py
```

### 9. Training (batch jobs)
A run validates on one fold and trains on the other four. H0 heads come first (out-of-fold by
default: the refiner's y0 always comes from an H0 that never saw that image), then the refiner:
```bash
mkdir -p logs
bash jobs/cv.sh attempt11 0               # fold 0: H0 job, then refiner job (held until H0 finishes)
bash jobs/cv.sh attempt11 "0 1 2 3 4"     # all five folds
qstat -u <BU_USER>                       # status: qw = waiting, r = running
tail -F logs/attempt11_f0.*.log
```
- New experiment: copy `experiments/attempt11.json`, change it, give it a new `"run"` name.
  Jobs write to `weights/<BU_USER>-<run>/fold<F>/` (= the shared `runs/`), so members never share a run folder.
  Per-fold settings go in `"fold_overrides": {"2": {"lr": 1e-4}}`.
- Architecture: `"arch"` picks a preset in `submission/config.py`; ablations without a new preset:
  `bash jobs/cv.sh attempt11 0 --set core.layers=6 --run <BU_USER>-attempt11-l6`.
- Halves instead of out-of-fold: `"h0_scheme": "halves"`.
- Outputs: `weights/<BU_USER>-<run>/fold<F>/refiner_best.safetensors` (+ `run.json` with every setting and the git commit).
  Re-submitting continues a killed job from its last epoch; `train.py` refuses to reuse a run folder with different settings.
- Quick check on an interactive GPU: `python train.py --config experiments/attempt11.json --val-fold 0 --max-images 50 --val-max-images 20 --epochs 1`.

### 10. Package the submission
```bash
python export_submission.py --refiner weights/<BU_USER>-attempt11/fold0/refiner_best.safetensors \
  --out dist/submission --zip --check val_fold0/images
unzip -l dist/submission.zip                     # infer.py, frozen_encoder.py, submission/, ONE weights file
```
`--check` unpacks into an empty folder and runs `infer.py` there, like a teammate starting from the zip.
The leaderboard runs `python infer.py --input IMAGES --output OUT`, which writes `OUT/k<K>/<id>.png`
(1 = road, 0 = non-road) for K = 0, 1, 2, 4, 6, 8. `infer.py` rebuilds the model from the config stored in
the checkpoint, so `ACTIVE` in `submission/config.py` only matters for checkpoints without one.
The DINOv2 encoder is not packed: link the public weights in the Gradescope comment.
Copy it to your Mac — **run this on your Mac**, not on SCC:
```bash
scp scc:/projectnb/ec523kb/projects/CowenZeollaZinTan/code/<BU_USER>/deep_learning_bu_project/project_a/cli/dist/submission.zip ~/Downloads/
```

### SCC quick reference
| Task | Command |
|---|---|
| Connect | `ssh scc` |
| Interactive GPU (1 h) | `qrsh -P ec523kb -l gpus=1 -l gpu_c=7.0 -l h_rt=01:00:00` |
| Activate env | `module load python3/3.12.4 && source /projectnb/ec523kb/projects/CowenZeollaZinTan/envs/samc/midway/bin/activate` |
| Check GPU | `nvidia-smi` |
| Submit / status / cancel job | `bash jobs/cv.sh <exp> 0` / `qstat -u <BU_USER>` / `qdel <JOB_ID>` |
| Disk usage of the team space | `du -sh /projectnb/ec523kb/projects/CowenZeollaZinTan/*` |
| Copy SCC → Mac (on Mac) | `scp scc:<path> ~/Downloads/` |

