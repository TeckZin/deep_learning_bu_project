#!/bin/bash -l
# C0: inference-only commitment diagnostic (commit_c0.py), ordinary + stress. From project_a/cli:  qsub DIAG/commit_c0.sh RUN [FOLD] [TAUS]
# Writes weights/RUN/foldFOLD/commit_c0/commit_c0.json; tables at the end of the log.
#$ -P ec523kb
#$ -N c0
#$ -l h_rt=06:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -pe omp 4
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log
source jobs/common.sh
RUN="${1:?usage: qsub commit_c0.sh RUN [FOLD] [TAUS]}"; FOLD="${2:-0}"; TAUS="${3:-2,3,4}"
DIR="weights/$RUN/fold$FOLD"
H0=$(python -c "import json; print(json.load(open('$DIR/run.json'))['eval_h0'])")
STRESS=()
[ "$FOLD" = 0 ] && STRESS=(--stress-manifest weights/eval/val_fold0_stress/manifest.json)
python /projectnb/ec523kb/projects/CowenZeollaZinTan/code/fdzeolla/diag/commit_c0.py \
    --weights "$DIR/refiner_best.safetensors" --h0 "$H0" --val-fold "$FOLD" --taus "$TAUS" --out "$DIR/commit_c0" "${STRESS[@]}"
