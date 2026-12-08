#!/bin/bash -l
# Uncertainty-budget diagnostic (unc.py) for a trained run, ordinary + stress. From project_a/cli:  qsub DIAG/unc.sh RUN [FOLD]
# Writes weights/RUN/foldFOLD/unc/unc.json; tables at the end of the log.
#$ -P ec523kb
#$ -N unc
#$ -l h_rt=06:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -pe omp 4
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log
source jobs/common.sh
RUN="${1:?usage: qsub unc.sh RUN [FOLD]}"; FOLD="${2:-0}"
DIR="weights/$RUN/fold$FOLD"
H0=$(python -c "import json; print(json.load(open('$DIR/run.json'))['eval_h0'])")
STRESS=()
[ "$FOLD" = 0 ] && STRESS=(--stress-manifest weights/eval/val_fold0_stress/manifest.json)
python /projectnb/ec523kb/projects/CowenZeollaZinTan/code/fdzeolla/diag/unc.py \
    --weights "$DIR/refiner_best.safetensors" --h0 "$H0" --val-fold "$FOLD" --out "$DIR/unc" "${STRESS[@]}"
