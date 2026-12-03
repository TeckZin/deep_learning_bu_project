#!/bin/bash -l
# Patch-grid seams and fix A (blurred coarse map) at inference (seams.py) for a trained run.
# From the cli folder:  mkdir -p logs && qsub jobs/seams.sh RUN FOLD [extra seams.py flags]
#   e.g. qsub jobs/seams.sh fdzeolla-attempt10 0
# Reads weights/RUN/foldFOLD/refiner_best.safetensors and the H0 head from its run.json (eval_h0).
# Writes weights/RUN/foldFOLD/seams/seams.json; the table is at the end of the log.
#$ -P ec523kb
#$ -N seams
#$ -l h_rt=03:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -pe omp 4
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log

source jobs/common.sh
RUN="${1:?usage: qsub jobs/seams.sh RUN FOLD [flags]}"; FOLD="${2:?fold}"; shift 2
DIR="weights/$RUN/fold$FOLD"
H0=$(python -c "import json; print(json.load(open('$DIR/run.json'))['eval_h0'])")
python seams.py --weights "$DIR/refiner_best.safetensors" --h0 "$H0" --val-fold "$FOLD" \
    --out "$DIR/seams" "$@"
