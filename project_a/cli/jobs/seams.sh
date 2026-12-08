#!/bin/bash -l
# Patch-grid seams and fix A (blurred coarse map) at inference (seams.py) for a trained run.
# From the cli folder:  mkdir -p logs && qsub jobs/seams.sh RUN FOLD [WEIGHTS_STEM] [extra seams.py flags]
#   e.g. qsub jobs/seams.sh fdzeolla-attempt10 0
#        qsub jobs/seams.sh RUN 0 refiner_ema      (EMA weights -> seams_ema/)
# Reads weights/RUN/foldFOLD/WEIGHTS_STEM.safetensors (default refiner_best) and the H0 head from its run.json (eval_h0).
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
RUN="${1:?usage: qsub jobs/seams.sh RUN FOLD [WEIGHTS_STEM] [flags]}"; FOLD="${2:?fold}"; shift 2
# Optional weights stem (default refiner_best; e.g. refiner_ema). Any stem but refiner_best writes to
# seams_<stem minus "refiner_">/ (refiner_ema -> seams_ema/), so raw and EMA results never overwrite each other.
STEM=refiner_best
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then STEM="$1"; shift; fi
SUFFIX=""; [ "$STEM" != refiner_best ] && SUFFIX="_${STEM#refiner_}"
DIR="weights/$RUN/fold$FOLD"
[ -f "$DIR/$STEM.safetensors" ] || { echo "missing $DIR/$STEM.safetensors"; exit 1; }
echo "weights $DIR/$STEM.safetensors -> $DIR/seams$SUFFIX"
H0=$(python -c "import json; print(json.load(open('$DIR/run.json'))['eval_h0'])")
python seams.py --weights "$DIR/$STEM.safetensors" --h0 "$H0" --val-fold "$FOLD" \
    --out "$DIR/seams$SUFFIX" "$@"
