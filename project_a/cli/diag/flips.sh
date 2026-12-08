#!/bin/bash -l
# Per-step flip diagnostic (flips.py) for a trained run, ordinary + stress. From project_a/cli:  qsub DIAG/flips.sh RUN [FOLD] [WEIGHTS_STEM]
# WEIGHTS_STEM defaults to refiner_best; any other stem writes to flips_<stem minus "refiner_">/
# (refiner_ema -> flips_ema/). Writes weights/RUN/foldFOLD/flips/flips.json; tables at the end of the log.
#$ -P ec523kb
#$ -N flips
#$ -l h_rt=06:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -pe omp 4
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log
source jobs/common.sh
RUN="${1:?usage: qsub flips.sh RUN [FOLD] [WEIGHTS_STEM]}"; FOLD="${2:-0}"; STEM="${3:-refiner_best}"
SUFFIX=""; [ "$STEM" != refiner_best ] && SUFFIX="_${STEM#refiner_}"
DIR="weights/$RUN/fold$FOLD"
[ -f "$DIR/$STEM.safetensors" ] || { echo "missing $DIR/$STEM.safetensors"; exit 1; }
echo "weights $DIR/$STEM.safetensors -> $DIR/flips$SUFFIX"
H0=$(python -c "import json; print(json.load(open('$DIR/run.json'))['eval_h0'])")
STRESS=()
[ "$FOLD" = 0 ] && STRESS=(--stress-manifest weights/eval/val_fold0_stress/manifest.json)
python /projectnb/ec523kb/projects/CowenZeollaZinTan/code/fdzeolla/diag/flips.py \
    --weights "$DIR/$STEM.safetensors" --h0 "$H0" --val-fold "$FOLD" --out "$DIR/flips$SUFFIX" "${STRESS[@]}"
