#!/bin/bash -l
# Example panels (examples.py) for a trained run: best / worst / improves / no_gain / late / uses_z.
# From the cli folder:  mkdir -p logs && qsub jobs/examples.sh RUN FOLD [WEIGHTS_STEM] [extra examples.py flags]
#   e.g. qsub jobs/examples.sh fdzeolla-attempt10 0
#        qsub jobs/examples.sh RUN 0 refiner_ema      (EMA weights -> examples_ema/)
# Reads weights/RUN/foldFOLD/WEIGHTS_STEM.safetensors (default refiner_best) and the H0 head from its run.json (eval_h0).
# Writes weights/RUN/foldFOLD/examples/ (scores.csv, one folder of PNGs per category).
# Add  --share DIR --title "..."  for a small gallery to commit (README.md + JPEGs); it can also be
# built later without a GPU:  python examples.py --out DIR/examples --share ../../docs/experiments/NAME
#$ -P ec523kb
#$ -N examples
#$ -l h_rt=03:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -pe omp 4
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log

source jobs/common.sh
RUN="${1:?usage: qsub jobs/examples.sh RUN FOLD [WEIGHTS_STEM] [flags]}"; FOLD="${2:?fold}"; shift 2
# Optional weights stem (default refiner_best; e.g. refiner_ema). Any stem but refiner_best writes to
# examples_<stem minus "refiner_">/ (refiner_ema -> examples_ema/), so raw and EMA results never overwrite each other.
STEM=refiner_best
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then STEM="$1"; shift; fi
SUFFIX=""; [ "$STEM" != refiner_best ] && SUFFIX="_${STEM#refiner_}"
DIR="weights/$RUN/fold$FOLD"
[ -f "$DIR/$STEM.safetensors" ] || { echo "missing $DIR/$STEM.safetensors"; exit 1; }
echo "weights $DIR/$STEM.safetensors -> $DIR/examples$SUFFIX"
H0=$(python -c "import json; print(json.load(open('$DIR/run.json'))['eval_h0'])")
python examples.py --weights "$DIR/$STEM.safetensors" --h0 "$H0" --val-fold "$FOLD" \
    --out "$DIR/examples$SUFFIX" "$@"
