#!/bin/bash -l
# Build + check a leaderboard bundle. From project_a/cli:  qsub -N NAME DIAG/export.sh REFINER OUT
#$ -P ec523kb
#$ -l h_rt=01:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -pe omp 4
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log
source jobs/common.sh
python export_submission.py --refiner "$1" --out "$2" --zip --check weights/eval/export_check_images
