#!/bin/bash -l
# Run a diagnostic script from code/fdzeolla/diag on a GPU. From project_a/cli:  qsub DIAG/run_diag.sh SCRIPT.py ARGS...
#$ -P ec523kb
#$ -N diag
#$ -l h_rt=02:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -pe omp 4
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log
source jobs/common.sh
S="$1"; shift
python /projectnb/ec523kb/projects/CowenZeollaZinTan/code/fdzeolla/diag/"$S" "$@"
