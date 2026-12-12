#!/bin/bash
# 31.10.2026 Runs run_hybrid.py for the four supine age-9 policies (01.11.2026: full DCEE grid;
# a file that already holds some bodies is extended, not skipped), one after the other (never
# two at once). Needs the age-9 recordings of run_all.sh. Bodies already in a file are kept.
# Afterwards open openloop_study.ipynb, section 5.
#
#   ./results/openloop_study/run_hybrid_all.sh

cd "$(dirname "$0")/../.."      # the MIMo folder
OUT=results/openloop_study/data
export MUJOCO_GL=osmesa
mkdir -p $OUT/hybrid/supine

for r in 0 1 2 3; do
  python results/openloop_study/run_hybrid.py \
      --model models/roll_over/26-10-11/supine/26-10-11_supine_age9_metabolicpen34_run_$r/model_1.zip \
      --recording $OUT/supine/run_$r.npz \
      --out $OUT/hybrid/supine/run_$r.npz >> $OUT/hybrid/supine/run_$r.log 2>&1
done
echo done
