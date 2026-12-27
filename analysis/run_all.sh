#!/bin/bash
# Regenerate every analysis product and the article's numbers.tex and figures from the raw data (each step < ~25 min).
# Order: per-device analysis, registered exclusions on stages B and D, laptop rerun, thermal audit, further numbers,
# second-pass verification, tables and figures.
set -e
# Usage: bash analysis/run_all.sh [OUTPUT_DIR]   (default: article_out/ in the repository root)
R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "${1:-$R/article_out}/figs"; ART=$(cd "${1:-$R/article_out}" && pwd)
cd $R/analysis
python analyze.py $R/data/laptop LA > $R/data/laptop/analyze.log 2>&1
python analyze.py $R/data/kaggle_parttime-power-t4-s2/out TS > $R/data/kaggle_parttime-power-t4-s2/out/analyze.log 2>&1
python analyze.py $R/data/kaggle_parttime-power-t4/out TF > $R/data/kaggle_parttime-power-t4/out/analyze.log 2>&1
for d in $R/data/laptop $R/data/kaggle_parttime-power-t4-s2/out; do python b_exclusion.py $d; python d_exclusion.py $d; done
python d_exclusion.py $R/data/kaggle_parttime-power-t4/out
python analyze_rerun.py $R/data/laptop_a4 $R/data/laptop/results.json > /dev/null
python thermal_check.py > /dev/null
python r2_numbers.py > /dev/null
python stage_g_t4.py > /dev/null
python common_window.py > /dev/null
python posthoc_checks.py > /dev/null
python verify.py $R/data/laptop > $R/data/laptop/verify.log 2>&1
python verify.py $R/data/kaggle_parttime-power-t4-s2/out > $R/data/kaggle_parttime-power-t4-s2/out/verify.log 2>&1
python verify_rerun.py > $R/data/laptop_a4/verify.log
ARTICLE_DIR="${ART:-$R/article_numbers}" python p10n_findings.py > /dev/null   # findings moved from the separate pre-registered study (data/p10n)
python control_t4.py $R/data/kaggle_parttime-power-t4-control/out > /dev/null        # T4 polling control (A9), registered analysis
python control_t4_check.py $R/data/kaggle_parttime-power-t4-control/out > $R/data/kaggle_parttime-power-t4-control/control_t4_check.log   # second route
python control_numbers.py $R/data/kaggle_parttime-power-t4-control/out "${ART:-$R/article_numbers}"
python make_numbers.py "$ART/numbers.tex" $R/data/verdicts.json --dev TS=$R/data/kaggle_parttime-power-t4-s2/out --dev TF=$R/data/kaggle_parttime-power-t4/out --dev LA=$R/data/laptop
python figures.py "$ART/figs" LA=$R/data/laptop TF=$R/data/kaggle_parttime-power-t4-s2/out
echo done
