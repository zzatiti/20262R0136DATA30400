#!/bin/bash
set -e                       # stop at the first error
pip install -r requirements.txt
mkdir -p outputs submissions
for nb in 02_bm25 03_dense_zeroshot 04_finetune_dense 05_hybrid_ltr_v2; do
    echo "=== running $nb ==="
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=python3 $nb.ipynb
done
echo "done: submissions/2024320357_final.csv"