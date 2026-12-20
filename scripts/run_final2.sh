#!/usr/bin/env bash
# Second full-data model for the ensemble: different seed, longer stage 1, larger (224^3) fine-tune.
set -euo pipefail
cd /root/Vesuvius/code_v2
O=/root/Vesuvius/output
COMMON="--cache-dir /root/Vesuvius/to_delete --split splits/all.json --compile --val-max 4 --val-workers 4 --num-workers 8 --seed 1"
python -u train.py $COMMON --out-dir $O/FINAL2_all_r128 --patch 128 --batch 4 --iters 60000 --val-every 0 --save-every 2000
python -u train.py $COMMON --out-dir $O/FINAL2_all_r224 --patch 224 --batch 2 --iters 12000 --val-every 0 --save-every 1000 \
    --lr 0.002 --init-from $O/FINAL2_all_r128/last.pt
python tools/export_for_kaggle.py $O/FINAL2_all_r224/last.pt $O/kaggle_upload/final2_all_r224.pt
echo FINAL2_DONE
