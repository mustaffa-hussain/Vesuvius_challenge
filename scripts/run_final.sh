#!/usr/bin/env bash
# Final full-data model: stage 1 (128^3, batch 4) -> stage 2 fine-tune (192^3, batch 2). New recipe defaults.
set -euo pipefail
cd /root/Vesuvius/code_v2
O=/root/Vesuvius/output
COMMON="--cache-dir /root/Vesuvius/to_delete --split splits/all.json --compile --val-max 12 --val-workers 8 --num-workers 8"
python -u train.py $COMMON --out-dir $O/FINAL_all_r128 --patch 128 --batch 4 --iters 50000 --val-every 10000 --save-every 2000
python -u train.py $COMMON --out-dir $O/FINAL_all_r192 --patch 192 --batch 2 --iters 15000 --val-every 5000 --save-every 1000 \
    --lr 0.002 --init-from $O/FINAL_all_r128/last.pt
mkdir -p $O/kaggle_upload
python tools/export_for_kaggle.py $O/FINAL_all_r192/last.pt $O/kaggle_upload/final_all_r192.pt
python tools/export_for_kaggle.py $O/FINAL_all_r128/last.pt $O/kaggle_upload/final_all_r128.pt
echo FINAL_DONE
