#!/usr/bin/env bash
# Controlled test on the held-out-scroll split: same stage-1 weights, 12k fine-tune iterations (lr 0.002, batch 2) at 192 / 224 / 128.
set -euo pipefail
cd /root/Vesuvius/code_v2
O=/root/Vesuvius/output
for P in 192 224 128; do
  python -u train.py --cache-dir /root/Vesuvius/to_delete --split splits/s26002.json --compile --num-workers 8 --val-workers 8 \
     --out-dir $O/E2_ft${P}_s26002 --patch $P --batch 2 --iters 12000 --lr 0.002 --val-every 0 --val-max 40 --save-every 2000 \
     --init-from $O/E1_new_s26002_r128/last.pt
done
echo E2_DONE
