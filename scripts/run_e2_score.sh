#!/usr/bin/env bash
set -euo pipefail
cd /root/Vesuvius/code_v2
O=/root/Vesuvius/output; C=/root/Vesuvius/to_delete
for P in 128 192 224; do
  python -u infer.py --mode val --cache-dir $C --split splits/s26002.json --ckpt $O/E2_ft${P}_s26002/last.pt --tta flip4 --workers 20 \
     --prob-dir $O/pp_tune/probs_e2_$P --grid $O/pp_tune/grid_e2.json --results $O/pp_tune/e2_$P.results.json > $O/pp_tune/e2_$P.log 2>&1
done
python $O/rescore/average_probs.py $O/pp_tune/probs_e2_ens $O/pp_tune/probs_e2_192 $O/pp_tune/probs_e2_224
python -u infer.py --mode val --cache-dir $C --split splits/s26002.json --workers 20 --prob-dir $O/pp_tune/probs_e2_ens \
     --grid $O/pp_tune/grid_e2.json --results $O/pp_tune/e2_ens.results.json > $O/pp_tune/e2_ens.log 2>&1
echo E2SCORE_DONE
