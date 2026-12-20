#!/usr/bin/env bash
# One-time setup INSIDE the container for everything that lives on the /root mount (not in the image):
#   1. official scorer (topometrics-3d + Betti-matching C++ extension)
#   2. nnU-Net venv (nnunetv2 2.9.0, inherits torch from the image) + custom trainer symlink
#   3. data download check
set -euo pipefail
V=/root/Vesuvius

echo "== 1. official scorer"
M=$V/metric/topological-metrics-kaggle
if [ ! -d "$M" ]; then
  python - <<'PY'
import kagglehub; print(kagglehub.dataset_download("sohier/vesuvius-metric-resources"))
PY
  echo "copy topological-metrics-kaggle from the dataset above to $M, then re-run"; exit 1
fi
(cd "$M" && bash scripts/build_betti.sh && pip install -e . --no-deps --no-build-isolation)
python -c "import topometrics; print('scorer ok')"

echo "== 2. nnU-Net venv"
if [ ! -x $V/code_nnunet/.venv/bin/python ]; then
  python -m venv --system-site-packages $V/code_nnunet/.venv
  $V/code_nnunet/.venv/bin/pip install -r $V/docker_req/requirements-lock-nnunet-venv.txt
fi
ln -sf $V/code_nnunet/trainers/nnUNetTrainerVesuvius.py \
  $V/code_nnunet/.venv/lib/python3.11/site-packages/nnunetv2/training/nnUNetTrainer/variants/nnUNetTrainerVesuvius.py

echo "== 3. data"
python - <<'PY'
import kagglehub; print("competition data:", kagglehub.competition_download("vesuvius-challenge-surface-detection"))
PY
echo SETUP_DONE
