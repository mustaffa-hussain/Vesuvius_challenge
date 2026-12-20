# Reproducing the training and inference

All work ran in the container `vesuvius-dev`, started from the image `vesuvius-env` (built from `Dockerfile`) with
the host's `/root` bind-mounted. **`docker commit` captures the image only, not the `/root` mount**: code, the
nnU-Net venv, the official-scorer build, data and checkpoints all live on the mount and must be saved separately.

What is needed to rerun everything:

| part | where | size | how to keep it |
|---|---|---|---|
| OS + Python packages | image | ~15 GB | `Dockerfile.repro` (pinned) **or** `docker commit` snapshot |
| code, docs, splits, scorer source | `/root/Vesuvius` minus outputs/caches | < 0.5 GB | tar archive (below) |
| competition data | `/root/.cache/kagglehub` | 26 GB | re-download with kagglehub (needs `~/.kaggle` token) |
| npy cache, nnU-Net preprocessed | `to_delete/`, `output_nnunet/nnUNet_preprocessed` | 47 + 10 GB | regenerate (commands below) |
| final checkpoints | `output/kaggle_upload/`, `output_nnunet/kaggle_upload/` | ~1.7 GB | tar archive (below) |

## 1. Export (run on the HOST, not inside the container)

```bash
# a) exact snapshot of the image as it is now (includes the packages installed during the work)
docker commit vesuvius-dev vesuvius-env:snapshot-2026-12-20
docker save vesuvius-env:snapshot-2026-12-20 | gzip > vesuvius-env_snapshot_2026-12-20.tar.gz

# b) code + docs + small artefacts from the mount (no caches, no intermediate runs, no venv)
tar czf vesuvius_code_2026-12-20.tgz -C /root \
  --exclude='Vesuvius/to_delete' --exclude='Vesuvius/output' --exclude='Vesuvius/output_monai' \
  --exclude='Vesuvius/output_nnunet/nnUNet_preprocessed' --exclude='Vesuvius/output_nnunet/nnUNet_results' \
  --exclude='Vesuvius/output_nnunet/nnUNet_raw' --exclude='Vesuvius/output_nnunet/eval' \
  --exclude='Vesuvius/code_nnunet/.venv' --exclude='*/__pycache__' --exclude='*/external/Betti-Matching-3D/build' \
  Vesuvius

# c) final models (what was / can be submitted)
tar czf vesuvius_final_models_2026-12-20.tgz -C /root/Vesuvius output/kaggle_upload output_nnunet/kaggle_upload
```

## 2. Restore on a new machine

```bash
# image: either load the snapshot ...
docker load < vesuvius-env_snapshot_2026-12-20.tar.gz          # tag vesuvius-env:snapshot-2026-12-20
# ... or rebuild with pinned versions
cd Vesuvius/docker_req && docker build -f Dockerfile.repro -t vesuvius-env:repro .

mkdir -p /root && tar xzf vesuvius_code_2026-12-20.tgz -C /root
tar xzf vesuvius_final_models_2026-12-20.tgz -C /root/Vesuvius
docker run -d --name vesuvius-dev --gpus all --shm-size=16g \
  -v /root:/root -v ~/.kaggle:/root/.kaggle -v ~/.cache/kagglehub:/root/.cache/kagglehub \
  vesuvius-env:repro sleep infinity
docker exec -it vesuvius-dev bash /root/Vesuvius/docker_req/setup_in_container.sh   # scorer, nnU-Net venv, data
```

Hardware used: 1 × A100 80 GB, 22 CPU cores, 117 GB RAM. Python 3.11.11, torch 2.6.0+cu126, CUDA 12.6.

## 3. Rerun the submitted 224³ model (code_v2)

```bash
cd /root/Vesuvius/code_v2
python prepare_data.py --data-dir /root/.cache/kagglehub/competitions/vesuvius-challenge-surface-detection \
                       --cache-dir /root/Vesuvius/to_delete                    # npy cache, ~47 GB
python make_splits.py --cache-dir /root/Vesuvius/to_delete                     # splits/*.json (already in the archive)
bash /root/Vesuvius/output/run_final2.sh   # 60k it @128³ bs4 → 12k it @224³ bs2 on all 786 volumes (~6.5 h)
                                           # → output/kaggle_upload/final2_all_r224.pt
```
`run_final2.sh` is in `output/` (not in the code archive): its commands are

```bash
COMMON="--cache-dir /root/Vesuvius/to_delete --split splits/all.json --compile --val-max 4 --val-workers 4 --num-workers 8 --seed 1"
python -u train.py $COMMON --out-dir $O/FINAL2_all_r128 --patch 128 --batch 4 --iters 60000 --val-every 0 --save-every 2000
python -u train.py $COMMON --out-dir $O/FINAL2_all_r224 --patch 224 --batch 2 --iters 12000 --val-every 0 --save-every 1000 \
    --lr 0.002 --init-from $O/FINAL2_all_r128/last.pt
python tools/export_for_kaggle.py $O/FINAL2_all_r224/last.pt $O/kaggle_upload/final2_all_r224.pt
```

Held-out evaluation (decision split s26002, official metric, threshold grid):
```bash
python infer.py --mode val --cache-dir /root/Vesuvius/to_delete --split splits/s26002.json \
  --ckpt <ckpt.pt> --tta flip4 --workers 20 --prob-dir <cache dir> --grid <grid.json> --results <out.json>
```
Kaggle: `code_v2/vesuvius_submission.ipynb` + checkpoint + `best_pp.json` (thr 0.35, min_size 20000).

## 4. Rerun the nnU-Net model (code_nnunet)

See `code_nnunet/README.md`; in short (inside `source code_nnunet/env.sh`):
```bash
cd /root/Vesuvius/code_nnunet
python prepare_dataset.py
nnUNetv2_extract_fingerprint -d 100 -np 20
nnUNetv2_plan_experiment -d 100 -pl nnUNetPlannerResEncL
nnUNetv2_preprocess -d 100 -plans_name nnUNetResEncUNetLPlans -c 3d_fullres -np 18
python write_splits.py
./run_all.sh                                  # fold all, 250 epochs (~6.7 h alone on the A100)
python nnunet_standalone.py export <fold_all>/checkpoint_final.safetensors <plans.json> <out.pth>
```
Kaggle: `output_nnunet/kaggle_upload/` (weights, dynamic_network_architectures wheel, nnunet_pp.json, notebook).

## 5. Determinism
Seeds are fixed (`--seed`), but cuDNN autotuning, torch.compile and bf16 are not bit-deterministic: a rerun gives
the same recipe and very close, not identical, scores (expect differences of a few thousandths).
