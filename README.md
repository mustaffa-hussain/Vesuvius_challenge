# Vesuvius Challenge – Surface Detection

Code, settings and write-ups for our Kaggle submission: 3D segmentation of papyrus sheet surfaces in scroll CT.
Metric: 0.30·TopoScore + 0.35·SurfaceDice@2 + 0.35·VOI (label 2 ignored).

## Presentation

**[Slide deck (Google Slides)](https://docs.google.com/presentation/d/1t6841fXiEgnTjuYnBSRBFcjDUSvXna0eO4WO3n9h654/edit?usp=sharing)**: data, workflow, architecture, experiments and future work.
An offline copy is in [docs/deck/vesuvius_224_submission.pptx](docs/deck/vesuvius_224_submission.pptx).

## Submitted model

| | |
|---|---|
| Model | ResEnc 3D U-Net (32…320 features, blocks 1-3-4-6-6-6, InstanceNorm, LeakyReLU), deep supervision with max-pooled targets, ~107M params |
| Training | all 786 labelled volumes; 60k iters @ 128³ bs4, then 12k iters @ 224³ bs2 (lr 0.002); SGD Nesterov 0.99, poly LR, EMA 0.999, bf16 |
| Inference | sliding window 224³, 50 % overlap, Gaussian blending, flip4 TTA, per-volume z-score |
| Post-processing | threshold 0.35, remove components < 20 000 voxels ([submission/best_pp.json](submission/best_pp.json)) |
| Score | Kaggle LB ≈ 0.55 (a 192³ fine-tune of the same recipe scores about the same); 0.489 on our held-out scroll-26002 split |

## Layout

```
code_v2/            training / inference code (plain PyTorch) and the Kaggle notebook
  prepare_data.py     tif → npy cache + per-volume stats
  make_splits.py      splits/legacy_f0.json, s26002.json (40 held-out vols), all.json (all 786 for the final model)
  train.py            training (deep supervision, EMA, torch.compile, async validation)
  infer.py            validation scoring with the official metric / test inference
  network.py, losses.py, augment.py, data.py, sliding.py, postprocess.py, metrics.py, evaljobs.py
  tools/export_for_kaggle.py   strip a checkpoint to EMA weights for the notebook
  vesuvius_submission.ipynb    Kaggle submission notebook (2×T4, one worker per GPU)
scripts/            exact command lines of the runs
  run_final2.sh       ← submitted model (128³ → 224³, all data)
  run_final.sh        128³ → 192³ variant (also ≈0.55 LB)
  run_e2.sh, run_e2_score.sh   patch-size experiment 128 / 192 / 224 on the s26002 split
submission/best_pp.json        post-processing used on Kaggle
docs/
  final_strategy/       final strategy, model choice, training / inference flow
  progressive_patch_size/  why 128 → 192 → 224
  postprocessing_thinning/ thinning experiment (did not help) with examples
  eda/                  data deep-dive notebook, per-volume stats, train/val membership
  deck/                 presentation (vesuvius_224_submission.pptx, also on Google Slides) and its builder
docker_req/         Dockerfile, pinned package versions, setup script, REPRODUCE.md
```

## Reproduce

See [docker_req/REPRODUCE.md](docker_req/REPRODUCE.md). In short: build the image from `docker_req/Dockerfile.repro`,
run `docker_req/setup_in_container.sh` (official scorer, data download), then
`code_v2/prepare_data.py` → `code_v2/make_splits.py` → `scripts/run_final2.sh`.
The scripts use the absolute paths of the original setup (`/root/Vesuvius/code_v2`, cache in `/root/Vesuvius/to_delete`):
put this repo's `code_v2` there or edit the paths at the top of each script.

The official metric is built from the competition's `topological-metrics-kaggle` resources
(Kaggle dataset `sohier/vesuvius-metric-resources`), not included here.

## Weights

Checkpoints (~430 MB each) are too large for git and are not in this repo. The submitted one is
`final2_all_r224.pt` (430 285 812 bytes, sha256 `21199f25645aea6cb3acc7178e35ed6e5a159fc6b354cdc99ca595d4eb804a40`).
Attach it and `best_pp.json` to `code_v2/vesuvius_submission.ipynb` on Kaggle to resubmit.
