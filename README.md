# Vesuvius Challenge – Surface Detection

Code, settings and write-ups for our Kaggle submission: 3D segmentation of papyrus sheet surfaces in scroll CT.
Metric: 0.30·TopoScore + 0.35·SurfaceDice@2 + 0.35·VOI (label 2 ignored).

## Presentation

**[Slide deck (Google Slides)](https://docs.google.com/presentation/d/1t6841fXiEgnTjuYnBSRBFcjDUSvXna0eO4WO3n9h654/edit?usp=sharing)**: data, workflow, architecture, experiments and future work.

## Submitted model

| | |
|---|---|
| Model | ResEnc 3D U-Net (32…320 features, blocks 1-3-4-6-6-6, InstanceNorm, LeakyReLU), deep supervision with max-pooled targets, ~107M params |
| Training | all 786 labelled volumes; 60k iters @ 128³ bs4, then 12k iters @ 224³ bs2 (lr 0.002); SGD Nesterov 0.99, poly LR, EMA 0.999, bf16 |
| Inference | sliding window 224³, 50 % overlap, Gaussian blending, flip4 TTA, per-volume z-score |
| Post-processing | threshold 0.35, remove components < 20 000 voxels ([submission/best_pp.json](submission/best_pp.json)) |
| Score | Kaggle LB ≈ 0.55 (a 192³ fine-tune of the same recipe scores about the same); 0.489 on our held-out scroll-26002 split |
| Kaggle notebook | [Submission notebook (LB ≈ 0.55)](https://www.kaggle.com/code/mustaffahussain/notebookb9e57b17b8); source in [code_v2/vesuvius_submission.ipynb](code_v2/vesuvius_submission.ipynb) |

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

## Use of AI tools

**Tool:** Claude Code (Anthropic; Claude models, used in VS Code inside our Docker container). [Add any other tools you used, e.g. ChatGPT or Copilot, with their tasks.]

What we used it for:

- **Code:**
  - Wrote most of the `code_v2` pipeline: the ResEnc 3D U-Net in plain PyTorch, the losses (BCE + Dice + skeleton recall + far-false-positive), deep supervision with max-pooled targets, EMA, sliding-window inference with flip TTA, post-processing, and the official-metric validation scoring.
  - Turned the two public Kaggle notebooks into scripts (nnU-Net, MONAI).
  - Wrote the Kaggle submission notebooks.
- **Running experiments:**
  - Launched and monitored GPU training runs: the A/B recipe tests, the 128/192/224 patch-size experiment, the full-data final runs, and the nnU-Net comparison.
  - Ran threshold and post-processing grid searches and the thinning experiment, and summarised the results.
- **Debugging:**
  - Corrupted-checkpoint error on Kaggle.
  - nnU-Net custom-trainer crash.
  - MONAI out-of-memory at 320³.
  - Submission notebook not finding the test folder under Kaggle's new data path.
- **Architecture and strategy ideas:**
  - Reviewed our baseline (LB 0.52) and proposed the nnU-Net-style recipe (SGD + poly LR, EMA, deep supervision, larger patch fine-tuning).
  - Proposed the patch-size and thinning experiments.
  - Proposed the future-work ideas.
  - [Our own decisions: …]
- **Data analysis:** the EDA notebook (volume counts and sizes, scrolls, label statistics, the train/validation split).
- **Literature:**
  - No live web searches. Claude suggested the papers in *References* from its own knowledge.
  - We checked links where possible; the Kaggle notebook links came from us.
- **Text:**
  - Drafted the docs (`docs/`), this README, the reproducibility guide and Docker files.
  - Drafted a first version of the slide deck.
  - Explained concepts (EMA, Nesterov momentum, deep supervision) while we reviewed the work.

**Our role:** [e.g. chose the problem framing and which experiments to run, decided on full-data training and the final model, ran the Kaggle submissions, reviewed and edited all code and text, built the final presentation.]

## References and acknowledgements

This work builds on public ideas, papers and code. What we took from each:

**Competition and evaluation**
- [Vesuvius Challenge – Surface Detection](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection) (Kaggle) and the [Vesuvius Challenge](https://scrollprize.org/): data, task and metric definition.
- Kaggle notebook *vesuvius-2025-metric-demo* and dataset `sohier/vesuvius-metric-resources` (`topological-metrics-kaggle`): the official TopoScore + SurfaceDice + VOI scorer used for all our local validation.
- Betti-Matching-3D (bundled with the scorer) / [CubicalRipser](https://github.com/shizuo-kaji/CubicalRipser_3dim): topology part of the scorer; Stucki et al., *Topologically faithful image segmentation via induced matching of persistence barcodes*, ICML 2023.

**Public Kaggle notebooks (starting points)**
- [*Vesuvius Challenge – Surface Detection with nnUNet*](https://www.kaggle.com/code/jirkaborovec/surface-nnunet-training-inference-with-2xt4) by Jirka Borovec (`surface-nnunet-training-inference-with-2xt4`): nnU-Net v2 with the ignore label for the unlabelled voxels.
- [*Vesuvius Challenge – Surface Detection Baseline*](https://www.kaggle.com/code/jirkaborovec/surface-train-inference-3d-segm-gpu-augment) by Jirka Borovec (`surface-train-inference-3d-segm-gpu-augment`): MONAI pipeline with GPU augmentations and a `.npy` cache, the origin of our first baseline (LB ≈0.52).

**Architecture and training recipe**
- Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods 2021 ([code](https://github.com/MIC-DKFZ/nnUNet), [ignore label](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/ignore_label.md)): SGD Nesterov 0.99 + poly LR schedule, deep supervision, sliding-window inference with Gaussian blending, mirror TTA, partial-label loss.
- Isensee et al., *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation*, MICCAI 2024: the residual-encoder (ResEnc) U-Net that `code_v2/network.py` re-implements.
- Lee et al., *Deeply-Supervised Nets*, AISTATS 2015: deep supervision.
- Sutskever et al., *On the importance of initialization and momentum in deep learning*, ICML 2013: Nesterov momentum.
- Polyak & Juditsky, *Acceleration of stochastic approximation by averaging*, 1992: weight averaging behind the EMA model.

**Losses for thin structures**
- Shit et al., *clDice – a novel topology-preserving loss function for tubular structure segmentation*, CVPR 2021: soft skeleton.
- Kirchhoff et al., *Skeleton Recall Loss for connectivity conserving and resource efficient segmentation of thin tubular structures*, ECCV 2024: skeleton-recall term in `code_v2/losses.py`.

**Other**
- [MONAI](https://monai.io/) and Myronenko, *3D MRI brain tumor segmentation using autoencoder regularization* (SegResNet), 2018: used in the MONAI baseline and comparison run.

## Weights

Checkpoints (~430 MB each) are too large for git and are not in this repo. The submitted one is
`final2_all_r224.pt` (430 285 812 bytes, sha256 `21199f25645aea6cb3acc7178e35ed6e5a159fc6b354cdc99ca595d4eb804a40`).
Attach it and `best_pp.json` to `code_v2/vesuvius_submission.ipynb` on Kaggle to resubmit.
