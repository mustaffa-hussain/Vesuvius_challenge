# Vesuvius Surface Detection – improved pipeline (v2)

Replaces the notebook baseline (MONAI SegResNet, volumes resized to 160³, Lightning) with a patch-based,
topology-aware pipeline modelled on what the top public solutions did.

## What the metric rewards
`score = 0.30·TopoScore + 0.35·SurfaceDice@2 + 0.35·VOI` (VOI over 26-connected components).
Two thirds of the score is about *instances/topology* (no merged sheets, no split sheets), not voxel accuracy.
Sheets are only ~1.5–2.2 voxels thick in 320³ volumes, label 2 = unlabeled and must be ignored.

## Why the baseline is weak (from the notebook itself)
| Baseline | Problem | v2 |
|---|---|---|
| 320³ → 160³ trilinear resize, nearest back up | halves resolution of 2-voxel sheets, blocky upsampling | native-resolution 128³ patches, sliding-window inference |
| DiceCE + Tversky on one-hot with mask×target | predictions on ignored voxels still leak into Dice/Tversky denominators | every term masked on labeled voxels only |
| no topology/thin-structure loss | model can erode sheets / bridge neighbours | skeleton-recall + far-false-positive terms, deep supervision |
| AdamW lr 2e-3, batch 1 × accumulate 18, 20 epochs | far too short, no EMA | SGD-nnU-Net schedule (poly), EMA, iteration-based, fine-tune at larger patches |
| argmax at 0.5, no post-processing | merges/fragments cost VOI + Topo | hysteresis, watershed split, small-component removal, hole plugging, tuned on validation |
| random 80/20 split | volumes of one scroll leak | folds grouped by `scroll_id` |

## Ideas collected from public write-ups → where they are in the code
| Idea (source) | Status |
|---|---|
| Native patches 128³, then fine-tune at 192/256 (1st place) | `--patch`, `--init-from` |
| Skeleton-recall loss on top of Dice+CE (7th, 24th, 49th) | `losses.py` (`--w-skel`) – GPU soft-skeleton approximation of the hosts' medial-surface transform |
| False-positive penalty (49th) | `losses.far_fp` (`--w-fp`) – my formulation: predicted mass far from any labeled surface |
| Tversky α=0.7 (24th; baseline) | `--w-tversky` |
| Mild augmentation – stronger hurt (7th) | `augment.py`, `--aug` strength |
| Occlusion augmentation (49th) | `augment.py` (cut-out, labels kept) |
| Blur / low-res simulation (blurry scans, 18th) | `augment.py` |
| Don't binarise/Otsu inputs (49th) | per-volume z-score only |
| Ignore label 2 in loss | all terms masked |
| Ensembles of different patch sizes, weighted probabilities (1st) | `infer.py --ckpt a.pt:0.3 b.pt:0.7` |
| Mirror TTA (7th, 1st) | `--tta flip4/flip8` |
| Weight interpolation / snapshot averaging | `average_checkpoints.py` |
| Remove small components (<20k vox), plug holes, closing (1st: each step added score) | `postprocess.py` |
| Watershed instance separation against sheet merges (49th) | `postprocess.split_merged_sheets` (`separate`) |
| Hysteresis thresholds (several repos) | `hyst_high` |
| Tune threshold/post-processing on validation | `infer.py --mode val` |
| Re-process training labels like the re-issued test labels (7th: biggest single gain for them) | `prepare_data.py --fill-label-holes` – **experimental**, I could not see the hosts' exact pipeline |

### Not implemented (and why)
* nnU-Net v2 itself (ResEnc-L/M) – every gold-medal write-up I found used it, with 2000–8000 "epochs". This
  pipeline mirrors its recipe in plain PyTorch, but if you want the best score, train nnU-Net with the same loss
  ideas and reuse `postprocess.py` / `infer.py --mode val` on its probability maps.
* 1st place's 2×2×2 plug lookup table and height-map hole patching, 2nd place's topology post-processing,
  10th place's diffeomorphic refinement network – details were not available to me.
* Self-supervised (MAE) pre-training, pseudo-labelling of the extra scrollprize data.

## Usage
```bash
pip install torch numpy scipy scikit-image tifffile pandas
# official metric (once): built from the Kaggle dataset sohier/vesuvius-metric-resources into /root/Vesuvius/metric
python prepare_data.py --data-dir <competition dir> --cache-dir ./cache     # ~50 GB of .npy for 786 volumes
python make_splits.py --cache-dir ./cache                                  # splits/{legacy_f0,s26002,all}.json
python train.py --cache-dir ./cache --out-dir runs/r128 --split splits/s26002.json --patch 128 --batch 2 --iters 60000
python train.py --cache-dir ./cache --out-dir runs/r192 --split splits/s26002.json --patch 192 --batch 2 --iters 12000 \
                --init-from runs/r128/best.pt --lr 0.002
python infer.py --mode val --cache-dir ./cache --split splits/s26002.json --ckpt runs/r128/best.pt \
                --prob-dir runs/val_probs/r128 --save-pp runs/best_pp.json --results runs/val_r128.json
python infer.py --mode test --test-dir <test_images> --ckpt runs/r128/best.pt:0.3 runs/r192/best.pt:0.7 \
                --pp-config runs/best_pp.json --submission submission.zip
```
Final model: re-train with `--split splits/all.json --val-every 0` and keep the post-processing found on the split run.

## Changes of 2026-12-16 (after the first LB submission, 0.52)
* **Official metric everywhere** (`metrics.evaluate` → `topometrics`, exact Kaggle settings). ~55 s/volume on one
  core, so scoring runs in a spawn process pool (`evaluate_many`, `evaljobs.pp_eval_job`). In `train.py` it is
  asynchronous: training continues while the CPU scores; `best.pt` holds the EMA weights of the validated iteration.
* **Fixed validation volumes** (`make_splits.py`). The old fold 0 was scroll 34117 = 376/786 volumes (48 % of the data
  never trained on) and validation used the first 6 ids. New default split `s26002`: hold out scroll 26002 (82 vol.),
  train on 704, validate on 40 fixed random volumes of 26002. `legacy_f0` reproduces the old split for rescoring.
* **Deep-supervision targets by max-pool** (`--ds-mode maxpool`, default): strided sub-sampling broke the 2-voxel
  sheets into dotted fragments at 1/4–1/8 resolution.
* **Real medial-surface skeleton** for skeleton recall (`--skel-mode medial`, default): union of per-slice 2D
  skeletons along the 3 axes, computed per patch in the data loader (~0.07 s), passed as label 3. The old soft
  skeleton kept almost the whole 2-voxel sheet, i.e. it was a second recall term.
* **Occlusion augmentation off by default** (`--occlusion 0.2` restores it): it trained the net to draw surfaces in noise.
* bf16 autocast by default, 8 loader workers, `--val-every 0` for validation only at the end.
* `infer.py --mode val` caches probability maps (`--prob-dir`), always scores the current `--pp-config` too, and
  writes per-volume results (`--results`).

## Verification status – please read
* Run and checked on synthetic volumes: `prepare_data.py`, `analyze_data.py`, `metrics.py`, `postprocess.py`.
* **Only syntax-checked (no PyTorch / GPU in my sandbox): `network.py`, `losses.py`, `augment.py`, `data.py`,
  `sliding.py`, `train.py`, `infer.py`.** Do a 200-iteration smoke run (`--iters 200 --val-every 100 --val-max 1`)
  before launching long jobs and expect to fix small things.
* (superseded – the official scorer is now used) `metrics.py` was a **proxy**: SurfaceDice and VOI are re-implemented, but TopoScore (Betti matching) is replaced by a
  component-count ratio, and the VOI log base / normalisation may differ from the official scorer. Use it to rank
  settings; confirm with the official `topometrics` package (Kaggle dataset `sohier/vesuvius-metric-resources`).
* `remove_small` default 20 000 voxels follows the 1st place; one write-up notes real sheets in volume corners can be as
  small as a few hundred voxels, so tune it on validation.
* Loss weights (`w_skel 0.5`, `w_fp 0.2`) are starting points, not tuned. The 2nd-place write-up found medial-surface
  losses raised TopoScore but lowered SurfaceDice, so watch both on validation.
