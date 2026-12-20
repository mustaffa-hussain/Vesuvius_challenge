# Final strategy – Vesuvius Surface Detection

Metric: `0.30·TopoScore + 0.35·SurfaceDice@2 + 0.35·VOI`, per-volume mean (official `topometrics`, ignore label 2).

## 1. Decision

| Item | Choice |
|---|---|
| Submitted model | `final2_all_r224.pt` (seed 1; 60k it @128³ bs4 → 12k it @224³ bs2, all 786 volumes) |
| Size / sha256 | 430,285,812 B / `21199f25645aea6cb3acc7178e35ed6e5a159fc6b354cdc99ca595d4eb804a40` |
| Fallback | `final_all_r192.pt` (LB ≈ 0.55, known good; sha256 `5614da6f…aa1f9`) |
| Post-processing (`best_pp.json`) | thr 0.35, min_size 20000, no hysteresis, no watershed split, no hole plugging, no closing |
| Inference | sliding window 224³, Gaussian blend, overlap 0.5, flip TTA (4), per-volume z-score |
| Ensemble | none (no measured gain) |

## 2. Evidence (all official metric, 40 held-out volumes of scroll 26002, model trained on the other 704)

### 2.1 Patch size (controlled: same stage-1 weights, +12k iterations each)
In-train validation protocol (thr 0.5, min 5000, no TTA):

| Model | Score | Topo | SurfDice | VOI |
|---|---|---|---|---|
| stage-1 (128³, 60k) | 0.4649 | 0.115 | 0.663 | 0.567 |
| 128³ control (+12k) | 0.4625 | 0.106 | 0.666 | 0.564 |
| 192³ (+12k) | 0.4739 | 0.122 | 0.686 | 0.564 |
| 224³ (+12k) | 0.4856 | 0.142 | 0.700 | 0.566 |

Production protocol (flip4, tuned threshold, min 20000):

| Model | thr .30 | thr .35 | thr .40 |
|---|---|---|---|
| 128³ control | 0.4722 | 0.4742 | 0.4711 |
| 192³ | 0.4796 | 0.4805 | 0.4799 |
| 224³ | 0.4858 | 0.4891 | 0.4900 |
| 192+224 ensemble | 0.4836 | 0.4874 | 0.4851 |

Paired per-volume differences at thr 0.35: 224 vs 128: +0.0149 (SE 0.0041, 28/40 wins); 224 vs 192: +0.0087 (SE 0.0028, 26/40); 192 vs 128: +0.0063 (SE 0.0036, 25/40); ensemble vs 224: −0.0017 (SE 0.0025).

Conclusions: extra iterations alone give nothing (control); gain comes from patch size, mostly topology and surface dice; the ensemble does not help.

### 2.2 Things tried that did NOT help
* New loss recipe (medial-surface skeleton, max-pool deep supervision) vs old: +0.010 untuned, ≈0 (−0.0008) after threshold tuning; the old model just needed thr 0.3. Kept (harmless) but not credited with a gain.
* Ensembling two equal-quality models: 0.4698 vs 0.4699 single.
* Hole plugging: −0.006. Watershed split: helps only at thr 0.5, not at tuned thresholds. thr 0.6: clearly worse.
* Thinning post-processing (EDT ridge, 3D normal NMS): all 6 variants worse (best 0.4502 vs 0.4699). See `../postprocessing_thinning/`.
* channels-last: 35 % slower.

### 2.3 Earlier baselines (scroll 34117 val, 40 vols, flip4)
r128 0.5328, r192 0.5477, r128+r192 ensemble 0.5397 (weak+strong mix hurts). Original LB ≈0.52; final r192 on all data LB ≈0.55.
Note: those original models used only 410/786 volumes because the old fold 0 held out the whole scroll 34117 (376 volumes).

### 2.4 Limits of the evidence
Single seed, one held-out scroll, 40 volumes. The submitted model has no clean local score (trained on all data; its in-log validation is leaky). Leaderboard is the real test; fallback is r192.

## 3. Training pipeline

```mermaid
flowchart TD
  A[Raw Kaggle volumes + labels] --> B[prepare_data.py: cache npy images / labels, manifest.csv]
  B --> C[make_splits.py: splits by scroll_id<br/>legacy_f0 / s26002 / all]
  C --> D[PatchDataset: random patch, ~foreground-biased crop,<br/>medial-surface label 3 precomputed per patch]
  D --> E[GPUAugment: flips, rot90, scale/rotate, intensity, noise, blur]
  E --> F[ResEncUNet3D, deep supervision, bf16, torch.compile]
  F --> G[Loss: BCE + Dice + skeleton recall + FP penalty<br/>label 2 ignored, max-pool DS targets]
  G --> H[SGD nesterov 0.99, poly LR, EMA 0.999]
  H -->|stage 1: 128³ bs4, 50-60k it| I[last.pt]
  I -->|init-from, lr 0.002| J[stage 2: 192³ / 224³ bs2, 12-15k it]
  J --> K[tools/export_for_kaggle.py: EMA weights only, ~430 MB]
  H -.async.-> V[official-metric validation on 40 vols, best.pt]
```

## 4. Inference pipeline (Kaggle, T4×2, internet off)

```mermaid
flowchart TD
  A[test volume tif] --> B[per-volume z-score: volume mean/std]
  B --> C[sliding window 224³, overlap 0.5, Gaussian weights]
  C --> D[flip TTA x4, sigmoid, average]
  D --> E[probability map]
  E --> F[threshold 0.35]
  F --> G[remove components < 20000 vox]
  G --> H[binary mask uint8 -> submission.zip tif]
```

Windows per 320³ volume: 128³ 64, 192³ 27, 224³ 8. Measured on A100: r224 flip4 4.3 s/vol, r192 9.0 s/vol. T4 not measured (several × slower); the notebook has `TIME_BUDGET` and reduces TTA automatically.

## 5. Modules (in `code_v2/`)

* **prepare_data.py** – converts raw tifs to cached numpy arrays + `manifest.csv` (id, scroll_id, shape).
* **make_splits.py** – deterministic JSON splits by scroll: `legacy_f0` (train 410, val 40 of scroll 34117), `s26002` (train 704, val 40 of 26002), `all` (786; val ids leaky, only for logging). Splitting by scroll avoids leakage between neighbouring volumes.
* **data.py** – `PatchDataset`: random crops, foreground-biased sampling; `medial_surface()` = union of per-slice 2D skeletons along 3 axes → label 3 (surface on skeleton), used for skeleton-recall loss. Labels: 0 bg, 1 surface, 2 unlabeled (ignored), 3 skeleton surface.
* **augment.py** – `GPUAugment` on GPU (fast): mirror, rotation/scale, intensity/gamma, noise, blur; occlusion off by default.
* **network.py** – plain-PyTorch ResEncUNet3D (features 32-64-128-256-320-320, blocks 1-3-4-6-6-6, InstanceNorm, LeakyReLU, deep supervision, ~107M params). Fully convolutional so the same weights run at any patch divisible by 32; this is what allows 128→192→224 progressive fine-tuning.
* **losses.py** – BCE + Dice + skeleton recall + FP term, all masked at label 2; deep-supervision targets downsampled by max-pool (strided subsampling destroyed 2-voxel-thick sheets).
* **train.py** – SGD nesterov 0.99, poly LR, EMA 0.999 (fused `_foreach` update), bf16, optional `--compile` (1.6× faster), `--init-from` for stage 2, async official-metric validation, non-finite step skipping without host sync.
* **sliding.py** – sliding-window inference with Gaussian blending and flip TTA.
* **postprocess.py** – threshold → optional hysteresis / watershed split / hole plug / closing → small-component removal. `thin_mask` exists but is off (failed experiment).
* **metrics.py / evaljobs.py** – official scorer wrapper (Betti matching, surface dice, VOI) with process pool; proxy fallback.
* **infer.py** – `--mode val` with cached probability maps and grid search of post-processing; `--mode test` for predictions.
* **tools/** – `bench.py`, `export_for_kaggle.py`, `make_pp_figures.py`.
* **vesuvius_submission.ipynb** – self-contained Kaggle notebook (embeds network/sliding/postprocess), loads `CKPTS` list + `best_pp.json`.

## 6. Why progressive patch size
Cheap 128³ stage-1 learns local appearance for 60k iterations; fine-tuning at larger context (224³) lets the network see more of sheet continuity and neighbouring layers, which directly reduces topology errors (Topo 0.106→0.142) and boundary error (SD 0.666→0.700). Details: `../progressive_patch_size/`.

## 7. Submission checklist
1. Upload `final2_all_r224.pt` and `best_pp.json` as a Kaggle dataset; verify size 430285812 and sha256 above after upload (an earlier truncated upload broke loading).
2. In the notebook set `CKPTS = [("<path>/final2_all_r224.pt", 1.0)]`, T4×2, internet off.
3. If its LB < 0.55, switch to `final_all_r192.pt` with the same json.
