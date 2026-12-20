# Competition data – EDA findings

Notebook: `vesuvius_eda.ipynb` (executed, outputs embedded; recomputes everything from the raw Kaggle tifs in
~18 min). Per-volume table: `volume_stats.csv`. Split membership of every volume: `split_membership.csv`.
Figures: `figures/`.

## 1. Files and ids
| item | count | note |
|---|---|---|
| `train.csv` ids | 806 | columns `id, scroll_id` |
| `train_images` / `train_labels` | 786 / 786 | 25.9 GB / 0.7 GB, every image has a label of the same shape |
| `deprecated_train_*` | 20 | exactly the 806 − 786 ids without an image (6 × 26002, 6 × 34117, 6 × 35360, 1 × 44430, 1 × 26010) |
| `test_images` (public) | 1 | id 1407735, scroll 26002, **byte-identical to deprecated train volume 1407735**; the hidden test set replaces it at scoring time |

## 2. Scrolls (6) – the data is dominated by one scroll
| scroll | volumes | share | mean intensity | contrast (std) | note |
|---|---|---|---|---|---|
| 34117 | 376 | 47.8 % | 66 | 43 | 41 volumes are 256³ |
| 35360 | 170 | 21.6 % | 126 | 47 | brightest |
| 26010 | 129 | 16.4 % | 72 | 41 | |
| 26002 | 82 | 10.4 % | 87 | **31** | lowest contrast, narrow histogram peak ≈ 80 → most distinct scroll; public test scroll |
| 44430 | 16 | 2.0 % | 54 | 41 | 6 × 256³, 1 × 384³, large zero (outside-scan) regions (32 % zeros) |
| 53997 | 13 | 1.7 % | 95 | 41 | most unlabeled (73 %) |

Scroll brightness differs a lot (mean 54–126) → per-volume normalisation is required (code_v2 z-scores each volume;
nnU-Net uses a global clip + z-score).

## 3. Volumes
* dtype: images and labels all `uint8`; values 0–255 in every volume.
* Shapes are cubes: **738 × 320³, 47 × 256³, 1 × 384³** (25.0 G voxels in total). Inference must handle any size.
* Every 320³ volume has a **3-voxel zero border on the two in-plane axes** (non-zero box 320 × 314 × 314): ≥3.7 % zeros
  everywhere; the label there is "unlabeled". nnU-Net crops this away; the median shape it reports is 320 × 314 × 314.

## 4. Labels
| label | share of all voxels | mean intensity |
|---|---|---|
| 0 background | 39.0 % | 83 |
| 1 surface | **5.3 %** | 106 (brighter: papyrus) |
| 2 unlabeled (ignored by the metric) | **55.7 %** | 81 |

* Among labelled voxels background : surface = 7.4 : 1. Per volume the surface fraction is 0.9–17 %, never zero.
* Only *some* sheets of each volume are labelled; the rest is marked unlabeled (see `figures/examples_per_scroll.png`).
  15 volumes are > 90 % unlabeled. → losses and metrics must ignore label 2, and unlabeled ≠ background.
* The labelled region spans almost the full depth axis but often only part of the in-plane axes (median extent 98 %,
  minimum 22 %).
* Surface label = thin sheets: estimated thickness **≈ 2 voxels** (median 1.8, max 3). This is why down-sampling (the
  MONAI notebook's 160³ resize, nnU-Net's 3d_lowres) is harmful, and why deep-supervision targets are max-pooled.
* Connectivity (26-conn): median **7 sheet components per volume** (2–21), all large (≥ 1000 voxels); the largest
  holds only 22 % of the surface. Separate sheets that touch in a prediction are merges for VOI / topology.
* Intensity: surface voxels are brighter on average, but the background / unlabeled histograms overlap them heavily
  (`figures/intensity_histograms.png`), so intensity alone does not separate them; context matters (bigger patches).

## 5. Splits: what legacy_f0, s26002 and all are
All splits are by scroll, so no scroll is in both train and validation (neighbouring volumes of one scroll are
near-duplicates, so a random split would leak). Files: `code_v2/splits/*.json`; per volume: `split_membership.csv`.

| split | train | validation | unused | used for |
|---|---|---|---|---|
| **legacy_f0** | 410 (all scrolls except 34117) | 40 volumes of 34117 | 336 (rest of 34117) | the original fold 0 of the first models: holding out the whole of 34117 (48 % of the data) meant the first r128/r192 models trained on only 410/786 volumes |
| **s26002** | 704 (all scrolls except 26002) | 40 fixed volumes of 26002 | 42 (rest of 26002) | **every decision**: loss recipe A/B, patch size 128/192/224 (E2), thresholds, post-processing, nnU-Net vs ours; clean, comparable scores (official metric) |
| **all** | **786 (everything)** | same 40 ids as s26002, but they are also in train → leaky, monitor only | 0 | the **final** models submitted to Kaggle (FINAL r192, FINAL2 r224, nnU-Net); judged on the leaderboard |

Why the final step uses all data: the held-out scroll is only needed to make decisions. Once the recipe is fixed,
leaving 26002 out wastes 10 % of the data – and the most distinct scroll, which is also the public test scroll. So
each final model is retrained with the fixed recipe on all 786 volumes (no clean local score exists for these by
construction; the leaderboard is the check).

| stage | split | train volumes | result |
|---|---|---|---|
| original r128 / r192 | legacy_f0 | 410 | LB ≈ 0.52 |
| experiments: A/B loss-recipe test, E2 patch-size test (see below) | s26002 | 704 | best = 224³ fine-tune: 0.4891 local¹ |
| FINAL r192 / FINAL2 r224 | all | 786 | LB ≈ 0.55 both |
| nnU-Net ResEncL 192³, 250 epochs | all | 786 | LB pending |

¹ *local* = official metric on the 40 held-out scroll-26002 volumes (not the leaderboard; this scroll is hard, so
local and LB numbers are on different scales), with flip4 test-time augmentation (each window predicted as-is and
flipped along each axis, averaged) and probability threshold 0.35.

* **A/B loss-recipe test** (128³): new recipe (medial-surface skeleton loss, max-pooled deep-supervision targets) vs
  old recipe, otherwise identical. 0.465 vs 0.454 at threshold 0.5, but after tuning each model's threshold
  0.4699 vs 0.4707 → no real gain; the old model just needed a lower threshold. Recipe kept (harmless).
* **E2 patch-size test**: the same 128³ model fine-tuned 12k more iterations at 128³ (control) / 192³ / 224³:
  0.4742 / 0.4805 / **0.4891**. The control shows extra training alone gives nothing, so the gain is from patch size
  (more context → better topology and surface dice). This is why the final models use 192³ and 224³.

## 6. Data-quality flags (details in notebook §8)
* Lowest contrast volumes are mostly scroll 26002 (e.g. 3281388561, 599381487).
* Large outside-scan zero regions: 3866421231 (82 % zeros), 3545147380 (67 %) – scroll 44430.
* 15 almost-unlabeled volumes (> 90 % label 2) contribute little supervision.
