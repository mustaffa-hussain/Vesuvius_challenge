# Post-processing experiment: thinning over-thick predicted sheets

Written 2026-12-18, before the results were in. The hypothesis and the decision rule are recorded here first, so a failed
experiment stays documented too.

## Context
- Leaderboard after the full-data model + retuned threshold: ~0.55 (baseline was 0.52, top ~0.60).
- Local validation (40 volumes of the held-out scroll 26002, official `topometrics` scorer): 0.4699 with the best
  plain post-processing (`thr 0.35, min_size 20000, separate off`). This is the number to beat.
- Weakest metric component: topology (0.11 on this scroll), then VOI. Of VOI, the *merge* term (~1.4 bits) is now larger
  than the split term (~1.0 bit) at the best threshold.

## Observation that motivated it
The model's probability maps are **much wider than the labelled sheet**:
- Foreground fraction of the labelled region, volume 2136851012: label 14.8 %, prediction at thr 0.35 26.6 %.
- Over 6 validation volumes the prediction is ~1.7x the label foreground, and ~3x thicker by a medial-ridge measure
  (voxels per ridge voxel: label 3.1-5.8, prediction 8.4-12.5).
- `*_profile.png` (left): the probability peaks are ~10-15 voxels wide, the label is ~8 voxels wide at the same place.
- `*_zoom.png`: the predicted band is a wide ribbon, the label a thin line on its edge.

## Hypothesis
Thick predictions put neighbouring sheets within a few voxels of each other, so they fuse into one 26-connected component.
That produces (a) merges, which cost VOI, and (b) wrong component/cycle counts, which cost TopoScore. Reducing every sheet
to a thin core, then re-thickening it to about the label thickness *inside the original mask*, should cut merges without
losing much surface dice (the tolerance is 2 voxels).

## What was implemented (`code_v2/postprocess.py`, `thin_mask`)
| `thin` | Method |
|---|---|
| 1 | medial ridge of the Euclidean distance transform of the thresholded mask |
| 2 | 3D non-maximum suppression: keep a voxel only if its smoothed probability (sigma 1.5) is a maximum along the local sheet normal (gradient direction), radius `thin_r` = 3 |

Both are followed by `thin_dil` rounds of 6-connected dilation, intersected with the original mask. Grid tested:
`thin` in {1, 2} x `thin_dil` in {1, 2, 3}, all at `thr 0.35, min_size 20000`.

## Risks stated up front (what could make it fail)
1. **The offset problem.** In the zoom figure the predicted band is not centred on the label: the label lies on one edge
   of the band (red next to blue). Thinning to the band's centre cannot fix an offset; it may even lower surface dice.
2. **Thin cores break.** Ridge/NMS cores are not guaranteed to be connected, so thinning can create *splits*
   (VOI split term and TopoScore both get worse).
3. Voxel-level precision barely improves (0.24 -> 0.32 on one volume), because labels are only 1-2 voxels off. Only the
   official metric can tell.

## Decision rule
Adopt a thinning variant only if its official score on the 40 validation volumes beats 0.4699 by more than ~0.003 and
the gain is not driven by one volume (check `per_volume` in `output/pp_tune/gridC.results.json`). Otherwise keep
`best_pp.json` unchanged and document the negative result here.

## Files
- `2136851012_overview.png`, `2136851012_zoom.png`: image | label | baseline | thin=1 | thin=2, on 3 orthogonal slices.
  Green = predicted and labelled, red = predicted but not labelled, blue = labelled but missed, grey = unlabeled (ignored).
- `2136851012_profile.png`: probability along one row vs the label, and foreground fractions.
- `2136851012_masks.npz`: the label, the ignore mask and the three predictions, for re-plotting.
- Regenerate: `python code_v2/tools/make_pp_figures.py --id <id> --out-dir docs/postprocessing_thinning`.

## Results (finished 2026-12-19) - NEGATIVE: thinning hurts; `best_pp.json` unchanged
Official metric, 40 validation volumes of scroll 26002, `thr 0.35, min_size 20000`. Baseline without thinning: **0.4699**
(topo 0.109, SD 0.665, VOI 0.584).

| thin | thin_dil | Score | Topo | Surface Dice | VOI | split / merge (bits) |
|---|---|---|---|---|---|---|
| none (baseline) | - | **0.4699** | 0.109 | 0.665 | 0.584 | 1.01 / 1.39 |
| 1 (EDT ridge) | 1 | 0.4165 | 0.006 | 0.638 | 0.546 | 1.13 / 1.68 |
| 1 | 2 | 0.4416 | 0.033 | 0.670 | 0.563 | 1.14 / 1.48 |
| 1 | 3 | 0.4502 | 0.045 | 0.672 | 0.576 | 1.08 / 1.40 |
| 2 (normal NMS) | 1 | 0.4328 | 0.072 | 0.642 | 0.533 | 1.47 / 1.48 |
| 2 | 2 | 0.4443 | 0.079 | 0.664 | 0.538 | 1.60 / 1.29 |
| 2 | 3 | 0.4498 | 0.077 | 0.662 | 0.557 | 1.37 / 1.31 |

(The baseline row is taken from the earlier grid B run on the same cached probabilities, thr 0.35, min_size 20000.)

### What happened vs. the hypothesis
- **Every variant is worse than the baseline** (best 0.4502 vs 0.4699, -0.020). The decision rule (adopt only if > +0.003) is
  not met, so thinning is **not** adopted.
- The score rises monotonically with `thin_dil`, i.e. the closer the result gets to the un-thinned mask, the better.
  That is the signature of "thinning only removes good voxels".
- **Merges did drop with NMS** (merge 1.39 -> 1.29-1.31 bits, i.e. the hypothesis about fused sheets was partly right), but
  **splits rose by more** (1.01 -> 1.4-1.6 bits). Ridge and NMS cores are likely not fully connected (we did not
  measure core connectivity directly), so thin sheets fragment (risk 2 in the list above).
- **TopoScore collapsed for the EDT ridge** (0.109 -> 0.006 at dil 1): fragmented cores create many spurious components
  and holes, which Betti matching punishes heavily. NMS fragmented less (0.07-0.08) but still lost ~0.03 vs baseline.
- Risk 1 (the label lies on one edge of the predicted band, so thinning to the centre cannot place the surface better)
  is consistent with Surface Dice not improving (0.64-0.67 vs 0.665).

### Lessons / what we would try instead
- The predicted ribbon being wider than the label is **not** what limits the score. Surface Dice has a 2-voxel tolerance and
  the metric already tolerates the extra width; the cost of removing voxels (connectivity) is higher than the gain.
- Untested alternatives that address merges without fragmenting: (a) thin only to *cut* thin bridges between large
  components (opening with a small element, then restoring voxels connected to the surviving cores), (b) train the network
  with a loss that penalises the predicted width directly (e.g. a boundary/thickness-aware term), (c) per-component
  adaptive thresholds. None has been run.
- Code is kept in `postprocess.py` (`thin=0` default, so production behaviour is unchanged).
