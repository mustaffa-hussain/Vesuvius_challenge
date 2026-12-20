# Progressive patch size: 128 -> 192 -> 224

Written 2026-12-18. Records what we did, why, what the numbers support, and what is still only reasoning.

## The recipe
| Stage | Patch | Batch | Iterations | LR | Starts from | Purpose |
|---|---|---|---|---|---|---|
| 1 | 128^3 | 2-4 | 50-60k | 0.01 poly decay to 0 | scratch | learn what a sheet looks like (local texture, thickness, edges) |
| 2 | 192^3 | 2 | 12-15k | 0.002 poly decay to 0 | stage-1 weights (EMA + model) | learn long-range continuity: which pieces belong to the same sheet |
| 3 (second model) | 224^3 | 2 | 12k | 0.002 poly decay to 0 | its own stage-1 weights | same idea, more context, different from model 1 for the ensemble |

The idea comes from the public 1st-place write-up (128 then 192/256), as summarised in `code_v2/README.md`; we did not
invent it. What we added is measuring it with the official metric.

## Why larger patches should help this metric
Two thirds of the score is about *instances and topology* (TopoScore 0.30, VOI 0.35), not voxel accuracy.
Those depend on decisions that no 128-voxel window can make well:

1. **Connectivity is a long-range property.** Whether two pieces of surface are one sheet or two neighbouring sheets
   depends on what happens many tens of voxels away (does it curve and rejoin, does a gap continue?). A 128^3 window
   cuts a 320^3 volume into pieces, and a sheet is often cut at the border, where the network has no context.
2. **Border effects.** A convolutional net sees zero padding outside the patch, so predictions within roughly the
   receptive-field radius of a patch face are less reliable. The share of a patch affected by that grows as the patch
   shrinks. Sliding-window inference blends overlapping windows with a Gaussian weight to hide it, but that is only
   averaging two uncertain predictions.
3. **Fewer seams at inference.** Number of windows per 320^3 volume at 50 % overlap (`sliding._starts`):

   | Patch | Windows per axis | Windows total | Bottleneck grid |
   |---|---|---|---|
   | 128 | 4 | 64 | 4^3 |
   | 192 | 3 | 27 | 6^3 |
   | 224 | 2 | 8 | 7^3 |

   Fewer seams means fewer places where two windows disagree about whether a sheet continues.
4. **A bigger bottleneck.** The U-Net downsamples by 32 (5 stride-2 stages). The deepest features, the ones that carry
   "this is one continuous sheet", live on a 4^3 grid at 128 and a 7^3 grid at 224. More cells see each other.

## Why not train at 192/224 from the start
- **Cost scales with volume.** Measured on the A100 (bf16, compiled, `tools/bench.py`):
  - 128^3 x batch 4: 0.235 s/step, 15.2 GB, 17.0 samples/s
  - 192^3 x batch 2: 0.399 s/step, 25.2 GB, 5.0 samples/s
  - 192^3 x batch 4: 0.782 s/step, 49.9 GB, 5.1 samples/s
  - Voxel throughput is the same (~36 Mvox/s); a 192^3 patch simply has 3.4x the voxels of a 128^3 one (224^3: 5.4x),
    so each sample costs that much more, and you see far fewer distinct locations per hour.
  - 224^3 x batch 2 was **not benchmarked**: ~40 GB is an extrapolation from the 192 number (25 GB x (224/192)^3).
- **The early phase does not need the context.** Learning edges, thickness and texture is local, so it is cheapest to learn
  from many small patches with a bigger batch (more, more varied locations per step).
- **The net is fully convolutional and uses InstanceNorm** (per-sample statistics), so weights trained on 128^3 apply
  unchanged to a 192^3 or 224^3 input. There is no batch-statistics shift to worry about.
- **Lower fine-tuning LR (0.002 instead of 0.01)** because the weights are already good; the aim is to adapt, not to
  restart. The schedule is again polynomial decay to zero, with a 500-step warm-up.

## What the data say
Rescore of the first two models with the official metric (40 volumes of scroll 34117, which neither model trained on;
post-processing held fixed; `output/rescore/`):

| Model | Score | TopoScore | Surface Dice | VOI |
|---|---|---|---|---|
| r128 (60k iters) | 0.5328 | 0.255 | 0.773 | 0.530 |
| r128 -> r192 (+12k iters) | 0.5477 | 0.286 | 0.788 | 0.531 |

Per volume (r192 minus r128, n = 40): mean score +0.0150 (standard error 0.0035), better on **31 of 40 volumes**;
TopoScore +0.031, better on 29/40. Merge error -0.02 bits, split error +0.003 bits.

How to read this:
- The gain is consistent across volumes, so it is probably not noise.
- It is concentrated in TopoScore, which is what the "longer-range context" argument predicts.
- It is **not** mainly fewer merges (merge error barely moved), so "larger context separates fused sheets" is *not*
  what the numbers show. The better-supported reading is "fewer wrong component and cycle counts".

## What we do NOT know (honest limits)
- **No controlled comparison.** The 192 stage had 12k *more* iterations and a learning-rate restart. We never continued the
  128 model for another 12k iterations with the same restart, so some of the +0.015 may be just more training.
  Cheap test if we want certainty: fine-tune the 128 model for 12k iterations at 128 with LR 0.002 and score it.
- **No data for 224 yet.** It is a bet that the trend continues (the 1st-place write-up used up to 256). It may saturate
  or even hurt: only 8 windows per volume, a 5.4x costlier step, and batch 2 means noisier gradients.
- **Ensembling and larger patches are mixed in the second model** (different seed, 60k instead of 50k iterations, 224 instead
  of 192), so a gain from the ensemble cannot be attributed to any single change.

## How the second model will be judged
It trains on all 786 volumes, so it cannot be validated fairly. Plan:
1. Submit the ensemble (model 1 r192 + model 2 r224, equal weights) and compare the leaderboard against model 1 alone (~0.55).
2. If we want a fair local number first, train the same chain on the `s26002` split (about 6 h) and score it with the
   official metric on the 40 held-out volumes. This is the only way to measure 224 vs 192.

## Timeline of what has run
| Date | Run | Result |
|---|---|---|
| 2026-12-13/14 | r128 (60k) then r192 (12k), 410 training volumes | LB 0.52; rescored 0.533 / 0.548 (official metric, scroll 34117) |
| 2026-12-17 | A/B on 704 volumes (new vs old loss recipe), 128^3 only | new 0.465 vs old 0.454 (scroll 26002) |
| 2026-12-17 | FINAL: 786 volumes, 128^3 50k then 192^3 15k | LB ~0.55 |
| 2026-12-18 | FINAL2: 786 volumes, seed 1, 128^3 60k then 224^3 12k | training (ETA ~00:30 UTC 12-19) |

## Update 2026-12-19: controlled test result (E2)
Same stage-1 weights (scroll-26002 split, 704 volumes), 12k fine-tune iterations each, official metric on 40 held-out volumes, flip4, thr 0.35, min 20000:
128³ control 0.4742, 192³ 0.4805, 224³ 0.4891 (thr 0.4: 0.4900). Paired: 224 vs 128 +0.0149 (SE 0.0041), 224 vs 192 +0.0087 (SE 0.0028), 192 vs 128 +0.0063 (SE 0.0036).
This resolves the earlier confound: extra iterations alone give no gain (control), so the gain is from patch size. 224³ is supported; 192³ over 128³ is weaker than the earlier untuned figure suggested. Caveat: one seed, one held-out scroll. Final model: `final2_all_r224.pt`. See `../final_strategy/`.
