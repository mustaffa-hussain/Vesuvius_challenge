# Progressive patch size: 128 -> 192 -> 224

Written 2026-12-18. Records what we did, why, what the numbers support, and what is still only reasoning.

## The recipe
| Stage | Patch | Batch | Iterations | LR | Starts from | Purpose |
|---|---|---|---|---|---|---|
| 1 | 128^3 | 2-4 | 50-60k | 0.01 poly decay to 0 | scratch | learn what a sheet looks like (local texture, thickness, edges) |
| 2 | 192^3 | 2 | 12-15k | 0.002 poly decay to 0 | stage-1 weights (EMA + model) | learn long-range continuity: which pieces belong to the same sheet |
| 3 (second model) | 224^3 | 2 | 12k | 0.002 poly decay to 0 | its own stage-1 weights | same idea, more context, different from model 1 for the ensemble |

The idea comes from the public 1st-place write-up (128 then 192/256), as summarised in `code_v2/README.md`.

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

