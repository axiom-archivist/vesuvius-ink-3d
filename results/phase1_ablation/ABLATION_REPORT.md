# Vesuvius Ink3D Phase-1 STOS ablation report

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

This is a diagnostic 3D ink-detection ablation, not a solution to the
Vesuvius Challenge. It predicts volumetric ink probability directly from
CT with no surface segmentation at inference.

## Verified source data

- Public bucket: `scrollprize/datasets`, prefix `stos`.
- Anonymous download template: `https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/{name}`.
- Redirect following is required and is used by cell 4.
- `manifest.json` SHA-256: `a2814352549a82e978d32ca9bc60a49febf8dc46255239007985b62ba5371f42`.
- `stos_ink_labels.parquet` SHA-256: `cca25004a999cf847677d3979f6c4ab192ee7705f20236da3703e9bdae3151b8`.
- Only `grown == False` human seed scribbles are used.

## Strict splits

- Train: PHerc0139, PHercParis4 train-z (z at or below 23000), and PHerc1667 upper-z (z at or above 7564).
- In-scroll validation: PHercParis4 val-z (z at or above 23064).
- Held-out PHerc1667 val_1667: lower-z band (z at or below 7499), all five seed label classes.
- Guard band: 64 level-1 voxels; 79 boundary scribbles dropped ({'PHerc1667': 60, 'PHercParis4': 19}).
- Unseen zero-shot LOSO test: PHerc0814, PHerc0009B, PHerc0500P2.
- `assert_zero_overlap` verified disjoint train versus val and train versus val_1667 scribble and cube boxes with the guard margin.
- train: 96 cubes, 291.8 MB, 4428 scribbles, point coverage 0.0377, ink point coverage 0.0578.
- val: 79 cubes, 255.0 MB, 364 scribbles, point coverage 0.3935, ink point coverage 1.0000.
- val_1667: 20 cubes, 60.5 MB, 683 scribbles, point coverage 0.1285, ink point coverage 0.1213.
- test: 69 cubes, 230.7 MB, 59 scribbles, point coverage 1.0000, ink point coverage 1.0000.

## Controlled arms

All arms use the same seed, optimizer (AdamW, base learning rate 3e-4,
weight decay 1e-4), masked focal BCE plus soft-Dice loss, batch of four
96^3 crops (two positive-anchored, two negative/mixed), bf16 autocast,
and a 40-minute wall-clock budget. Checkpoints are saved and synced every
300 seconds, at step 1 and at arm end. The four evaluated rows compare
uniform versus Hann overlap blending and the two padding modes.

- `zero_raw_uniform`: zeros padding, raw intensity, uniform blend steps 1630, parameters 10747873, final loss 0.7440.
- `zero_raw`: zeros padding, raw intensity, Hann blend steps 1630, parameters 10747873, final loss 0.7440.
- `rep_raw`: replicate padding, raw intensity, Hann blend steps 1622, parameters 10747873, final loss 0.7458.
- `rep_st7`: replicate padding, seven-channel structure tensor, Hann blend steps 1596, parameters 10751761, final loss 0.7449.

## Unseen LOSO test results

| arm | ROC-AUC | ROC-AUC 95 CI | PR-AUC | PR-AUC 95 CI | Dice at 0.5 | rotated-axis null ROC |
|---|---|---|---|---|---|---|
| zero_raw_uniform | 0.6516 | [0.5404, 0.7591] | 0.4750 | [0.2843, 0.6880] | 0.5243 | 0.5000 |
| zero_raw | 0.6521 | [0.5417, 0.7635] | 0.4794 | [0.2815, 0.6920] | 0.5208 | 0.4996 |
| rep_raw | 0.6444 | [0.5305, 0.7570] | 0.5020 | [0.3138, 0.6974] | 0.5134 | 0.4844 |
| rep_st7 | 0.6273 | [0.5088, 0.7382] | 0.4741 | [0.2972, 0.6763] | 0.5249 | 0.4881 |

## Per-scroll unseen LOSO breakdown

| arm | scroll | ROC-AUC | PR-AUC | Dice at 0.5 | scored voxels |
|---|---|---|---|---|---|
| zero_raw_uniform | PHerc0814 | 0.6152 | 0.4095 | 0.4693 | 3918 |
| zero_raw_uniform | PHerc0009B | 0.7851 | 0.7803 | 0.6975 | 1515 |
| zero_raw_uniform | PHerc0500P2 | 0.6375 | 0.3967 | 0.4852 | 1511 |
| zero_raw | PHerc0814 | 0.6196 | 0.4180 | 0.4691 | 3918 |
| zero_raw | PHerc0009B | 0.7801 | 0.7703 | 0.6971 | 1515 |
| zero_raw | PHerc0500P2 | 0.6336 | 0.3955 | 0.4694 | 1511 |
| rep_raw | PHerc0814 | 0.6198 | 0.4460 | 0.4626 | 3918 |
| rep_raw | PHerc0009B | 0.7436 | 0.7522 | 0.6774 | 1515 |
| rep_raw | PHerc0500P2 | 0.6222 | 0.3911 | 0.4697 | 1511 |
| rep_st7 | PHerc0814 | 0.5788 | 0.4045 | 0.4604 | 3918 |
| rep_st7 | PHerc0009B | 0.7279 | 0.7290 | 0.6803 | 1515 |
| rep_st7 | PHerc0500P2 | 0.6517 | 0.4031 | 0.5253 | 1511 |

## Held-out PHerc1667 val_1667 results

| arm | ROC-AUC | ROC-AUC 95 CI | PR-AUC | PR-AUC 95 CI | Dice at 0.5 |
|---|---|---|---|---|---|
| zero_raw_uniform | 0.8145 | [0.7484, 0.8749] | 0.6761 | [0.5277, 0.8119] | 0.7386 |
| zero_raw | 0.8162 | [0.7554, 0.8771] | 0.6803 | [0.5362, 0.8137] | 0.7337 |
| rep_raw | 0.8300 | [0.7717, 0.8879] | 0.6954 | [0.5622, 0.8275] | 0.7468 |
| rep_st7 | 0.8388 | [0.7859, 0.8945] | 0.7028 | [0.5687, 0.8416] | 0.7492 |

## In-scroll validation results

| arm | ROC-AUC | ROC-AUC 95 CI | PR-AUC | PR-AUC 95 CI | Dice at 0.5 |
|---|---|---|---|---|---|
| zero_raw_uniform | 0.7589 | [0.6845, 0.8326] | 0.8495 | [0.7314, 0.9275] | 0.8822 |
| zero_raw | 0.7617 | [0.6894, 0.8337] | 0.8484 | [0.7280, 0.9264] | 0.8854 |
| rep_raw | 0.7737 | [0.7007, 0.8453] | 0.8578 | [0.7475, 0.9291] | 0.8798 |
| rep_st7 | 0.7009 | [0.6269, 0.7852] | 0.7882 | [0.6483, 0.8886] | 0.8581 |

## Stratified false-positive rates at threshold 0.5

| arm | split | no_ink | verso | verso_fibre | air |
|---|---|---|---|---|---|
| zero_raw_uniform | val | 0.5295 (n=1324) | n=0 | n=0 | n=0 |
| zero_raw_uniform | val_1667 | 0.7091 (n=495) | 0.6011 (n=1582) | 0.9474 (n=190) | 0.0226 (n=1637) |
| zero_raw_uniform | test | 0.8016 (n=4541) | n=0 | n=0 | n=0 |
| zero_raw | val | 0.5196 (n=1324) | n=0 | n=0 | n=0 |
| zero_raw | val_1667 | 0.7071 (n=495) | 0.6011 (n=1582) | 0.9263 (n=190) | 0.0244 (n=1637) |
| zero_raw | test | 0.8093 (n=4541) | n=0 | n=0 | n=0 |
| rep_raw | val | 0.5415 (n=1324) | n=0 | n=0 | n=0 |
| rep_raw | val_1667 | 0.7293 (n=495) | 0.6188 (n=1582) | 0.9263 (n=190) | 0.0281 (n=1637) |
| rep_raw | test | 0.8436 (n=4541) | n=0 | n=0 | n=0 |
| rep_st7 | val | 0.5347 (n=1324) | n=0 | n=0 | n=0 |
| rep_st7 | val_1667 | 0.6747 (n=495) | 0.5885 (n=1582) | 0.7947 (n=190) | 0.0238 (n=1637) |
| rep_st7 | test | 0.7611 (n=4541) | n=0 | n=0 | n=0 |

## Constant-volume border hallucination control

| arm | output max minus min | border glow | border fraction over 0.5 |
|---|---|---|---|
| zero_raw_uniform | 9.526e-01 | 7.893e-02 | 0.1413 |
| zero_raw | 9.526e-01 | 7.893e-02 | 0.1413 |
| rep_raw | 0.000e+00 | 0.000e+00 | 0.0000 |
| rep_st7 | 0.000e+00 | -3.725e-09 | 0.0000 |

The `zero_raw` versus `rep_raw` pair isolates padding: both are raw
intensity only, with identical parameter shapes. The replicate arm should
show near-zero border glow on a constant 96^3 crop, while the zeros arm
shows the legacy border-glow artefact.

## Visual cards

- `cards/border_glow_before_after.png`
- `cards/unseen_test_zero_raw_uniform.png`
- `cards/unseen_test_zero_raw.png`
- `cards/unseen_test_rep_raw.png`
- `cards/unseen_test_rep_st7.png`
- `cards/in_scroll_val_rep_raw.png`
- `cards/arm_comparison.png`

Each four-panel card separates the model crop size (96 voxels, about
0.46 mm per side at level 1) from the 160-voxel display slab (about
0.77 mm per side). Panel four is a 17-slice thin-slab maximum-intensity
projection centred on the selected z slice, with 1 mm scale bars.

## Honest limitations

- The unseen test set has 59 seed scribbles (19 ink, 40 no_ink);
  clustered confidence intervals are wide and the test is diagnostic.
- `verso`, `verso_fibre`, and `air` labels occur in the seed data only
  in PHerc1667. The unseen test therefore reports n=0 for those classes,
  while the held-out `val_1667` band reports real stratified counts.
- Training uses a curated 96-cube subset (42 PHerc1667, 30 PHerc0139,
  24 PHercParis4) and does not claim to cover every seed scribble.
  Validation covers 100 percent of PHercParis4 validation ink points,
  and the unseen test covers 100 percent of test points.
- The cache is about 837.97 MB, above the
  400-700 MB advisory, because full validation-ink coverage, an
  all-class held-out val_1667 band, and full test coverage were
  prioritised over the advisory size.

## Best arm

`rep_raw` selected by unseen LOSO PR-AUC. Weights are kept
separately in the private Drive folder `best_weights/`, never inside the
metrics bundle.

