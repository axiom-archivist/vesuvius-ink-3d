# Official STOS 3D ink checkpoint: zero-trust diagnostic audit

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Generated: 2026-12-12T02:39:42Z

## Scope and honesty statement

The audited checkpoint is `stos-25.57m-linear-fs4.pt` from `scrollprize/stos`, SHA-256 `6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba`.

**in-distribution diagnostic reference (checkpoint trained on all 6 scrolls).** The official checkpoint was trained on all six STOS scrolls, so `val_1667`, `val` (PHercParis4), and `test` (PHerc0814, PHerc0009B, PHerc0500P2) are diagnostic slices of in-distribution data, not held-out generalization estimates. They are still useful for comparing architectures, padding modes, and the papyrus-versus-air shortcut on identical voxels.

Evaluation samples deterministic, class-balanced 128^3 level-0 cubes around human scribble voxels. It is not an exhaustive full-volume benchmark. Every cube SHA-256 is in the audit JSON.

## Verified input contract

| property | verified value |
|---|---|
| OME-Zarr level | 0 (native ~2.4 um) |
| model crop | 128^3 |
| output stride | 4 (centres 4j + 1.5) |
| normalization | uint8 / 255.0 |
| native padding | zeros |
| level-0 pitch um | PHerc1667=2.399, PHerc0139=2.399, PHercParis4=2.400, PHerc0814=2.399, PHerc0009B=2.401, PHerc0500P2=2.215 |

## Border glow on a constant cube

All-valid constant cubes were run at the official 128^3 crop. The readout is the 31^3 stride-4 lattice. `border_glow` is the border-shell mean probability minus the centre mean probability. The replicate hot-swap preserves every weight and sets `padding_mode=replicate` on all 49 3x3x3 convolutions.

| constant value | native glow | replicate glow | reduction | native range | replicate range |
|---|---|---|---|---|---|
| 0.000 | 0.211697 | 0.008254 | 25.65x | 0.999991 | 0.867458 |
| 0.299 | 0.167207 | 0.008254 | 20.26x | 0.987943 | 0.867458 |
| 0.500 | 0.008176 | 0.008254 | 0.99x | 0.900410 | 0.867461 |

The replicate swap sharply reduces zero-padding glow but does not make the constant-crop output exactly constant, because the official decoder uses `ConvTranspose3d`, which has no padding mode and therefore keeps a half-kernel boundary pattern.

## Main point-level evaluation (native official crop)

### val_1667

| metric | value |
|---|---|
| voxels | 4143 |
| positives | 1304 |
| negatives | 2839 |
| ROC-AUC | 0.9990 |
| ROC-AUC 95% CI | [0.9974, 0.9999] |
| PR-AUC (AP) | 0.9981 |
| PR-AUC 95% CI | [0.9941, 0.9997] |
| Dice at 0.5 | 0.9685 |
| best Dice | 0.9770 |
| best threshold | 0.70 |
| scribble clusters | 113 |

Air-excluded papyrus-only:

| metric | value |
|---|---|
| air voxels excluded | 826 |
| papyrus voxels | 3317 |
| papyrus ROC-AUC | 0.9988 |
| papyrus ROC-AUC 95% CI | [0.9964, 0.9999] |
| papyrus PR-AUC | 0.9982 |
| papyrus PR-AUC 95% CI | [0.9951, 0.9998] |
| papyrus Dice at 0.5 | 0.9700 |
| papyrus best Dice | 0.9774 |
| papyrus best threshold | 0.70 |

Stratified FPR at 0.5 and calibrated 0.70:

| class | n | FPR at 0.5 | FPR calibrated | delta |
|---|---|---|---|---|
| no_ink | 659 | 0.0000 | 0.0000 | 0.0000 |
| verso | 873 | 0.0607 | 0.0344 | -0.0263 |
| verso_fibre | 481 | 0.0000 | 0.0000 | 0.0000 |
| air | 826 | 0.0048 | 0.0012 | -0.0036 |

Rotated-axis null: ROC-AUC 0.4465, PR-AUC 0.2998 (papyrus-only ROC-AUC 0.4300).

### val

| metric | value |
|---|---|
| voxels | 1809 |
| positives | 850 |
| negatives | 959 |
| ROC-AUC | 1.0000 |
| ROC-AUC 95% CI | [1.0000, 1.0000] |
| PR-AUC (AP) | 1.0000 |
| PR-AUC 95% CI | [1.0000, 1.0000] |
| Dice at 0.5 | 0.9787 |
| best Dice | 1.0000 |
| best threshold | 0.70 |
| scribble clusters | 8 |

Air-excluded papyrus-only:

| metric | value |
|---|---|
| air voxels excluded | 0 |
| papyrus voxels | 1809 |
| papyrus ROC-AUC | 1.0000 |
| papyrus ROC-AUC 95% CI | [1.0000, 1.0000] |
| papyrus PR-AUC | 1.0000 |
| papyrus PR-AUC 95% CI | [1.0000, 1.0000] |
| papyrus Dice at 0.5 | 0.9787 |
| papyrus best Dice | 1.0000 |
| papyrus best threshold | 0.70 |

Stratified FPR at 0.5 and calibrated 0.70:

| class | n | FPR at 0.5 | FPR calibrated | delta |
|---|---|---|---|---|
| no_ink | 959 | 0.0386 | 0.0000 | -0.0386 |
| verso | 0 | n/a | n/a | n/a |
| verso_fibre | 0 | n/a | n/a | n/a |
| air | 0 | n/a | n/a | n/a |

Rotated-axis null: ROC-AUC 0.5572, PR-AUC 0.6366 (papyrus-only ROC-AUC 0.5572).

### test

| metric | value |
|---|---|
| voxels | 2438 |
| positives | 1184 |
| negatives | 1254 |
| ROC-AUC | 1.0000 |
| ROC-AUC 95% CI | [1.0000, 1.0000] |
| PR-AUC (AP) | 1.0000 |
| PR-AUC 95% CI | [1.0000, 1.0000] |
| Dice at 0.5 | 1.0000 |
| best Dice | 1.0000 |
| best threshold | 0.05 |
| scribble clusters | 16 |

Air-excluded papyrus-only:

| metric | value |
|---|---|
| air voxels excluded | 0 |
| papyrus voxels | 2438 |
| papyrus ROC-AUC | 1.0000 |
| papyrus ROC-AUC 95% CI | [1.0000, 1.0000] |
| papyrus PR-AUC | 1.0000 |
| papyrus PR-AUC 95% CI | [1.0000, 1.0000] |
| papyrus Dice at 0.5 | 1.0000 |
| papyrus best Dice | 1.0000 |
| papyrus best threshold | 0.05 |

Stratified FPR at 0.5 and calibrated 0.05:

| class | n | FPR at 0.5 | FPR calibrated | delta |
|---|---|---|---|---|
| no_ink | 1254 | 0.0000 | 0.0000 | 0.0000 |
| verso | 0 | n/a | n/a | n/a |
| verso_fibre | 0 | n/a | n/a | n/a |
| air | 0 | n/a | n/a | n/a |

Rotated-axis null: ROC-AUC 0.4552, PR-AUC 0.5924 (papyrus-only ROC-AUC 0.4552).

### Combined diagnostic sample

| metric | value |
|---|---|
| voxels | 8390 |
| positives | 3338 |
| negatives | 5052 |
| ROC-AUC | 0.9996 |
| ROC-AUC 95% CI | [0.9991, 1.0000] |
| PR-AUC (AP) | 0.9995 |
| PR-AUC 95% CI | [0.9986, 1.0000] |
| Dice at 0.5 | 0.9822 |
| best Dice | 0.9904 |
| best threshold | 0.70 |
| scribble clusters | 137 |

Air-excluded papyrus-only:

| metric | value |
|---|---|
| air voxels excluded | 826 |
| papyrus voxels | 7564 |
| papyrus ROC-AUC | 0.9996 |
| papyrus ROC-AUC 95% CI | [0.9987, 1.0000] |
| papyrus PR-AUC | 0.9995 |
| papyrus PR-AUC 95% CI | [0.9981, 0.9999] |
| papyrus Dice at 0.5 | 0.9828 |
| papyrus best Dice | 0.9906 |
| papyrus best threshold | 0.70 |

Stratified FPR at 0.5 and calibrated 0.70:

| class | n | FPR at 0.5 | FPR calibrated | delta |
|---|---|---|---|---|
| no_ink | 2872 | 0.0129 | 0.0000 | -0.0129 |
| verso | 873 | 0.0607 | 0.0344 | -0.0263 |
| verso_fibre | 481 | 0.0000 | 0.0000 | 0.0000 |
| air | 826 | 0.0048 | 0.0012 | -0.0036 |

Rotated-axis null: ROC-AUC 0.4763, PR-AUC 0.4603 (papyrus-only ROC-AUC 0.4723).

## Replicate-swap point-level comparison

Same cubes, same voxels, same native crop, with replicate padding hot-swapped into every 3x3x3 convolution.

### val_1667

| metric | value |
|---|---|
| voxels | 4143 |
| positives | 1304 |
| negatives | 2839 |
| ROC-AUC | 0.9944 |
| ROC-AUC 95% CI | [0.9879, 0.9987] |
| PR-AUC (AP) | 0.9896 |
| PR-AUC 95% CI | [0.9800, 0.9968] |
| Dice at 0.5 | 0.9070 |
| best Dice | 0.9498 |
| best threshold | 0.90 |
| scribble clusters | 113 |

Air-excluded papyrus-only:

| metric | value |
|---|---|
| air voxels excluded | 826 |
| papyrus voxels | 3317 |
| papyrus ROC-AUC | 0.9924 |
| papyrus ROC-AUC 95% CI | [0.9841, 0.9980] |
| papyrus PR-AUC | 0.9899 |
| papyrus PR-AUC 95% CI | [0.9790, 0.9969] |
| papyrus Dice at 0.5 | 0.9096 |
| papyrus best Dice | 0.9502 |
| papyrus best threshold | 0.90 |

Stratified FPR at 0.5 and calibrated 0.90:

| class | n | FPR at 0.5 | FPR calibrated | delta |
|---|---|---|---|---|
| no_ink | 659 | 0.1259 | 0.0197 | -0.1062 |
| verso | 873 | 0.1237 | 0.0733 | -0.0504 |
| verso_fibre | 481 | 0.0644 | 0.0000 | -0.0644 |
| air | 826 | 0.0097 | 0.0012 | -0.0085 |

Rotated-axis null: ROC-AUC 0.4820, PR-AUC 0.3211 (papyrus-only ROC-AUC 0.4616).

### val

| metric | value |
|---|---|
| voxels | 1809 |
| positives | 850 |
| negatives | 959 |
| ROC-AUC | 0.9751 |
| ROC-AUC 95% CI | [0.9066, 1.0000] |
| PR-AUC (AP) | 0.9746 |
| PR-AUC 95% CI | [0.8823, 0.9999] |
| Dice at 0.5 | 0.8818 |
| best Dice | 0.8847 |
| best threshold | 0.40 |
| scribble clusters | 8 |

Air-excluded papyrus-only:

| metric | value |
|---|---|
| air voxels excluded | 0 |
| papyrus voxels | 1809 |
| papyrus ROC-AUC | 0.9751 |
| papyrus ROC-AUC 95% CI | [0.9066, 1.0000] |
| papyrus PR-AUC | 0.9746 |
| papyrus PR-AUC 95% CI | [0.8823, 0.9999] |
| papyrus Dice at 0.5 | 0.8818 |
| papyrus best Dice | 0.8847 |
| papyrus best threshold | 0.40 |

Stratified FPR at 0.5 and calibrated 0.40:

| class | n | FPR at 0.5 | FPR calibrated | delta |
|---|---|---|---|---|
| no_ink | 959 | 0.2086 | 0.2179 | 0.0094 |
| verso | 0 | n/a | n/a | n/a |
| verso_fibre | 0 | n/a | n/a | n/a |
| air | 0 | n/a | n/a | n/a |

Rotated-axis null: ROC-AUC 0.5493, PR-AUC 0.5829 (papyrus-only ROC-AUC 0.5493).

### test

| metric | value |
|---|---|
| voxels | 2438 |
| positives | 1184 |
| negatives | 1254 |
| ROC-AUC | 0.9996 |
| ROC-AUC 95% CI | [0.9986, 1.0000] |
| PR-AUC (AP) | 0.9996 |
| PR-AUC 95% CI | [0.9975, 1.0000] |
| Dice at 0.5 | 0.9813 |
| best Dice | 0.9912 |
| best threshold | 0.80 |
| scribble clusters | 16 |

Air-excluded papyrus-only:

| metric | value |
|---|---|
| air voxels excluded | 0 |
| papyrus voxels | 2438 |
| papyrus ROC-AUC | 0.9996 |
| papyrus ROC-AUC 95% CI | [0.9986, 1.0000] |
| papyrus PR-AUC | 0.9996 |
| papyrus PR-AUC 95% CI | [0.9975, 1.0000] |
| papyrus Dice at 0.5 | 0.9813 |
| papyrus best Dice | 0.9912 |
| papyrus best threshold | 0.80 |

Stratified FPR at 0.5 and calibrated 0.80:

| class | n | FPR at 0.5 | FPR calibrated | delta |
|---|---|---|---|---|
| no_ink | 1254 | 0.0327 | 0.0128 | -0.0199 |
| verso | 0 | n/a | n/a | n/a |
| verso_fibre | 0 | n/a | n/a | n/a |
| air | 0 | n/a | n/a | n/a |

Rotated-axis null: ROC-AUC 0.4774, PR-AUC 0.5583 (papyrus-only ROC-AUC 0.4774).

## Uniform versus Hann tiling and seam discontinuity

A 192^3 level-0 cube was selected per scroll (five cubes covering PHerc1667, PHercParis4, PHerc0814, PHerc0009B, and PHerc0500P2) and tiled with 128^3 windows at stride 64. `seam_ratio` is the mean absolute one-voxel gradient across tile-boundary planes divided by the interior-plane gradient on the 31^3 stride-4 lattice.

| arm | mean seam ratio | mean boundary grad | mean interior grad | ROC-AUC | papyrus ROC-AUC |
|---|---|---|---|---|---|
| native_uniform | 1.7860 | 0.043616 | 0.026825 | 1.0000 | 1.0000 |
| native_hann | 1.3484 | 0.035611 | 0.026982 | 1.0000 | 1.0000 |
| replicate_swap_hann | 1.8324 | 0.064746 | 0.036857 | 1.0000 | 1.0000 |

| metric | value |
|---|---|
| voxels | 1491 |
| positives | 580 |
| negatives | 911 |
| ROC-AUC | 1.0000 |
| ROC-AUC 95% CI | [1.0000, 1.0000] |
| PR-AUC (AP) | 1.0000 |
| PR-AUC 95% CI | [1.0000, 1.0000] |
| Dice at 0.5 | 0.9991 |
| best Dice | 1.0000 |
| best threshold | 0.40 |
| scribble clusters | 37 |

Air-excluded papyrus-only:

| metric | value |
|---|---|
| air voxels excluded | 152 |
| papyrus voxels | 1339 |
| papyrus ROC-AUC | 1.0000 |
| papyrus ROC-AUC 95% CI | [1.0000, 1.0000] |
| papyrus PR-AUC | 1.0000 |
| papyrus PR-AUC 95% CI | [1.0000, 1.0000] |
| papyrus Dice at 0.5 | 0.9991 |
| papyrus best Dice | 1.0000 |
| papyrus best threshold | 0.05 |

Stratified FPR at 0.5 and calibrated 0.40:

| class | n | FPR at 0.5 | FPR calibrated | delta |
|---|---|---|---|---|
| no_ink | 542 | 0.0000 | 0.0000 | 0.0000 |
| verso | 217 | 0.0000 | 0.0000 | 0.0000 |
| verso_fibre | 0 | n/a | n/a | n/a |
| air | 152 | 0.0000 | 0.0000 | 0.0000 |

Rotated-axis null: ROC-AUC 0.5039, PR-AUC 0.4320 (papyrus-only ROC-AUC 0.4933).

## Artifacts

- `PATHC_OFFICIAL_STOS_AUDIT.json`: full metrics, cube SHA-256 values, and per-scroll breakdown.
- `cards/`: border-glow, tiling, and 4-panel visual cards.
- `SHA256SUMS`: artifact hashes.

## Limitations

1. Point metrics score human scribble voxels, not every voxel in a cube. Unlabelled CT is never treated as a negative.
2. Cubes are sampled by a deterministic class-balanced plan; larger samples will tighten the bootstrap intervals.
3. The checkpoint is in-distribution on every scroll; nothing in this report is a zero-shot LOSO claim.

