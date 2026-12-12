# vesuvius-ink-3d

**Zero-trust diagnostic audit harness, official `scrollprize/stos` checkpoint audit, and controlled 6-scroll LOSO 3D ink-detection ablation for the Vesuvius Challenge.**

Author: Yassir Essai (`yassirarchivist@proton.me`) | License: MIT

> **Honest scope:** This repository is a reproducible diagnostic toolkit, bug audit, and controlled ablation suite for 3D volumetric ink detection on the public `scrollprize/datasets` `stos` benchmark. It does not claim to solve the Vesuvius Challenge. Every evaluation of the official `stos-25.57m-linear-fs4.pt` checkpoint is explicitly labeled an **in-distribution diagnostic reference** because that checkpoint was trained across all six `stos` scrolls.

---

## Key Findings (Reproducible on Real Public Scroll Data)

### 1. Audit of Official `scrollprize/stos` Checkpoint (`stos-25.57m-linear-fs4.pt`)

We built a self-contained MIT PyTorch adapter (`src/official_stos_adapter.py`) verified **bit-identical (`0.0` max abs diff)** against `ScrollPrize/villa` commit `f182f60` (`vesuvius/src/vesuvius/ink_detection/stos/model.py`, `25,572,369` parameters, `strict=True` load with 0 missing/unexpected keys) after verifying that the current PyPI wheel (`vesuvius==0.1.10`) omits `ink_detection.stos`.

| Diagnostic Test on `stos-25.57m-linear-fs4.pt` | Native Official (`zeros` + uniform) | Fix Tested (`replicate_swap` / 3D Hann) | Engineering Takeaway |
| :--- | :---: | :---: | :--- |
| **Constant `128³` @ papyrus mean (`0.2986`)** | `0.1672` border glow (`16.36%` border `> 0.5`) | **`0.0083` glow (`0.25%` `> 0.5`, 20.26× lower)** | Official `nn.Conv3d` omits `padding_mode`; residual `0.0083` comes from `ConvTranspose3d` |
| **Constant `128³` @ `0.0000`** | `0.2117` border glow (`20.49%` border `> 0.5`) | **`0.0083` glow (`0.25%` `> 0.5`, 25.65× lower)** | Same `Conv3d` zero-padding boundary artifact |
| **Tile-seam discontinuity (`5 × 192³`, stride 64)** | **`1.7860`** mean seam ratio | **`1.3484`** mean seam ratio (**−24.5%**) | **Immediate zero-retrain win:** 3D Hann blending preserves `1.0000` ROC-AUC (`0.9991` Dice@0.5) |
| **Replicate hot-swap without retraining (`val`)** | `0.9787` Dice@0.5 (`3.86%` `no_ink` FPR) | `0.8818` Dice@0.5 (`20.86%` `no_ink` FPR; seam `1.8324`) | **Actionable rule:** apply 3D Hann blending at inference now; train replicate padding in from scratch |

![Official STOS constant-crop border glow at papyrus mean 0.2986](results/pathc_official_stos/cards/official_stos_border_glow_0p298607.png)

![Official STOS tiling uniform vs 3D Hann on PHerc0009B](results/pathc_official_stos/cards/official_stos_tiling_uniform_vs_hann_test_PHerc0009B.png)

![Official STOS hot-swap failure mode on PHerc0500P2](results/pathc_official_stos/cards/official_stos_tiling_native_vs_replicate_hann_test_PHerc0500P2.png)

Full quantitative tables (including `val_1667` air-excluded papyrus-only `0.9988` ROC-AUC, calibrated vs. `0.5` stratified FPR, and per-cube SHA-256 digests) are in [`results/pathc_official_stos/OFFICIAL_STOS_AUDIT_REPORT.md`](results/pathc_official_stos/OFFICIAL_STOS_AUDIT_REPORT.md).

---

### 2. Controlled 6-Scroll LOSO Ablation (`Ink3DNet`) & the `PHerc1667` Air-Shortcut Trap

Using strict zero-overlap spatial splits (`assert_zero_overlap`, 64-voxel level-1 guard band; trained on `PHerc1667` upper-z, `PHerc0139`, `PHercParis4` train-z; validated on `PHercParis4` val-z and all-class `val_1667`; zero-shot tested on unseen scrolls `PHerc0814`, `PHerc0009B`, `PHerc0500P2`) with a controlled 40-minute L4 budget per arm (`96³` crops = `0.46 mm/side`, well below the `2.5 mm` limit):

| Arm (`96³` level-1 crop) | Constant `96³` Border FPR | `val_1667` ROC / PR | `PHercParis4` Val ROC / PR | Unseen LOSO ROC / PR | `verso_fibre` FPR (`@0.5`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `zero_raw_uniform` (legacy) | **14.13%** | 0.8145 / 0.6761 | 0.7589 / 0.8495 | 0.6516 / 0.4750 | 94.74% |
| `zero_raw` (Hann blend) | **14.13%** | 0.8162 / 0.6803 | 0.7617 / 0.8484 | 0.6521 / 0.4794 | 92.63% |
| `rep_raw` (replicate + Hann) | **0.00%** | 0.8300 / 0.6954 | **0.7737 / 0.8578** | 0.6444 / **0.5020** | 92.63% |
| `rep_st7` (+ 3D structure tensor) | **0.00%** | **0.8388 / 0.7028** | 0.7009 / 0.7882 | 0.6273 / 0.4741 | **79.47%** |

* **Trained-in replicate padding drops constant-crop border glow to zero (`0.0000` range, `0.00%` border FPR)** while improving both `PHercParis4` validation (`+0.015` ROC-AUC) and unseen LOSO PR-AUC (`0.4750 -> 0.5020`).
* **`PHerc1667` air-vs-papyrus evaluation trap:** Because `PHerc1667` is the only scroll containing `air`, `verso`, and `verso_fibre` seed labels (`air` = 42% of `val_1667` negatives), aggregate `val_1667` ROC-AUC reaches `0.81–0.84` largely by separating papyrus from `air` (`2.3–2.8%` FPR) while masking `67–95%` false-positive rates on blank papyrus and `verso_fibre`. Our CLI therefore adds **`papyrus_only_metrics()`** (air excluded) and **calibrated stratified FPR**.
* **Structure-tensor tradeoff (`rep_st7`):** Adding 7-channel 3D structure-tensor features cuts `verso_fibre` FPR by **15.3 percentage points** (`94.74% -> 79.47%`) and ranks #1 on the higher-energy `111 keV` unseen scroll `PHerc0500P2` (`0.6517` ROC / `0.5253` Dice), while degrading `PHercParis4` validation.

![Phase-1 4-row ablation with scribble-clustered 95% CIs](results/phase1_ablation/cards/arm_comparison.png)

Full tables, per-scroll LOSO breakdowns, and honest limitations are in [`results/phase1_ablation/ABLATION_REPORT.md`](results/phase1_ablation/ABLATION_REPORT.md).

---

## Quick Start: Audit Your Own 3D `stos` Checkpoint

```bash
# 1. Run zero-trust synthetic alignment, eigensolver, border-glow, papyrus-only, and seam checks (<10s CPU)
python3 src/eval_and_audit.py --audit

# 2. Audit the official scrollprize/stos checkpoint (or any compatible .pt model)
python3 src/audit_stos_checkpoint.py \
  --mode official_stos \
  --checkpoint stos_cache/stos-25.57m-linear-fs4.pt \
  --out-dir metrics/pathc_official

# 3. Audit an Ink3DNet checkpoint
python3 src/audit_stos_checkpoint.py \
  --mode ink3d \
  --checkpoint checkpoints/best_rep_raw.pt \
  --out-dir metrics/pathc_ink3d
```

Self-contained Google Colab L4 notebooks (pure Python, SHA-256 verified downloads, private Drive sync):
* Official STOS checkpoint audit (~5 min L4): `dist/Vesuvius_Ink3D_PathC_Audit_Official_STOS_L4.ipynb`
* Phase-1 controlled 4-row LOSO ablation (~2h L4): `dist/Vesuvius_Ink3D_Phase1_STOS_L4.ipynb`
