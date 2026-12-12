# Vesuvius Ink in 3D — Phase-1 STOS Ablation + LOSO Benchmark

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License

Phase-1 upgrades the Phase-0 teacher-calibration pipeline into a controlled,
reproducible 3D ink-detection diagnostic built on the official **Dec 5, 2026
six-scroll human 3D scribble dataset** (`scrollprize/datasets`, prefix
`stos`). It ships:

- a live-verified dataset probe with exact SHA-256 checks;
- a strict spatial/LOSO loader and a compact level-1 cube cache, including
  a 42/30/24 per-scroll stratified 96-cube train plan and a held-out
  PHerc1667 `val_1667` band with all five seed label classes;
- a controlled three-arm padding/structure-tensor ablation evaluated as
  four rows (`zero_raw_uniform`, `zero_raw`, `rep_raw`, `rep_st7`);
- clustered confidence intervals, per-scroll LOSO breakdowns, stratified
  false-positive rates, a rotated-axis null, and a constant-volume
  border-glow test at crop 96;
- a 100% self-contained Colab Pro (L4) notebook with exactly eight
  pure-Python code cells, where every `src/` file and the verified STOS
  manifest are embedded byte-identically.

This is a diagnostic benchmark, **not** a solution to the Vesuvius
Challenge. It predicts volumetric ink probability directly from CT; there
is no surface segmentation at inference. The repository does not fabricate
ablation scores: the numbers are produced by actually running the notebook
on a GPU.

## Quick start (Colab Pro L4)

1. Download `dist/Vesuvius_Ink3D_Phase1_STOS_L4.ipynb` from this repository.
2. In Colab: File → Upload notebook → select the `.ipynb`.
3. Runtime → Change runtime type → GPU (L4). Cell 1 aborts on a CPU runtime
   (`REQUIRE_GPU = True`).
4. Run cells 1–8 in order. Work is checkpointed privately under
   `MyDrive/Vesuvius_Ink3D_Phase1`; `stos_cache/` is deliberately excluded
   from Drive sync. Cell 8 triggers a browser download of the metrics
   bundle. Best weights are kept separately in `best_weights/`.

Cell map (exactly 8 pure-Python code cells, zero IPython magics, zero
repository clones):

| Cell | Role |
|---|---|
| 1 | GPU/L4 guard; install only missing pinned runtime dependencies |
| 2 | Private Drive mount; restore `checkpoints/ablation/*` from Drive before the 180 s thread-safe atomic incremental syncer starts; per-arm resume |
| 3 | Unpack embedded sources byte-identically; run `AUDIT PASS drift=0` gate |
| 4 | Anonymous verified STOS download; exact SHA-256 asserts; strict splits; 160³ level-1 cube cache |
| 5 | Three-arm sequential ablation (`zero_raw`, `rep_raw`, `rep_st7`), batch 4 at `base_lr=3e-4`, 300 s checkpoints, 40 minutes each |
| 6 | Four-row evaluation (`zero_raw_uniform`, `zero_raw`, `rep_raw`, `rep_st7`) over `val`, `val_1667`, `test`; per-scroll LOSO breakdown; clustered 95% CIs; stratified FPR; null; 96³ border test |
| 7 | Four-panel unseen-scroll cards, 96³ before/after border-glow card, `ABLATION_REPORT.md` with 4-row, per-scroll LOSO, `val_1667`, and FPR tables |
| 8 | `Vesuvius_Ink3D_Phase1_bundle.zip` with metrics, report, PNGs, `SHA256SUMS`; stops the syncer before the final flush |

## Verified STOS data (probed live, Dec 11 2026)

`src/probe_stos_dataset.py` performed anonymous live verification and wrote
`docs/VERIFIED_STOS_MANIFEST.json`. Canonical bucket:

```
https://huggingface.co/buckets/scrollprize/datasets/tree/stos
```

Verified download method (anonymous, redirects must be followed):

```
https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/<name>
```

Exact published digests:

| File | SHA-256 |
|---|---|
| `manifest.json` | `a2814352549a82e978d32ca9bc60a49febf8dc46255239007985b62ba5371f42` |
| `stos_ink_labels.parquet` | `cca25004a999cf847677d3979f6c4ab192ee7705f20236da3703e9bdae3151b8` |

`SHA256SUMS` was downloaded and cross-checked against both digests.
`HfApi.download_bucket_files("scrollprize/datasets", files=[...])` was also
verified live; `hf_hub_download(..., repo_type="bucket")` does **not** work.
The 294 MiB parquet is never committed; it is cached under `stos_cache/`,
which is git-ignored.

### Parquet schema and counts

Verified Arrow schema:

```
scroll: string
scribble_id: string
label: string
grown: bool
parent_id: string
points_zyx: list<fixed_size_list<float>[3]>
```

19,094 rows, one row group, 188,853,611 total points. Rows with
`grown == False` are human seed scribbles (9,263 rows, 5,613 unique
`scribble_id`s). Grown rows (9,831) are never used for training or
evaluation. Duplicate rows for one seed scribble are stroke segments and
are merged; exact repeated voxels are deduplicated, leaving 921,848 unique
seed voxels.

| Scroll | Rows | Seed unique scribbles |
|---|---:|---:|
| PHerc1667 | 15,126 | 4,029 |
| PHerc0139 | 1,936 | 795 |
| PHercParis4 | 1,836 | 730 |
| PHerc0814 | 107 | 35 |
| PHerc0009B | 64 | 14 |
| PHerc0500P2 | 25 | 10 |

Label rows: `no_ink` 7,914; `verso` 4,945; `ink` 4,515; `verso_fibre`
1,534; `air` 186. The `verso`, `verso_fibre`, and `air` seed labels occur
only in PHerc1667.

### Six scrolls, verified level-0/level-1 OME-Zarr arrays

All six arrays are Zarr v2, `uint8`, chunks `128³`, no compressor,
multiscale factor 2. Level-1 coordinates are `level0_voxel // 2`.

| Scroll | Native pitch | Level-1 shape (z, y, x) | Level-1 pitch | 96³ crop |
|---|---:|---|---:|---:|
| PHerc1667 | 2.399 µm | 18,538 × 7,615 × 7,615 | 4.798 µm | 460.6 µm |
| PHerc0139 | 2.399 µm | 38,477 × 13,256 × 13,256 | 4.798 µm | 460.6 µm |
| PHercParis4 | 2.400 µm | 37,892 × 16,347 × 16,347 | 4.800 µm | 460.8 µm |
| PHerc0814 | 2.399 µm | 37,284 × 11,946 × 11,946 | 4.798 µm | 460.6 µm |
| PHerc0009B | 2.401 µm | 14,556 × 14,130 × 14,130 | 4.802 µm | 461.0 µm |
| PHerc0500P2 | 2.215 µm | 14,048 × 9,105 × 9,105 | 4.430 µm | 425.3 µm |

Every live chunk range probe succeeded, including a real `160³`
level-1 read around a verified seed point for each scroll. Every model crop
obeys `max(crop) * voxel_um <= 2500.0`.

## Strict splits and cube cache

`src/stos_loader.py` enforces the split law and raises on any violation:

- **Train:** PHerc0139 seed scribbles (795), the PHercParis4 train-z half
  (`bbox z_max <= 23,000` at level 1; 347 scribbles), and the upper-z
  portion of PHerc1667 (`bbox z_min >= 7,564`; 3,286 scribbles).
- **In-scroll validation:** PHercParis4 val-z (`bbox z_min >= 23,064`;
  364 scribbles, 108 ink).
- **Held-out PHerc1667 validation (`val_1667`):** lower-z band
  (`bbox z_max <= 7,499`; 683 scribbles: 272 ink, 176 no_ink, 72 verso,
  95 verso_fibre, 68 air). This is 17.0% of PHerc1667 seed scribbles.
- **Guard bands:** 64 level-1 voxels at both z boundaries. 79 scribbles
  are dropped (60 PHerc1667, 19 PHercParis4). `assert_zero_overlap` is
  verified on scribble boxes and on final cube boxes for both train/val
  and train/val_1667.
- **Unseen zero-shot LOSO test:** PHerc0814 (35), PHerc0009B (14),
  PHerc0500P2 (10); 59 scribbles total (19 ink, 40 no_ink).
- Grown ribbons are never used.

Measured partition counts: train 4,428 scribbles (1,215 ink); PHercParis4
validation 364 (108 ink); `val_1667` 683 (272 ink, all five classes);
guard 79; test 59 (19 ink, 40 no_ink).

The cache stores deterministic `160³` level-1 cubes at 32-voxel-aligned
origins with sparse `(coords, label_values, label_strings, scribble_ids)`
targets. A 160³ cube is about 4 MiB raw and is compressed to about 3 MiB.

| Partition | Cubes | Size | Point coverage | Ink point coverage |
|---|---:|---:|---:|---:|
| Train | 96 (42 PHerc1667, 30 PHerc0139, 24 PHercParis4) | 291.8 MiB | 3.8% | 5.8% |
| Validation (PHercParis4 val-z) | 79 | 255.0 MiB | 39.3% | 100% |
| Held-out `val_1667` | 20 | 60.5 MiB | 12.8% | 12.1% |
| Test | 69 | 230.7 MiB | 100% | 100% |
| **Total** | **264** | **838.0 MiB** | — | — |

The train partition is a curated, per-scroll stratified 96-cube subset
(42 PHerc1667 train-z + 30 PHerc0139 + 24 PHercParis4 train-z cubes),
planned with genuinely uncovered negative-only cubes and an assertion
that every training scroll has at least 15 cubes. The validation plan
adds partial cubes for long ink scribbles; the test plan adds partial
cubes for every remaining test scribble so the LOSO benchmark scores
100% of test points. The `val_1667` plan covers at least one cached
scribble of every class (3,411 ink, 588 no_ink, 1,897 verso, 216
verso_fibre, and 1,903 air voxels). The 838 MiB total is above the
400–700 MB advisory; the extra space buys per-scroll train balance, a
real all-class held-out band, full validation-ink coverage, and full
unseen-test coverage.

## Controlled three-arm ablation

All arms share the same seed, 96³ crops, augmentation stream, masked
focal-BCE plus soft-Dice loss, AdamW (`base_lr=3e-4`, weight decay
`1e-4`), bf16 autocast with gradient checkpointing, gradient clipping, and
a 40-minute wall-clock budget. Each optimizer step stacks a deterministic
batch of four crops seeded per `(SEED, step, b)`: two positive-anchored
crops (`pos_bias=1.0`) and two negative/mixed crops (`pos_bias=0.25`),
yielding a `(4, 1, 96, 96, 96)` tensor. Evaluation adds a fourth row,
`zero_raw_uniform` (`blend="uniform"`), beside the Hann-blended
`zero_raw`, `rep_raw`, and `rep_st7` rows.

| Arm | Padding | Input channels | Purpose |
|---|---|---|---|
| `zero_raw` | zeros | 1 (raw intensity) | Legacy border-glow baseline |
| `rep_raw` | replicate | 1 (raw intensity) | Isolates the padding fix |
| `rep_st7` | replicate | 7 (raw + structure tensor) | Adds sheet-normal features |

Checkpoints are atomic (`torch.save` to `.tmp`, then `os.replace`) and
synced to private Drive at step 1, every 300 seconds, and at arm end;
the background syncer itself runs every 180 seconds. Cell 2 restores any
completed or interrupted `checkpoints/ablation/<arm>/done.json` and
`last.pt` from Drive before the syncer starts. Completed arms are skipped
on rerun; interrupted arms resume from `last.pt`.

## Evaluation and audit

- `sliding_window_predict(..., blend="hann")` uses a separable 3D Hann
  window floored at 0.05; `blend="uniform"` keeps the legacy baseline.
- `scribble_bootstrap_ci(..., n_boot=200, seed=42)` resamples whole
  scribble clusters, not voxels, for paired 95% CIs on ROC-AUC and PR-AUC.
- `stratified_fpr` reports `no_ink`, `verso`, `verso_fibre`, and `air`
  separately. Absent classes return `n = 0` rather than a fabricated rate;
  the held-out `val_1667` band supplies real counts for all four negative
  classes.
- Per-scroll LOSO breakdowns filter the pooled test points by the
  `PHerc0814`, `PHerc0009B`, and `PHerc0500P2` scribble prefixes and
  compute `voxel_metrics` on each scroll; pooled metrics keep the
  scribble-clustered bootstrap CIs.
- Evaluation points are deduplicated by global `(scroll, z, y, x)` across
  overlapping cubes, so extra-cover cubes cannot pseudoreplicate points.
- A 90° rotated-axis null is scored on the same points. A constant-value
  96³ crop (`constant_crop_border_stats(..., crop=96)`) measures border
  hallucination for `zero_raw` versus `rep_raw`.
- Four-panel cards separate the model crop size (96³, about 0.46 mm/side at
  level 1) from the 160³ display slab (about 0.77 mm/side). Panel four is a
  thin-slab maximum-intensity projection over `z_idx - 8 : z_idx + 9` with
  1 mm scale bars.

The mandatory audit (`python3 src/eval_and_audit.py --audit`) verifies exact
voxel alignment (`drift == 0`), structure-tensor planarity, the Torch
closed-form eigensolver against `eigvalsh`, model forward/backward shapes,
the 2.5 mm guard, negative mutation controls, the constant-volume
spatial-invariance test, and the masked-scribble-loss test. Reference run:

```
constant-volume range replicate=0.00e+00 zeros=6.82e-01
border glow replicate=0.00e+00 zeros=-5.56e-03
masked loss: finite grads, zero-valid loss 0.0, unlabelled-target invariance delta 0.00e+00
AUDIT PASS drift=0
```

## Architecture updates (`src/`)

- `model_ink3d.py`
  - `padding_mode="replicate"` (default) or `"zeros"` on `ResBlock3D`,
    stem, down/up blocks, and input padding. The two variants have
    identical parameter shapes.
  - `Ink3DNet(use_structure_tensor=True)` uses 7 channels; `False` uses
    raw intensity only (1 channel). Every forward still enforces
    `assert_crop_within_2p5mm`.
  - `masked_scribble_loss` is a focal-weighted BCE plus masked soft-Dice
    strictly over `valid_mask > 0.5`. Empty-valid and empty-positive
    batches are safe (no NaN), and targets where `valid_mask == 0` cannot
    change the loss or gradients.
- `eval_and_audit.py`
  - Separable 3D Hann blending, paired scribble-cluster bootstrap CIs,
    stratified FPR, corrected visual-card headers, thin-slab MIP, and the
    two new mandatory audit tests.
- `stos_loader.py`
  - Verified parquet load, duplicate-row merging, strict zero-overlap
    splits for PHercParis4 and PHerc1667 (64-voxel guard), genuinely
    uncovered negative-only cube selection, 42/30/24 per-scroll train
    stratification (`positive_share=0.7`, minimum 15 cubes per scroll),
    a 20-cube all-class `val_1667` plan, deterministic greedy 160³ cube
    planning, extra-cover cubes for long scribbles, anonymous S3
    OME-Zarr reads, sparse targets, in-memory cube bank, and point-level
    evaluation with global deduplication.
- `probe_stos_dataset.py`
  - Live anonymous download and SHA-256 verification, parquet schema and
    counts, all six level-0/level-1 `.zarray` probes, real chunk range
    probes, and `docs/VERIFIED_STOS_MANIFEST.json`.

## Path C: audit of the official STOS teacher (Dec 12 2026)

Path C inspects the official Dec 5, 2026 **`stos-25.57m-linear-fs4.pt`**
teacher from `scrollprize/stos` live, then runs a zero-trust diagnostic
suite against it:

- **Checkpoint:** 102,396,684 bytes, SHA-256
  `6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba`.
  It is git-ignored and never committed.
- **Architecture:** residual 3D U-Net, widths `(16, 32, 64, 128, 160, 160)`,
  blocks `(1, 3, 4, 6, 6, 6)`, strided stem, spacing FiLM normalisation,
  no attention, linear ink head, 48 field channels, `field_stride=4`,
  25,572,369 parameters.
- **Native padding:** `zeros` (the official constructors omit
  `padding_mode`); the audit also tests a weight-preserving in-memory
  `replicate_swap` over all 49 3x3x3 convolutions.
- **Input contract:** level 0 (native 2.215-2.401 um), 128^3 crop,
  uint8/255 normalisation, 8x8 tile-validity mask, shifted 31^3 readout at
  centres `4j + 1.5`.

`src/official_stos_adapter.py` is a clean MIT reimplementation, because the
PyPI `vesuvius==0.1.10` wheel (16 files, 20,679 bytes) does **not** ship
`ink_detection.stos`. It loads the official teacher state dict with
`strict=True` (zero missing, zero unexpected), and was verified live against
the official Villa `model.py`: on an identical 128^3 CPU input the full
48x32x32x32 field and the 31^3 shifted logits are bit-identical
(maximum absolute difference `0.0`).

`src/audit_stos_checkpoint.py` runs:

- native and replicate-swap point evaluation on deterministic
  class-balanced level-0 cubes from `val_1667`, `val` (PHercParis4), and
  `test` (PHerc0814, PHerc0009B, PHerc0500P2);
- all-class and air-excluded papyrus-only ROC-AUC, PR-AUC, Dice, and paired
  scribble-clustered 95 percent CIs;
- stratified FPR at 0.5 and at the calibrated best threshold;
- per-scroll breakdowns, a rotated-axis null, and a tile-seam ratio for
  uniform versus 3D Hann blending;
- constant-volume border-glow controls at `0.0`, `0.5`, and the measured
  papyrus mean;
- four-panel visual cards and before/after border-glow cards.

```bash
python3 src/official_stos_adapter.py \
  --checkpoint stos_cache/stos-25.57m-linear-fs4.pt \
  --constant-check
python3 src/audit_stos_checkpoint.py \
  --mode official_stos \
  --checkpoint stos_cache/stos-25.57m-linear-fs4.pt \
  --out-dir metrics/pathc_official_stos
python3 scripts/build_pathc_audit_notebook.py
```

**Scope caveat:** the official checkpoint was trained on all six STOS
scrolls, so every split metric in this audit is explicitly labelled
**"in-distribution diagnostic reference (checkpoint trained on all 6
scrolls)"**. It is not a zero-shot or held-out generalization estimate.
Point metrics score human scribble voxels only; unlabelled CT is never
treated as a negative.

`dist/Vesuvius_Ink3D_PathC_Audit_Official_STOS_L4.ipynb` has exactly six
pure-Python cells:

| Cell | Role |
|---|---|
| 1 | GPU/L4 guard; install only missing pinned dependencies |
| 2 | Private Drive mount; thread-safe atomic incremental syncer |
| 3 | Unpack embedded sources byte-identically; run `AUDIT PASS drift=0` |
| 4 | Download and SHA-256 verify the official checkpoint, parquet, manifest, and SHA256SUMS; strict load; live forward |
| 5 | Deterministic level-0 cube cache; full official audit; CPU-exact border-glow controls |
| 6 | Private Drive bundle and browser download |

The notebook embeds every `src/*.py` file and both verified manifests as
base64 with per-file SHA-256 checks. It contains no magics, no shell
escapes, and no repository clone.

## Local verification (Codespaces, CPU)

```bash
python3 src/probe_stos_dataset.py          # rewrites docs/VERIFIED_STOS_MANIFEST.json
python3 src/eval_and_audit.py --audit      # prints AUDIT PASS drift=0
python3 scripts/build_phase1_notebook.py   # rebuilds the notebook + self-audit
python3 scripts/build_pathc_audit_notebook.py  # rebuilds the Path C notebook + self-audit
```

The Path C builder independently verifies its notebook: exactly 6 code
cells, every cell `ast.parse`-clean, zero `%` or `!` characters anywhere,
zero external clone strings, and every embedded source byte-identical to
the repository file. It prints the notebook SHA-256.

Runtime dependencies for local checks: `numpy`, `torch`, `matplotlib`,
`pyarrow`, `zarr==2.18.3`, `numcodecs<0.16`, `s3fs`. The notebook installs
only missing packages and never reinstalls numpy/scipy/matplotlib/torch.

## Honest limitations and provenance

- **No fabricated results.** This repository was built in a CPU Codespace;
  the 40-minute-per-arm training and GPU evaluation are meant to be run in
  Colab. No AUC, Dice, or ablation ranking is claimed here.
- **Small LOSO test.** The unseen test has 59 seed scribbles (19 ink,
  40 no_ink). Clustered CIs are correspondingly wide.
- **Missing negative classes in the unseen test.** `verso`,
  `verso_fibre`, and `air` occur only in PHerc1667 seed labels. The unseen
  LOSO test therefore reports `n = 0` for those classes; the held-out
  `val_1667` band (20 cubes) reports real stratified FPR counts instead.
- **Sparse supervision.** Human labels are scribbles, not dense
  segmentation. The masked loss learns only at labelled voxels and never
  treats unlabelled background as negative.
- **Curated training coverage.** The train partition uses the stratified
  96-cube subset above and covers 5.8% of train ink points. PHercParis4
  validation covers 100% of validation ink points, and the unseen test
  covers 100% of test points.
- **Padding and structure tensor are engineering interventions.** The
  ablation tests their effect under a fixed budget; it is not a claim of
  state-of-the-art performance.
- **Data terms.** The STOS data is public but remains subject to the
  original dataset terms; the MIT license here covers this repository's
  code only.

## Repository layout

```
dist/Vesuvius_Ink3D_Phase1_STOS_L4.ipynb   Phase-1 Colab notebook (upload this)
docs/VERIFIED_STOS_MANIFEST.json            live-probed STOS ground truth
src/probe_stos_dataset.py                   live dataset + S3 probe
src/stos_loader.py                          strict splits, cube cache, evaluation
src/model_ink3d.py                          padding arms, structure-tensor switch, masked loss
src/eval_and_audit.py                       metrics, CIs, FPR, visual cards, audit
src/official_stos_adapter.py                verified official STOS loader + padding swap
src/audit_stos_checkpoint.py                Path C official/ink3d diagnostic audit
src/structure_tensor_3d.py                  7-channel sheet-normal features
scripts/build_phase1_notebook.py            self-contained Phase-1 notebook builder
scripts/build_pathc_audit_notebook.py       self-contained Path C notebook builder
docs/VERIFIED_OFFICIAL_STOS_CHECKPOINT.json live-verified official checkpoint facts
checkpoints/                                local audit artifacts (git-ignored)
stos_cache/                                 parquet + checkpoint + cube cache (git-ignored)
dist/Vesuvius_Ink3D_PathC_Audit_Official_STOS_L4.ipynb  Path C Colab notebook
dist/Vesuvius_Ink3D_Phase0_L4.ipynb         retained Phase-0 archive
docs/VERIFIED_S3_MANIFEST.json              retained Phase-0 S3 manifest
```

Phase-0 remains available as a historical calibration artifact; its
limitations (teacher-prediction labels rather than human ground truth) are
superseded by Phase-1's human seed scribbles.

## License

MIT License, copyright Yassir Essai <yassirarchivist@proton.me>. See
`LICENSE`.
