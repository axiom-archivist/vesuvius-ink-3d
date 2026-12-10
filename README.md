# Vesuvius Ink in 3D — Phase-0 Calibration + Wave-1 Training Pipeline

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License

A clean, audited Phase-0 pipeline for direct 3D volumetric ink prediction
from Vesuvius Challenge CT data, packaged as a 100% self-contained Colab
Pro (L4 GPU) notebook. Everything the notebook needs — verified S3 paths
and all Python source — is embedded inside the `.ipynb`. There are no
repository clones and no external code downloads at notebook runtime.

Target prizes (dates as supplied in the build brief; this repository does
not claim independent live verification of prize pages):

- $150,000 "Ink in 3D" Prize (closes Jan 10, 2027)
- $20,000 Monthly Best Submission / Progress Prize (closes Dec 31, 2026)

## Quick start (Colab)

1. In Codespaces, right-click `dist/Vesuvius_Ink3D_Phase0_L4.ipynb` → Download
   (the `.zip` bundle `dist/vesuvius_ink3d_colab_bundle.zip` contains the
   same notebook plus `src/`, the manifest, and this README).
2. In Colab: File → Upload notebook → select the downloaded `.ipynb`.
3. Runtime → Change runtime type → GPU (L4). Cell 1 aborts within a second
   on a CPU runtime (`REQUIRE_GPU = True`).
4. Run cells 1–7 in order. Outputs checkpoint privately to
   `MyDrive/Vesuvius_Ink3D_Checkpoints` (never shared publicly); the final
   bundle also triggers a browser download.

Cell map (exactly 7 pure-Python code cells, zero IPython magics):

| Cell | Role |
|---|---|
| 1 | GPU/disk/RAM guard + dependency install via `subprocess` |
| 2 | Private Drive mount (`[DRIVE OK]`), 180 s incremental syncer, resume |
| 3 | Unpack embedded code; run `eval_and_audit.py --audit` gate before any download |
| 4 | Anonymous S3 OME-Zarr slab streamer; ink-first slab scan; disjoint train/val boxes |
| 5 | Time-boxed training wave (`WAVE_MINUTES = 60`), bf16, cosine LR, Dice+BCE+focal |
| 6 | Held-out sliding-window validation, empty-crop + axis-permuted nulls, visual cards |
| 7 | `SUMMARY.md` + `SHA256SUMS` + `Vesuvius_Ink3D_Phase0_bundle.zip` to private Drive |

## Verified S3 data (probed live, Dec 10 2026)

`src/probe_vesuvius_s3.py` (stdlib-only, anonymous) generated
`docs/VERIFIED_S3_MANIFEST.json` (41,636 bytes) from the bucket
`s3://vesuvius-challenge-open-data/`. Headline verified paths:

| Scroll | Volume (canonical, non-fast) | Voxel | Level-0 shape (z,y,x) |
|---|---|---|---|
| PHerc0172 | `PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/` | 7.91 µm | 21000×6700×9100 |
| PHerc0814 | `PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/` | 9.362 µm | 19390×5784×5784 |
| PHerc1203 | `PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/` | 9.362 µm | 18977×6844×6844 |
| PHercParis4 | `PHercParis4/volumes/20260323153942-2.400um-0.2m-137keV-masked.zarr/` | 2.4 µm | 6625×8431×8431 |

Primary Phase-0 training pair (the only shape-aligned volumetric ink
array verified in the bucket at probe time):

- Volume: `PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/`
- Ink teacher: `PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/`
- Shapes verified identical at all 6 pyramid levels; Phase-0 trains at
  level 2 (effective voxel 9.6 µm, shape 18946×8174×8174), so a 96³ crop
  is 921.6 µm and 128³ is 1228.8 µm — both well under the 2500 µm limit.

### Honesty notes (what the probe actually found)

- **Fragments:** `PHercParis2Fr47` (Frag1) and `PHerc51Cr4Fr8` (Frag6)
  contain **only photos** in this bucket. Their CT data sits behind legacy
  volpkg URLs recorded in the manifest
  (`https://dl.ash2txt.org/fragments/Frag1/PHercParis2Fr47.volpkg/`,
  `.../Frag6/PHerc51Cr4Fr8.volpkg/`). No broken S3 keys are invented for
  them; fragment ground-truth training is Phase-1 work.
- **Labels:** the ink-3d array is a *teacher prediction* (v3 fullsup),
  not human ground truth. Phase-0 calibrates against it and labels every
  metric accordingly. Hugging Face `scrollprize` datasets probed live at
  build time listed only `scrollprize/profilometer` (surface topography),
  which is not a 3D ink label source.
- **Slab origins** in the manifest are geometric candidates inside the
  verified level shape only. Cell 4 scans the ink slab live and selects
  an ink-bearing slab before downloading CT bytes for that origin.

## Compliance guards (enforced in code, tested by the audit)

- **2.5 mm crop law:** `assert_crop_within_2p5mm` / the model's forward
  pass raise `AssertionError` when `max(crop) * voxel_um > 2500.0` on the
  actual input tensor (e.g. 128³ at 20 µm = 2560 µm is rejected; 128³ at
  7.91 µm = 1012.5 µm is accepted).
- **Spatial holdout law:** `assert_zero_overlap` raises if any train/val
  bounding boxes share a single voxel (optional guard-margin expansion).
  Cell 4 carves train/val boxes from opposite ends of the slab with a
  guard gap; Cell 6 re-verifies before inference.
- **No surface segmentation at inference:** `Ink3DNet` maps a raw 3D CT
  crop (+ internally computed structure-tensor channels) directly to a
  volumetric ink logit map of the same shape.
- **Negative controls:** empty-papyrus crop hallucination rate and an
  axis-rotated (90°) null Dice are always reported next to real metrics.

## Architecture (`src/`)

- `structure_tensor_3d.py` — 7-channel sheet-normal-aware features:
  raw, Gaussian-smoothed, planarity `(λ2−λ1)/(λ3+eps)` (ascending
  eigenvalues), fractional anisotropy, gradient magnitude, Laplacian,
  and z-local mean-subtracted intensity. Independent NumPy and Torch
  implementations; the Torch eigensolver is the closed-form
  trigonometric method, verified against `eigvalsh`.
- `model_ink3d.py` — `Ink3DNet`, a 3D residual UNet (default base 24 =
  10,751,761 parameters, inside the 4M–12M budget) with gradient
  checkpointing for bf16 training on a 24 GB L4.
- `eval_and_audit.py` — holdout law, dependency-free ROC-AUC / PR-AUC /
  Dice, sliding-window inference, visual cards with 1 mm / 1 cm scale
  bars, and the synthetic calibration audit.
- `probe_vesuvius_s3.py` — the live anonymous S3 probe described above.

## Local verification (Codespaces, CPU)

```bash
python3 src/probe_vesuvius_s3.py                 # rewrites docs/VERIFIED_S3_MANIFEST.json
python3 src/eval_and_audit.py --audit            # prints AUDIT PASS drift=0 (~5–8 s)
python3 scripts/build_colab_notebook.py          # rebuilds dist/ artifacts + self-audit
```

The audit plants letter-stroke ink on curved synthetic sheets and checks:
exact voxel alignment (drift 0); planarity peaks on sheets (on-sheet
0.107 vs far-background 0.0002 in the reference run); Torch vs NumPy
on-sheet channel correlation > 0.95; perfect-score AUC/Dice = 1.0 with the
axis-rotated null at 0.138; model forward/backward shapes; and negative
mutation controls (overlapping boxes and >2.5 mm crops must raise).

The builder additionally verifies the generated notebook independently:
exactly 7 code cells, every cell `ast.parse`-clean, zero `%`/`!`
characters anywhere, zero external clone strings, and embedded sources
byte-identical to `src/` (checked after generation, not just by the
builder's own assertions).

## Repository layout

```
dist/Vesuvius_Ink3D_Phase0_L4.ipynb        Colab notebook (upload this)
dist/vesuvius_ink3d_colab_bundle.zip       notebook + src + manifest + README
docs/VERIFIED_S3_MANIFEST.json             live-probed S3 ground truth
src/probe_vesuvius_s3.py
src/structure_tensor_3d.py
src/model_ink3d.py
src/eval_and_audit.py
scripts/build_colab_notebook.py
checkpoints/                               local audit artifacts (git-ignored)
```
