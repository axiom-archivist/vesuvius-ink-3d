"""Zero-trust spatial-holdout auditor + synthetic calibration audit.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Components:

* ``assert_zero_overlap`` -- geometric bounding-box holdout law.  Raises
  ``AssertionError`` if a train box and a validation box share even one
  voxel (optionally after expanding train boxes by a guard margin).
* Voxel metrics with no third-party statistics dependency: ROC-AUC by
  the Mann-Whitney rank identity (exact, tie-corrected), average
  precision (PR-AUC step form), Dice/F1 threshold sweep.
* ``render_visual_card`` -- 4-panel visual verification card: CT slice,
  label slice overlay, prediction slice at the same z, and prediction
  maximum-intensity projection, each with a physical 1 mm scale bar
  (plus a 1 cm bar when it fits) and a metadata header.
* ``sliding_window_predict`` -- overlap-blended volumetric inference
  with the same <= 2.5 mm crop guard enforced by the model.
* ``make_synthetic_papyrus`` + ``run_audit`` -- the built-in synthetic
  calibration test (``python3 eval_and_audit.py --audit``, CPU, seconds).
  It plants letter-stroke ink on curved synthetic sheets, verifies
  exact voxel alignment (drift == 0), verifies structure-tensor
  planarity peaks on the synthetic sheets, verifies the torch
  closed-form eigensolver against ``eigvalsh``, verifies Ink3DNet
  forward/backward shapes and the 2.5 mm guard, and runs negative
  mutation controls (overlapping boxes must raise; oversized crops
  must raise; permuted labels must score worse; flat volumes must give
  exactly zero planarity).  Prints ``AUDIT PASS drift=0`` on success.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np


# ---------------------------------------------------------------------------
# Spatial holdout law
# ---------------------------------------------------------------------------

def _overlap_len(a_lo, a_hi, b_lo, b_hi):
    return min(a_hi, b_hi) - max(a_lo, b_lo)


def boxes_overlap(box_a, box_b):
    """True if half-open boxes ((z0,z1),(y0,y1),(x0,x1)) share a voxel."""
    for axis in range(3):
        if _overlap_len(box_a[axis][0], box_a[axis][1], box_b[axis][0], box_b[axis][1]) <= 0:
            return False
    return True


def assert_zero_overlap(train_boxes, val_boxes, guard=0):
    """Raise AssertionError if any train/val box pair overlaps.

    Boxes are half-open ((z0,z1),(y0,y1),(x0,x1)) in global voxel
    coordinates of one volume.  ``guard`` expands every train box by
    that many voxels on each side before the check (use a guard of at
    least the crop size / 2 to keep receptive fields disjoint too).
    """
    for tb in train_boxes:
        expanded = tuple(
            (max(0, lo - guard), hi + guard) for (lo, hi) in tb
        )
        for vb in val_boxes:
            if boxes_overlap(expanded, vb):
                raise AssertionError(
                    "spatial holdout violated: train box " + str(tb)
                    + " (guard-expanded " + str(expanded) + ") overlaps val box "
                    + str(vb)
                )
    return True


# ---------------------------------------------------------------------------
# Voxel metrics (exact, dependency-free)
# ---------------------------------------------------------------------------

def _average_ranks(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape, dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    n = values.shape[0]
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # ranks are 1-based
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def roc_auc(label, score):
    """ROC-AUC via Mann-Whitney U with exact tie handling."""
    y = np.asarray(label).ravel().astype(bool)
    s = np.asarray(score, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    n_neg = int(y.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC undefined for single-class label")
    ranks = _average_ranks(s)
    auc = (ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def average_precision(label, score):
    """Average precision (step-form area under the PR curve)."""
    y = np.asarray(label).ravel().astype(bool)
    s = np.asarray(score, dtype=np.float64).ravel()
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(np.logical_not(y_sorted))
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("AP undefined with no positives")
    precision = tp / (tp + fp)
    # AP = sum over positive ranks of precision-at-that-rank / n_pos
    return float(precision[y_sorted].sum() / n_pos)


def dice_at_threshold(label, score, threshold):
    y = np.asarray(label).ravel().astype(bool)
    pred = np.asarray(score, dtype=np.float64).ravel() > threshold
    inter = int(np.logical_and(pred, y).sum())
    denom = int(pred.sum()) + int(y.sum())
    if denom == 0:
        return 1.0
    return float(2.0 * inter / denom)


def threshold_sweep(label, score, thresholds=None):
    if thresholds is None:
        thresholds = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    rows = []
    for thr in thresholds:
        rows.append({"threshold": float(thr), "dice": dice_at_threshold(label, score, float(thr))})
    best = max(rows, key=lambda r: r["dice"])
    return rows, best


def voxel_metrics(label, score):
    rows, best = threshold_sweep(label, score)
    return {
        "roc_auc": roc_auc(label, score),
        "pr_auc_average_precision": average_precision(label, score),
        "dice_at_0p5": dice_at_threshold(label, score, 0.5),
        "best_dice": best["dice"],
        "best_threshold": best["threshold"],
        "threshold_sweep": rows,
        "n_voxels": int(np.asarray(label).size),
        "n_positive": int(np.asarray(label).astype(bool).sum()),
    }


# ---------------------------------------------------------------------------
# Visual verification cards
# ---------------------------------------------------------------------------

def render_visual_card(volume, label, prob, voxel_um, out_path, title="", box=None):
    """Render 4 panels (CT slice, label overlay, prediction slice, prob MIP).

    The prediction panel at the same z as the label overlay makes
    slice-to-slice alignment visually auditable; the MIP panel shows the
    full volumetric prediction.  Every panel carries physical scale bars.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vol = np.asarray(volume, dtype=np.float32)
    lab = np.asarray(label)
    pr = np.asarray(prob, dtype=np.float32)
    if lab.any():
        z_idx = int(np.argmax(lab.reshape(lab.shape[0], -1).sum(axis=1)))
    else:
        z_idx = vol.shape[0] // 2
    ct_slice = vol[z_idx]
    lab_slice = lab[z_idx]
    prob_slice = pr[z_idx]
    prob_mip = pr.max(axis=0)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    panels = [
        (ct_slice, "gray", "CT slice z=" + str(z_idx)),
        (ct_slice, "gray", "Label slice z overlay"),
        (prob_slice, "inferno", "Prediction slice z=" + str(z_idx)),
        (prob_mip, "inferno", "Prediction MIP along z"),
    ]
    width_px = vol.shape[2]
    for ax, (img, cmap, panel_title) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(panel_title, fontsize=10)
        ax.axis("off")
        # Physical scale bars drawn in pixel (data) coordinates of imshow.
        row = img.shape[0] - 6
        px_1mm = 1000.0 / float(voxel_um)
        if px_1mm < width_px - 12:
            ax.plot([4, 4 + px_1mm], [row, row], color="red", linewidth=3)
            ax.text(4, row - 3, "1 mm", color="red", fontsize=9)
        px_1cm = 10000.0 / float(voxel_um)
        if px_1cm < width_px - 12:
            ax.plot([4, 4 + px_1cm], [row - 9, row - 9], color="cyan", linewidth=3)
            ax.text(4, row - 12, "1 cm", color="cyan", fontsize=9)
    overlay = np.ma.masked_where(np.logical_not(lab_slice.astype(bool)), lab_slice)
    axes[1].imshow(overlay, cmap="Reds", alpha=0.85, vmin=0, vmax=1)
    header = (
        "Vesuvius Ink3D visual card | voxel " + f"{voxel_um:.3f}" + " um | "
        + "crop " + f"{max(vol.shape) * voxel_um / 1000.0:.2f}" + " mm/side"
    )
    if box is not None:
        header = header + " | box " + str(box)
    if title:
        header = title + "\n" + header
    fig.suptitle(header, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Sliding-window volumetric inference
# ---------------------------------------------------------------------------

def _starts(length, crop, stride):
    if length <= crop:
        return [0]
    last = length - crop
    starts = list(range(0, last + 1, stride))
    if starts[-1] < last:
        starts.append(last)
    return starts


def sliding_window_predict(model, volume, device="cpu", crop=96, stride=48):
    """Overlap-blended prediction for a (D,H,W) float volume in [0,1].

    The model's own forward enforces max(crop)*voxel_um <= 2500 on every
    window.  Windows are uniform-weighted and averaged.  On CUDA the
    model call runs under bf16 autocast for faster L4 inference.
    """
    import torch

    vol = np.asarray(volume, dtype=np.float32)
    prob_sum = np.zeros(vol.shape, dtype=np.float32)
    weight_sum = np.zeros(vol.shape, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for z0 in _starts(vol.shape[0], crop, stride):
            for y0 in _starts(vol.shape[1], crop, stride):
                for x0 in _starts(vol.shape[2], crop, stride):
                    patch = vol[z0 : z0 + crop, y0 : y0 + crop, x0 : x0 + crop]
                    if patch.shape == (crop, crop, crop):
                        tensor = torch.from_numpy(patch)[None, None].to(device)
                    else:
                        padded = np.zeros((crop, crop, crop), dtype=np.float32)
                        padded[: patch.shape[0], : patch.shape[1], : patch.shape[2]] = patch
                        tensor = torch.from_numpy(padded)[None, None].to(device)
                    if str(device).startswith("cuda"):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(tensor)
                    else:
                        logits = model(tensor)
                    prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
                    prob = prob[: patch.shape[0], : patch.shape[1], : patch.shape[2]]
                    prob_sum[z0 : z0 + crop, y0 : y0 + crop, x0 : x0 + crop] += prob
                    weight_sum[z0 : z0 + crop, y0 : y0 + crop, x0 : x0 + crop] += 1.0
    return prob_sum / np.maximum(weight_sum, 1.0)


# ---------------------------------------------------------------------------
# Synthetic calibration papyrus
# ---------------------------------------------------------------------------

def synthetic_sheet_centers(shape):
    """z-center of two curved sheets as a function of (y, x)."""
    depth, height, width = shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    sheet1 = 12.0 + 3.0 * np.sin(yy / 8.0) + 1.5 * np.cos(xx / 10.0)
    sheet2 = sheet1 + 13.0
    return sheet1, sheet2


def synthetic_ink_mask(shape):
    """Deterministic letter-stroke-like ink mask on sheet 1 (y, x pattern)."""
    depth, height, width = shape
    sheet1, sheet2 = synthetic_sheet_centers(shape)
    zz, yy, xx = np.mgrid[0:depth, 0:height, 0:width].astype(np.float32)
    dist1 = np.abs(zz - sheet1[None, :, :])
    pattern = (
        np.sin(yy / 2.3)
        + np.sin(xx / 4.1 + 1.0)
        + 0.6 * np.sin((xx - yy) / 3.0)
    )
    band = dist1 < 2.0
    ink = np.logical_and(band, pattern > 1.25)
    return ink.astype(np.uint8), dist1, np.minimum(dist1, np.abs(zz - sheet2[None, :, :]))


def make_synthetic_papyrus(shape=(40, 56, 56), seed=0):
    """Curved two-sheet volume with planted ink strokes + flat background.

    Sheets carry an in-plane intensity pattern (gradients spread over the
    two tangent directions), so structure-tensor planarity
    (lambda2 - lambda1) / (lambda3 + eps) peaks on the sheets.  Outside
    the sheet bands the intensity is exactly constant.
    """
    shape = tuple(shape)
    depth, height, width = shape
    zz, yy, xx = np.mgrid[0:depth, 0:height, 0:width].astype(np.float32)
    sheet1, sheet2 = synthetic_sheet_centers(shape)
    dist = np.minimum(
        np.abs(zz - sheet1[None, :, :]), np.abs(zz - sheet2[None, :, :])
    )
    band = np.exp(-(dist ** 2) / (2.0 * 1.6 ** 2)).astype(np.float32)
    band[dist > 6.0] = 0.0
    in_plane = (
        0.55
        + 0.30 * np.sin(xx / 2.7) * np.sin(yy / 3.1)
        + 0.15 * np.sin((xx + yy) / 5.0)
    )
    volume = (0.18 + band * in_plane).astype(np.float32)
    label, dist1, _ = synthetic_ink_mask(shape)
    volume[label.astype(bool)] = 0.97
    sheet_mask = dist < 2.5
    info = {
        "shape": shape,
        "dist_to_sheet": dist,
        "sheet_mask": sheet_mask,
        "seed": seed,
    }
    return np.clip(volume, 0.0, 1.0).astype(np.float32), label, info


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def _expect_assertion(fn, label):
    try:
        fn()
    except AssertionError:
        print("  [negative control OK] " + label + " raised AssertionError")
        return True
    raise AssertionError("negative control FAILED (no raise): " + label)


def run_audit(visual_out=None):
    import time

    t0 = time.time()
    print("=== Vesuvius Ink3D synthetic calibration audit ===")
    drift_total = 0

    volume, label, info = make_synthetic_papyrus()
    print("[1] synthetic papyrus shape=" + str(volume.shape)
          + " ink voxels=" + str(int(label.sum())))

    # 1) Exact voxel alignment: recompute the ink mask from coordinates.
    expected_label, _, _ = synthetic_ink_mask(volume.shape)
    drift = int(np.abs(expected_label.astype(int) - label.astype(int)).sum())
    drift_total += drift
    assert drift == 0, "label drift " + str(drift)
    print("    coordinate alignment drift=" + str(drift))

    # 2) Structure-tensor planarity peaks on sheets (NumPy path).
    from structure_tensor_3d import structure_tensor_features_numpy

    feats = structure_tensor_features_numpy(volume)
    planarity = feats[2]
    on_sheet = info["dist_to_sheet"] < 2.5
    far_bg = info["dist_to_sheet"] > 8.0
    p_on = float(planarity[on_sheet].mean())
    p_off = float(planarity[far_bg].mean())
    print("    planarity on-sheet=" + f"{p_on:.4f}" + " far-background=" + f"{p_off:.4f}")
    assert p_on > p_off + 0.05, "planarity does not peak on synthetic sheets"

    # Flat-volume control, BOTH implementations: planarity (ch2) and
    # fractional anisotropy (ch3) must be exactly near-zero on a constant
    # volume (regression test for the clamped-p flat/air anisotropy bug).
    flat_feats = structure_tensor_features_numpy(np.full((12, 12, 12), 0.4, dtype=np.float32))
    for ch, ch_name in ((2, "planarity"), (3, "fractional_anisotropy")):
        flat_max = float(np.abs(flat_feats[ch]).max())
        assert flat_max < 1e-5, "numpy flat " + ch_name + " not zero: " + str(flat_max)
        print("    numpy flat-volume " + ch_name + " max=" + f"{flat_max:.2e}")

    # 3) Torch eigensolver + torch/ST agreement on-sheet.
    import torch
    from structure_tensor_3d import (
        structure_tensor_features_torch,
        symmetric_eigenvalues_3x3_torch,
    )

    rng = np.random.default_rng(0)
    mats = rng.standard_normal((256, 3, 3))
    mats = mats + mats.transpose(0, 2, 1)
    true_ev = np.linalg.eigvalsh(mats)
    mt = torch.tensor(mats)
    pred_ev = torch.stack(
        symmetric_eigenvalues_3x3_torch(
            mt[:, 0, 0], mt[:, 0, 1], mt[:, 0, 2],
            mt[:, 1, 1], mt[:, 1, 2], mt[:, 2, 2],
        ),
        dim=1,
    ).numpy()
    eig_err = float(np.abs(pred_ev - true_ev).max())
    assert eig_err < 1e-4, "closed-form eigensolver drift " + str(eig_err)
    print("    torch eigensolver max err vs eigvalsh = " + f"{eig_err:.2e}")

    flat_torch = structure_tensor_features_torch(
        torch.full((1, 1, 12, 12, 12), 0.4)
    ).numpy()[0]
    for ch, ch_name in ((2, "planarity"), (3, "fractional_anisotropy")):
        flat_t_max = float(np.abs(flat_torch[ch]).max())
        assert flat_t_max < 1e-5, "torch flat " + ch_name + " not zero: " + str(flat_t_max)
        print("    torch flat-volume " + ch_name + " max=" + f"{flat_t_max:.2e} (must be ~0)")

    torch_feats = structure_tensor_features_torch(torch.tensor(volume)[None, None]).numpy()[0]
    for ch, name in ((2, "planarity"), (4, "gradient_magnitude")):
        a = feats[ch][on_sheet].ravel()
        b = torch_feats[ch][on_sheet].ravel()
        corr = float(np.corrcoef(a, b)[0, 1])
        print("    torch/numpy on-sheet corr " + name + " = " + f"{corr:.4f}")
        assert corr > 0.9, name + " torch/numpy disagreement"

    # 4) Metrics sanity + axis-permuted null control.
    perfect = label.astype(np.float32)
    m = voxel_metrics(label, perfect)
    assert abs(m["roc_auc"] - 1.0) < 1e-9 and abs(m["dice_at_0p5"] - 1.0) < 1e-9
    permuted = np.rot90(label, k=1, axes=(1, 2))
    dice_perm = dice_at_threshold(label, permuted.astype(np.float32), 0.5)
    print("    perfect-score AUC/Dice = 1.0; axis-rotated null Dice = " + f"{dice_perm:.4f}")
    assert dice_perm < 0.9, "permuted-label null should score far below aligned"

    # 5) Model shapes, parameter budget, backward pass.
    from model_ink3d import Ink3DNet, assert_crop_within_2p5mm

    model = Ink3DNet()
    n_params = model.count_parameters()
    print("    Ink3DNet default parameters = " + str(n_params))
    assert 4_000_000 <= n_params <= 12_000_000, "parameter count out of 4M-12M budget"

    small = Ink3DNet(base=16, voxel_um=9.6)
    small.train()
    x = torch.rand(1, 1, 32, 32, 32)
    logits = small(x)
    assert tuple(logits.shape) == (1, 1, 32, 32, 32), "logit shape mismatch"
    loss = logits.mean()
    loss.backward()
    any_grad = any(p.grad is not None for p in small.parameters() if p.requires_grad)
    assert any_grad, "no gradients reached parameters"
    print("    Ink3DNet forward/backward 32^3 OK, logits " + str(tuple(logits.shape)))

    # 6) Negative mutation controls.
    print("[2] negative mutation controls")
    _expect_assertion(
        lambda: assert_zero_overlap(
            [((0, 10), (0, 10), (0, 10))], [((5, 15), (0, 10), (0, 10))]
        ),
        "overlapping train/val boxes",
    )
    assert assert_zero_overlap(
        [((0, 10), (0, 10), (0, 10))], [((10, 20), (0, 10), (0, 10))]
    )
    print("    [control OK] adjacent disjoint boxes accepted")
    _expect_assertion(
        lambda: assert_crop_within_2p5mm((128, 128, 128), 20.0),
        "128 voxels at 20 um = 2560 um crop",
    )
    guard_model = Ink3DNet(base=8, voxel_um=20.0)
    guard_model.eval()
    _expect_assertion(
        lambda: guard_model(torch.rand(1, 1, 128, 128, 128)),
        "model forward with crop over 2.5 mm",
    )
    ok_um = assert_crop_within_2p5mm((128, 128, 128), 7.91)
    print("    [control OK] 128 voxels at 7.91 um = " + f"{ok_um:.1f}" + " um accepted")

    # 7) Sliding-window smoke test on a sub-volume.
    sub = volume[:32, :32, :32]
    sub_label = label[:32, :32, :32]
    tiny = Ink3DNet(base=8, voxel_um=9.6)
    prob = sliding_window_predict(tiny, sub, device="cpu", crop=16, stride=8)
    assert prob.shape == sub.shape and float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
    _ = sub_label
    print("    sliding-window predict shape/range OK")

    # 8) Visual card smoke test.
    if visual_out is None:
        visual_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints", "audit_visual_card.png")
    os.makedirs(os.path.dirname(os.path.abspath(visual_out)), exist_ok=True)
    render_visual_card(
        volume, label, perfect, 9.6, visual_out,
        title="synthetic audit card", box=((0, 40), (0, 56), (0, 56)),
    )
    size = os.path.getsize(visual_out)
    assert size > 10000, "visual card suspiciously small"
    print("    visual card written: " + str(visual_out) + " (" + str(size) + " bytes)")

    elapsed = time.time() - t0
    print("audit elapsed seconds = " + f"{elapsed:.1f}")
    assert drift_total == 0
    print("AUDIT PASS drift=0")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="run synthetic calibration audit")
    parser.add_argument("--visual", default=None, help="output PNG for the audit visual card")
    args = parser.parse_args()
    if args.audit:
        run_audit(visual_out=args.visual)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
