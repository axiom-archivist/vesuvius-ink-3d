"""Zero-trust spatial-holdout auditor, clustered metrics, and calibration audit.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Components:

* ``assert_zero_overlap`` -- geometric bounding-box holdout law.  Raises
  ``AssertionError`` if a train box and a validation box share even one
  voxel (optionally after expanding train boxes by a guard margin).
* Voxel metrics with no third-party statistics dependency: ROC-AUC by
  the Mann-Whitney rank identity (exact, tie-corrected), average
  precision (PR-AUC step form), Dice/F1 threshold sweep.
* ``scribble_bootstrap_ci`` -- paired, scribble-clustered 95 percent
  bootstrap confidence intervals for ROC-AUC and PR-AUC.  Resampling
  whole scribbles (not voxels) avoids voxel pseudoreplication.
* ``stratified_fpr`` -- per-negative-class false-positive rate audit for
  no_ink, verso, verso_fibre, and air scribbles.
* ``stratified_fpr_calibrated`` -- the same audit at both the fixed 0.5
  operating point and a supplied calibrated threshold (for example the
  validation-sweep ``best_threshold``), so calibration error is separated
  from ranking error.
* ``papyrus_only_metrics`` -- exact ROC-AUC, PR-AUC, Dice and paired
  scribble-clustered 95 percent CIs after dropping every ``air`` voxel,
  exposing a papyrus-versus-air shortcut in an all-class score.
* ``tile_seam_discontinuity`` -- direct tile-seam measurement on a
  predicted 3D volume: mean absolute one-voxel gradient across tile
  boundary planes divided by the interior-plane gradient.
* ``render_visual_card`` -- 4-panel visual verification card: CT slice,
  label slice overlay, prediction slice at the same z, and a thin-slab
  prediction maximum-intensity projection (17 slices centred on z), each
  with a physical scale bar chosen to fit inside the panel, and a header
  that separates the model crop size from the display slab size.
* ``sliding_window_predict`` -- overlap-blended volumetric inference
  with a separable 3D Hann weight window (default) or the legacy uniform
  blend, and the same <= 2.5 mm crop guard enforced by the model.
* ``constant_crop_border_stats`` -- direct constant-volume border-glow
  measurement used to prove the replicate-padding fix.
* ``make_synthetic_papyrus`` + ``run_audit`` -- the built-in synthetic
  calibration test (``python3 eval_and_audit.py --audit``, CPU, seconds).
  It plants letter-stroke ink on curved synthetic sheets, verifies exact
  voxel alignment (drift == 0), verifies structure-tensor planarity peaks
  on the synthetic sheets, verifies the torch closed-form eigensolver
  against ``eigvalsh``, verifies Ink3DNet forward/backward shapes and the
  2.5 mm guard, runs negative mutation controls, and adds the mandatory
  constant-volume spatial-invariance and masked-scribble-loss tests.
  Prints ``AUDIT PASS drift=0`` on success.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

NEGATIVE_SCRIBBLE_CLASSES = ("no_ink", "verso", "verso_fibre", "air")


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


def scribble_bootstrap_ci(y_true, y_score, scribble_ids, n_boot=200, seed=42):
    """Cluster bootstrap 95 percent CIs for ROC-AUC and PR-AUC.

    Whole scribbles are resampled with replacement (paired resampling:
    the same cluster draw is used for both metrics), which respects the
    dependence between voxels of one stroke and avoids voxel-level
    pseudoreplication.  Resamples containing a single class are skipped
    and counted.
    """
    y = np.asarray(y_true).ravel().astype(bool)
    s = np.asarray(y_score, dtype=np.float64).ravel()
    ids = np.asarray(scribble_ids, dtype=str).ravel()
    if not (y.shape[0] == s.shape[0] == ids.shape[0]):
        raise ValueError("y_true, y_score and scribble_ids must have equal length")
    if y.shape[0] == 0:
        raise ValueError("cannot bootstrap an empty label vector")
    uniq, inv = np.unique(ids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    boundaries = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    clusters = [order[boundaries[i] : boundaries[i + 1]] for i in range(len(uniq))]
    point_auc = roc_auc(y, s)
    point_ap = average_precision(y, s)
    rng = np.random.default_rng(int(seed))
    aucs = []
    aps = []
    skipped = 0
    for _ in range(int(n_boot)):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([clusters[int(j)] for j in pick])
        yy = y[idx]
        n_pos = int(yy.sum())
        if n_pos == 0 or n_pos == int(yy.shape[0]):
            skipped += 1
            continue
        ss = s[idx]
        aucs.append(roc_auc(yy, ss))
        aps.append(average_precision(yy, ss))
    if len(aucs) == 0:
        return {
            "roc_auc": point_auc,
            "pr_auc_average_precision": point_ap,
            "roc_auc_ci95": [float("nan"), float("nan")],
            "pr_auc_ci95": [float("nan"), float("nan")],
            "n_boot": int(n_boot),
            "n_boot_valid": 0,
            "n_boot_skipped": skipped,
            "n_scribble_clusters": int(len(uniq)),
        }
    return {
        "roc_auc": point_auc,
        "pr_auc_average_precision": point_ap,
        "roc_auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "pr_auc_ci95": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
        "n_boot": int(n_boot),
        "n_boot_valid": int(len(aucs)),
        "n_boot_skipped": int(skipped),
        "n_scribble_clusters": int(len(uniq)),
    }


def stratified_fpr(labels_str, probs, threshold=0.5):
    """Mean probability and FPR per negative scribble class.

    ``labels_str`` holds the human label string of every scored voxel
    (ink, no_ink, verso, verso_fibre, air).  FPR is the fraction of that
    class with predicted probability strictly above ``threshold``.
    Classes absent from the evaluated split are reported with n == 0 and
    null statistics rather than silently dropped.
    """
    labels = np.asarray(labels_str, dtype=str).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    if labels.shape[0] != p.shape[0]:
        raise ValueError("labels_str and probs must have equal length")
    out = {}
    for cls in NEGATIVE_SCRIBBLE_CLASSES:
        mask = labels == cls
        n = int(mask.sum())
        if n == 0:
            out[cls] = {"n": 0, "mean_prob": None, "fpr": None, "threshold": float(threshold)}
            continue
        sel = p[mask]
        out[cls] = {
            "n": n,
            "mean_prob": float(sel.mean()),
            "fpr": float((sel > float(threshold)).mean()),
            "threshold": float(threshold),
        }
    return out


def stratified_fpr_calibrated(labels_str, probs, thresholds=(0.5,)):
    """Stratified FPR at 0.5 and at a supplied calibrated threshold.

    Reports every requested operating point, always including 0.5 first.
    The second threshold (when supplied) is treated as the calibrated
    operating point, which makes the calibration-versus-ranking split
    explicit: a high FPR at 0.5 with a low FPR at ``best_threshold`` is a
    calibration error, while a high FPR at both is a ranking error.
    """
    labels = np.asarray(labels_str, dtype=str).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    if labels.shape[0] != p.shape[0]:
        raise ValueError("labels_str and probs must have equal length")
    requested = []
    for value in thresholds:
        value = float(value)
        if not np.isfinite(value):
            continue
        if not any(abs(value - existing) < 1.0e-12 for existing in requested):
            requested.append(value)
    if not any(abs(value - 0.5) < 1.0e-12 for value in requested):
        requested.insert(0, 0.5)
    else:
        requested = [0.5] + [value for value in requested if abs(value - 0.5) >= 1.0e-12]
    by_threshold = {}
    for value in requested:
        by_threshold[f"{value:.3f}"] = stratified_fpr(labels, p, threshold=value)
    calibrated = requested[1] if len(requested) > 1 else 0.5
    at_0p5 = by_threshold["0.500"]
    at_calibrated = by_threshold[f"{calibrated:.3f}"]
    delta = {}
    for cls in NEGATIVE_SCRIBBLE_CLASSES:
        fpr_0p5 = at_0p5[cls]["fpr"]
        fpr_cal = at_calibrated[cls]["fpr"]
        delta[cls] = (
            None if fpr_0p5 is None or fpr_cal is None else float(fpr_cal - fpr_0p5)
        )
    return {
        "thresholds": requested,
        "calibrated_threshold": float(calibrated),
        "by_threshold": by_threshold,
        "at_0p5": at_0p5,
        "at_calibrated": at_calibrated,
        "fpr_delta_calibrated_minus_0p5": delta,
        "negative_classes": list(NEGATIVE_SCRIBBLE_CLASSES),
    }


PAPYRUS_NEGATIVE_CLASSES = ("no_ink", "verso", "verso_fibre")
AIR_LABEL = "air"


def papyrus_only_metrics(
    y_true, y_score, label_strings, scribble_ids, n_boot=200, seed=42
):
    """Metrics on papyrus voxels only, with every ``air`` label removed.

    The deep supervision checkpoint treats air as a negative class, so an
    all-class score can look excellent by learning a papyrus-versus-air
    shortcut.  This function drops every voxel whose human label string is
    ``air`` and scores only ``ink`` versus ``no_ink`` / ``verso`` /
    ``verso_fibre``, with paired scribble-clustered 95 percent bootstrap
    CIs.  It is the direct Phase-1 PHerc1667 shortcut control.
    """
    y = np.asarray(y_true).ravel().astype(bool)
    s = np.asarray(y_score, dtype=np.float64).ravel()
    labels = np.asarray(label_strings, dtype=str).ravel()
    ids = np.asarray(scribble_ids, dtype=str).ravel()
    if not (y.shape[0] == s.shape[0] == labels.shape[0] == ids.shape[0]):
        raise ValueError("y_true, y_score, label_strings and scribble_ids must share length")
    keep = labels != AIR_LABEL
    n_air_excluded = int(np.logical_not(keep).sum())
    y_p = y[keep]
    s_p = s[keep]
    labels_p = labels[keep]
    ids_p = ids[keep]
    unexpected = sorted(
        set(labels_p.tolist())
        - set(PAPYRUS_NEGATIVE_CLASSES)
        - {"ink"}
    )
    if unexpected:
        raise ValueError("unexpected papyrus labels: " + str(unexpected))
    if y_p.shape[0] == 0:
        raise ValueError("no papyrus voxels remain after excluding air")
    metrics = voxel_metrics(y_p, s_p)
    ci = scribble_bootstrap_ci(y_p, s_p, ids_p, n_boot=n_boot, seed=seed)
    metrics.update(
        {
            "scope": "papyrus_only_air_excluded",
            "air_label_excluded": AIR_LABEL,
            "n_air_excluded": n_air_excluded,
            "n_voxels": int(y_p.shape[0]),
            "n_positive": int(y_p.sum()),
            "n_negative": int(y_p.shape[0] - y_p.sum()),
            "n_scribble_clusters": int(np.unique(ids_p).shape[0]),
            "roc_auc_ci95": ci["roc_auc_ci95"],
            "pr_auc_ci95": ci["pr_auc_ci95"],
            "n_boot": ci["n_boot"],
            "n_boot_valid": ci["n_boot_valid"],
            "n_boot_skipped": ci["n_boot_skipped"],
            "label_strings_present": sorted(set(labels_p.tolist())),
        }
    )
    return metrics



# ---------------------------------------------------------------------------
# Visual verification cards
# ---------------------------------------------------------------------------

SCALE_BAR_CHOICES = (
    ("1 cm", 10000.0),
    ("1 mm", 1000.0),
    ("0.5 mm", 500.0),
    ("0.25 mm", 250.0),
    ("0.1 mm", 100.0),
)


def choose_scale_bar(width_px, voxel_um, margin_px=16.0, min_px=4.0):
    """Largest crisp physical bar that fits inside ``width_px - margin_px``.

    Returns ``(label, pixel_length)`` or ``None``.  The bar is never
    allowed to extend into an empty margin: the old Phase-1 card widened
    the axes past the image to force a 1 mm bar into white space, which
    detached the bar from the image.  This helper instead shrinks the bar
    label until it fits comfortably over the image itself.
    """
    width_px = float(width_px)
    voxel_um = float(voxel_um)
    if width_px <= 0.0 or voxel_um <= 0.0:
        raise ValueError("width_px and voxel_um must be positive")
    limit = width_px - float(margin_px)
    for label, nanometres in SCALE_BAR_CHOICES:
        length_px = float(nanometres) / voxel_um
        if min_px <= length_px <= limit:
            return label, length_px
    return None


def _draw_scale_bar(ax, img, voxel_um, color="red"):
    chosen = choose_scale_bar(img.shape[1], voxel_um)
    if chosen is None:
        return None
    label, length_px = chosen
    row = float(img.shape[0]) - 6.0
    ax.plot([4.0, 4.0 + length_px], [row, row], color=color, linewidth=3)
    ax.text(4.0, row - 3.0, label, color=color, fontsize=9)
    return chosen


def render_visual_card(
    volume,
    label,
    prob,
    voxel_um,
    out_path,
    title="",
    box=None,
    model_crop=96,
):
    """Render 4 panels (CT slice, label overlay, prediction slice, thin MIP).

    Panel 4 is a thin-slab maximum-intensity projection over
    ``z_idx - 8 : z_idx + 9`` (17 slices), not a projection through the
    whole volume, so individual strokes stay crisp.  The header always
    states the model crop in millimetres per side separately from the
    display slab size; the display slab is never mislabelled as a model
    crop.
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
    z_lo = max(0, z_idx - 8)
    z_hi = min(pr.shape[0], z_idx + 9)
    prob_mip = pr[z_lo:z_hi].max(axis=0)
    n_mip = int(z_hi - z_lo)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    panels = [
        (ct_slice, "gray", "CT slice z=" + str(z_idx)),
        (ct_slice, "gray", "Human scribble label overlay z=" + str(z_idx)),
        (prob_slice, "inferno", "Prediction slice z=" + str(z_idx)),
        (
            prob_mip,
            "inferno",
            "Thin-slab MIP z=[" + str(z_lo) + "," + str(z_hi) + ") ("
            + str(n_mip) + " slices)",
        ),
    ]
    width_px = vol.shape[2]
    for ax, (img, cmap, panel_title) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_xlim(-4.0, float(width_px) - 4.0)
        ax.set_title(panel_title, fontsize=10)
        ax.axis("off")
        _draw_scale_bar(ax, img, voxel_um)
    overlay = np.ma.masked_where(np.logical_not(lab_slice.astype(bool)), lab_slice)
    axes[1].imshow(overlay, cmap="Reds", alpha=0.85, vmin=0, vmax=1)
    model_mm = float(model_crop) * float(voxel_um) / 1000.0
    display_mm = float(max(vol.shape)) * float(voxel_um) / 1000.0
    header = (
        "Vesuvius Ink3D visual card | voxel " + f"{voxel_um:.3f}" + " um | "
        + "model crop " + str(int(model_crop)) + "^3 = " + f"{model_mm:.2f}"
        + " mm/side (<= 2.5 mm) | display slab " + "x".join(str(int(v)) for v in vol.shape)
        + " = " + f"{display_mm:.2f}" + " mm/side"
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


def render_border_glow_card(
    prob_before,
    prob_after,
    voxel_um,
    out_path,
    title="",
    label_before="zeros padding (legacy)",
    label_after="replicate padding (fix)",
    suptitle_prefix="Constant-volume border-glow control",
    input_crop=None,
):
    """Two-panel before/after card for the constant-crop border-glow fix.

    The colorbar uses a dedicated axes on the right instead of
    ``fig.colorbar(..., ax=axes)``.  Sharing an axes list lets the
    colorbar steal width from the right-hand panel after
    ``tight_layout()``; an explicit ``fig.add_axes`` slot keeps both
    panels exactly the same size.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    before = np.asarray(prob_before, dtype=np.float32)
    after = np.asarray(prob_after, dtype=np.float32)
    z_before = before.shape[0] // 2
    z_after = after.shape[0] // 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, img, name in (
        (axes[0], before[z_before], label_before),
        (axes[1], after[z_after], label_after),
    ):
        im = ax.imshow(img, cmap="inferno", vmin=0.0, vmax=1.0)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
        _draw_scale_bar(ax, img, voxel_um)
    side_mm = before.shape[0] * float(voxel_um) / 1000.0
    if input_crop is None:
        input_note = "input readout " + str(int(before.shape[0])) + "^3"
    else:
        input_note = "model input " + str(int(input_crop)) + "^3"
    header = (
        suptitle_prefix + " | " + input_note
        + " | readout " + str(int(before.shape[0])) + "^3 = " + f"{side_mm:.2f}" + " mm/side | "
        + "before range " + f"{float(before.max() - before.min()):.3e}"
        + " vs after range " + f"{float(after.max() - after.min()):.3e}"
    )
    if title:
        header = title + "\n" + header
    fig.suptitle(header, fontsize=10)
    fig.subplots_adjust(left=0.04, right=0.88, bottom=0.06, top=0.84, wspace=0.06)
    cbar_ax = fig.add_axes([0.90, 0.14, 0.02, 0.68])
    fig.colorbar(im, cax=cbar_ax, label="ink probability")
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


def hann_window_3d(crop, floor=0.05):
    """Separable 3D raised-cosine Hann window, floored to avoid zero weights."""
    one = np.hanning(int(crop)).astype(np.float32)
    win = one[:, None, None] * one[None, :, None] * one[None, None, :]
    return np.maximum(win, float(floor)).astype(np.float32)


def tile_seam_discontinuity(prob_volume, crop, stride):
    """Measure tile-boundary seams directly on a predicted 3D volume.

    For each axis the one-voxel absolute gradient profile is split into
    planes that coincide with a tile start or tile end and interior
    planes (global-volume edge planes are ignored to avoid padding
    effects).  ``seam_ratio`` is the mean boundary-plane gradient divided
    by the mean interior-plane gradient.  A seam-free prediction should
    have ``seam_ratio`` close to 1; a hard uniform blend typically shows
    a ratio well above 1 at the same tile geometry.
    """
    vol = np.asarray(prob_volume, dtype=np.float32)
    crop = int(crop)
    stride = int(stride)
    if vol.ndim != 3:
        raise ValueError("prob_volume must be a 3D array, got " + str(vol.shape))
    if crop < 2:
        raise ValueError("crop must be at least 2, got " + str(crop))
    if stride < 1:
        raise ValueError("stride must be positive, got " + str(stride))
    boundary_values = []
    interior_values = []
    per_axis = {}
    for axis in range(3):
        length = int(vol.shape[axis])
        starts = _starts(length, crop, stride)
        boundaries = set()
        for start in starts:
            if start > 0:
                boundaries.add(int(start) - 1)
            end = int(start) + crop
            if end < length:
                boundaries.add(int(end) - 1)
        grad = np.abs(np.diff(vol, axis=axis))
        profile = grad.mean(axis=tuple(index for index in range(3) if index != axis))
        keep_interior = [
            index
            for index in range(profile.shape[0])
            if index not in boundaries and index != 0 and index != profile.shape[0] - 1
        ]
        boundary_indices = sorted(boundaries)
        if boundary_indices:
            boundary_values.extend(profile[boundary_indices].tolist())
        if keep_interior:
            interior_values.extend(profile[keep_interior].tolist())
        per_axis["zyx"[axis]] = {
            "tile_starts": [int(value) for value in starts],
            "boundary_planes": boundary_indices,
            "n_boundary_planes": len(boundary_indices),
            "n_interior_planes": len(keep_interior),
            "boundary_grad": (
                float(np.mean(profile[boundary_indices])) if boundary_indices else None
            ),
            "interior_grad": (
                float(np.mean(profile[keep_interior])) if keep_interior else None
            ),
        }
    boundary_grad = float(np.mean(boundary_values)) if boundary_values else None
    interior_grad = float(np.mean(interior_values)) if interior_values else None
    seam_ratio = (
        None
        if boundary_grad is None or interior_grad is None or interior_grad <= 0.0
        else float(boundary_grad / interior_grad)
    )
    return {
        "shape": [int(value) for value in vol.shape],
        "crop": crop,
        "stride": stride,
        "boundary_grad": boundary_grad,
        "interior_grad": interior_grad,
        "seam_ratio": seam_ratio,
        "n_boundary_planes_total": int(len(boundary_values)),
        "n_interior_planes_total": int(len(interior_values)),
        "per_axis": per_axis,
    }


def sliding_window_predict(
    model,
    volume,
    device="cpu",
    crop=96,
    stride=48,
    blend="hann",
):
    """Overlap-blended prediction for a (D,H,W) float volume in [0,1].

    ``blend="hann"`` uses a separable 3D raised-cosine Hann weight window
    floored at 0.05, which suppresses tile-boundary seams.  ``blend``
    can be ``"uniform"`` for the legacy Arm 1 baseline comparison.

    The model's own forward enforces max(crop) * voxel_um <= 2500 on every
    window.  Windows are edge-padded and weighted; on CUDA the model call
    runs under bf16 autocast for faster L4 inference.
    """
    import torch

    if blend not in ("hann", "uniform"):
        raise ValueError("blend must be 'hann' or 'uniform'")
    vol = np.asarray(volume, dtype=np.float32)
    prob_sum = np.zeros(vol.shape, dtype=np.float32)
    weight_sum = np.zeros(vol.shape, dtype=np.float32)
    if blend == "hann":
        window = hann_window_3d(crop)
    else:
        window = np.ones((crop, crop, crop), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for z0 in _starts(vol.shape[0], crop, stride):
            for y0 in _starts(vol.shape[1], crop, stride):
                for x0 in _starts(vol.shape[2], crop, stride):
                    patch = vol[z0 : z0 + crop, y0 : y0 + crop, x0 : x0 + crop]
                    shape = patch.shape
                    if shape == (crop, crop, crop):
                        padded = patch
                    else:
                        pads = (
                            (0, crop - shape[0]),
                            (0, crop - shape[1]),
                            (0, crop - shape[2]),
                        )
                        padded = np.pad(patch, pads, mode="edge")
                    tensor = torch.from_numpy(np.ascontiguousarray(padded))[None, None].to(device)
                    if str(device).startswith("cuda"):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(tensor)
                    else:
                        logits = model(tensor)
                    prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
                    prob = prob[: shape[0], : shape[1], : shape[2]]
                    weight = window[: shape[0], : shape[1], : shape[2]]
                    prob_sum[z0 : z0 + shape[0], y0 : y0 + shape[1], x0 : x0 + shape[2]] += prob * weight
                    weight_sum[z0 : z0 + shape[0], y0 : y0 + shape[1], x0 : x0 + shape[2]] += weight
    return prob_sum / np.maximum(weight_sum, 1e-6).astype(np.float32)


def constant_crop_border_stats(model, value=0.5, crop=32, device="cpu"):
    """Run a constant-valued cube and quantify border glow directly.

    Returns the output range, border and centre means, the border glow
    (border mean minus centre mean), and the fraction of border voxels
    above the 0.5 ink threshold.  A replicate-padded model should return
    an approximately constant map; a zero-padded model glows at the border.
    """
    import torch

    crop = int(crop)
    tensor = torch.full((1, 1, crop, crop, crop), float(value), dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
    shell = max(1, crop // 8)
    border = np.zeros(prob.shape, dtype=bool)
    border[:shell, :, :] = True
    border[-shell:, :, :] = True
    border[:, :shell, :] = True
    border[:, -shell:, :] = True
    border[:, :, :shell] = True
    border[:, :, -shell:] = True
    center = np.zeros(prob.shape, dtype=bool)
    c0 = crop // 4
    c1 = crop - crop // 4
    center[c0:c1, c0:c1, c0:c1] = True
    border_vals = prob[border]
    center_vals = prob[center]
    return {
        "crop": crop,
        "value": float(value),
        "output_max_minus_min": float(prob.max() - prob.min()),
        "border_mean": float(border_vals.mean()),
        "center_mean": float(center_vals.mean()),
        "border_glow": float(border_vals.mean() - center_vals.mean()),
        "border_frac_over_0p5": float((border_vals > 0.5).mean()),
        "center_frac_over_0p5": float((center_vals > 0.5).mean()),
        "border_std": float(border_vals.std()),
        "center_std": float(center_vals.std()),
    }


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
    """Curved two-sheet volume with planted ink strokes plus flat background."""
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


def _masked_loss_checks():
    """Mandatory masked-scribble-loss gradient and invariance checks."""
    import torch
    from model_ink3d import masked_scribble_loss

    torch.manual_seed(0)
    logits = torch.randn(1, 1, 8, 8, 8, requires_grad=True)
    target = torch.rand(1, 1, 8, 8, 8)
    valid = (torch.rand(1, 1, 8, 8, 8) > 0.5).float()
    loss = masked_scribble_loss(logits, target, valid, pos_weight=2.0)
    loss.backward()
    assert bool(torch.isfinite(loss)), "masked loss is not finite"
    assert logits.grad is not None, "masked loss produced no gradient"
    assert bool(torch.isfinite(logits.grad).all()), "masked loss gradient is not finite"
    base = float(loss.detach())
    target_perturbed = target.clone()
    target_perturbed[valid <= 0.5] = 1.0e6
    logits2 = logits.detach().clone().requires_grad_(True)
    loss2 = masked_scribble_loss(logits2, target_perturbed, valid, pos_weight=2.0)
    delta = abs(float(loss2.detach()) - base)
    assert delta < 1e-6, "masked loss leaks unlabelled target values, delta " + str(delta)
    logits3 = logits.detach().clone().requires_grad_(True)
    empty = torch.zeros_like(valid)
    loss_empty = masked_scribble_loss(logits3, target, empty)
    loss_empty.backward()
    assert bool(torch.isfinite(loss_empty)), "empty-valid loss is not finite"
    assert float(loss_empty.detach()) == 0.0, "empty-valid loss should be exactly zero"
    assert bool(torch.isfinite(logits3.grad).all()), "empty-valid gradient is not finite"
    logits4 = logits.detach().clone().requires_grad_(True)
    all_negative = torch.zeros_like(target)
    loss_neg = masked_scribble_loss(logits4, all_negative, valid)
    loss_neg.backward()
    assert bool(torch.isfinite(loss_neg)), "empty-positive loss is not finite"
    assert bool(torch.isfinite(logits4.grad).all()), "empty-positive gradient is not finite"
    print(
        "    masked scribble loss: finite grads, zero-valid loss 0.0, "
        + "unlabelled-target invariance delta " + f"{delta:.2e}"
    )
    return {
        "base_loss": base,
        "unlabelled_target_delta": delta,
        "empty_valid_loss": float(loss_empty.detach()),
        "empty_positive_loss": float(loss_neg.detach()),
    }


def _constant_volume_checks():
    """Mandatory replicate-vs-zeros constant-volume spatial invariance test."""
    import torch
    from model_ink3d import Ink3DNet

    torch.manual_seed(1)
    rep = Ink3DNet(base=8, voxel_um=9.6, padding_mode="replicate")
    rep.eval()
    zeros = Ink3DNet(base=8, voxel_um=9.6, padding_mode="zeros")
    zeros.eval()
    x = torch.full((1, 1, 32, 32, 32), 0.5, dtype=torch.float32)
    with torch.no_grad():
        out_rep = rep(x)
        out_zeros = zeros(x)
    rep_range = float(out_rep.max() - out_rep.min())
    zero_range = float(out_zeros.max() - out_zeros.min())
    assert rep_range < 1.0e-5, (
        "replicate padding is not spatially constant on a constant volume, range "
        + str(rep_range)
    )
    assert zero_range > 1.0e-5, (
        "zeros padding unexpectedly produced no border variance, range " + str(zero_range)
    )
    rep_stats = constant_crop_border_stats(rep, value=0.5, crop=32, device="cpu")
    zero_stats = constant_crop_border_stats(zeros, value=0.5, crop=32, device="cpu")
    assert abs(rep_stats["border_glow"]) < 1.0e-5, "replicate border glow is non-zero"
    assert abs(zero_stats["border_glow"]) > 1.0e-5, "zeros border glow was not detected"
    print(
        "    constant-volume range replicate=" + f"{rep_range:.2e}"
        + " zeros=" + f"{zero_range:.2e}"
        + " | border glow replicate=" + f"{rep_stats['border_glow']:.2e}"
        + " zeros=" + f"{zero_stats['border_glow']:.2e}"
    )
    return {"replicate": rep_stats, "zeros": zero_stats}


def _bootstrap_checks():
    """Smoke test the paired scribble-cluster bootstrap on separated data."""
    y = []
    s = []
    ids = []
    rng = np.random.default_rng(5)
    for cluster in range(40):
        for k in range(5):
            y.append(1)
            s.append(0.85 + 0.05 * float(rng.random()))
            ids.append("scribble:" + str(cluster))
            y.append(0)
            s.append(0.15 + 0.05 * float(rng.random()))
            ids.append("scribble:" + str(cluster))
    out = scribble_bootstrap_ci(y, s, ids, n_boot=30, seed=7)
    assert out["roc_auc"] > 0.999, "bootstrap smoke AUC should be 1.0"
    assert out["n_scribble_clusters"] == 40
    assert out["n_boot_valid"] > 0
    lo, hi = out["roc_auc_ci95"]
    assert 0.999 <= lo <= hi <= 1.0, "bootstrap CI is inconsistent"
    print(
        "    scribble bootstrap: AUC " + f"{out['roc_auc']:.4f}"
        + " CI [" + f"{lo:.4f}" + ", " + f"{hi:.4f}" + "]"
        + " clusters " + str(out["n_scribble_clusters"])
    )
    return out


def _stratified_checks():
    labels = np.array(
        ["no_ink", "verso", "air", "verso_fibre", "no_ink", "ink"], dtype=str
    )
    probs = np.array([0.2, 0.7, 0.1, 0.9, 0.6, 0.99])
    out = stratified_fpr(labels, probs, threshold=0.5)
    assert out["no_ink"]["n"] == 2
    assert abs(out["no_ink"]["mean_prob"] - 0.4) < 1e-12
    assert abs(out["no_ink"]["fpr"] - 0.5) < 1e-12
    assert out["verso"]["fpr"] == 1.0
    assert out["verso_fibre"]["fpr"] == 1.0
    assert out["air"]["fpr"] == 0.0
    absent = stratified_fpr(np.array(["ink"]), np.array([0.9]))
    assert absent["verso"]["n"] == 0 and absent["verso"]["fpr"] is None
    calibrated = stratified_fpr_calibrated(
        labels, probs, thresholds=(0.95, 0.5)
    )
    assert calibrated["thresholds"] == [0.5, 0.95]
    assert calibrated["at_0p5"]["no_ink"]["fpr"] == 0.5
    assert calibrated["at_calibrated"]["no_ink"]["fpr"] == 0.0
    assert calibrated["at_calibrated"]["verso"]["fpr"] == 0.0
    assert abs(
        calibrated["fpr_delta_calibrated_minus_0p5"]["no_ink"] + 0.5
    ) < 1e-12
    print(
        "    stratified FPR: no_ink/verso/verso_fibre/air values verified; "
        "calibrated 0.95 split verified; absent class safe"
    )
    return {"at_0p5": out, "calibrated": calibrated}


def _papyrus_only_checks():
    """Unit check: air voxels must be dropped before papyrus metrics."""
    rng = np.random.default_rng(11)
    y = []
    score = []
    labels = []
    ids = []
    for cluster in range(20):
        label = "ink" if cluster % 2 == 0 else "no_ink"
        value = 1 if label == "ink" else 0
        for k in range(8):
            y.append(value)
            score.append(0.82 + 0.08 * float(rng.random()) if value else 0.12 + 0.08 * float(rng.random()))
            labels.append(label)
            ids.append("papyrus:" + str(cluster))
        for k in range(5):
            y.append(0)
            score.append(0.97 + 0.02 * float(rng.random()))
            labels.append("air")
            ids.append("air:" + str(cluster))
    out = papyrus_only_metrics(y, score, labels, ids, n_boot=24, seed=3)
    assert out["air_label_excluded"] == "air"
    assert out["n_air_excluded"] == 100
    assert out["n_voxels"] == 160
    assert out["scope"] == "papyrus_only_air_excluded"
    assert out["label_strings_present"] == ["ink", "no_ink"]
    assert abs(out["roc_auc"] - 1.0) < 1e-12
    assert out["roc_auc_ci95"][0] == 1.0 and out["roc_auc_ci95"][1] == 1.0
    assert out["n_scribble_clusters"] == 20
    all_auc = roc_auc(y, score)
    assert all_auc < out["roc_auc"] - 0.05, "air shortcut was not exposed"
    print(
        "    papyrus-only metrics: air excluded n=" + str(out["n_air_excluded"])
        + " papyrus ROC=" + f"{out['roc_auc']:.4f}"
        + " all-class ROC=" + f"{all_auc:.4f}"
        + " clusters=" + str(out["n_scribble_clusters"])
    )
    return {"papyrus": out, "all_class_roc_auc": all_auc}


def _tile_seam_checks():
    """Unit check: synthetic seam must raise the ratio, healed seam must not."""
    shape = (48, 48, 48)
    base = np.full(shape, 0.2, dtype=np.float32)
    yy, zz = np.meshgrid(
        np.linspace(0.0, 0.01, shape[1], dtype=np.float32),
        np.linspace(0.0, 0.01, shape[0], dtype=np.float32),
    )
    ramp = base + yy[:, :, None] + zz[:, None, :]
    smooth = tile_seam_discontinuity(ramp, crop=16, stride=16)
    assert smooth["seam_ratio"] is not None
    assert abs(smooth["seam_ratio"] - 1.0) < 0.1, "smooth ramp seam ratio is not 1"
    seamed = ramp.copy()
    seamed[:, :, 16] += 0.45
    hard = tile_seam_discontinuity(seamed, crop=16, stride=16)
    assert hard["seam_ratio"] > 1.5, "planted tile seam was not detected"
    moved = ramp.copy()
    moved[:, :, 24] += 0.45
    shifted = tile_seam_discontinuity(moved, crop=16, stride=16)
    assert shifted["seam_ratio"] < hard["seam_ratio"] - 0.5, (
        "a seam moved off the tile boundary must not be counted as a seam"
    )
    assert hard["per_axis"]["x"]["n_boundary_planes"] == 2
    print(
        "    tile seam: smooth ratio=" + f"{smooth['seam_ratio']:.4f}"
        + " planted ratio=" + f"{hard['seam_ratio']:.4f}"
        + " off-boundary ratio=" + f"{shifted['seam_ratio']:.4f}"
    )
    return {"smooth": smooth, "planted": hard, "off_boundary": shifted}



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

    # Flat-volume control, BOTH implementations.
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

    # 5) Bootstrap, stratified-FPR, papyrus-only, and tile-seam smoke tests.
    _bootstrap_checks()
    _stratified_checks()
    _papyrus_only_checks()
    _tile_seam_checks()

    # 6) Model shapes, parameter budget, backward pass.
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

    # 7) Mandatory constant-volume spatial invariance test.
    print("[2] constant-volume spatial-invariance test")
    _constant_volume_checks()

    # 8) Mandatory masked-scribble-loss test.
    print("[3] masked-scribble-loss test")
    _masked_loss_checks()

    # 9) Negative mutation controls.
    print("[4] negative mutation controls")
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

    # 10) Sliding-window smoke test, Hann and uniform blends.
    sub = volume[:32, :32, :32]
    tiny = Ink3DNet(base=8, voxel_um=9.6)
    for blend in ("hann", "uniform"):
        prob = sliding_window_predict(tiny, sub, device="cpu", crop=16, stride=8, blend=blend)
        assert prob.shape == sub.shape
        assert float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
        print("    sliding-window predict blend=" + blend + " shape/range OK")

    # 11) Visual cards: standard 4-panel and before/after border-glow card.
    if visual_out is None:
        visual_out = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints", "audit_visual_card.png"
        )
    os.makedirs(os.path.dirname(os.path.abspath(visual_out)), exist_ok=True)
    bar = choose_scale_bar(128, 2.4)
    assert bar is not None and bar[0] == "0.25 mm", "128 px at 2.4 um must fit a 0.25 mm bar"
    assert 4.0 + bar[1] <= 128.0 - 12.0, "scale bar extends past the image"
    lattice_bar = choose_scale_bar(31, 9.6)
    assert lattice_bar is not None and lattice_bar[0] == "0.1 mm"
    print(
        "    scale bar choice: 128 px @ 2.4 um -> " + bar[0]
        + "; 31 px @ 9.6 um -> " + lattice_bar[0]
    )
    render_visual_card(
        volume, label, perfect, 9.6, visual_out,
        title="synthetic audit card", box=((0, 40), (0, 56), (0, 56)), model_crop=32,
    )
    size = os.path.getsize(visual_out)
    assert size > 10000, "visual card suspiciously small"
    print("    visual card written: " + str(visual_out) + " (" + str(size) + " bytes)")

    border_out = os.path.join(os.path.dirname(os.path.abspath(visual_out)), "audit_border_glow_card.png")
    rep_model = Ink3DNet(base=8, voxel_um=9.6, padding_mode="replicate")
    zero_model = Ink3DNet(base=8, voxel_um=9.6, padding_mode="zeros")
    with torch.no_grad():
        p_zero = torch.sigmoid(zero_model(torch.full((1, 1, 32, 32, 32), 0.5))).float()[0, 0].numpy()
        p_rep = torch.sigmoid(rep_model(torch.full((1, 1, 32, 32, 32), 0.5))).float()[0, 0].numpy()
    render_border_glow_card(p_zero, p_rep, 9.6, border_out, title="synthetic border-glow audit")
    assert os.path.getsize(border_out) > 10000, "border-glow card suspiciously small"
    print("    border-glow card written: " + str(border_out))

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
