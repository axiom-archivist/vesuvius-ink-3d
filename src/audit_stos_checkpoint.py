"""Zero-trust diagnostic audit for the official STOS 3D ink checkpoint.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

The suite is deliberately self-contained and honest about scope:

* The official ``stos-25.57m-linear-fs4.pt`` checkpoint was trained on all
  six STOS scrolls.  Every split metric produced here is therefore an
  **in-distribution diagnostic reference**, not a generalization estimate.
* Evaluation uses a deterministic, class-balanced sample of 128^3 level-0
  cubes from the anonymous OME-Zarr volumes, never full volumes.  The
  sample plan and cube SHA-256 values are written into the audit JSON so a
  reviewer can reproduce every number.
* All metrics are computed at human scribble voxels.  Scores are read at
  the exact official stride-4 lattice centres ``4 * j + 1.5``.
* ``air`` is reported separately and then excluded from the papyrus-only
  metrics, exposing the Phase-1 PHerc1667 papyrus-versus-air shortcut.

CLI examples::

    python3 src/audit_stos_checkpoint.py \\
        --mode official_stos \\
        --checkpoint stos_cache/stos-25.57m-linear-fs4.pt \\
        --out-dir metrics/pathc_official

    python3 src/audit_stos_checkpoint.py \\
        --mode ink3d --checkpoint checkpoints/best_model.pt \\
        --out-dir metrics/pathc_ink3d
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_and_audit import (
    NEGATIVE_SCRIBBLE_CLASSES,
    _starts,
    average_precision,
    hann_window_3d,
    papyrus_only_metrics,
    render_border_glow_card,
    render_visual_card,
    roc_auc,
    scribble_bootstrap_ci,
    sliding_window_predict,
    stratified_fpr_calibrated,
    threshold_sweep,
    tile_seam_discontinuity,
    voxel_metrics,
)
from official_stos_adapter import (
    CHECKPOINT_FILENAME,
    CHECKPOINT_SHA256,
    INPUT_CROP,
    INPUT_LEVEL,
    OUTPUT_STRIDE,
    constant_crop_border_stats,
    forward_window_logits,
    load_official_stos,
    sha256_file,
)
from stos_loader import (
    ALL_SCROLLS,
    DEFAULT_VERIFIED_MANIFEST,
    NEGATIVE_LABELS,
    TEST_SCROLLS,
    VAL_SCROLL,
    ZarrReader,
    load_stos_labels,
    load_verified_manifest,
    partition_records,
    sha256_of,
)

AUDIT_VERSION = "pathc-official-stos-v1"
DEFAULT_OUT_DIR = os.path.join("metrics", "pathc_official_stos")
DEFAULT_CACHE_DIR = os.path.join("stos_cache", "pathc_cubes")
OFFICIAL_MODEL_NAME = "stos-25.57m-linear-fs4.pt"
OFFICIAL_CAVEAT = (
    "in-distribution diagnostic reference (checkpoint trained on all 6 scrolls)"
)
SPLIT_SCROLLS = {
    "val_1667": ["PHerc1667"],
    "val": ["PHercParis4"],
    "test": ["PHerc0814", "PHerc0009B", "PHerc0500P2"],
}
SPLIT_LABELS = {
    "val_1667": ["ink", "no_ink", "verso", "verso_fibre", "air"],
    "val": ["ink", "no_ink"],
    "test": ["ink", "no_ink"],
}
DEFAULT_MAX_CUBES = {"val_1667": 16, "val": 12, "test": 6}
MAIN_CUBE = 128
TILING_CUBE = 192
TILING_STRIDE = 64
TILING_LATTICE_CROP = 31
TILING_LATTICE_STRIDE = 16
INK3D_CUBE = 96
INK3D_TILING_CUBE = 144
INK3D_TILING_STRIDE = 48
TILE_SHIFT = 4


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _log(message):
    print(message, flush=True)


def _clamp_origin(origin, cube, shape):
    origin = [int(value) for value in origin]
    clamped = []
    for axis in range(3):
        limit = max(0, int(shape[axis]) - int(cube))
        clamped.append(max(0, min(origin[axis], limit)))
    return tuple(clamped)


def _points_for_level(record, level):
    return record["points_level0"] if int(level) == 0 else record["points_level1"]


def _shape_for_level(manifest, scroll, level):
    key = str(int(level))
    if key not in manifest["volumes"][scroll]["levels"]:
        raise KeyError("manifest has no level " + key + " for " + scroll)
    return tuple(
        int(value) for value in manifest["volumes"][scroll]["levels"][key]["shape_zyx"]
    )


def _voxel_um(manifest, scroll, level):
    volume = manifest["volumes"][scroll]
    if int(level) == 0:
        return float(volume.get("native_pitch_um", 0.0))
    return float(volume.get("level1_pitch_um", volume.get("native_pitch_um", 0.0) * 2.0))


def _selected_cells_for_scroll(records, scroll, level, cube, max_cubes, required_labels):
    cells = {}
    for record in records:
        if record["scroll"] != scroll:
            continue
        points = np.asarray(_points_for_level(record, level), dtype=np.int64)
        if points.shape[0] == 0:
            continue
        keys = points // int(cube)
        point_map = {}
        for point, key in zip(points, keys):
            key_tuple = (int(key[0]), int(key[1]), int(key[2]))
            point_map.setdefault(key_tuple, {})[tuple(int(v) for v in point)] = record["label"]
        for key, values in point_map.items():
            entry = cells.setdefault(
                key, {"points": set(), "labels": {}}
            )
            entry["points"].update(values.keys())
            for label in values.values():
                entry["labels"][label] = int(entry["labels"].get(label, 0)) + 1
    for entry in cells.values():
        entry["n_points"] = int(len(entry["points"]))
        del entry["points"]
    selected = []
    selected_keys = set()
    labels = [label for label in required_labels if label]

    def _best_for(label):
        best = None
        for key, entry in cells.items():
            if key in selected_keys:
                continue
            count = int(entry["labels"].get(label, 0))
            if count <= 0:
                continue
            rank = (count, int(entry["n_points"]), key)
            if best is None or rank > best[0]:
                best = (rank, key)
        return None if best is None else best[1]

    for label in labels:
        key = _best_for(label)
        if key is not None:
            selected.append(key)
            selected_keys.add(key)
    cursor = 0
    guard = 0
    while len(selected) < int(max_cubes) and cells:
        if cursor >= len(labels):
            cursor = 0
            guard += 1
        if guard > len(labels) + 2:
            break
        label = labels[cursor % len(labels)]
        cursor += 1
        key = _best_for(label)
        if key is None:
            continue
        selected.append(key)
        selected_keys.add(key)
        guard = 0
    if len(selected) < int(max_cubes):
        for key, entry in sorted(
            cells.items(),
            key=lambda item: (-item[1]["n_points"], item[0]),
        ):
            if len(selected) >= int(max_cubes):
                break
            if key in selected_keys:
                continue
            selected.append(key)
            selected_keys.add(key)
    plans = []
    for key in selected:
        entry = cells[key]
        plans.append(
            {
                "scroll": scroll,
                "cell": [int(value) for value in key],
                "origin": [int(key[axis]) * int(cube) for axis in range(3)],
                "est_points": int(entry["n_points"]),
                "est_labels": {k: int(v) for k, v in sorted(entry["labels"].items())},
            }
        )
    return plans


def plan_evaluation_cubes(
    partitions,
    manifest,
    mode,
    max_cubes,
    level,
    cube,
):
    """Deterministic class-balanced cube plan for all three splits."""
    all_plans = {}
    for split, scrolls in SPLIT_SCROLLS.items():
        split_plans = []
        for scroll in scrolls:
            count = int(max_cubes[split])
            if split == "test":
                count = int(max_cubes[split])
            plans = _selected_cells_for_scroll(
                partitions[split],
                scroll,
                level,
                cube,
                count,
                SPLIT_LABELS[split],
            )
            for plan in plans:
                shape = _shape_for_level(manifest, scroll, level)
                plan["origin"] = list(_clamp_origin(plan["origin"], cube, shape))
                plan["level"] = int(level)
                plan["cube"] = int(cube)
                plan["split"] = split
                plan["shape"] = [int(value) for value in shape]
                split_plans.append(plan)
        # Clamping can collapse two cells to one origin near a volume edge.
        deduped = {}
        for plan in split_plans:
            key = (plan["scroll"], tuple(plan["origin"]))
            if key not in deduped:
                deduped[key] = plan
            else:
                deduped[key]["est_points"] += plan["est_points"]
        all_plans[split] = list(deduped.values())
    return all_plans


def _balanced_cells_for_scroll(records, scroll, level, cube, n_cells):
    """Pick up to ``n_cells`` cells with both ink and non-ink targets."""
    cells = {}
    for record in records:
        if record["scroll"] != scroll:
            continue
        points = np.asarray(_points_for_level(record, level), dtype=np.int64)
        if points.shape[0] == 0:
            continue
        keys = points // int(cube)
        point_map = {}
        for point, key in zip(points, keys):
            key_tuple = (int(key[0]), int(key[1]), int(key[2]))
            point_map.setdefault(key_tuple, {})[tuple(int(v) for v in point)] = record["label"]
        for key, values in point_map.items():
            entry = cells.setdefault(key, {"points": set(), "ink": 0, "negative": 0})
            entry["points"].update(values.keys())
            for label in values.values():
                if label == "ink":
                    entry["ink"] += 1
                else:
                    entry["negative"] += 1
    ranked = sorted(
        cells.items(),
        key=lambda item: (
            -min(item[1]["ink"], item[1]["negative"]),
            -int(item[1]["ink"] + item[1]["negative"]),
            item[0],
        ),
    )
    return [key for key, entry in ranked[: int(n_cells)]]


def plan_tiling_cubes(partitions, manifest, mode, level, cube, stride, n_per_scroll=1):
    plans = []
    for split, scrolls in SPLIT_SCROLLS.items():
        for scroll in scrolls:
            records = [record for record in partitions[split] if record["scroll"] == scroll]
            if not records:
                continue
            shape = _shape_for_level(manifest, scroll, level)
            for cell in _balanced_cells_for_scroll(
                records, scroll, level, cube, n_per_scroll
            ):
                origin = list(_clamp_origin([int(value) * int(cube) for value in cell], cube, shape))
                plans.append(
                    {
                        "split": split,
                        "scroll": scroll,
                        "cell": [int(value) for value in cell],
                        "origin": origin,
                        "level": int(level),
                        "cube": int(cube),
                        "shape": [int(value) for value in shape],
                        "stride": int(stride),
                    }
                )
    return plans


def _sparse_targets_level(records, split, scroll, origin, cube, level):
    origin = np.asarray(origin, dtype=np.int64)
    upper = origin + int(cube)
    entries = {}
    for record in records:
        if record["scroll"] != scroll:
            continue
        points = np.asarray(_points_for_level(record, level), dtype=np.int64)
        inside = np.all(np.logical_and(points >= origin, points < upper), axis=1)
        if not bool(inside.any()):
            continue
        local = points[inside] - origin
        value = 1.0 if record["label"] == "ink" else 0.0
        label = str(record["label"])
        scribble = str(record["scribble_id"])
        for point in local:
            key = (int(point[0]), int(point[1]), int(point[2]))
            slot = entries.get(key)
            if slot is None:
                entries[key] = [value, label, scribble, 0]
            elif slot[3] == 0:
                if not (slot[0] == value):
                    slot[3] = 1
                elif scribble < slot[2]:
                    slot[2] = scribble
    coords = []
    values = []
    label_strings = []
    scribble_ids = []
    conflicts = 0
    for key in sorted(entries):
        value, label, scribble, conflict = entries[key]
        if conflict:
            conflicts += 1
            continue
        coords.append(key)
        values.append(value)
        label_strings.append(label)
        scribble_ids.append(scribble)
    return {
        "coords": np.asarray(coords, dtype=np.int16).reshape(-1, 3),
        "values": np.asarray(values, dtype=np.float32),
        "label_strings": np.asarray(label_strings, dtype="U16"),
        "scribble_ids": np.asarray(scribble_ids, dtype="U64"),
        "n_conflicts_dropped": int(conflicts),
    }


def _cube_name(split, plan, kind):
    origin = plan["origin"]
    return (
        kind + "_" + split + "_" + plan["scroll"]
        + "_z" + str(int(origin[0]))
        + "_y" + str(int(origin[1]))
        + "_x" + str(int(origin[2]))
        + "_c" + str(int(plan["cube"])) + ".npz"
    )


def _read_and_cache_cube(reader, records, split, plan, kind, cache_dir):
    name = _cube_name(split, plan, kind)
    path = os.path.join(cache_dir, name)
    raw = reader.read_cube(
        plan["scroll"], plan["origin"], (plan["cube"], plan["cube"], plan["cube"])
    )
    targets = _sparse_targets_level(
        records,
        split,
        plan["scroll"],
        plan["origin"],
        plan["cube"],
        plan["level"],
    )
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        volume=raw,
        coords=targets["coords"],
        values=targets["values"],
        label_strings=targets["label_strings"],
        scribble_ids=targets["scribble_ids"],
        origin_zyx=np.asarray(plan["origin"], dtype=np.int32),
        cube=np.asarray(plan["cube"], dtype=np.int32),
        level=np.asarray(plan["level"], dtype=np.int32),
        split=np.asarray(split),
        scroll=np.asarray(plan["scroll"]),
        kind=np.asarray(kind),
        n_conflicts_dropped=np.asarray(targets["n_conflicts_dropped"], dtype=np.int64),
    )
    os.replace(tmp, path)
    entry = dict(plan)
    entry.update(
        {
            "name": name,
            "path": path,
            "kind": kind,
            "bytes": int(os.path.getsize(path)),
            "sha256": sha256_file(path),
            "n_targets": int(targets["coords"].shape[0]),
            "n_positive": int((targets["values"] > 0.5).sum()),
            "n_negative": int((targets["values"] <= 0.5).sum()),
            "n_conflicts_dropped": int(targets["n_conflicts_dropped"]),
            "label_strings_present": sorted(set(targets["label_strings"].tolist())),
        }
    )
    return entry


def _read_cache_index(cache_dir):
    path = os.path.join(cache_dir, "index.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _plan_signature(plans):
    payload = json.dumps(plans, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ensure_cube_cache(
    records,
    partitions,
    manifest,
    mode,
    cache_dir,
    max_cubes,
    level,
    cube,
    workers=8,
    force=False,
):
    """Download or reuse the deterministic diagnostic cube cache."""
    os.makedirs(cache_dir, exist_ok=True)
    plans = plan_evaluation_cubes(partitions, manifest, mode, max_cubes, level, cube)
    tiling_plans = plan_tiling_cubes(
        partitions,
        manifest,
        mode,
        level,
        TILING_CUBE if mode == "official_stos" else INK3D_TILING_CUBE,
        TILING_STRIDE if mode == "official_stos" else INK3D_TILING_STRIDE,
    )
    signature = _plan_signature({"eval": plans, "tiling": tiling_plans})
    index = _read_cache_index(cache_dir)
    reusable = (
        index is not None
        and index.get("signature") == signature
        and index.get("level") == int(level)
        and index.get("cube") == int(cube)
    )
    if reusable and not force:
        entries = index["entries"]
        missing = []
        for entry in entries:
            path = entry["path"]
            if not os.path.exists(path) or int(os.path.getsize(path)) != int(entry["bytes"]):
                missing.append(entry)
            elif sha256_file(path) != entry["sha256"]:
                missing.append(entry)
        if not missing:
            _log(
                "[CACHE REUSE] " + str(len(entries)) + " verified cubes from "
                + cache_dir + " in 0.0 s"
            )
            return index
    reader = ZarrReader(
        {scroll: {"volume_url": manifest["volumes"][scroll]["volume_url"]} for scroll in ALL_SCROLLS},
        level=int(level),
    )
    jobs = []
    for split, split_plans in plans.items():
        for plan in split_plans:
            jobs.append(("eval", split, plan))
    for plan in tiling_plans:
        jobs.append(("tiling", plan["split"], plan))
    _log(
        "[CACHE] downloading " + str(len(jobs)) + " level-" + str(level)
        + " cubes with " + str(workers) + " workers"
    )
    started = time.time()
    entries = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as executor:
        futures = {
            executor.submit(
                _read_and_cache_cube,
                reader,
                partitions[split],
                split,
                plan,
                kind,
                cache_dir,
            ): (kind, split, plan)
            for kind, split, plan in jobs
        }
        for future in concurrent.futures.as_completed(futures):
            kind, split, plan = futures[future]
            entry = future.result()
            entries.append(entry)
            _log(
                "  [CUBE] " + entry["name"] + " " + str(entry["bytes"]) + " bytes"
                + " targets " + str(entry["n_targets"])
            )
    entries.sort(key=lambda entry: (entry["kind"], entry["split"], entry["name"]))
    elapsed = time.time() - started
    index = {
        "audit_version": AUDIT_VERSION,
        "generated_utc": utc_now(),
        "mode": mode,
        "level": int(level),
        "cube": int(cube),
        "signature": signature,
        "elapsed_seconds": round(float(elapsed), 2),
        "n_cubes": int(len(entries)),
        "total_bytes": int(sum(entry["bytes"] for entry in entries)),
        "plans": {"eval": plans, "tiling": tiling_plans},
        "entries": entries,
    }
    tmp = os.path.join(cache_dir, "index.json.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, os.path.join(cache_dir, "index.json"))
    _log(
        "[CACHE] complete " + str(len(entries)) + " cubes, "
        + str(round(sum(entry["bytes"] for entry in entries) / 1e6, 1)) + " MB, "
        + str(round(elapsed, 1)) + " s"
    )
    return index


def _load_cube(entry):
    with np.load(entry["path"], allow_pickle=False) as payload:
        return {
            "volume": np.asarray(payload["volume"], dtype=np.uint8),
            "coords": np.asarray(payload["coords"], dtype=np.int64).reshape(-1, 3),
            "values": np.asarray(payload["values"], dtype=np.float32),
            "label_strings": np.asarray(payload["label_strings"], dtype=str),
            "scribble_ids": np.asarray(payload["scribble_ids"], dtype=str),
            "origin": np.asarray(payload["origin_zyx"], dtype=np.int64),
            "scroll": str(payload["scroll"]),
            "split": str(payload["split"]),
            "kind": str(payload["kind"]),
        }


def _nearest_lattice_scores(prob, coords):
    cells = np.rint((coords.astype(np.float64) - 1.5) / float(TILE_SHIFT)).astype(np.int64)
    cells = np.clip(cells, 0, np.asarray(prob.shape) - 1)
    scores = prob[cells[:, 0], cells[:, 1], cells[:, 2]]
    offsets = np.abs(coords.astype(np.float64) - (4.0 * cells + 1.5))
    return np.asarray(scores, dtype=np.float32), offsets


class OfficialBackend:
    name = "official_stos"
    level = 0
    cube = MAIN_CUBE
    crop = INPUT_CROP
    field_stride = OUTPUT_STRIDE

    def __init__(self, checkpoint, device="cpu", verify_sha=True, need_replicate=True):
        self.device = device
        self.native = load_official_stos(
            checkpoint, device=device, mode="native", verify_sha=verify_sha
        )
        self.replicate = (
            load_official_stos(
                checkpoint, device=device, mode="replicate_swap", verify_sha=False
            )
            if need_replicate
            else None
        )

    def predict(self, volume_uint8, scroll, mode="native"):
        import torch

        model = self.native if mode == "native" else self.replicate
        if model is None:
            raise ValueError("replicate model not loaded")
        raw = torch.from_numpy(np.ascontiguousarray(volume_uint8))[None]
        with torch.no_grad():
            logits = forward_window_logits(model, raw)
            prob = torch.sigmoid(logits.float())[0].cpu().numpy()
        return np.asarray(prob, dtype=np.float32)

    def score(self, prob, coords):
        scores, offsets = _nearest_lattice_scores(prob, coords)
        return scores, {"max_abs_lattice_offset_voxels": float(offsets.max()) if offsets.size else 0.0}

    def rotate(self, prob):
        return np.ascontiguousarray(np.rot90(prob, k=1, axes=(1, 2)))

    def dense_card_prob(self, prob, target_shape):
        target_shape = tuple(int(value) for value in target_shape)
        grid = np.indices(target_shape).reshape(3, -1).T
        cells = np.rint((grid.astype(np.float64) - 1.5) / float(self.field_stride)).astype(
            np.int64
        )
        cells = np.clip(cells, 0, np.asarray(prob.shape) - 1)
        dense = prob[cells[:, 0], cells[:, 1], cells[:, 2]].reshape(target_shape)
        return np.asarray(dense, dtype=np.float32)


class Ink3DBackend:
    name = "ink3d"
    level = 1
    cube = INK3D_CUBE
    crop = 96
    field_stride = 1

    def __init__(self, checkpoint, device="cpu", padding_mode="replicate"):
        from model_ink3d import Ink3DNet

        checkpoint_payload = __import__("torch").load(
            checkpoint, map_location="cpu", weights_only=False
        )
        if isinstance(checkpoint_payload, dict) and "model" in checkpoint_payload:
            state = checkpoint_payload["model"]
            saved_config = checkpoint_payload.get("model_config", {})
        else:
            state = checkpoint_payload
            saved_config = {}
        state = {key.removeprefix("module."): value for key, value in state.items()}
        base = int(state["stem.weight"].shape[0])
        in_channels = int(state["stem.weight"].shape[1])
        use_structure_tensor = in_channels > 1
        saved_config = dict(saved_config)
        self.model = Ink3DNet(
            base=int(saved_config.get("base", base)),
            voxel_um=float(saved_config.get("voxel_um", 9.6)),
            use_structure_tensor=bool(
                saved_config.get("use_structure_tensor", use_structure_tensor)
            ),
            padding_mode=str(saved_config.get("padding_mode", padding_mode)),
            use_checkpointing=False,
        )
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.model.to(device)
        self.device = device
        self.voxel_um = float(getattr(self.model, "voxel_um", 9.6))
        self.native = self.model
        self.replicate = None
        self.saved_config = saved_config

    def predict(self, volume_uint8, scroll, mode="native"):
        volume = np.asarray(volume_uint8, dtype=np.float32) / 255.0
        return sliding_window_predict(
            self.model,
            volume,
            device=self.device,
            crop=int(self.crop),
            stride=int(self.crop),
            blend="hann",
        )

    def score(self, prob, coords):
        coords = coords.astype(np.int64)
        if coords.size == 0:
            return np.zeros((0,), dtype=np.float32), {"max_abs_lattice_offset_voxels": 0.0}
        valid = np.all(np.logical_and(coords >= 0, coords < np.asarray(prob.shape)), axis=1)
        scores = np.zeros((coords.shape[0],), dtype=np.float32)
        scores[valid] = prob[coords[valid, 0], coords[valid, 1], coords[valid, 2]]
        return scores, {
            "n_outside": int(np.logical_not(valid).sum()),
            "max_abs_lattice_offset_voxels": 0.0,
        }

    def rotate(self, prob):
        return np.ascontiguousarray(np.rot90(prob, k=1, axes=(1, 2)))

    def dense_card_prob(self, prob, target_shape):
        return np.asarray(prob, dtype=np.float32)


def _merge_ci(metrics, ci):
    metrics = dict(metrics)
    metrics["roc_auc_ci95"] = ci["roc_auc_ci95"]
    metrics["pr_auc_ci95"] = ci["pr_auc_ci95"]
    metrics["n_scribble_clusters"] = ci["n_scribble_clusters"]
    metrics["n_boot"] = ci["n_boot"]
    metrics["n_boot_valid"] = ci["n_boot_valid"]
    metrics["n_boot_skipped"] = ci["n_boot_skipped"]
    return metrics


def _metric_block(y_true, y_score, labels, scribble_ids, null_scores, n_boot):
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    if y.size == 0:
        return {"status": "empty"}
    if int(y.sum()) == 0 or int(y.sum()) == int(y.size):
        return {
            "status": "single_class",
            "n_voxels": int(y.size),
            "n_positive": int(y.sum()),
        }
    base = voxel_metrics(y, s)
    ci = scribble_bootstrap_ci(y, s, scribble_ids, n_boot=n_boot, seed=42)
    base = _merge_ci(base, ci)
    papyrus = papyrus_only_metrics(
        y, s, labels, scribble_ids, n_boot=n_boot, seed=42
    )
    fpr = stratified_fpr_calibrated(
        labels, s, thresholds=(0.5, base["best_threshold"])
    )
    null = {
        "roc_auc": None,
        "pr_auc_average_precision": None,
    }
    if null_scores is not None and int(y.sum()) > 0 and int(y.sum()) < int(y.size):
        null = {
            "roc_auc": float(roc_auc(y, null_scores)),
            "pr_auc_average_precision": float(average_precision(y, null_scores)),
        }
        try:
            papyrus_null = papyrus_only_metrics(
                y,
                null_scores,
                labels,
                scribble_ids,
                n_boot=max(20, int(n_boot) // 4),
                seed=42,
            )
            null["papyrus_only_roc_auc"] = papyrus_null["roc_auc"]
            null["papyrus_only_pr_auc_average_precision"] = papyrus_null[
                "pr_auc_average_precision"
            ]
        except Exception:
            pass
    return {
        "status": "ok",
        "all_class": base,
        "papyrus_only_air_excluded": papyrus,
        "stratified_fpr": fpr,
        "rotated_axis_null": null,
        "class_counts": {
            label: int((np.asarray(labels) == label).sum())
            for label in sorted(set(np.asarray(labels).tolist()))
        },
    }


def _evaluate_entries(backend, entries, split, mode, n_boot, keep_card=False):
    ys = []
    scores = []
    labels = []
    scribbles = []
    scrolls = []
    null_scores = []
    keys = []
    cards = []
    details = []
    for entry in entries:
        cube = _load_cube(entry)
        prob = backend.predict(cube["volume"], cube["scroll"], mode=mode)
        cube_scores, score_info = backend.score(prob, cube["coords"])
        rotated = backend.rotate(prob)
        null_cube, _ = backend.score(rotated, cube["coords"])
        global_coords = cube["coords"] + cube["origin"][None, :]
        keys.append(
            np.asarray(
                [
                    cube["scroll"] + "|" + str(int(row[0])) + "|"
                    + str(int(row[1])) + "|" + str(int(row[2]))
                    for row in global_coords
                ],
                dtype=str,
            )
        )
        ys.append(cube["values"].astype(np.float32))
        scores.append(cube_scores)
        null_scores.append(null_cube)
        labels.append(cube["label_strings"])
        scribbles.append(
            np.asarray(
                [cube["scroll"] + "|" + value for value in cube["scribble_ids"]],
                dtype=str,
            )
        )
        scrolls.append(np.full(cube["coords"].shape[0], cube["scroll"], dtype=object))
        if keep_card and (cube["values"] > 0.5).any():
            dense_label = np.zeros(cube["volume"].shape, dtype=np.float32)
            coords = cube["coords"]
            if coords.shape[0] > 0:
                dense_label[
                    coords[:, 0], coords[:, 1], coords[:, 2]
                ] = cube["values"]
            candidate = {
                "entry": entry,
                "volume": cube["volume"],
                "coords": coords,
                "values": cube["values"],
                "label_strings": cube["label_strings"],
                "scribble_ids": cube["scribble_ids"],
                "label_dense": dense_label,
                "prob": prob,
                "origin": cube["origin"],
            }
            if not cards or float(prob.max()) > float(cards[0]["prob"].max()):
                cards = [candidate]
        details.append(
            {
                "name": entry["name"],
                "scroll": cube["scroll"],
                "origin": [int(value) for value in cube["origin"]],
                "n_targets": int(cube["coords"].shape[0]),
                "n_positive": int((cube["values"] > 0.5).sum()),
                "n_negative": int((cube["values"] <= 0.5).sum()),
                "prob_mean": float(prob.mean()),
                "prob_max": float(prob.max()),
                "score_info": score_info,
            }
        )
    if not ys:
        return {"metrics": {"status": "empty"}, "arrays": None, "cards": cards}
    y = np.concatenate(ys)
    s = np.concatenate(scores)
    lab = np.concatenate(labels)
    sid = np.concatenate(scribbles)
    scr = np.concatenate(scrolls)
    null = np.concatenate(null_scores)
    key = np.concatenate(keys)
    n_before = int(key.shape[0])
    _, first = np.unique(key, return_index=True)
    first = np.sort(first)
    y, s, lab, sid, scr, null = (
        y[first], s[first], lab[first], sid[first], scr[first], null[first]
    )
    metrics = _metric_block(y, s, lab, sid, null, n_boot)
    metrics["split"] = split
    metrics["mode"] = mode
    metrics["n_cubes"] = int(len(entries))
    metrics["n_points_before_dedup"] = n_before
    metrics["n_duplicate_points_dropped"] = int(n_before - first.shape[0])
    metrics["cube_details"] = details
    per_scroll = {}
    for scroll in sorted(set(scr.tolist())):
        mask = scr == scroll
        if int(mask.sum()) == 0:
            continue
        per_scroll[scroll] = _metric_block(
            y[mask], s[mask], lab[mask], sid[mask], null[mask], n_boot
        )
        per_scroll[scroll]["n_voxels"] = int(mask.sum())
    metrics["per_scroll"] = per_scroll
    arrays = {
        "y_true": y,
        "y_score": s,
        "label_strings": lab,
        "scribble_ids": sid,
        "scrolls": scr,
        "y_score_null": null,
        "split": split,
        "mode": mode,
    }
    return {"metrics": metrics, "arrays": arrays, "cards": cards}


def _tiled_window_logits(backend, volume_uint8, stride, mode="native"):
    """Run every 128^3 window once and return shifted logits plus origins."""
    import torch

    volume = np.asarray(volume_uint8)
    crop = int(backend.crop)
    windows = []
    for z0 in _starts(volume.shape[0], crop, stride):
        for y0 in _starts(volume.shape[1], crop, stride):
            for x0 in _starts(volume.shape[2], crop, stride):
                patch = volume[z0 : z0 + crop, y0 : y0 + crop, x0 : x0 + crop]
                if patch.shape != (crop, crop, crop):
                    pad = tuple((0, crop - patch.shape[axis]) for axis in range(3))
                    patch = np.pad(patch, pad, mode="edge")
                raw = torch.from_numpy(np.ascontiguousarray(patch))[None]
                model = backend.native if mode == "native" else backend.replicate
                with torch.no_grad():
                    logits = forward_window_logits(model, raw)[0].float().cpu().numpy()
                windows.append(
                    {
                        "origin": (int(z0), int(y0), int(x0)),
                        "logits": logits,
                    }
                )
    lattice = int(max(
        window["origin"][axis] // TILE_SHIFT + window["logits"].shape[axis]
        for window in windows
        for axis in range(3)
    ))
    return windows, lattice


def _blend_tiled_logits(windows, lattice, blend):
    weight_1d = hann_window_3d(TILING_LATTICE_CROP) if blend == "hann" else np.ones(
        (TILING_LATTICE_CROP, TILING_LATTICE_CROP, TILING_LATTICE_CROP), dtype=np.float32
    )
    total = np.zeros((lattice, lattice, lattice), dtype=np.float64)
    weights = np.zeros((lattice, lattice, lattice), dtype=np.float64)
    for window in windows:
        origin_cell = tuple(value // TILE_SHIFT for value in window["origin"])
        logits = np.clip(window["logits"].astype(np.float64), -40.0, 40.0)
        slices = tuple(
            slice(origin_cell[axis], origin_cell[axis] + logits.shape[axis])
            for axis in range(3)
        )
        total[slices] += logits * weight_1d
        weights[slices] += weight_1d
    logits = total / np.maximum(weights, 1.0e-8)
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    prob[weights <= 0] = 0.0
    return np.asarray(prob, dtype=np.float32)


def _evaluate_tiling(backend, entries, arms, n_boot):
    results = {}
    arrays_by_arm = {}
    cards = []
    for arm in arms:
        arm_mode = "replicate_swap" if arm.startswith("replicate") else "native"
        blend = "uniform" if arm.endswith("uniform") else "hann"
        ys = []
        scores = []
        labels = []
        scribbles = []
        null_scores = []
        seam_rows = []
        details = []
        for entry in entries:
            cube = _load_cube(entry)
            windows, lattice = _tiled_window_logits(
                backend, cube["volume"], TILING_STRIDE, mode=arm_mode
            )
            prob = _blend_tiled_logits(windows, lattice, blend)
            cube_scores, score_info = backend.score(prob, cube["coords"])
            rotated = backend.rotate(prob)
            null_cube, _ = backend.score(rotated, cube["coords"])
            seam = tile_seam_discontinuity(
                prob, crop=TILING_LATTICE_CROP, stride=TILING_LATTICE_STRIDE
            )
            seam_rows.append({"name": entry["name"], **seam})
            ys.append(cube["values"].astype(np.float32))
            scores.append(cube_scores)
            null_scores.append(null_cube)
            labels.append(cube["label_strings"])
            scribbles.append(
                np.asarray(
                    [cube["scroll"] + "|" + value for value in cube["scribble_ids"]],
                    dtype=str,
                )
            )
            details.append(
                {
                    "name": entry["name"],
                    "n_targets": int(cube["coords"].shape[0]),
                    "seam_ratio": seam["seam_ratio"],
                    "boundary_grad": seam["boundary_grad"],
                    "interior_grad": seam["interior_grad"],
                    "score_info": score_info,
                }
            )
            if arm == arms[0]:
                cards.append(
                    {
                        "entry": entry,
                        "prob": prob,
                        "volume": cube["volume"],
                        "coords": cube["coords"],
                        "values": cube["values"],
                    }
                )
        if not ys:
            results[arm] = {"status": "empty"}
            continue
        y = np.concatenate(ys)
        s = np.concatenate(scores)
        lab = np.concatenate(labels)
        sid = np.concatenate(scribbles)
        null = np.concatenate(null_scores)
        metrics = _metric_block(y, s, lab, sid, null, n_boot)
        metrics["arm"] = arm
        metrics["cubes"] = details
        metrics["seam_ratios"] = [
            {
                "name": row["name"],
                "seam_ratio": row["seam_ratio"],
                "boundary_grad": row["boundary_grad"],
                "interior_grad": row["interior_grad"],
            }
            for row in seam_rows
        ]
        results[arm] = metrics
        arrays_by_arm[arm] = {
            "y_true": y,
            "y_score": s,
            "label_strings": lab,
            "scribble_ids": sid,
            "y_score_null": null,
            "arm": arm,
        }
    return results, arrays_by_arm, cards


def _combine_arrays(array_list):
    y = np.concatenate([item["y_true"] for item in array_list])
    s = np.concatenate([item["y_score"] for item in array_list])
    lab = np.concatenate([item["label_strings"] for item in array_list])
    sid = np.concatenate([item["scribble_ids"] for item in array_list])
    null = np.concatenate([item["y_score_null"] for item in array_list])
    return y, s, lab, sid, null


def _papyrus_mean_intensity(entries):
    values = []
    for entry in entries:
        if entry["kind"] != "eval":
            continue
        cube = _load_cube(entry)
        volume = cube["volume"]
        nonzero = volume[volume > 0]
        if nonzero.size:
            values.append(nonzero.astype(np.float64) / 255.0)
    if not values:
        return 0.5
    merged = np.concatenate(values)
    return float(merged.mean())


def _save_constant_glow(
    backend, values, voxel_um, out_dir, n_boot=0
):
    import torch

    cards_dir = os.path.join(out_dir, "cards")
    os.makedirs(cards_dir, exist_ok=True)
    results = {}
    for value in values:
        native = constant_crop_border_stats(
            backend.native, float(value), crop=INPUT_CROP, device=backend.device
        )
        replicate = constant_crop_border_stats(
            backend.replicate, float(value), crop=INPUT_CROP, device=backend.device
        )
        key = f"{float(value):.6f}"
        results[key] = {
            "value": float(value),
            "native": {k: v for k, v in native.items() if k != "prob"},
            "replicate_swap": {k: v for k, v in replicate.items() if k != "prob"},
            "native_minus_replicate_glow": float(
                native["border_glow"] - replicate["border_glow"]
            ),
            "glow_reduction_factor": (
                None
                if abs(replicate["border_glow"]) < 1.0e-12
                else float(native["border_glow"] / replicate["border_glow"])
            ),
        }
        slug = key.replace(".", "p")
        card_path = os.path.join(cards_dir, "official_stos_border_glow_" + slug + ".png")
        render_border_glow_card(
            native["prob"],
            replicate["prob"],
            voxel_um,
            card_path,
            title=(
                "Official stos-25.57m constant-crop border glow | value "
                + f"{float(value):.4f}"
            ),
            input_crop=INPUT_CROP,
        )
        results[key]["card"] = card_path
    return results


def _save_visual_cards(backend, evaluated, out_dir):
    cards_dir = os.path.join(out_dir, "cards")
    os.makedirs(cards_dir, exist_ok=True)
    paths = []
    for split in ("val_1667", "val", "test"):
        item = evaluated.get(split)
        if not item or not item.get("cards"):
            continue
        card = item["cards"][0]
        entry = card["entry"]
        prob_dense = backend.dense_card_prob(card["prob"], card["volume"].shape)
        voxel_um = float(entry.get("voxel_um", 2.4))
        path = os.path.join(cards_dir, "official_stos_visual_card_" + split + ".png")
        render_visual_card(
            card["volume"].astype(np.float32) / 255.0,
            card["label_dense"],
            prob_dense,
            voxel_um,
            path,
            title=(
                "Official stos-25.57m | " + split + " | " + OFFICIAL_CAVEAT
            ),
            box=(
                tuple(int(v) for v in entry["origin"]),
                tuple(int(v) for v in np.asarray(entry["origin"]) + int(entry["cube"])),
            ),
            model_crop=INPUT_CROP,
        )
        paths.append(path)
    return paths


def _save_tiling_cards(backend, tiling_cards, out_dir):
    cards_dir = os.path.join(out_dir, "cards")
    os.makedirs(cards_dir, exist_ok=True)
    paths = []
    if not tiling_cards:
        return paths
    for index, card in enumerate(tiling_cards[:3]):
        split = card["entry"]["split"]
        scroll = card["entry"]["scroll"]
        volume = card["volume"]
        windows, lattice = _tiled_window_logits(backend, volume, TILING_STRIDE, mode="native")
        uniform = _blend_tiled_logits(windows, lattice, "uniform")
        hann = _blend_tiled_logits(windows, lattice, "hann")
        path = os.path.join(
            cards_dir,
            "official_stos_tiling_uniform_vs_hann_" + split + "_" + scroll + ".png",
        )
        render_border_glow_card(
            uniform,
            hann,
            4.0 * float(card["entry"].get("voxel_um", 2.4)),
            path,
            title=(
                "Official stos-25.57m tiling | " + split
                + " | native uniform vs native Hann"
            ),
            label_before="native uniform blend",
            label_after="native 3D Hann blend",
            suptitle_prefix="Tile-seam comparison",
            input_crop=TILING_CUBE,
        )
        paths.append(path)
        if backend.replicate is not None:
            rep_windows, rep_lattice = _tiled_window_logits(
                backend, volume, TILING_STRIDE, mode="replicate_swap"
            )
            rep_hann = _blend_tiled_logits(rep_windows, rep_lattice, "hann")
            path2 = os.path.join(
                cards_dir,
                "official_stos_tiling_native_vs_replicate_hann_"
                + split + "_" + scroll + ".png",
            )
            render_border_glow_card(
                hann,
                rep_hann,
                4.0 * float(card["entry"].get("voxel_um", 2.4)),
                path2,
                title=(
                    "Official stos-25.57m tiling | " + split
                    + " | native Hann vs replicate-swap Hann"
                ),
                label_before="native Hann",
                label_after="replicate-swap Hann",
                suptitle_prefix="Padding hot-swap comparison",
                input_crop=TILING_CUBE,
            )
            paths.append(path2)
    return paths


def _add_voxel_um(entries, manifest):
    for entry in entries:
        entry["voxel_um"] = _voxel_um(manifest, entry["scroll"], entry["level"])
    return entries


def _regenerate_phase1_cards(phase1_root, output_dir, device="cpu"):
    """Regenerate fixed-layout Phase-1 cards when Drive checkpoints exist."""
    import torch
    from model_ink3d import Ink3DNet

    if not phase1_root or not os.path.isdir(phase1_root):
        return {"status": "skipped", "reason": "phase1 root not found"}
    checkpoint_paths = []
    for name in ("best_model.pt", "last_model.pt"):
        path = os.path.join(phase1_root, "checkpoints", name)
        if os.path.exists(path):
            checkpoint_paths.append(path)
    ablation_root = os.path.join(phase1_root, "checkpoints", "ablation")
    if os.path.isdir(ablation_root):
        for arm in sorted(os.listdir(ablation_root)):
            for filename in ("best.pt", "last.pt"):
                path = os.path.join(ablation_root, arm, filename)
                if os.path.exists(path):
                    checkpoint_paths.append(path)
    if not checkpoint_paths:
        return {"status": "skipped", "reason": "no Phase-1 checkpoints in Drive"}
    cube_paths = []
    for root_name in ("stos_cache", "cube_cache"):
        root = os.path.join(phase1_root, root_name)
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            if name.endswith(".npz") and name.startswith("cube_"):
                cube_paths.append(os.path.join(root, name))
    if not cube_paths:
        return {"status": "skipped", "reason": "no Phase-1 cube cache to score"}
    cards_dir = os.path.join(output_dir, "cards")
    os.makedirs(cards_dir, exist_ok=True)
    made = []
    for checkpoint_path in checkpoint_paths[:4]:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = payload.get("model", payload)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        base = int(state["stem.weight"].shape[0])
        in_channels = int(state["stem.weight"].shape[1])
        arm_name = os.path.basename(os.path.dirname(checkpoint_path))
        padding_mode = "zeros" if "zero" in arm_name.lower() else "replicate"
        model = Ink3DNet(
            base=base,
            voxel_um=9.6,
            use_structure_tensor=in_channels > 1,
            padding_mode=padding_mode,
            use_checkpointing=False,
        )
        model.load_state_dict(state, strict=True)
        model.eval()
        model.to(device)
        with np.load(cube_paths[0], allow_pickle=False) as cube:
            volume = np.asarray(cube["volume"], dtype=np.uint8)
            coords = np.asarray(cube["coords"], dtype=np.int64)
            values = np.asarray(cube["values"], dtype=np.float32)
        prob = sliding_window_predict(
            model,
            volume.astype(np.float32) / 255.0,
            device=device,
            crop=96,
            stride=48,
            blend="hann",
        )
        label_dense = np.zeros(volume.shape, dtype=np.float32)
        if coords.shape[0]:
            label_dense[coords[:, 0], coords[:, 1], coords[:, 2]] = values
        safe = "".join(
            character if character.isalnum() else "_"
            for character in os.path.basename(checkpoint_path)
        )
        path = os.path.join(cards_dir, "phase1_regenerated_" + arm_name + "_" + safe + ".png")
        render_visual_card(
            volume.astype(np.float32) / 255.0,
            label_dense,
            prob,
            9.6,
            path,
            title="Phase-1 " + arm_name + " | rebuilt with fixed card layout",
            model_crop=96,
        )
        made.append(path)
    return {"status": "ok", "cards": made}


def run_audit_suite(
    checkpoint,
    mode="official_stos",
    manifest_path=None,
    parquet_path=None,
    cache_dir=DEFAULT_CACHE_DIR,
    out_dir=DEFAULT_OUT_DIR,
    device="cpu",
    max_cubes=None,
    n_boot=200,
    workers=8,
    verify_sha=True,
    need_replicate=True,
    phase1_root=None,
    force_cache=False,
    skip_tiling=False,
):
    """Run the complete diagnostic suite and write JSON, cards, and report."""
    if max_cubes is None:
        max_cubes = dict(DEFAULT_MAX_CUBES)
    started = time.time()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "cards"), exist_ok=True)
    manifest = load_verified_manifest(manifest_path or DEFAULT_VERIFIED_MANIFEST)
    records, label_meta = load_stos_labels(parquet_path, verify_sha256=True)
    partitions = partition_records(records)
    level = 0 if mode == "official_stos" else 1
    cube = MAIN_CUBE if mode == "official_stos" else INK3D_CUBE
    _log("[MANIFEST] " + str(manifest.get("generated_utc", "unknown")))
    _log("[LABELS] " + str(label_meta["n_records"]) + " seed scribbles, "
         + str(label_meta["n_points"]) + " level-0 voxels")
    for split in ("val_1667", "val", "test"):
        _log(
            "  [SPLIT] " + split + " records " + str(len(partitions[split]))
            + " points " + str(sum(int(record["n_points"]) for record in partitions[split]))
        )
    index = ensure_cube_cache(
        records,
        partitions,
        manifest,
        mode,
        cache_dir,
        max_cubes,
        level,
        cube,
        workers=workers,
        force=force_cache,
    )
    eval_entries = _add_voxel_um(
        [entry for entry in index["entries"] if entry["kind"] == "eval"], manifest
    )
    tiling_entries = _add_voxel_um(
        [entry for entry in index["entries"] if entry["kind"] == "tiling"], manifest
    )
    if mode == "official_stos":
        backend = OfficialBackend(
            checkpoint, device=device, verify_sha=verify_sha,
            need_replicate=need_replicate,
        )
    else:
        backend = Ink3DBackend(checkpoint, device=device)
    _log("[MODEL] loaded " + mode + " on " + str(device))
    evaluation = {}
    native_eval = {}
    replicate_eval = {}
    for split in ("val_1667", "val", "test"):
        entries = [entry for entry in eval_entries if entry["split"] == split]
        if not entries:
            _log("[WARN] no eval cubes for split " + split)
            continue
        _log("[EVAL] " + split + " native on " + str(len(entries)) + " cubes")
        native = _evaluate_entries(
            backend, entries, split, "native", n_boot, keep_card=True
        )
        native_eval[split] = native
        evaluation[split] = {"native": native["metrics"]}
        if backend.replicate is not None:
            _log("[EVAL] " + split + " replicate_swap on " + str(len(entries)) + " cubes")
            replicate = _evaluate_entries(
                backend, entries, split, "replicate_swap", n_boot, keep_card=False
            )
            replicate_eval[split] = replicate
            evaluation[split]["replicate_swap"] = replicate["metrics"]
    combined = {}
    if native_eval:
        y, s, lab, sid, null = _combine_arrays(
            [item["arrays"] for item in native_eval.values() if item["arrays"]]
        )
        combined["native"] = _metric_block(y, s, lab, sid, null, n_boot)
        combined["native"]["n_points_before_dedup"] = int(y.size)
    if replicate_eval:
        y, s, lab, sid, null = _combine_arrays(
            [item["arrays"] for item in replicate_eval.values() if item["arrays"]]
        )
        combined["replicate_swap"] = _metric_block(y, s, lab, sid, null, n_boot)
    tiling = {}
    tiling_arrays = {}
    tiling_cards = []
    if tiling_entries and not skip_tiling:
        arms = ["native_uniform", "native_hann"]
        if backend.replicate is not None:
            arms.append("replicate_swap_hann")
        _log("[TILING] " + str(len(tiling_entries)) + " cubes, arms " + str(arms))
        tiling, tiling_arrays, tiling_cards = _evaluate_tiling(
            backend, tiling_entries, arms, n_boot
        )
    papyrus_mean = _papyrus_mean_intensity(eval_entries)
    constant_glow = {}
    if mode == "official_stos":
        _log("[GLOW] constant-crop native vs replicate_swap")
        constant_glow = _save_constant_glow(
            backend,
            [0.0, 0.5, papyrus_mean],
            4.0 * float(_voxel_um(manifest, "PHerc1667", 0)),
            out_dir,
        )
    visual_cards = _save_visual_cards(backend, native_eval, out_dir)
    tiling_cards_paths = _save_tiling_cards(backend, tiling_cards, out_dir)
    phase1 = _regenerate_phase1_cards(phase1_root, out_dir, device=device)
    elapsed = time.time() - started
    results = {
        "audit_version": AUDIT_VERSION,
        "generated_utc": utc_now(),
        "author": "Yassir Essai <yassirarchivist@proton.me>",
        "license": "MIT",
        "mode": mode,
        "scope": OFFICIAL_CAVEAT if mode == "official_stos" else "ink3d diagnostic",
        "checkpoint": {
            "path": os.path.abspath(checkpoint),
            "sha256": sha256_file(checkpoint),
            "bytes": int(os.path.getsize(checkpoint)),
            "expected_sha256": CHECKPOINT_SHA256 if mode == "official_stos" else None,
            "sha256_match": (
                sha256_file(checkpoint) == CHECKPOINT_SHA256
                if mode == "official_stos"
                else None
            ),
        },
        "verified_manifest_path": os.path.abspath(manifest_path or DEFAULT_VERIFIED_MANIFEST),
        "label_meta": label_meta,
        "input_contract": {
            "level": int(level),
            "cube": int(cube),
            "level0_pitch_um": {
                scroll: float(manifest["volumes"][scroll].get("native_pitch_um", 0.0))
                for scroll in ALL_SCROLLS
            },
            "official_crop_voxels": INPUT_CROP if mode == "official_stos" else 96,
            "official_output_stride": OUTPUT_STRIDE if mode == "official_stos" else 1,
            "normalization": "uint8 / 255.0",
            "official_native_padding_mode": "zeros" if mode == "official_stos" else None,
        },
        "cache": {
            "path": os.path.abspath(cache_dir),
            "elapsed_seconds": index.get("elapsed_seconds"),
            "n_cubes": index.get("n_cubes"),
            "total_bytes": index.get("total_bytes"),
            "signature": index.get("signature"),
            "entries": [
                {
                    "name": entry["name"],
                    "kind": entry["kind"],
                    "split": entry["split"],
                    "scroll": entry["scroll"],
                    "origin": entry["origin"],
                    "cube": entry["cube"],
                    "level": entry["level"],
                    "sha256": entry["sha256"],
                    "bytes": entry["bytes"],
                    "n_targets": entry["n_targets"],
                    "n_positive": entry["n_positive"],
                    "n_negative": entry["n_negative"],
                }
                for entry in index["entries"]
            ],
        },
        "papyrus_mean_intensity": papyrus_mean,
        "constant_crop_border_glow": constant_glow,
        "evaluation": evaluation,
        "combined": combined,
        "tiling": tiling,
        "visual_cards": visual_cards,
        "tiling_cards": tiling_cards_paths,
        "phase1_regenerated_cards": phase1,
        "elapsed_seconds": round(float(elapsed), 1),
    }
    json_path = os.path.join(out_dir, "PATHC_OFFICIAL_STOS_AUDIT.json")
    tmp = json_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, json_path)
    report_path = os.path.join(out_dir, "OFFICIAL_STOS_AUDIT_REPORT.md")
    report = build_report(results)
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(report)
    _write_sha256sums(out_dir)
    _log("[DONE] " + json_path)
    _log("[DONE] " + report_path)
    _log("[DONE] elapsed " + str(round(elapsed, 1)) + " s")
    return results


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _metric_table(metrics):
    if not metrics or metrics.get("status") != "ok":
        reason = "n/a" if not metrics else metrics.get("status", "n/a")
        return "| metric | value |\n|---|---|\n| status | " + str(reason) + " |\n"
    all_class = metrics["all_class"]
    papyrus = metrics["papyrus_only_air_excluded"]
    fpr = metrics["stratified_fpr"]
    lines = [
        "| metric | value |",
        "|---|---|",
        "| voxels | " + str(all_class["n_voxels"]) + " |",
        "| positives | " + str(all_class["n_positive"]) + " |",
        "| negatives | " + str(all_class["n_voxels"] - all_class["n_positive"]) + " |",
        "| ROC-AUC | " + _fmt(all_class["roc_auc"]) + " |",
        "| ROC-AUC 95% CI | [" + _fmt(all_class["roc_auc_ci95"][0]) + ", "
        + _fmt(all_class["roc_auc_ci95"][1]) + "] |",
        "| PR-AUC (AP) | " + _fmt(all_class["pr_auc_average_precision"]) + " |",
        "| PR-AUC 95% CI | [" + _fmt(all_class["pr_auc_ci95"][0]) + ", "
        + _fmt(all_class["pr_auc_ci95"][1]) + "] |",
        "| Dice at 0.5 | " + _fmt(all_class["dice_at_0p5"]) + " |",
        "| best Dice | " + _fmt(all_class["best_dice"]) + " |",
        "| best threshold | " + _fmt(all_class["best_threshold"], 2) + " |",
        "| scribble clusters | " + str(all_class["n_scribble_clusters"]) + " |",
        "",
        "Air-excluded papyrus-only:",
        "",
        "| metric | value |",
        "|---|---|",
        "| air voxels excluded | " + str(papyrus["n_air_excluded"]) + " |",
        "| papyrus voxels | " + str(papyrus["n_voxels"]) + " |",
        "| papyrus ROC-AUC | " + _fmt(papyrus["roc_auc"]) + " |",
        "| papyrus ROC-AUC 95% CI | [" + _fmt(papyrus["roc_auc_ci95"][0]) + ", "
        + _fmt(papyrus["roc_auc_ci95"][1]) + "] |",
        "| papyrus PR-AUC | " + _fmt(papyrus["pr_auc_average_precision"]) + " |",
        "| papyrus PR-AUC 95% CI | [" + _fmt(papyrus["pr_auc_ci95"][0]) + ", "
        + _fmt(papyrus["pr_auc_ci95"][1]) + "] |",
        "| papyrus Dice at 0.5 | " + _fmt(papyrus["dice_at_0p5"]) + " |",
        "| papyrus best Dice | " + _fmt(papyrus["best_dice"]) + " |",
        "| papyrus best threshold | " + _fmt(papyrus["best_threshold"], 2) + " |",
        "",
    ]
    lines.append(
        "Stratified FPR at 0.5 and calibrated "
        + _fmt(fpr["calibrated_threshold"], 2) + ":"
    )
    lines.append("")
    lines.append("| class | n | FPR at 0.5 | FPR calibrated | delta |")
    lines.append("|---|---|---|---|---|")
    for cls in fpr["negative_classes"]:
        row_05 = fpr["at_0p5"][cls]
        row_cal = fpr["at_calibrated"][cls]
        lines.append(
            "| " + cls + " | " + str(row_05["n"]) + " | " + _fmt(row_05["fpr"])
            + " | " + _fmt(row_cal["fpr"]) + " | "
            + _fmt(fpr["fpr_delta_calibrated_minus_0p5"][cls]) + " |"
        )
    null = metrics.get("rotated_axis_null", {})
    lines.append("")
    lines.append(
        "Rotated-axis null: ROC-AUC " + _fmt(null.get("roc_auc"))
        + ", PR-AUC " + _fmt(null.get("pr_auc_average_precision"))
        + " (papyrus-only ROC-AUC " + _fmt(null.get("papyrus_only_roc_auc")) + ")."
    )
    return "\n".join(lines) + "\n"


def build_report(results):
    lines = []
    lines.append("# Official STOS 3D ink checkpoint: zero-trust diagnostic audit")
    lines.append("")
    lines.append("Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.")
    lines.append("")
    lines.append("Generated: " + str(results["generated_utc"]))
    lines.append("")
    lines.append("## Scope and honesty statement")
    lines.append("")
    lines.append(
        "The audited checkpoint is `stos-25.57m-linear-fs4.pt` from "
        "`scrollprize/stos`, SHA-256 `" + str(results["checkpoint"]["sha256"]) + "`."
    )
    lines.append("")
    lines.append(
        "**" + OFFICIAL_CAVEAT + ".** The official checkpoint was trained "
        "on all six STOS scrolls, so `val_1667`, `val` (PHercParis4), and "
        "`test` (PHerc0814, PHerc0009B, PHerc0500P2) are diagnostic slices "
        "of in-distribution data, not held-out generalization estimates. "
        "They are still useful for comparing architectures, padding modes, "
        "and the papyrus-versus-air shortcut on identical voxels."
    )
    lines.append("")
    lines.append(
        "Evaluation samples deterministic, class-balanced 128^3 level-0 "
        "cubes around human scribble voxels. It is not an exhaustive "
        "full-volume benchmark. Every cube SHA-256 is in the audit JSON."
    )
    lines.append("")
    lines.append("## Verified input contract")
    lines.append("")
    contract = results["input_contract"]
    lines.append("| property | verified value |")
    lines.append("|---|---|")
    lines.append("| OME-Zarr level | " + str(contract["level"]) + " (native ~2.4 um) |")
    lines.append("| model crop | " + str(contract["official_crop_voxels"]) + "^3 |")
    lines.append("| output stride | " + str(contract["official_output_stride"]) + " (centres 4j + 1.5) |")
    lines.append("| normalization | " + str(contract["normalization"]) + " |")
    lines.append("| native padding | " + str(contract["official_native_padding_mode"]) + " |")
    lines.append(
        "| level-0 pitch um | "
        + ", ".join(
            key + "=" + _fmt(value, 3)
            for key, value in contract["level0_pitch_um"].items()
        )
        + " |"
    )
    lines.append("")
    lines.append("## Border glow on a constant cube")
    lines.append("")
    lines.append(
        "All-valid constant cubes were run at the official 128^3 crop. "
        "The readout is the 31^3 stride-4 lattice. `border_glow` is the "
        "border-shell mean probability minus the centre mean probability. "
        "The replicate hot-swap preserves every weight and sets "
        "`padding_mode=replicate` on all 49 3x3x3 convolutions."
    )
    lines.append("")
    lines.append("| constant value | native glow | replicate glow | reduction | native range | replicate range |")
    lines.append("|---|---|---|---|---|---|")
    for key in sorted(results["constant_crop_border_glow"], key=float):
        row = results["constant_crop_border_glow"][key]
        lines.append(
            "| " + _fmt(row["value"], 3) + " | " + _fmt(row["native"]["border_glow"], 6)
            + " | " + _fmt(row["replicate_swap"]["border_glow"], 6)
            + " | " + _fmt(row["glow_reduction_factor"], 2) + "x"
            + " | " + _fmt(row["native"]["output_max_minus_min"], 6)
            + " | " + _fmt(row["replicate_swap"]["output_max_minus_min"], 6) + " |"
        )
    lines.append("")
    lines.append(
        "The replicate swap sharply reduces zero-padding glow but does not "
        "make the constant-crop output exactly constant, because the "
        "official decoder uses `ConvTranspose3d`, which has no padding "
        "mode and therefore keeps a half-kernel boundary pattern."
    )
    lines.append("")
    lines.append("## Main point-level evaluation (native official crop)")
    lines.append("")
    for split in ("val_1667", "val", "test"):
        if split not in results["evaluation"]:
            continue
        lines.append("### " + split)
        lines.append("")
        lines.append(_metric_table(results["evaluation"][split].get("native")))
    if "combined" in results and "native" in results["combined"]:
        lines.append("### Combined diagnostic sample")
        lines.append("")
        lines.append(_metric_table(results["combined"]["native"]))
    if any(
        split in results["evaluation"] and "replicate_swap" in results["evaluation"][split]
        for split in ("val_1667", "val", "test")
    ):
        lines.append("## Replicate-swap point-level comparison")
        lines.append("")
        lines.append(
            "Same cubes, same voxels, same native crop, with replicate "
            "padding hot-swapped into every 3x3x3 convolution."
        )
        lines.append("")
        for split in ("val_1667", "val", "test"):
            if split not in results["evaluation"]:
                continue
            rep = results["evaluation"][split].get("replicate_swap")
            if rep:
                lines.append("### " + split)
                lines.append("")
                lines.append(_metric_table(rep))
    if results.get("tiling"):
        lines.append("## Uniform versus Hann tiling and seam discontinuity")
        lines.append("")
        lines.append(
            "A 192^3 level-0 cube was selected per scroll (five cubes covering "
            "PHerc1667, PHercParis4, PHerc0814, PHerc0009B, and PHerc0500P2) "
            "and tiled with 128^3 windows at stride 64. `seam_ratio` is the "
            "mean absolute one-voxel gradient across tile-boundary planes "
            "divided by the interior-plane gradient on the 31^3 stride-4 "
            "lattice."
        )
        lines.append("")
        lines.append("| arm | mean seam ratio | mean boundary grad | mean interior grad | ROC-AUC | papyrus ROC-AUC |")
        lines.append("|---|---|---|---|---|---|")
        for arm, metrics in results["tiling"].items():
            if metrics.get("status") != "ok":
                continue
            rows = metrics.get("seam_ratios", [])
            ratios = [row["seam_ratio"] for row in rows if row["seam_ratio"] is not None]
            boundaries = [row["boundary_grad"] for row in rows if row["boundary_grad"] is not None]
            interiors = [row["interior_grad"] for row in rows if row["interior_grad"] is not None]
            ratio = float(np.mean(ratios)) if ratios else None
            lines.append(
                "| " + arm + " | " + _fmt(ratio, 4)
                + " | " + _fmt(float(np.mean(boundaries)) if boundaries else None, 6)
                + " | " + _fmt(float(np.mean(interiors)) if interiors else None, 6)
                + " | " + _fmt(metrics["all_class"]["roc_auc"])
                + " | " + _fmt(metrics["papyrus_only_air_excluded"]["roc_auc"])
                + " |"
            )
        lines.append("")
        lines.append(_metric_table(results["tiling"].get("native_hann")))
    if results.get("phase1_regenerated_cards", {}).get("status") == "ok":
        lines.append("## Phase-1 regenerated cards")
        lines.append("")
        for path in results["phase1_regenerated_cards"]["cards"]:
            lines.append("- `" + path + "`")
        lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append("- `PATHC_OFFICIAL_STOS_AUDIT.json`: full metrics, cube SHA-256 values, and per-scroll breakdown.")
    lines.append("- `cards/`: border-glow, tiling, and 4-panel visual cards.")
    lines.append("- `SHA256SUMS`: artifact hashes.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "1. Point metrics score human scribble voxels, not every voxel in a "
        "cube. Unlabelled CT is never treated as a negative."
    )
    lines.append(
        "2. Cubes are sampled by a deterministic class-balanced plan; "
        "larger samples will tighten the bootstrap intervals."
    )
    lines.append(
        "3. The checkpoint is in-distribution on every scroll; nothing in "
        "this report is a zero-shot LOSO claim."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def _write_sha256sums(out_dir):
    rows = []
    for root, dirnames, filenames in os.walk(out_dir):
        dirnames[:] = sorted(
            name for name in dirnames if name not in ("__pycache__", ".ipynb_checkpoints")
        )
        for name in sorted(filenames):
            if name in ("SHA256SUMS", "SHA256SUMS.tmp"):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, out_dir)
            rows.append(sha256_file(path) + "  " + rel)
    rows.sort(key=lambda row: row.split("  ", 1)[1])
    tmp = os.path.join(out_dir, "SHA256SUMS.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write("\n".join(rows) + "\n")
    os.replace(tmp, os.path.join(out_dir, "SHA256SUMS"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("official_stos", "ink3d"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=DEFAULT_VERIFIED_MANIFEST)
    parser.add_argument("--parquet", default=None)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default="cuda" if _cuda_available() else "cpu")
    parser.add_argument("--val1667-cubes", type=int, default=DEFAULT_MAX_CUBES["val_1667"])
    parser.add_argument("--val-cubes", type=int, default=DEFAULT_MAX_CUBES["val"])
    parser.add_argument("--test-cubes", type=int, default=DEFAULT_MAX_CUBES["test"])
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-verify-sha", action="store_true")
    parser.add_argument("--skip-tiling", action="store_true")
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--phase1-root", default=None)
    return parser.parse_args(argv)


def _cuda_available():
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def main(argv=None):
    args = parse_args(argv)
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = DEFAULT_OUT_DIR if args.mode == "official_stos" else os.path.join(
            "metrics", "pathc_ink3d"
        )
    results = run_audit_suite(
        checkpoint=args.checkpoint,
        mode=args.mode,
        manifest_path=args.manifest,
        parquet_path=args.parquet,
        cache_dir=args.cache_dir,
        out_dir=out_dir,
        device=args.device,
        max_cubes={
            "val_1667": int(args.val1667_cubes),
            "val": int(args.val_cubes),
            "test": int(args.test_cubes),
        },
        n_boot=int(args.n_boot),
        workers=int(args.workers),
        verify_sha=not args.no_verify_sha and args.mode == "official_stos",
        phase1_root=args.phase1_root,
        force_cache=bool(args.force_cache),
        skip_tiling=bool(args.skip_tiling),
    )
    summary = {
        "mode": results["mode"],
        "checkpoint_sha256": results["checkpoint"]["sha256"],
        "scope": results["scope"],
        "constant_crop_border_glow": {
            key: {
                "native_glow": row["native"]["border_glow"],
                "replicate_glow": row["replicate_swap"]["border_glow"],
            }
            for key, row in results["constant_crop_border_glow"].items()
        },
        "splits": {
            split: {
                arm: {
                    "roc_auc": metrics.get("all_class", {}).get("roc_auc"),
                    "papyrus_only_roc_auc": metrics.get(
                        "papyrus_only_air_excluded", {}
                    ).get("roc_auc"),
                }
                for arm, metrics in arms.items()
            }
            for split, arms in results["evaluation"].items()
        },
        "tiling": {
            arm: {
                "seam_ratio_mean": float(
                    np.mean(
                        [
                            row["seam_ratio"]
                            for row in metrics.get("seam_ratios", [])
                            if row["seam_ratio"] is not None
                        ]
                    )
                )
                if metrics.get("seam_ratios")
                else None,
                "all_class_roc_auc": (
                    metrics.get("all_class") or {}
                ).get("roc_auc"),
            }
            for arm, metrics in results["tiling"].items()
        },
        "elapsed_seconds": results["elapsed_seconds"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
