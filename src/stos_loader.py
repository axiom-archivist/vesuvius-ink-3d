"""Strict STOS loader, spatial splits, and compact scribble-cube cacher.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Data source (live verified by ``src/probe_stos_dataset.py``):
``https://huggingface.co/buckets/scrollprize/datasets/tree/stos``.

Label semantics
---------------
``stos_ink_labels.parquet`` stores one row per scribble or grown region.
Seed scribbles have ``grown == False``.  Duplicate rows for one
``scribble_id`` are stroke segments and are merged before use.  Level-0
``points_zyx`` are sub-voxel floats and are rounded to the nearest
level-0 voxel; every model and cache coordinate below is level 1
(``level = 1``, ``level0_voxel // 2``), where the pitch is about 4.8 um.

Strict split law
----------------
* Train: PHerc0139 seed scribbles, the PHercParis4 train-z half whose
  level-1 bounding boxes end at or below
  ``PHERCPARIS4_Z_TRAIN_MAX_L1 = 23000``, and the upper-z portion of
  PHerc1667 whose level-1 bounding boxes start at or above
  ``PHERC1667_Z_TRAIN_MIN_L1 = 7564``.
* In-scroll validation: PHercParis4 scribbles whose level-1 bounding
  boxes start at or above ``PHERCPARIS4_Z_VAL_MIN_L1 = 23064``, plus a
  held-out lower-z PHerc1667 band whose boxes end at or below
  ``PHERC1667_Z_VAL_MAX_L1 = 7499``.  Both boundaries drop a 64-voxel
  Level-1 guard band.
* Unseen zero-shot LOSO test: all seed scribbles of PHerc0814,
  PHerc0009B and PHerc0500P2.
* Grown ribbons are never used, for training or evaluation.

Cube caching
------------
A deterministic greedy set-cover places compact 160^3 level-1 cubes at
32-voxel-aligned origins.  Cube origins are chosen so a cube is aligned
to at most two 128-voxel Zarr chunks per axis, which keeps each anonymous
S3 read to eight chunks.  Each cube stores the uint8 CT volume plus exact
sparse ``(coords, label_values, label_strings, scribble_ids)`` arrays.
The raw ``stos_cache/`` directory is git-ignored and excluded from Drive.
"""

import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import threading
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE_DIR = os.path.join(ROOT, "stos_cache")
DEFAULT_PARQUET = os.path.join(DEFAULT_CACHE_DIR, "stos_ink_labels.parquet")
DEFAULT_INDEX = os.path.join(DEFAULT_CACHE_DIR, "index.json")
DEFAULT_VERIFIED_MANIFEST = os.path.join(ROOT, "docs", "VERIFIED_STOS_MANIFEST.json")

HF_RESOLVE_TEMPLATE = (
    "https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/{name}"
)
S3_ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PARQUET_NAME = "stos_ink_labels.parquet"
PARQUET_SHA256 = "cca25004a999cf847677d3979f6c4ab192ee7705f20236da3703e9bdae3151b8"
MANIFEST_NAME = "manifest.json"
MANIFEST_SHA256 = "a2814352549a82e978d32ca9bc60a49febf8dc46255239007985b62ba5371f42"

TRAIN_SCROLLS = ("PHerc1667", "PHerc0139")
TEST_SCROLLS = ("PHerc0814", "PHerc0009B", "PHerc0500P2")
VAL_SCROLL = "PHercParis4"
ALL_SCROLLS = (
    "PHerc1667",
    "PHerc0139",
    "PHercParis4",
    "PHerc0814",
    "PHerc0009B",
    "PHerc0500P2",
)
NEGATIVE_LABELS = ("no_ink", "verso", "verso_fibre", "air")
POSITIVE_LABEL = "ink"
TRAIN_LEVEL = 1
CUBE = 160
ALIGN = 32
MODEL_CROP = 96
PHERCPARIS4_Z_TRAIN_MAX_L1 = 23000
PHERCPARIS4_Z_VAL_MIN_L1 = 23064
PHERC1667_Z_VAL_MAX_L1 = 7499
PHERC1667_Z_TRAIN_MIN_L1 = 7564
GUARD_L1 = 64
TRAIN_CAP = 96
TRAIN_CUBE_ALLOCATION = {
    "PHerc1667": 42,
    "PHerc0139": 30,
    "PHercParis4": 24,
}
VAL_1667_CAP = 20
VAL_1667_MAX_CUBES = 24
VAL_1667_REQUIRED_LABELS = (
    "ink",
    "no_ink",
    "verso",
    "verso_fibre",
    "air",
)
CACHE_VERSION = 2


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_stos_file(name, dest_dir=DEFAULT_CACHE_DIR, force=False, timeout=900):
    """Anonymous download of one live-verified ``stos`` bucket file.

    The direct resolve URL redirects to the public Hugging Face Xet CDN;
    ``urllib`` follows the redirect automatically.  Writes a partial file
    and atomically renames it, so an interrupted download can never be
    mistaken for a valid cache entry.
    """
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, name)
    expected = None
    if name == PARQUET_NAME:
        expected = PARQUET_SHA256
    elif name == MANIFEST_NAME:
        expected = MANIFEST_SHA256
    if os.path.exists(dest) and not force:
        if expected is None or sha256_of(dest) == expected:
            return dest
    url = HF_RESOLVE_TEMPLATE.format(name=name)
    tmp = dest + ".part"
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "vesuvius-ink3d-phase1/1.0",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        with open(tmp, "wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
    os.replace(tmp, dest)
    if expected is not None:
        digest = sha256_of(dest)
        if not (digest == expected):
            raise AssertionError(
                "SHA-256 mismatch for " + name + ": expected " + expected
                + ", got " + digest
            )
    return dest


def load_verified_manifest(path=None):
    if path is None:
        path = os.environ.get("VERIFIED_STOS_MANIFEST", DEFAULT_VERIFIED_MANIFEST)
    if not os.path.exists(path):
        raise FileNotFoundError(
            "verified STOS manifest not found at " + path
            + "; run src/probe_stos_dataset.py first"
        )
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if "volumes" not in manifest or "parquet" not in manifest:
        raise AssertionError("verified manifest is missing volumes or parquet metadata")
    missing = [scroll for scroll in ALL_SCROLLS if scroll not in manifest["volumes"]]
    if missing:
        raise AssertionError("verified manifest is missing scrolls: " + str(missing))
    return manifest


def lower_bounds_from_manifest(manifest):
    shapes = {}
    pitches = {}
    for scroll in ALL_SCROLLS:
        volume = manifest["volumes"][scroll]
        shapes[scroll] = tuple(int(value) for value in volume["levels"]["1"]["shape_zyx"])
        pitches[scroll] = float(volume["level1_pitch_um"])
    return shapes, pitches


# ---------------------------------------------------------------------------
# Parquet loading and record merging
# ---------------------------------------------------------------------------

def _round_level0_to_int(points):
    """Round sub-voxel level-0 floats to nearest voxel, then floor to level 1."""
    rounded = np.floor(np.asarray(points, dtype=np.float32) + 0.5).astype(np.int32)
    return rounded


def load_stos_labels(path=None, verify_sha256=True, seed_only=True):
    """Load and merge STOS scribbles into per-``scribble_id`` records.

    Returns ``(records, meta)`` where every record is a dict with
    ``scroll``, ``scribble_id``, ``label``, ``parent_id``, ``n_points``,
    ``points_level0`` (N,3 int32), ``points_level1`` (N,3 int32), and
    level-1 bounding boxes.  Duplicate rows of one scribble are merged by
    concatenating their stroke segments.
    """
    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except Exception as exc:
        raise RuntimeError("pyarrow is required to load STOS labels: " + str(exc))
    if path is None:
        path = DEFAULT_PARQUET
    if not os.path.exists(path):
        path = download_stos_file(PARQUET_NAME, os.path.dirname(path) or DEFAULT_CACHE_DIR)
    if verify_sha256:
        digest = sha256_of(path)
        if not (digest == PARQUET_SHA256):
            raise AssertionError(
                "stos parquet SHA-256 mismatch: expected " + PARQUET_SHA256
                + ", got " + digest
            )
    parquet_file = pq.ParquetFile(path)
    merged_points = {}
    merged_rows = {}
    label_conflicts = 0
    for batch in parquet_file.iter_batches(
        batch_size=128,
        columns=["scroll", "scribble_id", "label", "grown", "parent_id", "points_zyx"],
    ):
        if seed_only:
            batch = batch.filter(pc.equal(batch.column(3), False))
            if batch.num_rows == 0:
                continue
        scrolls = batch.column(0).to_pylist()
        ids = batch.column(1).to_pylist()
        labels = batch.column(2).to_pylist()
        parents = batch.column(4).to_pylist()
        points = batch.column(5)
        offsets = points.offsets.to_numpy()
        flat = points.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3)
        for row_index in range(batch.num_rows):
            key = (scrolls[row_index], ids[row_index])
            start = int(offsets[row_index])
            end = int(offsets[row_index + 1])
            if end <= start:
                continue
            rounded = _round_level0_to_int(flat[start:end])
            if key in merged_points:
                if not (merged_rows[key]["label"] == labels[row_index]):
                    label_conflicts += 1
                    continue
                merged_points[key].append(rounded)
                merged_rows[key]["n_rows"] += 1
            else:
                merged_points[key] = [rounded]
                merged_rows[key] = {
                    "scroll": scrolls[row_index],
                    "scribble_id": ids[row_index],
                    "label": labels[row_index],
                    "parent_id": parents[row_index],
                    "n_rows": 1,
                }
    records = []
    total_points = 0
    for key in sorted(merged_points):
        points = np.concatenate(merged_points[key], axis=0)
        # Deduplicate exact repeated voxels inside one scribble.
        points = np.unique(points, axis=0)
        points_l1 = points // 2
        levels = [points_l1[:, axis] for axis in range(3)]
        record = dict(merged_rows[key])
        record["n_points"] = int(points.shape[0])
        record["points_level0"] = points.astype(np.int32, copy=False)
        record["points_level1"] = points_l1.astype(np.int32, copy=False)
        record["bbox_l1_min"] = [int(levels[axis].min()) for axis in range(3)]
        record["bbox_l1_max"] = [int(levels[axis].max()) for axis in range(3)]
        record["bbox_level0_min"] = [int(points[:, axis].min()) for axis in range(3)]
        record["bbox_level0_max"] = [int(points[:, axis].max()) for axis in range(3)]
        total_points += int(points.shape[0])
        records.append(record)
    meta = {
        "parquet": path,
        "parquet_sha256": sha256_of(path),
        "seed_only": bool(seed_only),
        "n_records": len(records),
        "n_points": int(total_points),
        "duplicate_label_rows_skipped": int(label_conflicts),
        "level": TRAIN_LEVEL,
        "pitch_note": "points_level1 = rounded level0 voxel // 2",
    }
    return records, meta


# ---------------------------------------------------------------------------
# Strict spatial split law
# ---------------------------------------------------------------------------

def partition_record(record):
    """Assign one seed scribble to a strict spatial partition."""
    if record["scroll"] in TEST_SCROLLS:
        return "test"
    if record["scroll"] == "PHerc1667":
        z_min = int(record["bbox_l1_min"][0])
        z_max = int(record["bbox_l1_max"][0])
        if z_max <= PHERC1667_Z_VAL_MAX_L1:
            return "val_1667"
        if z_min >= PHERC1667_Z_TRAIN_MIN_L1:
            return "train"
        return "guard"
    if record["scroll"] in TRAIN_SCROLLS:
        return "train"
    if record["scroll"] == VAL_SCROLL:
        z_min = int(record["bbox_l1_min"][0])
        z_max = int(record["bbox_l1_max"][0])
        if z_max <= PHERCPARIS4_Z_TRAIN_MAX_L1:
            return "train"
        if z_min >= PHERCPARIS4_Z_VAL_MIN_L1:
            return "val"
        return "guard"
    raise ValueError("unexpected scroll in STOS record: " + str(record["scroll"]))


def partition_records(records):
    partitions = {"train": [], "val": [], "val_1667": [], "test": [], "guard": []}
    for record in records:
        partitions[partition_record(record)].append(record)
    return partitions


def _half_open_box(record):
    lo = record["bbox_l1_min"]
    hi = record["bbox_l1_max"]
    return tuple((int(lo[axis]), int(hi[axis]) + 1) for axis in range(3))


def assert_partition_laws(partitions, guard=GUARD_L1):
    """Enforce the zero-overlap law and the exact scroll membership."""
    train_scrolls = {record["scroll"] for record in partitions["train"]}
    val_scrolls = {record["scroll"] for record in partitions["val"]}
    val_1667_scrolls = {record["scroll"] for record in partitions["val_1667"]}
    if not (train_scrolls == set(TRAIN_SCROLLS) | {VAL_SCROLL}):
        raise AssertionError("unexpected train scrolls: " + str(sorted(train_scrolls)))
    if not (val_scrolls == {VAL_SCROLL}):
        raise AssertionError("unexpected val scrolls: " + str(sorted(val_scrolls)))
    if not (val_1667_scrolls == {"PHerc1667"}):
        raise AssertionError(
            "unexpected val_1667 scrolls: " + str(sorted(val_1667_scrolls))
        )
    if not partitions["val_1667"]:
        raise AssertionError("val_1667 partition is empty")
    test_scrolls = {record["scroll"] for record in partitions["test"]}
    if not (test_scrolls == set(TEST_SCROLLS)):
        raise AssertionError("unexpected test scrolls: " + str(sorted(test_scrolls)))
    if partitions["guard"]:
        guard_scrolls = {record["scroll"] for record in partitions["guard"]}
        if not guard_scrolls.issubset({VAL_SCROLL, "PHerc1667"}):
            raise AssertionError(
                "guard band contains unexpected scrolls: " + str(sorted(guard_scrolls))
            )
    from eval_and_audit import assert_zero_overlap

    paris4_train_boxes = [
        _half_open_box(record)
        for record in partitions["train"]
        if record["scroll"] == VAL_SCROLL
    ]
    paris4_val_boxes = [_half_open_box(record) for record in partitions["val"]]
    if paris4_train_boxes and paris4_val_boxes:
        assert_zero_overlap(paris4_train_boxes, paris4_val_boxes, guard=int(guard))

    pheric1667_train_boxes = [
        _half_open_box(record)
        for record in partitions["train"]
        if record["scroll"] == "PHerc1667"
    ]
    pheric1667_val_boxes = [
        _half_open_box(record) for record in partitions["val_1667"]
    ]
    if pheric1667_train_boxes and pheric1667_val_boxes:
        assert_zero_overlap(
            pheric1667_train_boxes, pheric1667_val_boxes, guard=int(guard)
        )
    guard_by_scroll = {}
    for record in partitions["guard"]:
        guard_by_scroll[record["scroll"]] = guard_by_scroll.get(record["scroll"], 0) + 1
    return {
        "train_scrolls": sorted(train_scrolls),
        "val_scrolls": sorted(val_scrolls),
        "val_1667_scrolls": sorted(val_1667_scrolls),
        "test_scrolls": sorted(test_scrolls),
        "guard_scribbles_dropped": len(partitions["guard"]),
        "guard_by_scroll": guard_by_scroll,
        "guard_l1": int(guard),
        "paris4_train_max_l1": PHERCPARIS4_Z_TRAIN_MAX_L1,
        "paris4_val_min_l1": PHERCPARIS4_Z_VAL_MIN_L1,
        "pheric1667_val_max_l1": PHERC1667_Z_VAL_MAX_L1,
        "pheric1667_train_min_l1": PHERC1667_Z_TRAIN_MIN_L1,
        "zero_overlap_verified": True,
    }


# ---------------------------------------------------------------------------
# Greedy cube planning
# ---------------------------------------------------------------------------

def cube_origin_for_bbox(bbox_min, bbox_max, shape_l1, cube=CUBE, align=ALIGN):
    """Return a 160-cube origin that contains the inclusive level-1 bbox."""
    extent = [int(bbox_max[axis]) - int(bbox_min[axis]) + 1 for axis in range(3)]
    if max(extent) > int(cube):
        return None
    origin = []
    for axis in range(3):
        dim = int(shape_l1[axis])
        if dim < int(cube):
            raise AssertionError("level-1 axis shorter than one cube")
        center = (int(bbox_min[axis]) + int(bbox_max[axis]) + 1) / 2.0
        start = int(math.floor((center - cube / 2.0) / align) * align)
        start = max(0, min(start, dim - int(cube)))
        while start > int(bbox_min[axis]):
            start -= align
        while start + int(cube) <= int(bbox_max[axis]):
            start += align
        start = max(0, min(start, dim - int(cube)))
        if start > int(bbox_min[axis]) or start + int(cube) <= int(bbox_max[axis]):
            return None
        origin.append(int(start))
    return tuple(origin)


def _candidate_coverage(records, shapes_l1, cube=CUBE):
    candidates = {}
    too_large = []
    for index, record in enumerate(records):
        origin = cube_origin_for_bbox(
            record["bbox_l1_min"], record["bbox_l1_max"], shapes_l1[record["scroll"]], cube=cube
        )
        if origin is None:
            too_large.append(index)
            continue
        key = (record["scroll"], origin)
        entry = candidates.setdefault(
            key,
            {
                "scroll": record["scroll"],
                "origin_l1": list(origin),
                "members": [],
                "n_ink_members": 0,
                "n_negative_members": 0,
                "n_points": 0,
            },
        )
        entry["members"].append(index)
        if record["label"] == POSITIVE_LABEL:
            entry["n_ink_members"] += 1
        else:
            entry["n_negative_members"] += 1
        entry["n_points"] += int(record["n_points"])
    return candidates, too_large


def _greedy_select(candidates, pool, max_cubes):
    remaining = set(pool)
    selected = []
    while remaining and (max_cubes is None or len(selected) < int(max_cubes)):
        best_key = None
        best_entry = None
        best_cover = None
        for key, entry in candidates.items():
            cover = [member for member in entry["members"] if member in remaining]
            if not cover:
                continue
            score = (
                len(cover),
                entry["n_ink_members"],
                entry["n_points"],
                -key[1][0],
                -key[1][1],
                -key[1][2],
            )
            if best_key is None or score > best_key:
                best_key = score
                best_entry = entry
                best_cover = cover
        if best_entry is None:
            break
        selected.append(
            {
                "scroll": best_entry["scroll"],
                "origin_l1": list(best_entry["origin_l1"]),
                "size_l1": int(CUBE),
                "covered_records": int(len(best_cover)),
                "n_ink_records_in_cube": int(best_entry["n_ink_members"]),
                "n_negative_records_in_cube": int(best_entry["n_negative_members"]),
                "n_points_in_cube": int(best_entry["n_points"]),
            }
        )
        remaining -= set(best_cover)
    return selected, remaining


def _covered_members(candidates, plans):
    covered = set()
    for plan in plans:
        key = (plan["scroll"], tuple(int(value) for value in plan["origin_l1"]))
        covered.update(candidates[key]["members"])
    return covered


def plan_cubes(
    records,
    shapes_l1,
    max_cubes,
    positive_share=0.8,
    cube=CUBE,
):
    """Plan compact 160^3 cubes with deterministic greedy set cover.

    Capped partitions reserve ``positive_share`` of the budget for cubes
    containing ink scribbles and the remainder for genuinely uncovered
    negative-only cubes (``no_ink``, ``verso``, ``verso_fibre``, ``air``).
    An uncapped partition (the unseen LOSO test) keeps selecting until
    every eligible scribble is covered.
    """
    candidates, too_large = _candidate_coverage(records, shapes_l1, cube=cube)
    too_large_set = set(too_large)
    all_indices = [i for i in range(len(records)) if i not in too_large_set]
    positive_indices = [i for i in all_indices if records[i]["label"] == POSITIVE_LABEL]
    negative_indices = [i for i in all_indices if records[i]["label"] != POSITIVE_LABEL]
    selected_neg = []
    if max_cubes is None:
        selected, remaining = _greedy_select(candidates, all_indices, None)
        phase = "all"
    else:
        n_pos_cap = int(math.ceil(int(max_cubes) * float(positive_share)))
        n_neg_cap = int(max_cubes) - n_pos_cap
        selected_pos, _ = _greedy_select(candidates, positive_indices, n_pos_cap)
        covered = _covered_members(candidates, selected_pos)
        uncovered_negative = [
            index for index in negative_indices if index not in covered
        ]
        selected_neg, _ = _greedy_select(
            candidates, uncovered_negative, n_neg_cap
        )
        selected = selected_pos + selected_neg
        covered = _covered_members(candidates, selected)
        remaining = set(all_indices) - covered
        free = int(max_cubes) - len(selected)
        if free > 0 and remaining:
            extra, remaining = _greedy_select(candidates, sorted(remaining), free)
            selected = selected + extra
        phase = "balanced"
    selected.sort(
        key=lambda item: (
            item["scroll"],
            item["origin_l1"][0],
            item["origin_l1"][1],
            item["origin_l1"][2],
        )
    )
    return {
        "phase": phase,
        "cubes": selected,
        "n_selected": len(selected),
        "n_records": len(records),
        "n_records_too_large": len(too_large),
        "too_large_record_keys": [
            [records[i]["scroll"], records[i]["scribble_id"]] for i in too_large
        ],
        "n_uncovered_eligible_records": len(remaining),
        "uncovered_eligible_keys": [
            [records[i]["scroll"], records[i]["scribble_id"]] for i in sorted(remaining)
        ],
        "positive_share": float(positive_share),
        "n_negative_eligible": int(len(negative_indices)),
        "n_selected_negative_pool": int(len(selected_neg)) if max_cubes is not None else None,
    }


def plan_train_cubes(
    partitions,
    shapes_l1,
    train_cap=TRAIN_CAP,
    allocation=None,
    positive_share=0.7,
):
    """Plan the train partition with explicit per-scroll cube budgets.

    The initial allocation is 42 PHerc1667 + 30 PHerc0139 + 24
    PHercParis4 train-z cubes.  Any slot a scroll cannot fill is offered
    to the other scrolls in the same deterministic order, so the total
    stays at ``train_cap`` without silently starving a scroll.
    """
    if allocation is None:
        allocation = dict(TRAIN_CUBE_ALLOCATION)
    allocation = {str(key): int(value) for key, value in allocation.items()}
    if set(allocation) != set(TRAIN_SCROLLS) | {VAL_SCROLL}:
        raise ValueError("train allocation must cover exactly the three train scrolls")
    if sum(allocation.values()) != int(train_cap):
        raise ValueError("train allocation must sum to train_cap")
    records_by_scroll = {
        scroll: [
            record for record in partitions["train"] if record["scroll"] == scroll
        ]
        for scroll in allocation
    }
    plans = {}
    for scroll in allocation:
        plans[scroll] = plan_cubes(
            records_by_scroll[scroll],
            shapes_l1,
            allocation[scroll],
            positive_share=positive_share,
        )
    total = sum(len(plan["cubes"]) for plan in plans.values())
    surplus = int(train_cap) - total
    if surplus > 0:
        for scroll in allocation:
            if surplus <= 0:
                break
            current = len(plans[scroll]["cubes"])
            trial_cap = allocation[scroll] + surplus
            trial = plan_cubes(
                records_by_scroll[scroll],
                shapes_l1,
                trial_cap,
                positive_share=positive_share,
            )
            gained = len(trial["cubes"]) - current
            if gained > 0:
                allocation[scroll] = trial_cap
                plans[scroll] = trial
                surplus -= gained
    cubes = []
    for scroll in allocation:
        cubes.extend(plans[scroll]["cubes"])
    cubes.sort(
        key=lambda item: (
            item["scroll"],
            item["origin_l1"][0],
            item["origin_l1"][1],
            item["origin_l1"][2],
        )
    )
    scroll_cube_counts = {
        scroll: int(len(plans[scroll]["cubes"])) for scroll in allocation
    }
    if len(cubes) != int(train_cap):
        raise AssertionError(
            "train plan placed " + str(len(cubes)) + " of " + str(train_cap) + " cubes"
        )
    for scroll, count in scroll_cube_counts.items():
        if count < 15:
            raise AssertionError(
                "train scroll " + scroll + " has only " + str(count)
                + " cubes (minimum 15)"
            )
    return {
        "phase": "stratified_scroll_balanced",
        "cubes": cubes,
        "n_selected": int(len(cubes)),
        "n_records": int(sum(len(records) for records in records_by_scroll.values())),
        "scroll_cube_counts": scroll_cube_counts,
        "scroll_caps": allocation,
        "positive_share": float(positive_share),
        "n_uncovered_eligible_records": int(
            sum(plan["n_uncovered_eligible_records"] for plan in plans.values())
        ),
        "n_records_too_large": int(
            sum(plan["n_records_too_large"] for plan in plans.values())
        ),
        "per_scroll": {
            scroll: {
                "n_records": int(len(records_by_scroll[scroll])),
                "n_cubes": int(len(plans[scroll]["cubes"])),
                "n_uncovered_eligible_records": int(
                    plans[scroll]["n_uncovered_eligible_records"]
                ),
                "n_records_too_large": int(plans[scroll]["n_records_too_large"]),
            }
            for scroll in allocation
        },
    }


def assert_cube_split_zero_overlap(train_plans, val_plans, guard=GUARD_L1):
    """Enforce zero-overlap between train and held-out cube boxes.

    Every scroll present in both plans is checked (PHercParis4 train-z
    versus val-z, and PHerc1667 train-z versus val_1667).  The guard is
    applied with the same half-open convention as the scribble check.
    """
    from eval_and_audit import assert_zero_overlap

    def boxes(plans, scroll):
        result = []
        for plan in plans:
            if plan["scroll"] != scroll:
                continue
            origin = plan["origin_l1"]
            result.append(
                tuple(
                    (int(origin[axis]), int(origin[axis]) + int(plan["size_l1"]))
                    for axis in range(3)
                )
            )
        return result

    train_scrolls = {plan["scroll"] for plan in train_plans}
    val_scrolls = {plan["scroll"] for plan in val_plans}
    shared = sorted(train_scrolls & val_scrolls)
    for scroll in shared:
        train_boxes = boxes(train_plans, scroll)
        val_boxes = boxes(val_plans, scroll)
        if train_boxes and val_boxes:
            assert_zero_overlap(train_boxes, val_boxes, guard=int(guard))
    return {"zero_overlap_verified": True, "scrolls": shared}


def _points_covered_mask(points, plans, scroll, cube=CUBE):
    """Boolean mask of level-1 points that fall inside any planned cube."""
    hit = np.zeros(points.shape[0], dtype=bool)
    for plan in plans:
        if plan["scroll"] != scroll:
            continue
        origin = np.asarray(plan["origin_l1"], dtype=np.int64)
        size = int(plan.get("size_l1", cube))
        hit |= np.all(
            np.logical_and(points >= origin, points < origin + size), axis=1
        )
    return hit


def plan_extra_cover(
    records,
    plans,
    shapes_l1,
    select_labels=None,
    max_extra=64,
    per_record_limit=6,
    cube=CUBE,
    align=ALIGN,
):
    """Add partial cubes until selected records' points are covered.

    Long scribbles do not fit inside one 160^3 level-1 cube.  This
    deterministic pass adds point-centred cubes for those records.  The
    in-scroll validation pass is restricted to ink (the scientifically
    important class); the unseen LOSO test pass covers every label so
    stratified FPR is computed over all of its negative scribbles.
    """
    extra = []
    existing = {
        (plan["scroll"], tuple(int(value) for value in plan["origin_l1"]))
        for plan in plans
    }
    ordered = sorted(
        records,
        key=lambda record: (
            record["label"] != POSITIVE_LABEL,
            -int(record["n_points"]),
            record["scroll"],
            record["scribble_id"],
        ),
    )
    n_uncovered_before = 0
    n_uncovered_after = 0
    n_records_with_extra = 0
    for record in ordered:
        if select_labels is not None and record["label"] not in select_labels:
            continue
        if len(extra) >= int(max_extra):
            break
        points = record["points_level1"]
        if points.shape[0] == 0:
            continue
        covered = _points_covered_mask(points, plans, record["scroll"], cube=cube)
        covered |= _points_covered_mask(points, extra, record["scroll"], cube=cube)
        remaining = points[~covered]
        if remaining.shape[0] == 0:
            continue
        n_uncovered_before += int(remaining.shape[0])
        n_records_with_extra += 1
        dims = np.asarray(shapes_l1[record["scroll"]], dtype=np.int64)
        origins = set()
        for point in remaining:
            origin = np.clip(point - int(cube) // 2, 0, dims - int(cube))
            origin = (origin // int(align)) * int(align)
            origins.add(tuple(int(value) for value in origin))
        candidates = []
        for origin in origins:
            box = np.asarray(origin, dtype=np.int64)
            mask = np.all(
                np.logical_and(remaining >= box, remaining < box + int(cube)), axis=1
            )
            candidates.append((int(mask.sum()), origin, mask))
        remaining_mask = np.ones(remaining.shape[0], dtype=bool)
        picked = 0
        while (
            remaining_mask.any()
            and picked < int(per_record_limit)
            and len(extra) < int(max_extra)
        ):
            best = max(candidates, key=lambda item: int((item[2] & remaining_mask).sum()))
            new_cover = int((best[2] & remaining_mask).sum())
            if new_cover == 0:
                break
            origin = best[1]
            key = (record["scroll"], origin)
            if key not in existing:
                extra.append(
                    {
                        "scroll": record["scroll"],
                        "origin_l1": [int(value) for value in origin],
                        "size_l1": int(cube),
                        "covered_records": 0,
                        "n_ink_records_in_cube": 0,
                        "n_negative_records_in_cube": 0,
                        "n_points_in_cube": 0,
                        "extra_cover": True,
                    }
                )
                existing.add(key)
            remaining_mask &= ~best[2]
            picked += 1
        n_uncovered_after += int(remaining_mask.sum())
    return {
        "cubes": extra,
        "n_extra_cubes": len(extra),
        "n_records_needing_extra": int(n_records_with_extra),
        "n_uncovered_points_before": int(n_uncovered_before),
        "n_uncovered_points_after": int(n_uncovered_after),
        "select_labels": None if select_labels is None else list(select_labels),
        "max_extra": int(max_extra),
        "per_record_limit": int(per_record_limit),
    }


def point_coverage(records, plans, cube=CUBE):
    """Exact point-level coverage of the final cube plan, by label."""
    totals = {}
    covered = {}
    n_records_with_uncovered = 0
    for record in records:
        points = record["points_level1"]
        if points.shape[0] == 0:
            continue
        mask = _points_covered_mask(points, plans, record["scroll"], cube=cube)
        label = record["label"]
        totals[label] = totals.get(label, 0) + int(points.shape[0])
        covered[label] = covered.get(label, 0) + int(mask.sum())
        if not bool(mask.all()):
            n_records_with_uncovered += 1
    total = int(sum(totals.values()))
    total_covered = int(sum(covered.values()))
    ink_total = int(totals.get(POSITIVE_LABEL, 0))
    ink_covered = int(covered.get(POSITIVE_LABEL, 0))
    return {
        "n_points": total,
        "n_points_covered": total_covered,
        "point_coverage_fraction": float(total_covered / total) if total else 0.0,
        "n_ink_points": ink_total,
        "n_ink_points_covered": ink_covered,
        "ink_point_coverage_fraction": float(ink_covered / ink_total) if ink_total else 0.0,
        "by_label_total": {key: int(value) for key, value in sorted(totals.items())},
        "by_label_covered": {key: int(value) for key, value in sorted(covered.items())},
        "n_records_with_uncovered_points": int(n_records_with_uncovered),
    }


def ensure_label_coverage(
    records,
    plans,
    shapes_l1,
    labels,
    max_cubes,
    cube=CUBE,
    align=ALIGN,
):
    """Add point-centred cubes until every requested label has cached voxels.

    Used by ``val_1667`` so the held-out stratified FPR table can report
    real ``verso``, ``verso_fibre``, and ``air`` negatives rather than
    silently falling back to ``n = 0``.  The total plan is capped.
    """
    extras = []
    coverage = point_coverage(records, plans)
    for label in labels:
        if coverage["by_label_covered"].get(label, 0) > 0:
            continue
        extra = plan_extra_cover(
            records,
            plans + extras,
            shapes_l1,
            select_labels=(label,),
            max_extra=1,
            per_record_limit=1,
            cube=cube,
            align=align,
        )
        extras.extend(extra["cubes"])
        coverage = point_coverage(records, plans + extras)
    missing = [
        label
        for label in labels
        if coverage["by_label_covered"].get(label, 0) <= 0
    ]
    if missing:
        raise AssertionError(
            "held-out partition is missing cached labels: " + str(missing)
        )
    if len(plans) + len(extras) > int(max_cubes):
        raise AssertionError(
            "label coverage pushed the plan to "
            + str(len(plans) + len(extras))
            + " cubes (cap "
            + str(max_cubes)
            + ")"
        )
    return extras, coverage


def https_volume_to_s3(volume_url, level=TRAIN_LEVEL):
    """Convert the verified public HTTPS volume URL to an anonymous S3 path."""
    from urllib.parse import urlparse

    parsed = urlparse(volume_url)
    host = parsed.netloc
    if parsed.scheme not in ("https", "http") or ".s3." not in host:
        raise ValueError("unexpected public volume URL: " + volume_url)
    bucket = host.split(".s3.")[0]
    key = parsed.path.lstrip("/").rstrip("/")
    return "s3://" + bucket + "/" + key + "/" + str(int(level))


class ZarrReader:
    """Thread-local anonymous level-1 OME-Zarr reader."""

    def __init__(self, volumes, level=TRAIN_LEVEL, max_pool_connections=64):
        self.volumes = volumes
        self.level = int(level)
        self.max_pool_connections = int(max_pool_connections)
        self._local = threading.local()

    def _array(self, scroll):
        import s3fs
        import zarr
        from zarr.storage import FSStore

        arrays = getattr(self._local, "arrays", None)
        if arrays is None:
            arrays = {}
            self._local.arrays = arrays
        if scroll not in arrays:
            fs = getattr(self._local, "fs", None)
            if fs is None:
                fs = s3fs.S3FileSystem(
                    anon=True,
                    config_kwargs={"max_pool_connections": self.max_pool_connections},
                )
                self._local.fs = fs
            url = self.volumes[scroll]["volume_url"]
            base = https_volume_to_s3(url, level=self.level)
            store = FSStore(base, fs=fs)
            arrays[scroll] = zarr.open_array(store, mode="r")
        return arrays[scroll]

    def read_cube(self, scroll, origin_zyx, size_zyx):
        array = self._array(scroll)
        origin = [int(value) for value in origin_zyx]
        size = [int(value) for value in size_zyx]
        shape = array.shape
        for axis in range(3):
            if origin[axis] < 0 or origin[axis] + size[axis] > int(shape[axis]):
                raise AssertionError(
                    "cube read out of bounds on " + scroll + " axis " + str(axis)
                    + ": origin " + str(origin) + " size " + str(size)
                    + " shape " + str(tuple(shape))
                )
        slices = tuple(slice(origin[axis], origin[axis] + size[axis]) for axis in range(3))
        return np.asarray(array[slices], dtype=np.uint8)

    def read_region(self, scroll, origin_zyx, size_zyx):
        return self.read_cube(scroll, origin_zyx, size_zyx)


def make_zarr_reader(manifest):
    volumes = {
        scroll: {"volume_url": manifest["volumes"][scroll]["volume_url"]}
        for scroll in ALL_SCROLLS
    }
    return ZarrReader(volumes)


# ---------------------------------------------------------------------------
# Sparse target construction
# ---------------------------------------------------------------------------

def sparse_targets_for_cube(records, partition, scroll, origin_l1, size_l1):
    """Exact sparse targets for one cube from records of one partition.

    A coordinate that receives conflicting ink and negative labels is
    dropped and counted; it is never silently treated as either class.
    """
    origin = np.asarray(origin_l1, dtype=np.int64)
    upper = origin + int(size_l1)
    entries = {}
    n_points_considered = 0
    for record in records:
        if not (record["scroll"] == scroll):
            continue
        if record["partition"] not in (partition,):
            continue
        points = record["points_level1"]
        inside = np.all(np.logical_and(points >= origin, points < upper), axis=1)
        if not bool(inside.any()):
            continue
        local = points[inside] - origin
        n_points_considered += int(local.shape[0])
        value = 1.0 if record["label"] == POSITIVE_LABEL else 0.0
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
    n_conflicts = 0
    for key in sorted(entries):
        value, label, scribble, conflict = entries[key]
        if conflict:
            n_conflicts += 1
            continue
        coords.append(key)
        values.append(value)
        label_strings.append(label)
        scribble_ids.append(scribble)
    return {
        "coords": np.asarray(coords, dtype=np.int16).reshape(-1, 3),
        "label_values": np.asarray(values, dtype=np.float32),
        "label_strings": np.asarray(label_strings, dtype="U16"),
        "scribble_ids": np.asarray(scribble_ids, dtype="U64"),
        "n_points_considered": int(n_points_considered),
        "n_conflicts_dropped": int(n_conflicts),
    }


# ---------------------------------------------------------------------------
# Cache builder
# ---------------------------------------------------------------------------

def _cube_filename(plan):
    origin = plan["origin_l1"]
    return (
        "cube_" + plan["scroll"] + "_"
        + "z" + str(int(origin[0])) + "_"
        + "y" + str(int(origin[1])) + "_"
        + "x" + str(int(origin[2])) + ".npz"
    )


def _cache_one_cube(reader, records, partition, plan, cache_dir, cube=CUBE):
    scroll = plan["scroll"]
    origin = [int(value) for value in plan["origin_l1"]]
    volume = reader.read_cube(scroll, origin, [int(cube), int(cube), int(cube)])
    targets = sparse_targets_for_cube(
        records, partition, scroll, origin, int(cube)
    )
    name = _cube_filename(plan)
    path = os.path.join(cache_dir, name)
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        volume=volume,
        coords=targets["coords"],
        label_values=targets["label_values"],
        label_strings=targets["label_strings"],
        scribble_ids=targets["scribble_ids"],
        n_conflicts_dropped=np.asarray(targets["n_conflicts_dropped"], dtype=np.int64),
        origin_zyx=np.asarray(origin, dtype=np.int32),
        size_zyx=np.asarray([int(cube), int(cube), int(cube)], dtype=np.int32),
    )
    os.replace(tmp, path)
    return {
        "name": name,
        "path": path,
        "scroll": scroll,
        "partition": partition,
        "origin_l1": origin,
        "size_l1": int(cube),
        "bytes": int(os.path.getsize(path)),
        "sha256": sha256_of(path),
        "n_target_points": int(targets["coords"].shape[0]),
        "n_positive_points": int((targets["label_values"] > 0.5).sum()),
        "n_negative_points": int((targets["label_values"] <= 0.5).sum()),
        "n_conflicts_dropped": int(targets["n_conflicts_dropped"]),
        "label_strings_present": sorted(set(targets["label_strings"].tolist())),
    }


def cache_partition_cubes(
    records,
    partition,
    plans,
    cache_dir=DEFAULT_CACHE_DIR,
    manifest=None,
    workers=8,
    cube=CUBE,
    skip_existing=True,
):
    """Download planned 160^3 cubes to local SSD and build sparse targets."""
    if manifest is None:
        manifest = load_verified_manifest()
    os.makedirs(cache_dir, exist_ok=True)
    reader = make_zarr_reader(manifest)
    tasks = []
    for plan in plans:
        name = _cube_filename(plan)
        path = os.path.join(cache_dir, name)
        tasks.append((plan, path))
    results = [None] * len(tasks)
    started = time.time()

    def work(index):
        plan, path = tasks[index]
        if skip_existing and os.path.exists(path):
            try:
                with np.load(path) as payload:
                    if payload["volume"].shape == (int(cube), int(cube), int(cube)):
                        targets = {
                            "coords": payload["coords"],
                            "label_values": payload["label_values"],
                            "label_strings": payload["label_strings"],
                            "scribble_ids": payload["scribble_ids"],
                        }
                        return {
                            "name": os.path.basename(path),
                            "path": path,
                            "scroll": plan["scroll"],
                            "partition": partition,
                            "origin_l1": [int(value) for value in plan["origin_l1"]],
                            "size_l1": int(cube),
                            "bytes": int(os.path.getsize(path)),
                            "sha256": sha256_of(path),
                            "n_target_points": int(targets["coords"].shape[0]),
                            "n_positive_points": int((targets["label_values"] > 0.5).sum()),
                            "n_negative_points": int((targets["label_values"] <= 0.5).sum()),
                            "n_conflicts_dropped": int(
                                np.asarray(payload["n_conflicts_dropped"]).reshape(-1)[0]
                                if "n_conflicts_dropped" in payload
                                else 0
                            ),
                            "label_strings_present": sorted(
                                set(np.asarray(targets["label_strings"], dtype=str).tolist())
                            ),
                            "cache_hit": True,
                        }
            except Exception:
                pass
        return _cache_one_cube(reader, records, partition, plan, cache_dir, cube=cube)

    print(
        "[CACHE] partition " + partition + ": " + str(len(tasks))
        + " cubes, workers " + str(workers)
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as executor:
        futures = {executor.submit(work, index): index for index in range(len(tasks))}
        done = 0
        for future in concurrent.futures.as_completed(futures):
            index = futures[future]
            results[index] = future.result()
            done += 1
            if done == len(tasks) or done // 10 > (done - 1) // 10:
                total_mb = sum(
                    (item["bytes"] for item in results if item is not None)
                ) / (1024.0 * 1024.0)
                print(
                    "[CACHE] " + partition + " " + str(done) + "/" + str(len(tasks))
                    + " cubes, " + f"{total_mb:.1f}" + " MB local, "
                    + f"{time.time() - started:.1f}" + " s"
                )
    for item in results:
        if item is None:
            raise AssertionError("cube cache worker returned no result")
    return results


def build_cache_index(
    cache_dir=DEFAULT_CACHE_DIR,
    train_cap=TRAIN_CAP,
    val_cap=48,
    test_cap=None,
    workers=8,
    parquet_path=None,
    manifest_path=None,
    force=False,
):
    """End-to-end plan and cache of train, held-out val, and LOSO cubes."""
    manifest = load_verified_manifest(manifest_path)
    shapes_l1, pitches = lower_bounds_from_manifest(manifest)
    records, meta = load_stos_labels(parquet_path)
    partitions = partition_records(records)
    laws = assert_partition_laws(partitions)
    for record in records:
        record["partition"] = partition_record(record)
    train_plans = plan_train_cubes(
        partitions, shapes_l1, train_cap=train_cap, positive_share=0.7
    )
    val_plans = plan_cubes(partitions["val"], shapes_l1, val_cap, positive_share=0.75)
    val_1667_plans = plan_cubes(
        partitions["val_1667"],
        shapes_l1,
        VAL_1667_CAP,
        positive_share=0.5,
    )
    val_1667_extras, val_1667_coverage = ensure_label_coverage(
        partitions["val_1667"],
        val_1667_plans["cubes"],
        shapes_l1,
        VAL_1667_REQUIRED_LABELS,
        max_cubes=VAL_1667_MAX_CUBES,
    )
    val_1667_plans["cubes"].extend(val_1667_extras)
    val_1667_extra = {
        "cubes": val_1667_extras,
        "n_extra_cubes": int(len(val_1667_extras)),
        "required_labels": list(VAL_1667_REQUIRED_LABELS),
        "coverage": val_1667_coverage,
    }
    test_plans = plan_cubes(partitions["test"], shapes_l1, test_cap, positive_share=0.5)
    val_extra = plan_extra_cover(
        partitions["val"],
        val_plans["cubes"],
        shapes_l1,
        select_labels=(POSITIVE_LABEL,),
        max_extra=32,
        per_record_limit=6,
    )
    val_plans["cubes"].extend(val_extra["cubes"])
    test_extra = plan_extra_cover(
        partitions["test"],
        test_plans["cubes"],
        shapes_l1,
        select_labels=None,
        max_extra=32,
        per_record_limit=6,
    )
    test_plans["cubes"].extend(test_extra["cubes"])
    assert_cube_split_zero_overlap(
        train_plans["cubes"], val_plans["cubes"], guard=GUARD_L1
    )
    assert_cube_split_zero_overlap(
        train_plans["cubes"], val_1667_plans["cubes"], guard=GUARD_L1
    )
    extras = {
        "train": None,
        "val": val_extra,
        "val_1667": val_1667_extra,
        "test": test_extra,
    }
    all_cubes = []
    plan_summary = {}
    for partition, plan in (
        ("train", train_plans),
        ("val", val_plans),
        ("val_1667", val_1667_plans),
        ("test", test_plans),
    ):
        if force:
            for cube_plan in plan["cubes"]:
                path = os.path.join(cache_dir, _cube_filename(cube_plan))
                if os.path.exists(path):
                    os.remove(path)
        cubes = cache_partition_cubes(
            records,
            partition,
            plan["cubes"],
            cache_dir=cache_dir,
            manifest=manifest,
            workers=workers,
        )
        all_cubes.extend(cubes)
        plan_summary[partition] = {
            key: value for key, value in plan.items() if key not in ("cubes",)
        }
        plan_summary[partition]["n_cubes"] = len(cubes)
        plan_summary[partition]["cube_bytes"] = int(sum(item["bytes"] for item in cubes))
        plan_summary[partition]["n_target_points"] = int(
            sum(item["n_target_points"] for item in cubes)
        )
        plan_summary[partition]["n_positive_points"] = int(
            sum(item["n_positive_points"] for item in cubes)
        )
        plan_summary[partition]["point_coverage"] = point_coverage(
            partitions[partition], plan["cubes"]
        )
        plan_summary[partition]["extra_cover"] = extras[partition]
    total_bytes = int(sum(item["bytes"] for item in all_cubes))
    index = {
        "cache_version": CACHE_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_bucket": "https://huggingface.co/buckets/scrollprize/datasets/tree/stos",
        "parquet_sha256": meta["parquet_sha256"],
        "parquet_n_records": meta["n_records"],
        "parquet_n_points": meta["n_points"],
        "train_level": TRAIN_LEVEL,
        "cube_size_l1": CUBE,
        "align_l1": ALIGN,
        "model_crop": MODEL_CROP,
        "train_cap": int(train_cap),
        "val_cap": int(val_cap),
        "val_1667_cap": int(VAL_1667_CAP),
        "val_1667_max_cubes": int(VAL_1667_MAX_CUBES),
        "test_cap": test_cap,
        "workers": int(workers),
        "splits": laws,
        "train_scroll_cube_counts": dict(train_plans["scroll_cube_counts"]),
        "train_scroll_caps": dict(train_plans["scroll_caps"]),
        "plan_summary": plan_summary,
        "partition_record_counts": {
            key: int(len(value)) for key, value in partitions.items()
        },
        "partition_scroll_record_counts": {
            key: {
                scroll: int(sum(1 for record in value if record["scroll"] == scroll))
                for scroll in sorted({record["scroll"] for record in value})
            }
            for key, value in partitions.items()
        },
        "pitch_um_level1": pitches,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "cubes": all_cubes,
        "notes": [
            "Only grown == False human seed scribbles are used.",
            "Train/val and train/val_1667 cube boxes are checked with a 64-voxel guard.",
            "PHerc1667 lower-z val_1667 holds out all five seed label classes.",
            "All unseen LOSO test cubes are cached, including negative-only cubes.",
            "Raw stos_cache is excluded from Google Drive sync and from git.",
        ],
    }
    index_path = os.path.join(cache_dir, "index.json")
    tmp = index_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, index_path)
    print(
        "[CACHE OK] " + str(len(all_cubes)) + " cubes, "
        + f"{index['total_mb']:.1f}" + " MB local, index " + index_path
    )
    return index


def load_cache_index(path=DEFAULT_INDEX):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# In-memory training / evaluation bank
# ---------------------------------------------------------------------------

class ScribbleCubeBank:
    """Load one partition's cached cubes into RAM for fast L4 training."""

    def __init__(self, index, partition, cache_dir=None):
        if cache_dir is None:
            base = os.path.dirname(os.path.abspath(index.get("_path", DEFAULT_INDEX)))
            cache_dir = base
        self.cache_dir = cache_dir
        self.partition = partition
        self.entries = [
            cube for cube in index["cubes"] if cube["partition"] == partition
        ]
        if not self.entries:
            raise ValueError("no cached cubes for partition " + partition)
        self.volumes = []
        self.coords = []
        self.values = []
        self.labels = []
        self.scribble_ids = []
        self.origins = []
        for entry in self.entries:
            path = entry["path"]
            if not os.path.exists(path):
                path = os.path.join(cache_dir, entry["name"])
            with np.load(path) as payload:
                volume = np.asarray(payload["volume"], dtype=np.uint8)
                coords = np.asarray(payload["coords"], dtype=np.int16)
                values = np.asarray(payload["label_values"], dtype=np.float32)
                labels = np.asarray(payload["label_strings"], dtype=str)
                scribbles = np.asarray(payload["scribble_ids"], dtype=str)
            if not (volume.shape[0] == CUBE and volume.shape[1] == CUBE and volume.shape[2] == CUBE):
                raise AssertionError("cached cube has unexpected shape " + str(volume.shape))
            self.volumes.append(volume)
            self.coords.append(coords)
            self.values.append(values)
            self.labels.append(labels)
            self.scribble_ids.append(scribbles)
            self.origins.append(np.asarray(entry["origin_l1"], dtype=np.int32))
        self.mb = sum(int(volume.nbytes) for volume in self.volumes) / (1024.0 * 1024.0)
        self.n_positive = int(sum(int((values > 0.5).sum()) for values in self.values))
        self.n_negative = int(sum(int((values <= 0.5).sum()) for values in self.values))

    def __len__(self):
        return len(self.volumes)

    def cube_has_ink(self, index):
        return bool((self.values[index] > 0.5).any())

    def sample_crop(self, rng, crop=MODEL_CROP, pos_bias=0.75, augment=True):
        """Return (volume crop float32 in [0,1], target, valid mask)."""
        pick_positive = rng.random() < float(pos_bias)
        if pick_positive:
            pool = [
                index for index in range(len(self.volumes))
                if self.cube_has_ink(index)
            ]
        else:
            pool = list(range(len(self.volumes)))
        if not pool:
            pool = list(range(len(self.volumes)))
        index = int(pool[int(rng.integers(0, len(pool)))])
        coords = self.coords[index]
        values = self.values[index]
        ink_coords = coords[values > 0.5]
        if pick_positive and ink_coords.shape[0] > 0:
            anchor_pool = ink_coords
        else:
            anchor_pool = coords
        if anchor_pool.shape[0] > 0 and rng.random() < 0.8:
            point = anchor_pool[int(rng.integers(0, anchor_pool.shape[0]))].astype(np.int64)
            offset = rng.integers(0, int(crop), size=3)
            origin = point - offset
        else:
            origin = rng.integers(0, CUBE - int(crop) + 1, size=3)
        origin = np.clip(origin, 0, CUBE - int(crop)).astype(np.int64)
        z0, y0, x0 = int(origin[0]), int(origin[1]), int(origin[2])
        volume = self.volumes[index][z0 : z0 + crop, y0 : y0 + crop, x0 : x0 + crop]
        local = coords.astype(np.int64) - origin[None, :]
        inside = np.all(np.logical_and(local >= 0, local < int(crop)), axis=1)
        target = np.zeros((crop, crop, crop), dtype=np.float32)
        valid = np.zeros((crop, crop, crop), dtype=np.float32)
        if bool(inside.any()):
            selected = local[inside]
            target[selected[:, 0], selected[:, 1], selected[:, 2]] = self.values[index][inside]
            valid[selected[:, 0], selected[:, 1], selected[:, 2]] = 1.0
        volume = volume.astype(np.float32) / 255.0
        if augment:
            for axis in range(3):
                if rng.random() < 0.5:
                    volume = np.flip(volume, axis=axis)
                    target = np.flip(target, axis=axis)
                    valid = np.flip(valid, axis=axis)
            if rng.random() < 0.5:
                k = int(rng.integers(1, 4))
                volume = np.ascontiguousarray(np.rot90(volume, k=k, axes=(1, 2)))
                target = np.ascontiguousarray(np.rot90(target, k=k, axes=(1, 2)))
                valid = np.ascontiguousarray(np.rot90(valid, k=k, axes=(1, 2)))
        return (
            np.ascontiguousarray(volume),
            np.ascontiguousarray(target),
            np.ascontiguousarray(valid),
        )


def evaluate_partition_cubes(
    model,
    index,
    partition,
    cache_dir=None,
    device="cuda",
    crop=MODEL_CROP,
    stride=96,
    blend="hann",
):
    """Score every cached cube of a partition at its sparse human points.

    Returns concatenated point-level arrays: y_true, y_score,
    label_strings, scribble_ids (scroll-prefixed), cube_names, plus a
    rotated-axis null score array and per-cube details.
    """
    from eval_and_audit import sliding_window_predict

    if cache_dir is None:
        cache_dir = os.path.dirname(os.path.abspath(DEFAULT_INDEX))
    import torch

    bank = ScribbleCubeBank(index, partition, cache_dir=cache_dir)
    model.eval()
    ys = []
    scores = []
    labels = []
    scribbles = []
    null_scores = []
    cube_names = []
    global_keys = []
    details = []
    with torch.no_grad():
        for cube_index, entry in enumerate(bank.entries):
            volume = bank.volumes[cube_index].astype(np.float32) / 255.0
            prob = sliding_window_predict(
                model, volume, device=device, crop=crop, stride=stride, blend=blend
            )
            rotated = np.rot90(prob, k=1, axes=(1, 2))
            coords = bank.coords[cube_index].astype(np.int64)
            values = bank.values[cube_index]
            if coords.shape[0] == 0:
                continue
            local = coords
            origin = np.asarray(entry["origin_l1"], dtype=np.int64)
            global_zyx = local + origin[None, :]
            scores.append(prob[local[:, 0], local[:, 1], local[:, 2]].astype(np.float32))
            null_scores.append(
                rotated[local[:, 0], local[:, 1], local[:, 2]].astype(np.float32)
            )
            ys.append(values.astype(np.float32))
            labels.append(bank.labels[cube_index])
            scribbles.append(
                np.asarray(
                    [entry["scroll"] + "|" + value for value in bank.scribble_ids[cube_index]],
                    dtype=str,
                )
            )
            cube_names.append(np.full(coords.shape[0], entry["name"], dtype=object))
            global_keys.append(
                np.asarray(
                    [
                        entry["scroll"] + "|" + str(int(row[0])) + "|"
                        + str(int(row[1])) + "|" + str(int(row[2]))
                        for row in global_zyx
                    ],
                    dtype=str,
                )
            )
            details.append(
                {
                    "name": entry["name"],
                    "scroll": entry["scroll"],
                    "origin_l1": entry["origin_l1"],
                    "n_points": int(coords.shape[0]),
                    "n_positive": int((values > 0.5).sum()),
                    "n_negative": int((values <= 0.5).sum()),
                    "prob_max": float(prob.max()),
                    "prob_mean": float(prob.mean()),
                }
            )
    if not ys:
        raise ValueError("no target points found in partition " + partition)
    merged = {
        "y_true": np.concatenate(ys),
        "y_score": np.concatenate(scores),
        "label_strings": np.concatenate(labels),
        "scribble_ids": np.concatenate(scribbles),
        "y_score_rot90_null": np.concatenate(null_scores),
        "cube_names": np.concatenate(cube_names),
    }
    keys = np.concatenate(global_keys)
    n_before = int(keys.shape[0])
    _, first = np.unique(keys, return_index=True)
    first = np.sort(first)
    for name in list(merged):
        merged[name] = merged[name][first]
    merged["cube_details"] = details
    merged["bank_mb"] = float(bank.mb)
    merged["n_cubes"] = int(len(bank.entries))
    merged["n_points_before_dedup"] = n_before
    merged["n_duplicate_points_dropped"] = int(n_before - first.shape[0])
    return merged


def read_level1_region(index, scroll, origin_l1, size_l1, manifest=None):
    """Read an arbitrary level-1 region for visual cards (anonymous S3)."""
    if manifest is None:
        manifest = load_verified_manifest()
    reader = make_zarr_reader(manifest)
    return reader.read_cube(scroll, origin_l1, size_l1)


def verified_download_method():
    return {
        "url_template": HF_RESOLVE_TEMPLATE,
        "anonymous": True,
        "follow_redirects": True,
        "parquet_sha256": PARQUET_SHA256,
        "manifest_sha256": MANIFEST_SHA256,
    }
