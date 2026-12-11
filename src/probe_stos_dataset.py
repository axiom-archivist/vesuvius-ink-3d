"""Live probe of the official scrollprize/datasets stos bucket and S3 volumes.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

This script performs only live, anonymous verification.  It never guesses a
URL or schema: the bucket file list and the six volume URLs come from the
official Hugging Face bucket API and the downloaded manifest.

What it verifies
----------------
1. The anonymous download method for ``manifest.json``,
   ``SHA256SUMS`` and ``stos_ink_labels.parquet`` (direct HTTPS with
   redirect following, plus the huggingface_hub bucket API when installed).
2. The exact SHA-256 of ``manifest.json`` and
   ``stos_ink_labels.parquet`` against the published values, and
   ``manifest.json`` against ``SHA256SUMS``.
3. The parquet schema, row counts by scroll, label and grown flag, the
   number of unique seed scribbles, and the total point count.
4. For all six volumes: level-0 and level-1 OME-Zarr ``.zarray`` metadata
   (shape, chunks, dtype, compressor), the multiscale coordinate
   transforms, a live chunk range probe, the native pitch parsed from the
   official volume path, the level-1 pitch, and the 96-cube millimetre
   size against the 2.5 mm law.

Output: ``docs/VERIFIED_STOS_MANIFEST.json`` (default).

Usage:
    python3 src/probe_stos_dataset.py
    python3 src/probe_stos_dataset.py --force

The 294 MiB parquet is cached under ``stos_cache/`` (git-ignored) and is
never committed.
"""

import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE = os.path.join(ROOT, "stos_cache")
DEFAULT_OUT = os.path.join(ROOT, "docs", "VERIFIED_STOS_MANIFEST.json")

HF_BUCKET_ID = "scrollprize/datasets"
HF_BUCKET_PREFIX = "stos"
HF_RESOLVE_TEMPLATE = (
    "https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/{name}"
)
HF_API_TREE = "https://huggingface.co/api/buckets/scrollprize/datasets/tree/stos"

EXPECTED_SHA256 = {
    "manifest.json": "a2814352549a82e978d32ca9bc60a49febf8dc46255239007985b62ba5371f42",
    "stos_ink_labels.parquet": "cca25004a999cf847677d3979f6c4ab192ee7705f20236da3703e9bdae3151b8",
}
PARQUET_NAME = "stos_ink_labels.parquet"
MANIFEST_NAME = "manifest.json"
SUMS_NAME = "SHA256SUMS"

EXPECTED_SCROLLS = (
    "PHerc1667",
    "PHerc0139",
    "PHercParis4",
    "PHerc0814",
    "PHerc0009B",
    "PHerc0500P2",
)
MAX_CROP_UM = 2500.0
TRAIN_LEVEL = 1
MODEL_CROP = 96


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def download_file(url, dest, timeout=600):
    """Anonymous HTTPS download with redirect following and atomic rename."""
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "vesuvius-ink3d-stos-probe/1.0",
            "Accept": "*/*",
        },
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        status = int(response.status)
        final_url = response.geturl()
        length = response.headers.get("Content-Length")
        with open(tmp, "wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
    os.replace(tmp, dest)
    return {
        "requested_url": url,
        "final_url": final_url,
        "http_status": status,
        "content_length_header": int(length) if length is not None else None,
        "bytes_on_disk": os.path.getsize(dest),
        "elapsed_seconds": round(time.time() - started, 2),
    }


def fetch_bytes(url, timeout=60, headers=None):
    request = urllib.request.Request(
        url,
        headers=headers if headers is not None else {"User-Agent": "vesuvius-ink3d-stos-probe/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return int(response.status), response.read()


def fetch_json(url, timeout=60):
    status, body = fetch_bytes(url)
    return status, json.loads(body.decode("utf-8"))


def decode_sha256sums(text):
    entries = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError("unparseable SHA256SUMS line: " + line)
        digest = parts[0].lower()
        name = parts[-1].lstrip("*")
        entries[name] = digest
    return entries


def parse_pitch_um(volume_url):
    match = re.search(r"-([0-9]+(?:\.[0-9]+)?)um-", volume_url)
    if match is None:
        raise ValueError("cannot parse the native pitch from volume URL: " + volume_url)
    return float(match.group(1))


def check_huggingface_hub_method(cache_dir):
    """Cross-check the bucket API download path if huggingface_hub is present."""
    result = {"available": False, "verified": False}
    try:
        import huggingface_hub as hf
    except Exception as exc:
        result["note"] = "huggingface_hub not installed in this interpreter: " + str(exc)
        return result
    result["available"] = True
    result["version"] = getattr(hf, "__version__", "unknown")
    result["api"] = "HfApi.download_bucket_files(bucket_id, files=[(remote, local_path)])"
    tmp_dir = tempfile.mkdtemp(prefix="stos_hf_bucket_", dir=cache_dir)
    try:
        local_manifest = os.path.join(tmp_dir, MANIFEST_NAME)
        local_sums = os.path.join(tmp_dir, SUMS_NAME)
        hf.download_bucket_files(
            HF_BUCKET_ID,
            files=[
                (HF_BUCKET_PREFIX + "/" + MANIFEST_NAME, local_manifest),
                (HF_BUCKET_PREFIX + "/" + SUMS_NAME, local_sums),
            ],
        )
        result["manifest_sha256"] = sha256_of(local_manifest)
        result["sha256sums_sha256"] = sha256_of(local_sums)
        result["verified"] = result["manifest_sha256"] == EXPECTED_SHA256[MANIFEST_NAME]
        result["note"] = (
            "hf_hub_download does not accept repo_type='bucket'; "
            "HfApi.download_bucket_files is the verified bucket API."
        )
    except Exception as exc:
        result["note"] = "bucket API cross-check failed: " + str(exc)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return result


def probe_parquet(path):
    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except Exception as exc:
        raise RuntimeError("pyarrow is required to inspect the parquet schema: " + str(exc))

    parquet_file = pq.ParquetFile(path)
    schema = parquet_file.schema_arrow
    scalar = parquet_file.read(
        columns=["scroll", "scribble_id", "label", "grown", "parent_id"]
    )
    scrolls = scalar["scroll"].to_pylist()
    labels = scalar["label"].to_pylist()
    grown = scalar["grown"].to_pylist()
    ids = scalar["scribble_id"].to_pylist()
    parents = scalar["parent_id"].to_pylist()

    rows_by_scroll = collections.Counter(scrolls)
    rows_by_label = collections.Counter(labels)
    grown_counts = collections.Counter(bool(value) for value in grown)
    rows_by_scroll_label_grown = collections.Counter(
        (scrolls[i], labels[i], bool(grown[i])) for i in range(len(scrolls))
    )
    seed_ids = {ids[i] for i in range(len(ids)) if not grown[i]}
    grown_ids = {ids[i] for i in range(len(ids)) if grown[i]}
    ids_by_scroll_label = collections.Counter(
        (scrolls[i], labels[i]) for i in range(len(ids)) if not grown[i]
    )
    unique_ids_by_scroll_label = collections.defaultdict(set)
    for i in range(len(ids)):
        if not grown[i]:
            unique_ids_by_scroll_label[(scrolls[i], labels[i])].add(ids[i])

    total_points = 0
    points_per_row = []
    witness_points = {}
    import numpy as np

    for batch in parquet_file.iter_batches(
        batch_size=256, columns=["scroll", "scribble_id", "grown", "label", "points_zyx"]
    ):
        lengths = pc.list_value_length(batch.column(4)).to_numpy(zero_copy_only=False)
        total_points += int(lengths.sum())
        points_per_row.append(lengths)
        offsets = batch.column(4).offsets.to_numpy()
        flat = None
        batch_scrolls = batch.column(0).to_pylist()
        batch_ids = batch.column(1).to_pylist()
        batch_grown = batch.column(2).to_pylist()
        batch_labels = batch.column(3).to_pylist()
        for row_index in range(len(batch_scrolls)):
            scroll = batch_scrolls[row_index]
            if batch_grown[row_index]:
                continue
            have = scroll in witness_points
            if have and witness_points[scroll]["label"] == "ink":
                continue
            start = int(offsets[row_index])
            end = int(offsets[row_index + 1])
            if end <= start:
                continue
            if flat is None:
                flat = batch.column(4).values.values.to_numpy(
                    zero_copy_only=False
                ).reshape(-1, 3)
            point = flat[start]
            if have and batch_labels[row_index] != "ink":
                continue
            witness_points[scroll] = {
                "level0_zyx": [int(np.floor(float(value) + 0.5)) for value in point],
                "label": batch_labels[row_index],
                "scribble_id": batch_ids[row_index],
            }
    witness_rows = {}
    for scroll, witness in witness_points.items():
        witness_rows[scroll] = witness
    for scroll in sorted(witness_rows):
        witness_rows[scroll]["level1_zyx"] = [
            int(value) // 2 for value in witness_rows[scroll]["level0_zyx"]
        ]
        witness_rows[scroll]["level1_chunk_zyx"] = [
            int(value) // 128 for value in witness_rows[scroll]["level1_zyx"]
        ]

    per_row = np.concatenate(points_per_row) if points_per_row else np.zeros(0)
    point_stats = {
        "total_points": int(total_points),
        "min_points_per_row": int(per_row.min()) if per_row.size else 0,
        "max_points_per_row": int(per_row.max()) if per_row.size else 0,
        "mean_points_per_row": float(per_row.mean()) if per_row.size else 0.0,
        "median_points_per_row": float(np.median(per_row)) if per_row.size else 0.0,
    }

    return {
        "path": os.path.relpath(path, ROOT),
        "sha256": sha256_of(path),
        "bytes": os.path.getsize(path),
        "schema": str(schema),
        "columns": list(schema.names),
        "column_types": {field.name: str(field.type) for field in schema},
        "num_rows": int(parquet_file.metadata.num_rows),
        "num_row_groups": int(parquet_file.metadata.num_row_groups),
        "rows_by_scroll": dict(sorted(rows_by_scroll.items())),
        "rows_by_label": dict(sorted(rows_by_label.items())),
        "grown_counts": {"false": int(grown_counts.get(False, 0)), "true": int(grown_counts.get(True, 0))},
        "rows_by_scroll_label_grown": {
            scroll + "|" + label + "|" + ("grown" if flag else "seed"): int(count)
            for (scroll, label, flag), count in sorted(rows_by_scroll_label_grown.items())
        },
        "unique_seed_scribbles": int(len(seed_ids)),
        "unique_grown_regions": int(len(grown_ids)),
        "unique_seed_scribbles_by_scroll_label": {
            scroll + "|" + label: int(len(unique_ids_by_scroll_label[(scroll, label)]))
            for (scroll, label) in sorted(unique_ids_by_scroll_label)
        },
        "seed_rows_by_scroll_label": {
            scroll + "|" + label: int(count)
            for (scroll, label), count in sorted(ids_by_scroll_label.items())
        },
        "non_null_parent_rows": int(sum(1 for value in parents if value is not None)),
        "point_stats": point_stats,
        "witness_seed_points": witness_rows,
        "seed_note": (
            "Seed scribbles are rows with grown == False.  Duplicate rows for one "
            "scribble_id are stroke segments and are merged by scribble_id at load time."
        ),
    }


def probe_zarr(volume_url, witness_level0_zyx):
    base = volume_url.rstrip("/")
    zgroup_status, zgroup_body = fetch_json(base + "/.zgroup")
    zattrs_status, zattrs = fetch_json(base + "/.zattrs")
    multiscales = zattrs.get("multiscales", [])
    if len(multiscales) < 1:
        raise ValueError("volume has no multiscales metadata: " + volume_url)
    datasets = multiscales[0].get("datasets", [])
    witness_level0 = [int(value) for value in witness_level0_zyx]
    witness_level1 = [value // 2 for value in witness_level0]
    levels = {}
    for level in (0, 1):
        status, zarray = fetch_json(base + "/" + str(level) + "/.zarray")
        if status not in (200,):
            raise RuntimeError("level " + str(level) + " .zarray returned " + str(status))
        chunks = [int(value) for value in zarray["chunks"]]
        witness = witness_level0 if level == 0 else witness_level1
        chunk_index = [int(witness[axis]) // chunks[axis] for axis in range(3)]
        chunk_key = "/".join(str(value) for value in chunk_index)
        chunk_url = base + "/" + str(level) + "/" + chunk_key
        chunk_status = None
        chunk_bytes = None
        chunk_ok = False
        try:
            request = urllib.request.Request(
                chunk_url,
                headers={
                    "User-Agent": "vesuvius-ink3d-stos-probe/1.0",
                    "Range": "bytes=0-0",
                },
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                chunk_status = int(response.status)
                chunk_bytes = len(response.read())
                chunk_ok = chunk_status in (200, 206) and chunk_bytes == 1
        except urllib.error.HTTPError as exc:
            chunk_status = int(exc.code)
        levels[str(level)] = {
            "zarray_http_status": status,
            "shape_zyx": [int(value) for value in zarray["shape"]],
            "chunks_zyx": chunks,
            "dtype": zarray["dtype"],
            "compressor": zarray["compressor"],
            "filters": zarray["filters"],
            "dimension_separator": zarray.get("dimension_separator", "."),
            "fill_value": zarray.get("fill_value"),
            "order": zarray["order"],
            "witness_level0_zyx": witness_level0 if level == 0 else None,
            "witness_level1_zyx": witness_level1 if level == 1 else None,
            "chunk_key_probed": str(level) + "/" + chunk_key,
            "chunk_range_probe_http_status": chunk_status,
            "chunk_range_probe_bytes": chunk_bytes,
            "chunk_range_probe_ok": bool(chunk_ok),
        }
    level1_scale = None
    for dataset in datasets:
        if str(dataset.get("path")) == "1":
            transforms = dataset.get("coordinateTransformations", [])
            if transforms:
                level1_scale = [float(value) for value in transforms[0].get("scale", [])]
    shape0 = levels["0"]["shape_zyx"]
    shape1 = levels["1"]["shape_zyx"]
    expected_level1 = [(value + 1) // 2 for value in shape0]
    if shape1 != expected_level1:
        raise AssertionError(
            "level-1 shape " + str(shape1) + " is not ceil(level-0 / 2) "
            + str(expected_level1) + " for " + volume_url
        )
    if levels["1"]["dtype"] not in ("|u1", "uint8"):
        raise AssertionError("unexpected level-1 dtype " + str(levels["1"]["dtype"]))
    pitch = parse_pitch_um(volume_url)
    level1_pitch = pitch * 2.0
    crop_um = MODEL_CROP * level1_pitch
    if crop_um > MAX_CROP_UM:
        raise AssertionError("96-cube at level 1 exceeds 2.5 mm: " + str(crop_um))
    if level1_scale is not None and level1_scale != [2.0, 2.0, 2.0]:
        raise AssertionError("unexpected level-1 coordinate scale " + str(level1_scale))
    return {
        "volume_url": volume_url,
        "zgroup_http_status": zgroup_status,
        "zgroup": zgroup_body,
        "zattrs_http_status": zattrs_status,
        "axes": multiscales[0].get("axes", []),
        "multiscale_version": multiscales[0].get("version"),
        "level1_coordinate_scale": level1_scale,
        "native_pitch_um": pitch,
        "level1_pitch_um": level1_pitch,
        "model_crop": MODEL_CROP,
        "crop_96_level1_um": crop_um,
        "crop_96_level1_mm": crop_um / 1000.0,
        "crop_law_ok": bool(crop_um <= MAX_CROP_UM),
        "levels": levels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE, help="git-ignored local cache directory")
    parser.add_argument("--out", default=DEFAULT_OUT, help="verified manifest output JSON")
    parser.add_argument("--force", action="store_true", help="re-download cached bucket files")
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    started = time.time()

    print("[1] Hugging Face bucket tree probe: " + HF_API_TREE)
    tree_status, tree = fetch_json(HF_API_TREE)
    if not isinstance(tree, list):
        raise RuntimeError("unexpected bucket tree response: " + str(type(tree)))
    tree_files = {}
    for entry in tree:
        if entry.get("type") == "file":
            name = entry["path"].split("/")[-1]
            tree_files[name] = {
                "path": entry["path"],
                "size": int(entry["size"]),
                "xetHash": entry.get("xetHash"),
                "mtime": entry.get("mtime"),
            }
    print("    bucket files:", sorted(tree_files))
    for required in (MANIFEST_NAME, SUMS_NAME, PARQUET_NAME):
        if required not in tree_files:
            raise AssertionError("required file missing from live bucket tree: " + required)

    print("[2] Anonymous download method: direct HTTPS resolve with redirects")
    local_paths = {}
    download_records = {}
    for name in (MANIFEST_NAME, SUMS_NAME, PARQUET_NAME):
        dest = os.path.join(args.cache_dir, name)
        expected = EXPECTED_SHA256.get(name)
        if os.path.exists(dest) and not args.force and expected is not None:
            if sha256_of(dest) == expected:
                print("    cached and hash-verified:", name)
                download_records[name] = {
                    "requested_url": HF_RESOLVE_TEMPLATE.format(name=name),
                    "http_status": None,
                    "bytes_on_disk": os.path.getsize(dest),
                    "cache_hit": True,
                }
                local_paths[name] = dest
                continue
        record = download_file(HF_RESOLVE_TEMPLATE.format(name=name), dest)
        record["cache_hit"] = False
        digest = sha256_of(dest)
        record["sha256"] = digest
        if expected is not None:
            if digest != expected:
                raise AssertionError(
                    "SHA-256 mismatch for " + name + ": expected " + expected + ", got " + digest
                )
            record["expected_sha256_match"] = True
        print("    downloaded", name, record["bytes_on_disk"], "bytes, sha256", digest)
        download_records[name] = record
        local_paths[name] = dest

    with open(local_paths[MANIFEST_NAME], encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(local_paths[SUMS_NAME], encoding="utf-8") as handle:
        published_sums = decode_sha256sums(handle.read())
    if published_sums.get(MANIFEST_NAME) != EXPECTED_SHA256[MANIFEST_NAME]:
        raise AssertionError("SHA256SUMS does not publish the expected manifest hash")
    if published_sums.get(PARQUET_NAME) != EXPECTED_SHA256[PARQUET_NAME]:
        raise AssertionError("SHA256SUMS does not publish the expected parquet hash")
    print("    manifest.json and SHA256SUMS cross-checked against published digests")

    hf_api_check = check_huggingface_hub_method(args.cache_dir)
    if hf_api_check.get("verified"):
        print("    huggingface_hub bucket API cross-check PASS (version " + hf_api_check["version"] + ")")
    else:
        print("    huggingface_hub bucket API cross-check NOT recorded:", hf_api_check.get("note"))

    print("[3] Parquet inspection (schema, row counts, point counts)")
    parquet_info = probe_parquet(local_paths[PARQUET_NAME])
    print("    rows:", parquet_info["num_rows"], "seed:", parquet_info["grown_counts"]["false"],
          "grown:", parquet_info["grown_counts"]["true"])
    print("    unique seed scribbles:", parquet_info["unique_seed_scribbles"])
    print("    rows by scroll:", parquet_info["rows_by_scroll"])

    manifest_scrolls = [entry.get("scroll", entry.get("name")) for entry in manifest]
    if sorted(manifest_scrolls) != sorted(EXPECTED_SCROLLS):
        raise AssertionError(
            "manifest scrolls do not match the six expected scrolls: " + str(manifest_scrolls)
        )
    if sorted(parquet_info["rows_by_scroll"]) != sorted(EXPECTED_SCROLLS):
        raise AssertionError("parquet scrolls do not match the six expected scrolls")

    print("[4] Anonymous S3 OME-Zarr level-0 and level-1 probes")
    volumes = {}
    for entry in manifest:
        scroll = entry["scroll"]
        volume_url = entry["volume"]
        print("    probing", scroll)
        witness = parquet_info["witness_seed_points"].get(scroll)
        if witness is None:
            raise AssertionError("no seed point witness available for scroll " + scroll)
        volumes[scroll] = probe_zarr(volume_url, witness["level0_zyx"])
        volumes[scroll]["witness_seed_point"] = witness
        volumes[scroll]["manifest_labels"] = entry.get("labels")
        volumes[scroll]["manifest_weight"] = entry.get("weight")
        levels = volumes[scroll]["levels"]
        print(
            "      level0 " + str(levels["0"]["shape_zyx"]) + " "
            + str(levels["0"]["chunks_zyx"]) + " " + levels["0"]["dtype"]
            + " | level1 " + str(levels["1"]["shape_zyx"])
            + " | pitch " + str(volumes[scroll]["native_pitch_um"]) + " -> "
            + str(volumes[scroll]["level1_pitch_um"]) + " um | 96^3 = "
            + f"{volumes[scroll]['crop_96_level1_um']:.1f}" + " um"
        )
        if not levels["0"]["chunk_range_probe_ok"] or not levels["1"]["chunk_range_probe_ok"]:
            raise AssertionError("live chunk range probe failed for " + scroll)

    payload = {
        "manifest_version": "stos-phase1-v1",
        "generated_utc": utc_now(),
        "probe_script": "src/probe_stos_dataset.py",
        "source_bucket": "https://huggingface.co/buckets/scrollprize/datasets/tree/stos",
        "bucket_id": HF_BUCKET_ID,
        "bucket_prefix": HF_BUCKET_PREFIX,
        "api_tree_probe": {"url": HF_API_TREE, "http_status": tree_status},
        "verified_download_methods": {
            "direct_https": {
                "verified": True,
                "url_template": HF_RESOLVE_TEMPLATE,
                "follow_redirects": True,
                "records": download_records,
                "note": (
                    "Canonical method used by the Colab notebook: urllib.request.urlopen "
                    "follows the 302 to the public Xet CDN. No token and no login required."
                ),
            },
            "huggingface_hub_bucket_api": hf_api_check,
        },
        "published_sha256": EXPECTED_SHA256,
        "published_sha256sums": published_sums,
        "files": {
            name: {
                "size": tree_files[name]["size"],
                "xetHash": tree_files[name]["xetHash"],
                "mtime": tree_files[name]["mtime"],
                "sha256": (
                    EXPECTED_SHA256.get(name)
                    if name in EXPECTED_SHA256
                    else sha256_of(local_paths[name])
                ),
                "sha256_match_expected": (
                    EXPECTED_SHA256.get(name) == sha256_of(local_paths[name])
                    if name in EXPECTED_SHA256
                    else None
                ),
            }
            for name in (MANIFEST_NAME, SUMS_NAME, PARQUET_NAME)
        },
        "manifest": manifest,
        "parquet": parquet_info,
        "volumes": volumes,
        "crop_law": {
            "train_level": TRAIN_LEVEL,
            "model_crop": MODEL_CROP,
            "max_crop_um": MAX_CROP_UM,
            "all_volumes_ok": bool(
                all(volumes[scroll]["crop_law_ok"] for scroll in volumes)
            ),
        },
        "scrolls": list(EXPECTED_SCROLLS),
        "probe_elapsed_seconds": round(time.time() - started, 1),
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("[5] verified manifest written:", args.out, os.path.getsize(args.out), "bytes")
    print("VERIFIED DOWNLOAD METHOD:", HF_RESOLVE_TEMPLATE + " (follow redirects, anonymous)")
    print("PROBE PASS")


if __name__ == "__main__":
    main()
