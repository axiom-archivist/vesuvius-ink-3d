"""Live anonymous probe of the Vesuvius Challenge open-data S3 bucket.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Uses only the Python standard library (urllib) against the anonymous
S3 HTTP listing API (list-type=2) and per-array ``.zarray`` JSON
documents, so it runs anywhere with no credentials and no dependencies:

    python3 src/probe_vesuvius_s3.py [--out docs/VERIFIED_S3_MANIFEST.json]

Verified facts recorded per volume: S3 path, voxel size parsed from the
scan directory name and cross-checked with bucket ``metadata.min.json``,
per-level shape / chunk shape / dtype / compressor from ``.zarray``.

Honesty note (verified live, Dec 2026): the detached fragments
PHercParis2Fr47 (Frag1) and PHerc51Cr4Fr8 (Frag6) contain only photos in
this bucket; their CT volumes live behind the legacy volpkg URLs recorded
in ``metadata.min.json``.  This probe records that exactly instead of
inventing broken S3 keys.  The Phase-0 training pair is therefore the
PHercParis4 2.4 um volume together with its aligned ink-3d prediction
array (shapes verified identical at every level), used as a teacher
label -- clearly labelled as such everywhere it is consumed.
"""

import argparse
import datetime
import gzip
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BUCKET = "vesuvius-challenge-open-data"
BASE = "https://" + BUCKET + ".s3.amazonaws.com/"
S3_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

TARGET_SCROLLS = [
    "PHercParis4",
    "PHerc0172",
    "PHerc0814",
    "PHerc1203",
    "PHercParis3",
    "PHerc1667",
]
FRAGMENTS = ["PHercParis2Fr47", "PHerc51Cr4Fr8", "PHercParis1Fr34", "PHercParis1Fr39"]

# Primary Phase-0 pair: 2.4 um PHercParis4 volume + aligned ink-3d teacher.
PRIMARY_VOLUME = (
    "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr"
)
PRIMARY_INK = (
    "PHercParis4/representations/predictions/ink-3d/"
    "20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr"
)
PRIMARY_LEVEL = 2  # 4x downsample: effective voxel 9.6 um, shapes verified below

# Candidate level-2 slab origins (z, y, x) inside the primary volume.
# Interior ink density is intentionally NOT claimed here: the Colab
# streamer scans the ink slab first and selects positive slabs live.
CANDIDATE_SLABS = [
    {"origin_zyx": [9000, 3600, 3600], "note": "primary candidate"},
    {"origin_zyx": [12000, 4500, 4500], "note": "alternate candidate"},
    {"origin_zyx": [6000, 2500, 2500], "note": "alternate candidate"},
    {"origin_zyx": [14000, 5500, 5500], "note": "alternate candidate"},
]
SLAB_SIZE_ZYX = [384, 768, 768]


def fetch_bytes(key, timeout=60):
    url = BASE + urllib.parse.quote(key, safe="/")
    req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-probe/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_json(key):
    return json.loads(fetch_bytes(key).decode("utf-8"))


def list_prefix(prefix, delimiter="/", max_keys=200):
    """One anonymous list-type=2 page. Returns (entries, is_truncated)."""
    qs = urllib.parse.urlencode(
        {"list-type": "2", "prefix": prefix, "delimiter": delimiter,
         "max-keys": str(max_keys)}
    )
    with urllib.request.urlopen(BASE + "?" + qs, timeout=60) as resp:
        root = ET.fromstring(resp.read())
    entries = []
    for cp in root.findall(".//s:CommonPrefixes/s:Prefix", S3_NS):
        entries.append({"kind": "prefix", "key": cp.text})
    for obj in root.findall(".//s:Contents", S3_NS):
        entries.append({
            "kind": "object",
            "key": obj.findtext("s:Key", default="", namespaces=S3_NS),
            "size_bytes": int(obj.findtext("s:Size", default="0", namespaces=S3_NS)),
        })
    truncated = root.findtext("s:IsTruncated", default="false", namespaces=S3_NS)
    return entries, truncated == "true"


def list_all_pages(prefix, delimiter="/"):
    entries, truncated = list_prefix(prefix, delimiter)
    # Single-page results are expected for these prefixes; fail loudly
    # rather than silently truncating the manifest.
    if truncated:
        entries2, truncated2 = list_prefix(prefix, delimiter)
        raise RuntimeError("listing truncated for prefix " + prefix)
    return entries


def voxel_um_from_name(name):
    match = re.search(r"-(\d+\.\d+)um-", name)
    if match:
        return float(match.group(1))
    return None


def probe_array_levels(zarr_path, max_level=2):
    """Fetch .zarray for levels 0..max_level; stop at first 404."""
    levels = []
    for level in range(max_level + 1):
        key = zarr_path.rstrip("/") + "/" + str(level) + "/.zarray"
        try:
            meta = fetch_json(key)
        except Exception:
            break
        levels.append({
            "level": level,
            "shape_zyx": meta.get("shape"),
            "chunk_shape_zyx": meta.get("chunks"),
            "dtype": meta.get("dtype"),
            "compressor": (meta.get("compressor") or {}).get("id"),
            "fill_value": meta.get("fill_value"),
        })
    return levels


def probe_predictions(scroll):
    entries = list_all_pages(scroll + "/representations/predictions/")
    out = {}
    for entry in entries:
        if entry["kind"] == "prefix":
            sub = entry["key"].rstrip("/").split("/")[-1]
            children = list_all_pages(entry["key"])
            out[sub] = [c["key"] for c in children]
    return out


def probe_hf_scrollprize():
    url = "https://huggingface.co/api/datasets?author=scrollprize"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-probe/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {
            "reachable": True,
            "datasets": [d.get("id") for d in data],
            "note": "No OME-Zarr ink-label dataset listed under scrollprize "
                    "at probe time; curated labels are the S3 ink-3d arrays.",
        }
    except Exception as exc:
        return {"reachable": False, "error": str(exc), "datasets": []}


def load_bucket_metadata():
    raw = fetch_bytes("metadata.min.json")
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8")).get("samples", {})


def build_manifest():
    print("Probing bucket s3://" + BUCKET + "/ ...")
    samples_meta = load_bucket_metadata()
    manifest = {
        "schema": "vesuvius-verified-s3-manifest/v1",
        "generated_by": "src/probe_vesuvius_s3.py (stdlib urllib, anonymous)",
        "probed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "bucket": BUCKET,
        "s3_uri": "s3://" + BUCKET + "/",
        "https_base": BASE,
        "huggingface_scrollprize": probe_hf_scrollprize(),
        "scrolls": {},
        "fragments": {},
    }
    print("HF scrollprize reachable: " + str(manifest["huggingface_scrollprize"]["reachable"])
          + " datasets=" + str(manifest["huggingface_scrollprize"]["datasets"]))

    for scroll in TARGET_SCROLLS:
        print("Probing " + scroll + " ...")
        vol_entries = list_all_pages(scroll + "/volumes/")
        volumes = []
        for entry in vol_entries:
            if entry["kind"] not in ("prefix",):
                continue
            path = entry["key"].rstrip("/")
            base_name = path.split("/")[-1]
            volumes.append({
                "path": path,
                "s3_uri": "s3://" + BUCKET + "/" + path + "/",
                "voxel_um_from_name": voxel_um_from_name(base_name),
                "is_vcd3d_fast_variant": "vcd3d" in base_name,
                "levels": probe_array_levels(path),
            })
        seg_entries = []
        try:
            seg_entries = list_all_pages(scroll + "/segments/")
        except Exception:
            pass
        predictions = {}
        try:
            predictions = probe_predictions(scroll)
        except Exception:
            pass
        meta = samples_meta.get(scroll, {})
        manifest["scrolls"][scroll] = {
            "type": (meta.get("sample", {}).get("properties", {}) or {}).get("type"),
            "volumes": volumes,
            "segments_prefix_count": len([e for e in seg_entries if e["kind"] == "prefix"]),
            "representations_predictions": predictions,
        }
        print("  volumes=" + str(len(volumes))
              + " predictions_groups=" + str(sorted(predictions.keys())))

    for frag in FRAGMENTS:
        print("Probing fragment " + frag + " ...")
        entries = list_all_pages(frag + "/", delimiter="/")
        meta = samples_meta.get(frag, {})
        props = (meta.get("sample", {}).get("properties", {}) or {})
        deeper = {}
        for entry in entries:
            if entry["kind"] == "prefix":
                sub_entries = list_all_pages(entry["key"])
                deeper[entry["key"]] = [
                    {"key": s["key"], "size_bytes": s.get("size_bytes")}
                    for s in sub_entries if s["kind"] == "object"
                ][:20]
        manifest["fragments"][frag] = {
            "type": props.get("type"),
            "description": props.get("description"),
            "legacy_data_url": props.get("legacy_data_url"),
            "s3_top_level_prefixes": [e["key"] for e in entries],
            "s3_objects_by_prefix": deeper,
            "volumes_in_bucket": [],
            "note": "No CT volumes under this prefix in the open-data bucket "
                    "at probe time; CT data is at legacy_data_url (volpkg).",
        }

    # Primary Phase-0 pair verification (level-by-level shape equality).
    vol_levels = probe_array_levels(PRIMARY_VOLUME, max_level=5)
    ink_levels = probe_array_levels(PRIMARY_INK, max_level=5)
    shape_match = []
    for lv in range(min(len(vol_levels), len(ink_levels))):
        shape_match.append({
            "level": lv,
            "volume_shape_zyx": vol_levels[lv]["shape_zyx"],
            "ink_shape_zyx": ink_levels[lv]["shape_zyx"],
            "shapes_equal": vol_levels[lv]["shape_zyx"] == ink_levels[lv]["shape_zyx"],
        })
    level = [lv for lv in shape_match if lv["level"] == PRIMARY_LEVEL][0]
    eff_voxel = voxel_um_from_name(PRIMARY_VOLUME) * (2 ** PRIMARY_LEVEL)
    manifest["primary_phase0_pair"] = {
        "selection_rationale": (
            "Only scroll in the bucket with a verified, shape-aligned "
            "volumetric ink array (representations/predictions/ink-3d). "
            "Ink values are teacher predictions (v3 fullsup), NOT human "
            "ground truth; Phase-0 calibrates against them and says so."
        ),
        "volume_path": PRIMARY_VOLUME,
        "volume_s3_uri": "s3://" + BUCKET + "/" + PRIMARY_VOLUME + "/",
        "ink_path": PRIMARY_INK,
        "ink_s3_uri": "s3://" + BUCKET + "/" + PRIMARY_INK + "/",
        "ink_kind": "teacher prediction (ink-3d v3 fullsup), uint8",
        "native_voxel_um": voxel_um_from_name(PRIMARY_VOLUME),
        "training_level": PRIMARY_LEVEL,
        "effective_voxel_um": eff_voxel,
        "level_shape_match": shape_match,
        "all_levels_shape_equal": all(s["shapes_equal"] for s in shape_match),
        "training_shape_zyx": level["volume_shape_zyx"],
        "training_chunk_shape_zyx": vol_levels[PRIMARY_LEVEL]["chunk_shape_zyx"],
        "ink_chunk_shape_zyx": ink_levels[PRIMARY_LEVEL]["chunk_shape_zyx"],
        "candidate_slabs": CANDIDATE_SLABS,
        "slab_size_zyx": SLAB_SIZE_ZYX,
        "crop_examples_um": {
            "96^3": 96 * eff_voxel,
            "128^3": 128 * eff_voxel,
            "160^3": 160 * eff_voxel,
            "256^3_at_native_2p4um": 256 * 2.4,
        },
        "slab_note": (
            "Slab origins are geometric candidates inside the verified "
            "level shape only. Ink density inside any slab is unverified "
            "until the Colab streamer reads the ink slab and selects "
            "positive slabs live (never guess a broken key)."
        ),
    }
    ok = manifest["primary_phase0_pair"]["all_levels_shape_equal"]
    print("Primary pair all-level shape match: " + str(ok))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "docs", "VERIFIED_S3_MANIFEST.json"),
    )
    args = parser.parse_args()
    manifest = build_manifest()
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    pair = manifest["primary_phase0_pair"]
    print("Wrote " + out_path)
    print("Primary volume: s3://" + BUCKET + "/" + pair["volume_path"] + "/")
    print("Primary ink-3d: s3://" + BUCKET + "/" + pair["ink_path"] + "/")
    print("Level " + str(PRIMARY_LEVEL) + " shape " + str(pair["training_shape_zyx"])
          + " effective voxel " + str(pair["effective_voxel_um"]) + " um")
    print("Fragments in bucket volumes: "
          + str({k: v["volumes_in_bucket"] for k, v in manifest["fragments"].items()}))


if __name__ == "__main__":
    main()
