"""Build the self-contained Colab L4 audit notebook for the official STOS checkpoint.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Output:
  dist/Vesuvius_Ink3D_PathC_Audit_Official_STOS_L4.ipynb

Exactly six pure-Python code cells.  Every source file under ``src/`` and
both verified manifests under ``docs/`` are embedded as base64 and written
back byte-identically by cell 3.  No cell contains an IPython magic, a
percent character, a bang character, or a repository clone.

Run:  python3 scripts/build_pathc_audit_notebook.py
"""

import ast
import base64
import glob
import hashlib
import json
import os
import pprint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_IPYNB = os.path.join(
    ROOT, "dist", "Vesuvius_Ink3D_PathC_Audit_Official_STOS_L4.ipynb"
)
MANIFEST_RELS = (
    "docs/VERIFIED_STOS_MANIFEST.json",
    "docs/VERIFIED_OFFICIAL_STOS_CHECKPOINT.json",
)

CELL1 = r'''# Vesuvius Ink in 3D - Path C audit of the official STOS 3D ink checkpoint
# Author: Yassir Essai <yassirarchivist@proton.me> | MIT License
# HOW TO RUN: Runtime menu -> Change runtime type -> GPU (L4). Then run
# cells 1 to 6 in order. Every artifact is checkpointed privately under
# MyDrive/Vesuvius_Ink3D_PathC_Audit. This notebook has exactly 6 code cells.
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import time

REQUIRE_GPU = True
SEED = 42
CROP = 128
LEVEL = 0
MAX_CUBES = {"val_1667": 16, "val": 12, "test": 6}
N_BOOT = 200

import torch

print("torch version:", torch.__version__)
if REQUIRE_GPU and not torch.cuda.is_available():
    raise SystemExit(
        "GPU REQUIRED: this notebook aborts on a CPU runtime. Set Runtime -> "
        "Change runtime type -> GPU (L4), restart, and rerun from cell 1."
    )
props = torch.cuda.get_device_properties(0)
print("[GPU OK] name:", props.name)
print("[GPU OK] VRAM GB:", round(props.total_memory / 1e9, 2))
mem_total = ""
try:
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemTotal"):
                mem_total = line.strip()
                break
except OSError:
    pass
print("[HOST OK] RAM:", mem_total)
disk_base = "/content" if os.path.exists("/content") else "."
usage = shutil.disk_usage(disk_base)
print("[HOST OK] free disk GB:", round(usage.free / 1e9, 1))

# Install ONLY missing runtime dependencies. Never reinstall numpy, scipy,
# matplotlib, or torch: replacing them after import breaks Colab binaries.
DEPS = [
    "zarr==2.18.3",
    "numcodecs<0.16",
    "s3fs",
    "pyarrow",
    "scipy",
    "matplotlib",
]


def _version_tuple(text):
    parts = []
    for token in str(text).split("."):
        digits = ""
        for char in token:
            if char.isdigit():
                digits = digits + char
            else:
                break
        if len(digits) == 0:
            break
        parts.append(int(digits))
    return tuple(parts)


missing = []
for dep in DEPS:
    module = dep.split("=")[0].split("<")[0]
    if importlib.util.find_spec(module) is None:
        missing.append(dep)
        continue
    if dep.startswith("zarr=="):
        found = importlib.metadata.version("zarr")
        if not (found == "2.18.3"):
            missing.append(dep)
    if dep.startswith("numcodecs<"):
        found = importlib.metadata.version("numcodecs")
        if _version_tuple(found) >= (0, 16):
            missing.append(dep)
if missing:
    print("Installing missing runtime dependencies:", " ".join(missing))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)
else:
    print("[DEPS OK] every pinned dependency is already present")

import zarr

if not (zarr.__version__ == "2.18.3"):
    raise SystemExit("zarr 2.18.3 is required, found " + str(zarr.__version__))
import matplotlib
import pyarrow
import s3fs
import scipy

print("[DEPS OK] zarr", zarr.__version__)
print("[DEPS OK] pyarrow", pyarrow.__version__)
print("[DEPS OK] s3fs", s3fs.__version__)
print("[DEPS OK] scipy", scipy.__version__)
print("[DEPS OK] matplotlib", matplotlib.__version__)
print("[SETUP OK] official level-0 crop", CROP, "max cubes", MAX_CUBES,
      "bootstrap", N_BOOT)
'''

CELL2 = r'''# Cell 2 - private Drive folder and a thread-safe atomic incremental syncer
import datetime
import json
import os
import shutil
import threading
import time

from google.colab import drive

drive.mount("/content/drive", force_remount=False)
DRIVE_ROOT = "/content/drive/MyDrive/Vesuvius_Ink3D_PathC_Audit"
LOCAL_DIR = "/content/vesuvius_pathc"
SUBDIRS = [
    "src",
    "docs",
    "stos_cache",
    "metrics",
    "metrics/pathc_official_stos",
    "metrics/pathc_official_stos/cards",
    "bundle",
]
for sub in SUBDIRS:
    os.makedirs(os.path.join(LOCAL_DIR, sub), exist_ok=True)
os.makedirs(DRIVE_ROOT, exist_ok=True)
print("[DRIVE OK] private root:", DRIVE_ROOT)
print("[DRIVE OK] local workdir:", LOCAL_DIR)


def atomic_write_text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp, path)


def atomic_write_json(path, payload):
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


class AtomicSyncer:
    """Copy completed local files to private Drive with atomic replaces."""

    def __init__(self, local_dir, drive_root, interval_seconds=60):
        self.local_dir = local_dir
        self.drive_root = drive_root
        self.interval_seconds = float(interval_seconds)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.last_report = None

    def sync_once(self):
        with self.lock:
            copied = 0
            skipped = 0
            for section in ("src", "docs", "metrics", "cards"):
                source_root = os.path.join(self.local_dir, section)
                if not os.path.isdir(source_root):
                    continue
                for root, dirnames, filenames in os.walk(source_root):
                    dirnames[:] = sorted(
                        name for name in dirnames
                        if name not in ("__pycache__", ".ipynb_checkpoints")
                    )
                    for name in sorted(filenames):
                        if name.endswith(".tmp") or name.endswith(".part"):
                            skipped += 1
                            continue
                        source = os.path.join(root, name)
                        relative = os.path.relpath(source, self.local_dir)
                        destination = os.path.join(self.drive_root, relative)
                        os.makedirs(os.path.dirname(destination), exist_ok=True)
                        if (
                            os.path.exists(destination)
                            and os.path.getsize(destination) == os.path.getsize(source)
                        ):
                            skipped += 1
                            continue
                        temporary = destination + ".tmp"
                        shutil.copy2(source, temporary)
                        os.replace(temporary, destination)
                        copied += 1
            self.last_report = {
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
                    timespec="seconds"
                ).replace("+00:00", "Z"),
                "copied": int(copied),
                "skipped": int(skipped),
            }
            return self.last_report

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                report = self.sync_once()
                print("[SYNC]", report)
            except Exception as error:
                print("[SYNC WARN]", repr(error))
            self.stop_event.wait(self.interval_seconds)

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=30)


SYNCER = AtomicSyncer(LOCAL_DIR, DRIVE_ROOT, interval_seconds=60).start()
print("[SYNC OK] background atomic syncer started")
'''

CELL3_HEAD = r'''# Cell 3 - unpack byte-identical embedded sources, then run the audit gate
import base64
import hashlib
import json
import os
import subprocess
import sys
import time

LOCAL_DIR = globals().get("LOCAL_DIR", "/content/vesuvius_pathc")
SRC_DIR = os.path.join(LOCAL_DIR, "src")
DOCS_DIR = os.path.join(LOCAL_DIR, "docs")
METRICS_DIR = os.path.join(LOCAL_DIR, "metrics")
for path in (SRC_DIR, DOCS_DIR, METRICS_DIR):
    os.makedirs(path, exist_ok=True)

EMBEDDED_B64 = __EMBEDDED_B64__
EMBEDDED_SHA = __EMBEDDED_SHA__

unpacked = []
for rel in sorted(EMBEDDED_B64):
    payload = base64.b64decode(EMBEDDED_B64[rel])
    expected = EMBEDDED_SHA[rel]
    actual = hashlib.sha256(payload).hexdigest()
    if not (actual == expected):
        raise SystemExit("EMBEDDED SOURCE CORRUPTION: " + rel)
    dest = os.path.join(LOCAL_DIR, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".tmp"
    with open(tmp, "wb") as handle:
        handle.write(payload)
    os.replace(tmp, dest)
    unpacked.append({"path": rel, "bytes": len(payload), "sha256": actual})
    print("[UNPACK]", rel, len(payload), "bytes", actual)

sys.path.insert(0, SRC_DIR)
import stos_loader

print("[UNPACK OK] src on path:", SRC_DIR)
print("[UNPACK OK] verified parquet hash:", stos_loader.PARQUET_SHA256)
audit_path = os.path.join(SRC_DIR, "eval_and_audit.py")
started = time.time()
audit = subprocess.run(
    [sys.executable, audit_path, "--audit"],
    cwd=LOCAL_DIR,
    capture_output=True,
    text=True,
)
elapsed = time.time() - started
print(audit.stdout)
if audit.stderr:
    print("[AUDIT STDERR]")
    print(audit.stderr)
if not (audit.returncode == 0):
    raise SystemExit("AUDIT FAILED with return code " + str(audit.returncode))
if "AUDIT PASS drift=0" not in audit.stdout:
    raise SystemExit("AUDIT FAILED: success marker missing")
atomic_write_json(
    os.path.join(METRICS_DIR, "audit.json"),
    {
        "returncode": int(audit.returncode),
        "elapsed_seconds": round(elapsed, 2),
        "stdout_tail": audit.stdout.splitlines()[-40:],
        "stderr_tail": audit.stderr.splitlines()[-20:],
        "unpacked": unpacked,
        "bit_identical_embedded_sources": True,
        "success_marker": "AUDIT PASS drift=0",
    },
)
SYNCER.sync_once()
print("[AUDIT OK] AUDIT PASS drift=0 in", round(elapsed, 1), "seconds")
'''

CELL4 = r'''# Cell 4 - verified official checkpoint download, strict load, live forward
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request

SRC_DIR = os.path.join(LOCAL_DIR, "src")
sys.path.insert(0, SRC_DIR)
import official_stos_adapter as adapter
import stos_loader as L

CACHE_DIR = os.path.join(LOCAL_DIR, "stos_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
MANIFEST_PATH = os.path.join(CACHE_DIR, "manifest.json")
PARQUET_PATH = os.path.join(CACHE_DIR, "stos_ink_labels.parquet")
CHECKPOINT_PATH = os.path.join(CACHE_DIR, adapter.CHECKPOINT_FILENAME)
SUMS_PATH = os.path.join(CACHE_DIR, "SHA256SUMS")
VERIFIED_MANIFEST = os.path.join(LOCAL_DIR, "docs", "VERIFIED_STOS_MANIFEST.json")
VERIFIED_CHECKPOINT = os.path.join(
    LOCAL_DIR, "docs", "VERIFIED_OFFICIAL_STOS_CHECKPOINT.json"
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(url, dest, expected_sha256, expected_bytes=None):
    if os.path.exists(dest) and sha256_file(dest) == expected_sha256:
        print("[DL SKIP] verified cache hit:", os.path.basename(dest))
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": "vesuvius-pathc-audit"})
    started = time.time()
    with urllib.request.urlopen(request, timeout=180) as source:
        with open(tmp, "wb") as handle:
            shutil.copyfileobj(source, handle, length=1024 * 1024)
    actual = sha256_file(tmp)
    if not (actual == expected_sha256):
        os.remove(tmp)
        raise SystemExit(
            "SHA-256 mismatch for " + url + ": expected " + expected_sha256
            + ", got " + actual
        )
    if expected_bytes is not None and not (
        os.path.getsize(tmp) == int(expected_bytes)
    ):
        os.remove(tmp)
        raise SystemExit("byte size mismatch for " + url)
    os.replace(tmp, dest)
    print(
        "[DL OK]", os.path.basename(dest), os.path.getsize(dest), "bytes",
        actual, "in", round(time.time() - started, 1), "seconds",
    )
    return dest


BASE = "https://huggingface.co/scrollprize/stos/resolve/main/"
download_verified(BASE + "SHA256SUMS", SUMS_PATH, adapter.SHA256SUMS_SHA256)
lines = [
    line.strip()
    for line in open(SUMS_PATH, encoding="utf-8").read().splitlines()
    if line.strip()
]
published = {}
for line in lines:
    digest, name = line.split()
    published[name.lstrip("*")] = digest
assert published[adapter.CHECKPOINT_FILENAME] == adapter.CHECKPOINT_SHA256
print("[SUMS OK] published checkpoint digest matches the verified record")

download_verified(
    BASE + adapter.CHECKPOINT_FILENAME,
    CHECKPOINT_PATH,
    adapter.CHECKPOINT_SHA256,
    adapter.CHECKPOINT_BYTES,
)
L.download_stos_file("manifest.json", CACHE_DIR)
L.download_stos_file("stos_ink_labels.parquet", CACHE_DIR)
assert sha256_file(MANIFEST_PATH) == L.MANIFEST_SHA256
assert sha256_file(PARQUET_PATH) == L.PARQUET_SHA256
print("[DL OK] parquet", sha256_file(PARQUET_PATH), os.path.getsize(PARQUET_PATH))

summary = adapter.describe_checkpoint(
    CHECKPOINT_PATH, verify_sha=True, forward_check=True
)
print("[MODEL] sha256", summary["checkpoint"]["verified"]["sha256"])
print("[MODEL] bytes", summary["checkpoint"]["verified"]["bytes"])
print("[MODEL] parameters", summary["architecture"]["n_parameters"])
print("[MODEL] settings", json.dumps(summary["checkpoint"]["settings"]))
print("[MODEL] native padding", summary["architecture"]["native_padding_mode"])
print("[MODEL] input level", summary["input_contract"]["level"],
      "crop", summary["input_contract"]["crop_voxels"],
      "stride", summary["input_contract"]["output_stride"])
print("[MODEL] strict load missing=0 unexpected=0")
print("[MODEL] live CPU forward", json.dumps(summary["live_cpu_forward"]))
atomic_write_json(
    os.path.join(LOCAL_DIR, "metrics", "official_checkpoint_verified.json"),
    summary,
)
SYNCER.sync_once()
print("[MODEL OK] checkpoint is byte-verified and the live forward pass succeeded")
'''

CELL5 = r'''# Cell 5 - real level-0 cube cache and the full official diagnostic audit
import gc
import json
import os
import sys
import time

SRC_DIR = os.path.join(LOCAL_DIR, "src")
sys.path.insert(0, SRC_DIR)
import audit_stos_checkpoint as audit
import official_stos_adapter as adapter
import stos_loader as L

CACHE_DIR = os.path.join(LOCAL_DIR, "stos_cache")
PARQUET_PATH = os.path.join(CACHE_DIR, "stos_ink_labels.parquet")
CHECKPOINT_PATH = os.path.join(CACHE_DIR, adapter.CHECKPOINT_FILENAME)
MANIFEST_PATH = os.path.join(LOCAL_DIR, "docs", "VERIFIED_STOS_MANIFEST.json")
OUT_DIR = os.path.join(LOCAL_DIR, "metrics", "pathc_official_stos")

manifest = L.load_verified_manifest(MANIFEST_PATH)
records, label_meta = L.load_stos_labels(PARQUET_PATH, verify_sha256=True)
partitions = L.partition_records(records)
print("[DATA] records", label_meta["n_records"], "points", label_meta["n_points"])
for split in ("val_1667", "val", "test"):
    print("[DATA]", split, "records", len(partitions[split]),
          "points", sum(int(record["n_points"]) for record in partitions[split]))

cache_started = time.time()
INDEX = audit.ensure_cube_cache(
    records,
    partitions,
    manifest,
    "official_stos",
    CACHE_DIR,
    MAX_CUBES,
    LEVEL,
    CROP,
    workers=8,
)
cache_seconds = time.time() - cache_started
print("[CACHE TIME]", round(cache_seconds, 1), "seconds")
if cache_seconds >= 120.0:
    print("[CACHE WARN] cache build exceeded the two-minute target;")
    print("[CACHE WARN] the deterministic plan is still complete and auditable.")
else:
    print("[CACHE OK] cache build finished inside the two-minute target")
print("[CACHE] cubes", INDEX["n_cubes"], "MB", round(INDEX["total_bytes"] / 1e6, 1))

results = audit.run_audit_suite(
    checkpoint=CHECKPOINT_PATH,
    mode="official_stos",
    manifest_path=MANIFEST_PATH,
    parquet_path=PARQUET_PATH,
    cache_dir=CACHE_DIR,
    out_dir=OUT_DIR,
    device="cuda",
    max_cubes=MAX_CUBES,
    n_boot=N_BOOT,
    workers=8,
    verify_sha=True,
    need_replicate=True,
    force_cache=False,
    skip_tiling=False,
)
print("[AUDIT OK] elapsed", results["elapsed_seconds"], "seconds")

# The audit itself runs on the GPU.  Re-run the three constant-volume
# border-glow controls on CPU so the reported numbers are CPU-exact.
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
papyrus_mean = float(results["papyrus_mean_intensity"])
print("[GLOW CPU] papyrus mean", papyrus_mean)
cpu_native = adapter.load_official_stos(
    CHECKPOINT_PATH, device="cpu", mode="native", verify_sha=False
)
cpu_replicate = adapter.load_official_stos(
    CHECKPOINT_PATH, device="cpu", mode="replicate_swap", verify_sha=False
)
cpu_glow = {}
for value in (0.0, 0.5, papyrus_mean):
    native = adapter.constant_crop_border_stats(
        cpu_native, float(value), crop=CROP, device="cpu"
    )
    replicate = adapter.constant_crop_border_stats(
        cpu_replicate, float(value), crop=CROP, device="cpu"
    )
    key = f"{float(value):.6f}"
    cpu_glow[key] = {
        "value": float(value),
        "native": {k: v for k, v in native.items() if k not in ("prob",)},
        "replicate_swap": {k: v for k, v in replicate.items() if k not in ("prob",)},
    }
    print(
        "[GLOW CPU] value", key,
        "native glow", round(native["border_glow"], 9),
        "replicate glow", round(replicate["border_glow"], 9),
        "native range", round(native["output_max_minus_min"], 9),
        "replicate range", round(replicate["output_max_minus_min"], 9),
    )
cpu_path = os.path.join(OUT_DIR, "CPU_BORDER_GLOW.json")
with open(cpu_path + ".tmp", "w", encoding="utf-8") as handle:
    json.dump(cpu_glow, handle, indent=2, sort_keys=True)
    handle.write("\n")
os.replace(cpu_path + ".tmp", cpu_path)
print("[GLOW CPU] wrote", cpu_path)

split_summary = {}
for split, arms in results["evaluation"].items():
    split_summary[split] = {}
    for arm, metrics in arms.items():
        split_summary[split][arm] = {
            "all_class_roc_auc": (metrics.get("all_class") or {}).get("roc_auc"),
            "papyrus_only_roc_auc": (
                metrics.get("papyrus_only_air_excluded") or {}
            ).get("roc_auc"),
            "dice_at_0p5": (metrics.get("all_class") or {}).get("dice_at_0p5"),
        }
print("[SUMMARY]", json.dumps(split_summary, indent=2, sort_keys=True))
print("[SUMMARY] tiling", json.dumps(
    {
        arm: {
            "seam_ratio_mean": (
                sum(
                    row["seam_ratio"] for row in metrics.get("seam_ratios", [])
                    if row["seam_ratio"] is not None
                )
                / max(1, len([
                    row for row in metrics.get("seam_ratios", [])
                    if row["seam_ratio"] is not None
                ]))
            ),
            "all_class_roc_auc": (metrics.get("all_class") or {}).get("roc_auc"),
        }
        for arm, metrics in results["tiling"].items()
    },
    indent=2,
    sort_keys=True,
))
SYNCER.sync_once()
print("[DONE] full audit artifacts are under", OUT_DIR)
'''

CELL6 = r'''# Cell 6 - private Drive bundle and browser download
import glob
import hashlib
import os
import shutil
import zipfile

from google.colab import files

OUT_DIR = os.path.join(LOCAL_DIR, "metrics", "pathc_official_stos")
BUNDLE_DIR = os.path.join(LOCAL_DIR, "bundle")
os.makedirs(BUNDLE_DIR, exist_ok=True)
zip_path = os.path.join(BUNDLE_DIR, "Vesuvius_Ink3D_PathC_bundle.zip")

SYNCER.stop()
print("[SYNC STOP] background syncer stopped before the final flush")

include_roots = [
    os.path.join(LOCAL_DIR, "metrics"),
    os.path.join(LOCAL_DIR, "docs"),
    os.path.join(LOCAL_DIR, "src"),
]
rows = []
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for root in include_roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if not os.path.isfile(path):
                continue
            if "__pycache__" in path or path.endswith(".tmp") or path.endswith(".part"):
                continue
            arcname = os.path.relpath(path, LOCAL_DIR)
            bundle.write(path, arcname)
            rows.append(
                hashlib.sha256(open(path, "rb").read()).hexdigest() + "  " + arcname
            )
    sums = "\n".join(sorted(rows, key=lambda row: row.split("  ", 1)[1])) + "\n"
    bundle.writestr("SHA256SUMS", sums)
print("[BUNDLE OK]", zip_path, os.path.getsize(zip_path), "bytes")

drive_zip = os.path.join(DRIVE_ROOT, "Vesuvius_Ink3D_PathC_bundle.zip")
shutil.copy2(zip_path, drive_zip + ".tmp")
os.replace(drive_zip + ".tmp", drive_zip)
print("[DRIVE OK] private bundle copy:", drive_zip)
files.download(zip_path)
print("[DONE] browser download triggered for Vesuvius_Ink3D_PathC_bundle.zip")
'''


def read_bytes(rel):
    with open(os.path.join(ROOT, rel), "rb") as handle:
        return handle.read()


def embedded_files():
    paths = sorted(glob.glob(os.path.join(ROOT, "src", "*.py")))
    rels = [os.path.relpath(path, ROOT) for path in paths]
    rels.extend(MANIFEST_RELS)
    payload = {}
    digests = {}
    for rel in rels:
        data = read_bytes(rel)
        payload[rel] = base64.b64encode(data).decode("ascii")
        digests[rel] = hashlib.sha256(data).hexdigest()
    return payload, digests


def build_cells():
    payload, digests = embedded_files()
    cell3 = CELL3_HEAD.replace("__EMBEDDED_B64__", pprint.pformat(payload, width=100))
    cell3 = cell3.replace("__EMBEDDED_SHA__", pprint.pformat(digests, width=100))
    return [CELL1, CELL2, cell3, CELL4, CELL5, CELL6]


def audit_cells(cells):
    assert len(cells) == 6, "notebook must have exactly 6 code cells"
    joined = "\n".join(cells)
    for index, source in enumerate(cells, start=1):
        ast.parse(source)
        for line in source.splitlines():
            for token in ("%", "!"):
                if token in line:
                    raise AssertionError(
                        "cell " + str(index) + " contains forbidden token " + token
                    )
    for needle in ("get_ipython", "git clone", "github.com", "raw.githubusercontent"):
        assert needle not in joined, "notebook contains forbidden text: " + needle
    assert "AUDIT PASS drift=0" in cells[2]
    assert "EMBEDDED_B64" in cells[2] and "EMBEDDED_SHA" in cells[2]
    assert "Vesuvius_Ink3D_PathC_Audit" in cells[1]
    assert "run_audit_suite" in cells[4]
    payload, digests = embedded_files()
    for rel, encoded in payload.items():
        assert base64.b64decode(encoded) == read_bytes(rel)
        assert digests[rel] == hashlib.sha256(read_bytes(rel)).hexdigest()
    assert "src/audit_stos_checkpoint.py" in payload
    assert "src/official_stos_adapter.py" in payload
    assert "docs/VERIFIED_OFFICIAL_STOS_CHECKPOINT.json" in payload
    print("[NOTEBOOK] 6 cells pass ast.parse, token scan, and byte checks")


def write_notebook(cells):
    notebook_cells = []
    for index, source in enumerate(cells, start=1):
        notebook_cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "pathc-cell-" + str(index),
                "metadata": {},
                "outputs": [],
                "source": source.splitlines(keepends=True),
            }
        )
    notebook = {
        "cells": notebook_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    os.makedirs(os.path.dirname(OUT_IPYNB), exist_ok=True)
    with open(OUT_IPYNB, "w", encoding="utf-8") as handle:
        json.dump(notebook, handle, indent=1)
        handle.write("\n")
    digest = hashlib.sha256(open(OUT_IPYNB, "rb").read()).hexdigest()
    print("[NOTEBOOK OK]", OUT_IPYNB, os.path.getsize(OUT_IPYNB), "bytes")
    print("[NOTEBOOK SHA-256]", digest)


def main():
    cells = build_cells()
    audit_cells(cells)
    write_notebook(cells)


if __name__ == "__main__":
    main()
