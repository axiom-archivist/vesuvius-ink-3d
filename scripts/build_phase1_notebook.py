"""Build the self-contained Colab Pro (L4) Phase-1 STOS notebook.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Output:
  dist/Vesuvius_Ink3D_Phase1_STOS_L4.ipynb

The notebook has exactly eight pure-Python code cells.  Every source file
under ``src/`` and ``docs/VERIFIED_STOS_MANIFEST.json`` is embedded as
base64 and written back byte-identically by cell 3.  No cell contains an
IPython magic, a percent character, a bang character, a repository clone,
or an external code-host reference.

Run:  python3 scripts/build_phase1_notebook.py
"""

import ast
import base64
import glob
import hashlib
import json
import os
import pprint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_IPYNB = os.path.join(ROOT, "dist", "Vesuvius_Ink3D_Phase1_STOS_L4.ipynb")
MANIFEST_REL = "docs/VERIFIED_STOS_MANIFEST.json"

CELL1 = r'''# Vesuvius Ink in 3D - Phase-1 STOS ablation and LOSO benchmark (Colab Pro L4)
# Author: Yassir Essai <yassirarchivist@proton.me> | MIT License
# HOW TO RUN: Runtime menu -> Change runtime type -> GPU (L4). Then run cells
# 1 to 8 in order. Every artifact is checkpointed privately under
# MyDrive/Vesuvius_Ink3D_Phase1. This notebook has exactly 8 code cells.
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import time

REQUIRE_GPU = True
ARM_MINUTES = 40
TRAIN_LEVEL = 1
CROP = 96
SEED = 42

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
    "huggingface_hub",
    "tifffile",
]
missing = []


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


for dep in DEPS:
    module = dep.split("=")[0].split("<")[0]
    spec = importlib.util.find_spec(module)
    if spec is None:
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
import huggingface_hub
import pyarrow
import s3fs
import tifffile

print("[DEPS OK] zarr", zarr.__version__)
print("[DEPS OK] pyarrow", pyarrow.__version__)
print("[DEPS OK] s3fs", s3fs.__version__)
print("[DEPS OK] huggingface_hub", huggingface_hub.__version__)
print("[SETUP OK] ARM_MINUTES", ARM_MINUTES, "TRAIN_LEVEL", TRAIN_LEVEL,
      "CROP", CROP, "SEED", SEED)
'''

CELL2 = r'''# Cell 2 - private Drive folder, atomic incremental syncer, per-arm resume
import json
import os
import shutil
import threading
import time

from google.colab import drive

drive.mount("/content/drive", force_remount=False)
DRIVE_ROOT = "/content/drive/MyDrive/Vesuvius_Ink3D_Phase1"
LOCAL_DIR = "/content/vesuvius_phase1"
SUBDIRS = [
    "src",
    "docs",
    "stos_cache",
    "checkpoints",
    "checkpoints/ablation",
    "cards",
    "metrics",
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


# Restore any completed/interrupted arm from Drive BEFORE the background
# syncer starts, so a fresh Colab VM can immediately skip or resume work.
RESUME_RESTORED = []
for _arm in ("zero_raw", "rep_raw", "rep_st7"):
    _drive_arm = os.path.join(
        DRIVE_ROOT, "checkpoints", "ablation", _arm
    )
    _local_arm = os.path.join(
        LOCAL_DIR, "checkpoints", "ablation", _arm
    )
    os.makedirs(_local_arm, exist_ok=True)
    _restored = []
    for _name in ("done.json", "last.pt"):
        _src = os.path.join(_drive_arm, _name)
        _dst = os.path.join(_local_arm, _name)
        if not os.path.exists(_src):
            continue
        if os.path.exists(_dst) and os.path.getmtime(_dst) >= os.path.getmtime(_src):
            continue
        _tmp = _dst + ".restore.tmp"
        shutil.copy2(_src, _tmp)
        os.replace(_tmp, _dst)
        _restored.append(_name)
    if _restored:
        RESUME_RESTORED.append({"arm": _arm, "files": list(_restored)})
        print("[RESUME RESTORE] restored", _arm, " ".join(_restored))
if not RESUME_RESTORED:
    print("[RESUME RESTORE] no Drive checkpoints to restore")


class DriveSyncer:
    """Thread-safe incremental copier from local SSD to private Drive.

    Raw ``stos_cache/`` cubes are deliberately excluded: they are
    reproducible from the verified public source and would waste Drive
    space.  Metrics, reports, cards, checkpoints, and the bundle are
    copied atomically through a ``.tmp`` file and ``os.replace``.
    """

    def __init__(self, local_dir, drive_root):
        self.local_dir = local_dir
        self.drive_root = drive_root
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.last_copied = 0

    def sync_once(self):
        copied = 0
        with self.lock:
            for root, dirnames, filenames in os.walk(self.local_dir):
                dirnames[:] = [
                    name for name in dirnames
                    if name not in ("stos_cache", "__pycache__", ".ipynb_checkpoints")
                ]
                for name in filenames:
                    if name.endswith(".tmp") or name.endswith(".part"):
                        continue
                    src = os.path.join(root, name)
                    rel = os.path.relpath(src, self.local_dir)
                    dest = os.path.join(self.drive_root, rel)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    if os.path.exists(dest):
                        src_size = os.path.getsize(src)
                        dest_size = os.path.getsize(dest)
                        if src_size == dest_size and os.path.getmtime(dest) >= os.path.getmtime(src):
                            continue
                    tmp = dest + ".tmp"
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dest)
                    copied = copied + 1
        self.last_copied = copied
        return copied

    def _loop(self, interval_seconds):
        while not self.stop_event.is_set():
            try:
                copied = self.sync_once()
                if copied:
                    print("[DRIVE SYNC]", copied, "files")
            except Exception as exc:
                print("[DRIVE SYNC WARN]", type(exc).__name__, str(exc))
            self.stop_event.wait(float(interval_seconds))

    def start(self, interval_seconds=30):
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._loop, args=(interval_seconds,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()


SYNCER = DriveSyncer(LOCAL_DIR, DRIVE_ROOT)
SYNCER.start(180)
print("[SYNC OK] incremental syncer started every 180 s, stos_cache excluded")


def arm_dir(arm):
    path = os.path.join(LOCAL_DIR, "checkpoints", "ablation", arm)
    os.makedirs(path, exist_ok=True)
    return path


def arm_done(arm):
    return os.path.exists(os.path.join(arm_dir(arm), "done.json"))


def arm_last(arm):
    return os.path.join(arm_dir(arm), "last.pt")
'''

CELL3_HEAD = r'''# Cell 3 - unpack byte-identical embedded sources, then run the audit gate
import base64
import hashlib
import json
import os
import subprocess
import sys
import time

LOCAL_DIR = globals().get("LOCAL_DIR", "/content/vesuvius_phase1")
SRC_DIR = os.path.join(LOCAL_DIR, "src")
DOCS_DIR = os.path.join(LOCAL_DIR, "docs")
METRICS_DIR = os.path.join(LOCAL_DIR, "metrics")
for path in (SRC_DIR, DOCS_DIR, METRICS_DIR):
    os.makedirs(path, exist_ok=True)

EMBEDDED_B64 = __EMBEDDED_B64__

unpacked = []
for rel in sorted(EMBEDDED_B64):
    payload = base64.b64decode(EMBEDDED_B64[rel])
    dest = os.path.join(LOCAL_DIR, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".tmp"
    with open(tmp, "wb") as handle:
        handle.write(payload)
    os.replace(tmp, dest)
    digest = hashlib.sha256(payload).hexdigest()
    unpacked.append({"path": rel, "bytes": len(payload), "sha256": digest})
    print("[UNPACK]", rel, len(payload), "bytes", digest)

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
        "success_marker": "AUDIT PASS drift=0",
    },
)
SYNCER.sync_once()
print("[AUDIT OK] AUDIT PASS drift=0 in", round(elapsed, 1), "seconds")
'''

CELL4 = r'''# Cell 4 - verified STOS download, strict splits, compact level-1 cube cache
import json
import os
import time

import stos_loader as L

CACHE_DIR = os.path.join(LOCAL_DIR, "stos_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
MANIFEST_PATH = os.path.join(CACHE_DIR, "manifest.json")
PARQUET_PATH = os.path.join(CACHE_DIR, "stos_ink_labels.parquet")
VERIFIED_MANIFEST = os.path.join(LOCAL_DIR, "docs", "VERIFIED_STOS_MANIFEST.json")

print("[DL] anonymous direct resolve with redirect following:")
print("[DL]", L.HF_RESOLVE_TEMPLATE)
download_started = time.time()
L.download_stos_file("manifest.json", CACHE_DIR)
L.download_stos_file("stos_ink_labels.parquet", CACHE_DIR)
download_seconds = time.time() - download_started
manifest_digest = L.sha256_of(MANIFEST_PATH)
parquet_digest = L.sha256_of(PARQUET_PATH)
assert manifest_digest == L.MANIFEST_SHA256, "manifest SHA-256 mismatch"
assert parquet_digest == L.PARQUET_SHA256, "parquet SHA-256 mismatch"
print("[DL OK] manifest", manifest_digest)
print("[DL OK] parquet", parquet_digest, os.path.getsize(PARQUET_PATH), "bytes")
print("[DL OK] seconds", round(download_seconds, 1))

cache_started = time.time()
INDEX = L.build_cache_index(
    cache_dir=CACHE_DIR,
    workers=8,
    parquet_path=PARQUET_PATH,
    manifest_path=VERIFIED_MANIFEST,
)
cache_seconds = time.time() - cache_started
print("[CACHE TIME]", round(cache_seconds, 1), "seconds")
if cache_seconds >= 180.0:
    print(
        "[CACHE WARN] cache build took",
        round(cache_seconds, 1),
        "seconds; continuing because the cube cache is already complete.",
    )
else:
    print("[CACHE OK] cache build finished inside the three-minute budget")

splits = INDEX["splits"]
assert splits["zero_overlap_verified"] is True
for partition in ("train", "val", "val_1667", "test"):
    summary = INDEX["plan_summary"][partition]
    coverage = summary["point_coverage"]
    print(
        "[SPLIT]",
        partition,
        "cubes",
        summary["n_cubes"],
        "MB",
        round(summary["cube_bytes"] / (1024.0 * 1024.0), 1),
        "records",
        summary["n_records"],
        "point coverage",
        round(coverage["point_coverage_fraction"], 3),
        "ink coverage",
        round(coverage["ink_point_coverage_fraction"], 3),
    )
assert INDEX["plan_summary"]["train"]["n_cubes"] == 96
train_counts = INDEX["train_scroll_cube_counts"]
for scroll in ("PHerc1667", "PHerc0139", "PHercParis4"):
    assert train_counts[scroll] >= 15, "train scroll below 15 cubes: " + scroll
assert INDEX["plan_summary"]["val"]["point_coverage"]["ink_point_coverage_fraction"] == 1.0
assert INDEX["plan_summary"]["val_1667"]["n_cubes"] <= 24
val_1667_covered = INDEX["plan_summary"]["val_1667"]["point_coverage"]["by_label_covered"]
for label in ("ink", "no_ink", "verso", "verso_fibre", "air"):
    assert val_1667_covered.get(label, 0) > 0, "val_1667 missing held-out label: " + label
assert INDEX["plan_summary"]["test"]["point_coverage"]["point_coverage_fraction"] == 1.0
print("[SPLIT] train scrolls", splits["train_scrolls"])
print("[SPLIT] train cube counts", train_counts)
print("[SPLIT] val scrolls", splits["val_scrolls"])
print("[SPLIT] val_1667 scrolls", splits["val_1667_scrolls"])
print("[SPLIT] test scrolls", splits["test_scrolls"])
print("[SPLIT] guard band level-1 voxels", splits["guard_l1"],
      "dropped scribbles", splits["guard_scribbles_dropped"],
      "by scroll", splits["guard_by_scroll"])
print("[SPLIT] val_1667 held-out covered voxels", val_1667_covered)
print("[CACHE] total cubes", len(INDEX["cubes"]), "total MB", INDEX["total_mb"])
print("[CACHE] note: the cache is larger than the old 400-700 MB advisory;")
print("[CACHE] the extra space buys a real all-class held-out val_1667 split.")

atomic_write_json(os.path.join(LOCAL_DIR, "metrics", "cache_index.json"), INDEX)
atomic_write_json(
    os.path.join(LOCAL_DIR, "metrics", "cache_build.json"),
    {
        "download_seconds": round(download_seconds, 2),
        "cache_seconds": round(cache_seconds, 2),
        "manifest_sha256": manifest_digest,
        "parquet_sha256": parquet_digest,
        "parquet_bytes": os.path.getsize(PARQUET_PATH),
        "download_url_template": L.HF_RESOLVE_TEMPLATE,
        "total_cubes": len(INDEX["cubes"]),
        "total_mb": INDEX["total_mb"],
        "splits": splits,
        "plan_summary": {
            key: {
                "n_cubes": value["n_cubes"],
                "cube_bytes": value["cube_bytes"],
                "n_records": value["n_records"],
                "point_coverage": value["point_coverage"],
                "extra_cover": value.get("extra_cover"),
            }
            for key, value in INDEX["plan_summary"].items()
        },
    },
)
SYNCER.sync_once()
print("[CACHE OK] strict splits and compact cubes are ready")
'''

CELL5 = r'''# Cell 5 - controlled three-arm sequential ablation, 40 minutes per arm
import json
import math
import os
import random
import time

import numpy as np
import torch

from model_ink3d import Ink3DNet, masked_scribble_loss
import stos_loader as L

INDEX = json.load(open(os.path.join(LOCAL_DIR, "metrics", "cache_index.json")))
CACHE_DIR = os.path.join(LOCAL_DIR, "stos_cache")
BANK = L.ScribbleCubeBank(INDEX, "train", cache_dir=CACHE_DIR)
PITCH_UM = max(float(value) for value in INDEX["pitch_um_level1"].values())
print("[TRAIN] max level-1 pitch um", PITCH_UM)
print("[TRAIN] bank cubes", len(BANK), "RAM MB", round(BANK.mb, 1))
print("[TRAIN] positive points", BANK.n_positive, "negative points", BANK.n_negative)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
try:
    torch.backends.cuda.matmul.allow_tf32 = True
except Exception:
    pass

ARM_CONFIGS = {
    "zero_raw": {
        "padding_mode": "zeros",
        "use_structure_tensor": False,
        "description": "zeros padding, raw intensity only",
    },
    "rep_raw": {
        "padding_mode": "replicate",
        "use_structure_tensor": False,
        "description": "replicate padding, raw intensity only",
    },
    "rep_st7": {
        "padding_mode": "replicate",
        "use_structure_tensor": True,
        "description": "replicate padding, seven-channel structure tensor",
    },
}
ARM_ORDER = ["zero_raw", "rep_raw", "rep_st7"]
BATCH = 4
POSITIVE_ANCHORED = 2
BASE_LR = 3e-4
CHECKPOINT_SECONDS = 300.0


def seed_everything(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def build_model(config):
    model = Ink3DNet(
        base=24,
        voxel_um=PITCH_UM,
        padding_mode=config["padding_mode"],
        use_structure_tensor=config["use_structure_tensor"],
        use_checkpointing=True,
    )
    return model


def learning_rate(progress, base_lr=3e-4, min_lr=1e-5, warmup_steps=100, step=0):
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * float(progress)))
    return min_lr + (base_lr - min_lr) * cosine


def save_training_state(path, payload):
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train_one_arm(arm):
    config = ARM_CONFIGS[arm]
    directory = arm_dir(arm)
    done_path = os.path.join(directory, "done.json")
    last_path = os.path.join(directory, "last.pt")
    if os.path.exists(done_path):
        print("[SKIP]", arm, "already done")
        return json.load(open(done_path))

    seed_everything(SEED)
    model = build_model(config).cuda()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=1e-4)
    step = 0
    saved_elapsed = 0.0
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location="cuda", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        saved_elapsed = float(state["elapsed_s"])
        print("[RESUME]", arm, "step", step, "elapsed", round(saved_elapsed, 1))

    target_seconds = float(ARM_MINUTES) * 60.0
    started = time.time()
    empty_skipped = 0
    running_loss = 0.0
    running_count = 0
    last_grad_norm = 0.0
    last_checkpoint_elapsed = float(saved_elapsed)
    print(
        "[ARM START]", arm, config["description"],
        "params", model.count_parameters(),
        "batch", BATCH,
        "base_lr", BASE_LR,
    )
    while True:
        elapsed = saved_elapsed + (time.time() - started)
        if elapsed >= target_seconds:
            break
        samples = []
        for sample_index in range(BATCH):
            pos_bias = 1.0 if sample_index < POSITIVE_ANCHORED else 0.25
            sample_rng = np.random.default_rng(
                [int(SEED), int(step), int(sample_index)]
            )
            volume, target, valid = BANK.sample_crop(
                sample_rng, crop=CROP, pos_bias=pos_bias, augment=True
            )
            samples.append((volume, target, valid))
        if not any(bool(np.any(item[2] > 0.5)) for item in samples):
            empty_skipped = empty_skipped + 1
            step = step + 1
            continue
        volume = np.stack([item[0] for item in samples], axis=0)
        target = np.stack([item[1] for item in samples], axis=0)
        valid = np.stack([item[2] for item in samples], axis=0)
        x = torch.from_numpy(volume)[:, None].cuda(non_blocking=True)
        y = torch.from_numpy(target)[:, None].cuda(non_blocking=True)
        m = torch.from_numpy(valid)[:, None].cuda(non_blocking=True)
        lr = learning_rate(
            elapsed / target_seconds, step=step, warmup_steps=100
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = masked_scribble_loss(logits, y, m, pos_weight=2.0)
        if not bool(torch.isfinite(loss.detach())):
            raise SystemExit("non-finite loss in arm " + arm + " at step " + str(step))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(grad_norm.detach())):
            raise SystemExit("non-finite gradient in arm " + arm + " at step " + str(step))
        optimizer.step()
        last_grad_norm = float(grad_norm.detach())
        running_loss = running_loss + float(loss.detach())
        running_count = running_count + 1
        step = step + 1
        elapsed_now = saved_elapsed + (time.time() - started)
        if step == 1 or step == 20 or (step // 20) > ((step - 1) // 20):
            print(
                "[STEP]", arm, step,
                "loss", round(running_loss / max(running_count, 1), 4),
                "lr", format(lr, ".6f"),
                "grad", round(last_grad_norm, 3),
                "elapsed", round(elapsed, 1),
            )
        if step == 1 or (elapsed_now - last_checkpoint_elapsed) >= CHECKPOINT_SECONDS:
            save_training_state(
                last_path,
                {
                    "arm": arm,
                    "config": config,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "elapsed_s": elapsed_now,
                    "seed": int(SEED),
                    "pitch_um": PITCH_UM,
                    "crop": int(CROP),
                    "train_level": int(TRAIN_LEVEL),
                    "batch": int(BATCH),
                    "base_lr": float(BASE_LR),
                },
            )
            last_checkpoint_elapsed = elapsed_now
            SYNCER.sync_once()
            print("[CKPT]", arm, "step", step, "synced")

    elapsed = saved_elapsed + (time.time() - started)
    final_loss = running_loss / max(running_count, 1)
    payload = {
        "arm": arm,
        "config": config,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "elapsed_s": elapsed,
        "seed": int(SEED),
        "pitch_um": PITCH_UM,
        "crop": int(CROP),
        "train_level": int(TRAIN_LEVEL),
        "final_loss": final_loss,
        "empty_valid_skipped": int(empty_skipped),
        "parameters": int(model.count_parameters()),
        "batch": int(BATCH),
        "base_lr": float(BASE_LR),
    }
    save_training_state(last_path, payload)
    summary = {
        "arm": arm,
        "config": config,
        "step": int(step),
        "elapsed_s": round(elapsed, 2),
        "final_loss": round(final_loss, 6),
        "empty_valid_skipped": int(empty_skipped),
        "parameters": int(model.count_parameters()),
        "pitch_um": PITCH_UM,
        "crop": int(CROP),
        "seed": int(SEED),
        "batch": int(BATCH),
        "base_lr": float(BASE_LR),
        "checkpoint": last_path,
    }
    atomic_write_json(done_path, summary)
    SYNCER.sync_once()
    print("[ARM DONE]", arm, "steps", step, "final loss", round(final_loss, 4))
    return summary


ARM_RESULTS = {}
for arm in ARM_ORDER:
    ARM_RESULTS[arm] = train_one_arm(arm)
    torch.cuda.empty_cache()
atomic_write_json(os.path.join(LOCAL_DIR, "metrics", "arm_training.json"), ARM_RESULTS)
print("[TRAIN OK] three arms complete")
'''

CELL6 = r'''# Cell 6 - zero-shot LOSO and in-scroll evaluation, CIs, FPR, null, border
import json
import os
import shutil
import time

import numpy as np
import torch

from eval_and_audit import (
    constant_crop_border_stats,
    scribble_bootstrap_ci,
    stratified_fpr,
    voxel_metrics,
)
from model_ink3d import Ink3DNet
import stos_loader as L

INDEX = json.load(open(os.path.join(LOCAL_DIR, "metrics", "cache_index.json")))
CACHE_DIR = os.path.join(LOCAL_DIR, "stos_cache")
PITCH_UM = max(float(value) for value in INDEX["pitch_um_level1"].values())
EVAL_ARMS = {
    "zero_raw_uniform": {
        "train_arm": "zero_raw",
        "blend": "uniform",
        "description": "zeros padding, raw intensity, uniform blend",
    },
    "zero_raw": {
        "train_arm": "zero_raw",
        "blend": "hann",
        "description": "zeros padding, raw intensity, Hann blend",
    },
    "rep_raw": {
        "train_arm": "rep_raw",
        "blend": "hann",
        "description": "replicate padding, raw intensity, Hann blend",
    },
    "rep_st7": {
        "train_arm": "rep_st7",
        "blend": "hann",
        "description": "replicate padding, seven-channel structure tensor, Hann blend",
    },
}
EVAL_ORDER = ["zero_raw_uniform", "zero_raw", "rep_raw", "rep_st7"]
LOSO_SCROLLS = ["PHerc0814", "PHerc0009B", "PHerc0500P2"]


def load_arm_model(train_arm, checkpoint_name="last.pt"):
    path = os.path.join(arm_dir(train_arm), checkpoint_name)
    if not os.path.exists(path):
        raise SystemExit("missing checkpoint for arm " + train_arm + " at " + path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state["config"]
    model = Ink3DNet(
        base=24,
        voxel_um=float(state["pitch_um"]),
        padding_mode=config["padding_mode"],
        use_structure_tensor=config["use_structure_tensor"],
        use_checkpointing=False,
    )
    model.load_state_dict(state["model"])
    model.cuda()
    model.eval()
    return model, state


def per_scroll_breakdown(out):
    ids = np.asarray(out["scribble_ids"], dtype=str)
    prefixes = np.asarray([value.split("|")[0] for value in ids], dtype=str)
    breakdown = {}
    for scroll in sorted(set(prefixes.tolist())):
        mask = prefixes == scroll
        if not bool(mask.any()):
            continue
        breakdown[scroll] = {
            "n_points": int(mask.sum()),
            "voxel_metrics": voxel_metrics(
                out["y_true"][mask], out["y_score"][mask]
            ),
        }
    return breakdown


def evaluate_arm(arm, model, blend):
    result = {"arm": arm, "blend": blend, "val": None, "val_1667": None, "test": None}
    for partition in ("val", "val_1667", "test"):
        print("[EVAL]", arm, partition, "blend", blend, "start")
        started = time.time()
        out = L.evaluate_partition_cubes(
            model,
            INDEX,
            partition,
            cache_dir=CACHE_DIR,
            device="cuda",
            crop=CROP,
            stride=64,
            blend=blend,
        )
        elapsed = time.time() - started
        metrics = voxel_metrics(out["y_true"], out["y_score"])
        bootstrap = scribble_bootstrap_ci(
            out["y_true"], out["y_score"], out["scribble_ids"], n_boot=200, seed=SEED
        )
        fpr = stratified_fpr(out["label_strings"], out["y_score"], threshold=0.5)
        null_metrics = voxel_metrics(out["y_true"], out["y_score_rot90_null"])
        breakdown = per_scroll_breakdown(out)
        np.savez_compressed(
            os.path.join(LOCAL_DIR, "metrics", "points_" + arm + "_" + partition + ".npz"),
            y_true=out["y_true"],
            y_score=out["y_score"],
            label_strings=out["label_strings"],
            scribble_ids=out["scribble_ids"],
            y_score_rot90_null=out["y_score_rot90_null"],
        )
        payload = {
            "arm": arm,
            "blend": blend,
            "partition": partition,
            "voxel_metrics": metrics,
            "bootstrap": bootstrap,
            "stratified_fpr": fpr,
            "per_scroll": breakdown,
            "rotated_axis_null": null_metrics,
            "n_cubes": out["n_cubes"],
            "n_points_before_dedup": out["n_points_before_dedup"],
            "n_duplicate_points_dropped": out["n_duplicate_points_dropped"],
            "bank_mb": round(float(out["bank_mb"]), 2),
            "eval_seconds": round(elapsed, 2),
            "cube_details": out["cube_details"],
        }
        atomic_write_json(
            os.path.join(LOCAL_DIR, "metrics", "eval_" + arm + "_" + partition + ".json"),
            payload,
        )
        result[partition] = payload
        print(
            "[EVAL]", arm, partition,
            "ROC", round(bootstrap["roc_auc"], 4),
            "PR", round(bootstrap["pr_auc_average_precision"], 4),
            "null ROC", round(null_metrics["roc_auc"], 4),
            "scrolls", sorted(breakdown),
            "seconds", round(elapsed, 1),
        )
    return result


RESULTS = {"arms": {}, "pitch_um": PITCH_UM, "crop": int(CROP), "seed": int(SEED)}
for arm in EVAL_ORDER:
    config = EVAL_ARMS[arm]
    model, state = load_arm_model(config["train_arm"])
    RESULTS["arms"][arm] = evaluate_arm(arm, model, config["blend"])
    RESULTS["arms"][arm]["description"] = config["description"]
    RESULTS["arms"][arm]["train_arm"] = config["train_arm"]
    RESULTS["arms"][arm]["border"] = constant_crop_border_stats(
        model, value=0.5, crop=CROP, device="cuda"
    )
    RESULTS["arms"][arm]["training"] = {
        "step": int(state["step"]),
        "elapsed_s": float(state["elapsed_s"]),
        "final_loss": float(state.get("final_loss", float("nan"))),
        "parameters": int(model.count_parameters()),
        "batch": int(state.get("batch", 0)),
        "base_lr": float(state.get("base_lr", float("nan"))),
    }
    del model
    torch.cuda.empty_cache()

best_arm = max(
    EVAL_ORDER,
    key=lambda arm: RESULTS["arms"][arm]["test"]["voxel_metrics"]["pr_auc_average_precision"],
)
RESULTS["best_arm"] = best_arm
RESULTS["loso_scrolls"] = list(LOSO_SCROLLS)
atomic_write_json(os.path.join(LOCAL_DIR, "metrics", "ablation_metrics.json"), RESULTS)

best_dir = os.path.join(DRIVE_ROOT, "best_weights")
os.makedirs(best_dir, exist_ok=True)
best_train_arm = EVAL_ARMS[best_arm]["train_arm"]
best_source = os.path.join(arm_dir(best_train_arm), "last.pt")
best_dest = os.path.join(best_dir, "best_" + best_arm + ".pt")
tmp = best_dest + ".tmp"
shutil.copy2(best_source, tmp)
os.replace(tmp, best_dest)
atomic_write_json(
    os.path.join(LOCAL_DIR, "metrics", "best_arm.json"),
    {
        "best_arm": best_arm,
        "criterion": "unseen LOSO test PR-AUC (average precision)",
        "checkpoint_in_drive": best_dest,
        "note": "Weights are kept separate from the metrics bundle.",
    },
)
print("[BEST]", best_arm, "weights copied to", best_dest)

test_cubes = [cube for cube in INDEX["cubes"] if cube["partition"] == "test"]
val_cubes = [cube for cube in INDEX["cubes"] if cube["partition"] == "val"]


def cube_class_counts(cube):
    payload = np.load(cube["path"])
    values = payload["label_values"]
    return int((values > 0.5).sum()), int((values <= 0.5).sum())


test_both = []
for cube in test_cubes:
    positive, negative = cube_class_counts(cube)
    if positive > 0 and negative > 0:
        test_both.append(cube)
val_both = []
for cube in val_cubes:
    positive, negative = cube_class_counts(cube)
    if positive > 0 and negative > 0:
        val_both.append(cube)
test_source = max(test_both if test_both else test_cubes, key=lambda cube: cube["n_target_points"])
val_source = max(val_both if val_both else val_cubes, key=lambda cube: cube["n_target_points"])
atomic_write_json(
    os.path.join(LOCAL_DIR, "metrics", "visual_source.json"),
    {"test": test_source, "val": val_source},
)
SYNCER.sync_once()
print("[EVAL OK] metrics, point arrays, and visual sources saved")
'''

CELL7 = r'''# Cell 7 - comparison visual cards, border-glow before/after, ablation report
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from eval_and_audit import render_border_glow_card, render_visual_card, sliding_window_predict
from model_ink3d import Ink3DNet

RESULTS = json.load(open(os.path.join(LOCAL_DIR, "metrics", "ablation_metrics.json")))
INDEX = json.load(open(os.path.join(LOCAL_DIR, "metrics", "cache_index.json")))
VISUAL = json.load(open(os.path.join(LOCAL_DIR, "metrics", "visual_source.json")))
CACHE_DIR = os.path.join(LOCAL_DIR, "stos_cache")
CARDS_DIR = os.path.join(LOCAL_DIR, "cards")
os.makedirs(CARDS_DIR, exist_ok=True)
PITCH_UM = float(RESULTS["pitch_um"])
ARM_ORDER = ["zero_raw_uniform", "zero_raw", "rep_raw", "rep_st7"]
LOSO_SCROLLS = ["PHerc0814", "PHerc0009B", "PHerc0500P2"]


def load_arm_model(arm):
    train_arm = RESULTS["arms"][arm].get("train_arm", arm)
    path = os.path.join(arm_dir(train_arm), "last.pt")
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state["config"]
    model = Ink3DNet(
        base=24,
        voxel_um=float(state["pitch_um"]),
        padding_mode=config["padding_mode"],
        use_structure_tensor=config["use_structure_tensor"],
        use_checkpointing=False,
    )
    model.load_state_dict(state["model"])
    model.cuda()
    model.eval()
    return model


def load_cube_payload(entry):
    payload = np.load(entry["path"])
    volume = np.asarray(payload["volume"], dtype=np.uint8).astype(np.float32) / 255.0
    coords = np.asarray(payload["coords"], dtype=np.int64)
    values = np.asarray(payload["label_values"], dtype=np.float32)
    label = np.zeros(volume.shape, dtype=np.uint8)
    if coords.shape[0] > 0:
        label[coords[:, 0], coords[:, 1], coords[:, 2]] = (values > 0.5).astype(np.uint8)
    return volume, label, coords, values


test_volume, test_label, test_coords, test_values = load_cube_payload(VISUAL["test"])
val_volume, val_label, val_coords, val_values = load_cube_payload(VISUAL["val"])
print("[CARD] unseen test cube", VISUAL["test"]["name"], VISUAL["test"]["scroll"])
print("[CARD] in-scroll val cube", VISUAL["val"]["name"], VISUAL["val"]["scroll"])

for arm in ARM_ORDER:
    model = load_arm_model(arm)
    blend = "uniform" if arm == "zero_raw_uniform" else "hann"
    probability = sliding_window_predict(
        model, test_volume, device="cuda", crop=CROP, stride=64, blend=blend
    )
    path = os.path.join(CARDS_DIR, "unseen_test_" + arm + ".png")
    render_visual_card(
        test_volume,
        test_label,
        probability,
        PITCH_UM,
        path,
        title="Unseen LOSO test " + arm + " | " + VISUAL["test"]["scroll"],
        box=((0, 160), (0, 160), (0, 160)),
        model_crop=CROP,
    )
    print("[CARD]", path)
    del model
    torch.cuda.empty_cache()

best_arm = RESULTS["best_arm"]
model = load_arm_model(best_arm)
best_blend = "uniform" if best_arm == "zero_raw_uniform" else "hann"
val_probability = sliding_window_predict(
    model, val_volume, device="cuda", crop=CROP, stride=64, blend=best_blend
)
path = os.path.join(CARDS_DIR, "in_scroll_val_" + best_arm + ".png")
render_visual_card(
    val_volume,
    val_label,
    val_probability,
    PITCH_UM,
    path,
    title="In-scroll PHercParis4 val-z " + best_arm,
    box=((0, 160), (0, 160), (0, 160)),
    model_crop=CROP,
)
print("[CARD]", path)
del model
torch.cuda.empty_cache()

zero_model = load_arm_model("zero_raw")
rep_model = load_arm_model("rep_raw")
constant = torch.full((1, 1, CROP, CROP, CROP), 0.5, dtype=torch.float32, device="cuda")
with torch.no_grad():
    zero_prob = torch.sigmoid(zero_model(constant).float())[0, 0].cpu().numpy()
    rep_prob = torch.sigmoid(rep_model(constant).float())[0, 0].cpu().numpy()
border_path = os.path.join(CARDS_DIR, "border_glow_before_after.png")
render_border_glow_card(
    zero_prob,
    rep_prob,
    PITCH_UM,
    border_path,
    title="Constant-volume border-glow control, " + str(CROP) + "^3 level-1 voxels",
)
print("[CARD]", border_path)

arms = ARM_ORDER
roc = [float(RESULTS["arms"][arm]["test"]["bootstrap"]["roc_auc"]) for arm in arms]
roc_lo = [float(RESULTS["arms"][arm]["test"]["bootstrap"]["roc_auc_ci95"][0]) for arm in arms]
roc_hi = [float(RESULTS["arms"][arm]["test"]["bootstrap"]["roc_auc_ci95"][1]) for arm in arms]
pr = [float(RESULTS["arms"][arm]["test"]["bootstrap"]["pr_auc_average_precision"]) for arm in arms]
pr_lo = [float(RESULTS["arms"][arm]["test"]["bootstrap"]["pr_auc_ci95"][0]) for arm in arms]
pr_hi = [float(RESULTS["arms"][arm]["test"]["bootstrap"]["pr_auc_ci95"][1]) for arm in arms]
x = np.arange(len(arms))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for axis, values, lows, highs, label in (
    (axes[0], roc, roc_lo, roc_hi, "Unseen LOSO ROC-AUC"),
    (axes[1], pr, pr_lo, pr_hi, "Unseen LOSO PR-AUC"),
):
    errors = np.asarray([
        [values[index] - lows[index] for index in range(len(arms))],
        [highs[index] - values[index] for index in range(len(arms))],
    ])
    axis.bar(x, values, yerr=errors, capsize=4,
             color=["#c05621", "#777777", "#2b6cb0", "#2f855a"])
    axis.set_xticks(x)
    axis.set_xticklabels(arms, rotation=15)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel(label)
    axis.grid(axis="y", alpha=0.3)
fig.suptitle("Phase-1 controlled ablation, four evaluated rows, scribble-clustered 95 percent CIs")
fig.tight_layout()
comparison_path = os.path.join(CARDS_DIR, "arm_comparison.png")
fig.savefig(comparison_path, dpi=150)
plt.close(fig)
print("[CARD]", comparison_path)


def f4(value):
    if value is None:
        return "nan"
    return format(float(value), ".4f")


def ci_text(block, key):
    low, high = block[key + "_ci95"]
    return "[" + f4(low) + ", " + f4(high) + "]"


lines = []
lines.append("# Vesuvius Ink3D Phase-1 STOS ablation report")
lines.append("")
lines.append("Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.")
lines.append("")
lines.append("This is a diagnostic 3D ink-detection ablation, not a solution to the")
lines.append("Vesuvius Challenge. It predicts volumetric ink probability directly from")
lines.append("CT with no surface segmentation at inference.")
lines.append("")
lines.append("## Verified source data")
lines.append("")
lines.append("- Public bucket: `scrollprize/datasets`, prefix `stos`.")
lines.append("- Anonymous download template: `" + "https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/{name}`.")
lines.append("- Redirect following is required and is used by cell 4.")
lines.append("- `manifest.json` SHA-256: `" + "a2814352549a82e978d32ca9bc60a49febf8dc46255239007985b62ba5371f42`.")
lines.append("- `stos_ink_labels.parquet` SHA-256: `" + "cca25004a999cf847677d3979f6c4ab192ee7705f20236da3703e9bdae3151b8`.")
lines.append("- Only `grown == False` human seed scribbles are used.")
lines.append("")
lines.append("## Strict splits")
lines.append("")
splits = INDEX["splits"]
lines.append("- Train: PHerc0139, PHercParis4 train-z (z at or below " + str(splits["paris4_train_max_l1"]) + "), and PHerc1667 upper-z (z at or above " + str(splits["pheric1667_train_min_l1"]) + ").")
lines.append("- In-scroll validation: PHercParis4 val-z (z at or above " + str(splits["paris4_val_min_l1"]) + ").")
lines.append("- Held-out PHerc1667 val_1667: lower-z band (z at or below " + str(splits["pheric1667_val_max_l1"]) + "), all five seed label classes.")
lines.append("- Guard band: " + str(splits["guard_l1"]) + " level-1 voxels; " + str(splits["guard_scribbles_dropped"]) + " boundary scribbles dropped (" + str(splits["guard_by_scroll"]) + ").")
lines.append("- Unseen zero-shot LOSO test: PHerc0814, PHerc0009B, PHerc0500P2.")
lines.append("- `assert_zero_overlap` verified disjoint train versus val and train versus val_1667 scribble and cube boxes with the guard margin.")
for partition in ("train", "val", "val_1667", "test"):
    summary = INDEX["plan_summary"][partition]
    coverage = summary["point_coverage"]
    lines.append(
        "- " + partition + ": " + str(summary["n_cubes"]) + " cubes, "
        + str(round(summary["cube_bytes"] / (1024.0 * 1024.0), 1)) + " MB, "
        + str(summary["n_records"]) + " scribbles, point coverage "
        + f4(coverage["point_coverage_fraction"]) + ", ink point coverage "
        + f4(coverage["ink_point_coverage_fraction"]) + "."
    )
lines.append("")
lines.append("## Controlled arms")
lines.append("")
lines.append("All arms use the same seed, optimizer (AdamW, base learning rate 3e-4,")
lines.append("weight decay 1e-4), masked focal BCE plus soft-Dice loss, batch of four")
lines.append("96^3 crops (two positive-anchored, two negative/mixed), bf16 autocast,")
lines.append("and a 40-minute wall-clock budget. Checkpoints are saved and synced every")
lines.append("300 seconds, at step 1 and at arm end. The four evaluated rows compare")
lines.append("uniform versus Hann overlap blending and the two padding modes.")
lines.append("")
for arm in arms:
    training = RESULTS["arms"][arm]["training"]
    lines.append(
        "- `" + arm + "`: " + RESULTS["arms"][arm].get("description", "")
        + " steps " + str(training["step"])
        + ", parameters " + str(training["parameters"])
        + ", final loss " + f4(training["final_loss"]) + "."
    )
lines.append("")
lines.append("## Unseen LOSO test results")
lines.append("")
lines.append("| arm | ROC-AUC | ROC-AUC 95 CI | PR-AUC | PR-AUC 95 CI | Dice at 0.5 | rotated-axis null ROC |")
lines.append("|---|---|---|---|---|---|---|")
for arm in arms:
    block = RESULTS["arms"][arm]["test"]
    metrics = block["voxel_metrics"]
    lines.append(
        "| " + arm + " | " + f4(metrics["roc_auc"]) + " | " + ci_text(block["bootstrap"], "roc_auc")
        + " | " + f4(metrics["pr_auc_average_precision"]) + " | " + ci_text(block["bootstrap"], "pr_auc")
        + " | " + f4(metrics["dice_at_0p5"]) + " | "
        + f4(block["rotated_axis_null"]["roc_auc"]) + " |"
    )
lines.append("")
lines.append("## Per-scroll unseen LOSO breakdown")
lines.append("")
lines.append("| arm | scroll | ROC-AUC | PR-AUC | Dice at 0.5 | scored voxels |")
lines.append("|---|---|---|---|---|---|")
for arm in arms:
    per_scroll = RESULTS["arms"][arm]["test"]["per_scroll"]
    for scroll in LOSO_SCROLLS:
        if scroll not in per_scroll:
            continue
        block = per_scroll[scroll]
        metrics = block["voxel_metrics"]
        lines.append(
            "| " + arm + " | " + scroll + " | " + f4(metrics["roc_auc"])
            + " | " + f4(metrics["pr_auc_average_precision"])
            + " | " + f4(metrics["dice_at_0p5"])
            + " | " + str(block["n_points"]) + " |"
        )
lines.append("")
lines.append("## Held-out PHerc1667 val_1667 results")
lines.append("")
lines.append("| arm | ROC-AUC | ROC-AUC 95 CI | PR-AUC | PR-AUC 95 CI | Dice at 0.5 |")
lines.append("|---|---|---|---|---|---|")
for arm in arms:
    block = RESULTS["arms"][arm]["val_1667"]
    metrics = block["voxel_metrics"]
    lines.append(
        "| " + arm + " | " + f4(metrics["roc_auc"]) + " | " + ci_text(block["bootstrap"], "roc_auc")
        + " | " + f4(metrics["pr_auc_average_precision"]) + " | " + ci_text(block["bootstrap"], "pr_auc")
        + " | " + f4(metrics["dice_at_0p5"]) + " |"
    )
lines.append("")
lines.append("## In-scroll validation results")
lines.append("")
lines.append("| arm | ROC-AUC | ROC-AUC 95 CI | PR-AUC | PR-AUC 95 CI | Dice at 0.5 |")
lines.append("|---|---|---|---|---|---|")
for arm in arms:
    block = RESULTS["arms"][arm]["val"]
    metrics = block["voxel_metrics"]
    lines.append(
        "| " + arm + " | " + f4(metrics["roc_auc"]) + " | " + ci_text(block["bootstrap"], "roc_auc")
        + " | " + f4(metrics["pr_auc_average_precision"]) + " | " + ci_text(block["bootstrap"], "pr_auc")
        + " | " + f4(metrics["dice_at_0p5"]) + " |"
    )
lines.append("")
lines.append("## Stratified false-positive rates at threshold 0.5")
lines.append("")
lines.append("| arm | split | no_ink | verso | verso_fibre | air |")
lines.append("|---|---|---|---|---|---|")
for arm in arms:
    for partition in ("val", "val_1667", "test"):
        fpr = RESULTS["arms"][arm][partition]["stratified_fpr"]
        cells = []
        for name in ("no_ink", "verso", "verso_fibre", "air"):
            item = fpr[name]
            if item["n"] == 0:
                cells.append("n=0")
            else:
                cells.append(f4(item["fpr"]) + " (n=" + str(item["n"]) + ")")
        lines.append(
            "| " + arm + " | " + partition + " | " + " | ".join(cells) + " |"
        )
lines.append("")
lines.append("## Constant-volume border hallucination control")
lines.append("")
lines.append("| arm | output max minus min | border glow | border fraction over 0.5 |")
lines.append("|---|---|---|---|")
for arm in arms:
    border = RESULTS["arms"][arm]["border"]
    lines.append(
        "| " + arm + " | " + format(float(border["output_max_minus_min"]), ".3e")
        + " | " + format(float(border["border_glow"]), ".3e")
        + " | " + f4(border["border_frac_over_0p5"]) + " |"
    )
lines.append("")
lines.append("The `zero_raw` versus `rep_raw` pair isolates padding: both are raw")
lines.append("intensity only, with identical parameter shapes. The replicate arm should")
lines.append("show near-zero border glow on a constant 96^3 crop, while the zeros arm")
lines.append("shows the legacy border-glow artefact.")
lines.append("")
lines.append("## Visual cards")
lines.append("")
lines.append("- `cards/border_glow_before_after.png`")
lines.append("- `cards/unseen_test_zero_raw_uniform.png`")
lines.append("- `cards/unseen_test_zero_raw.png`")
lines.append("- `cards/unseen_test_rep_raw.png`")
lines.append("- `cards/unseen_test_rep_st7.png`")
lines.append("- `cards/in_scroll_val_" + best_arm + ".png`")
lines.append("- `cards/arm_comparison.png`")
lines.append("")
lines.append("Each four-panel card separates the model crop size (96 voxels, about")
lines.append("0.46 mm per side at level 1) from the 160-voxel display slab (about")
lines.append("0.77 mm per side). Panel four is a 17-slice thin-slab maximum-intensity")
lines.append("projection centred on the selected z slice, with 1 mm scale bars.")
lines.append("")
lines.append("## Honest limitations")
lines.append("")
lines.append("- The unseen test set has 59 seed scribbles (19 ink, 40 no_ink);")
lines.append("  clustered confidence intervals are wide and the test is diagnostic.")
lines.append("- `verso`, `verso_fibre`, and `air` labels occur in the seed data only")
lines.append("  in PHerc1667. The unseen test therefore reports n=0 for those classes,")
lines.append("  while the held-out `val_1667` band reports real stratified counts.")
lines.append("- Training uses a curated 96-cube subset (42 PHerc1667, 30 PHerc0139,")
lines.append("  24 PHercParis4) and does not claim to cover every seed scribble.")
lines.append("  Validation covers 100 percent of PHercParis4 validation ink points,")
lines.append("  and the unseen test covers 100 percent of test points.")
lines.append("- The cache is about " + str(INDEX["total_mb"]) + " MB, above the")
lines.append("  400-700 MB advisory, because full validation-ink coverage, an")
lines.append("  all-class held-out val_1667 band, and full test coverage were")
lines.append("  prioritised over the advisory size.")
lines.append("")
lines.append("## Best arm")
lines.append("")
lines.append("`" + best_arm + "` selected by unseen LOSO PR-AUC. Weights are kept")
lines.append("separately in the private Drive folder `best_weights/`, never inside the")
lines.append("metrics bundle.")
lines.append("")
report_path = os.path.join(LOCAL_DIR, "metrics", "ABLATION_REPORT.md")
atomic_write_text(report_path, "\n".join(lines) + "\n")
print("[REPORT]", report_path)
SYNCER.sync_once()
print("[CARD OK] visual comparison and report complete")
'''

CELL8 = r'''# Cell 8 - package metrics, report, and cards; best weights stay in Drive
import hashlib
import os
import shutil
import zipfile

from google.colab import files

BUNDLE_DIR = os.path.join(LOCAL_DIR, "bundle")
os.makedirs(BUNDLE_DIR, exist_ok=True)
for name in ("SHA256SUMS",):
    path = os.path.join(BUNDLE_DIR, name)
    if os.path.exists(path):
        os.remove(path)

for subdir in ("metrics", "cards"):
    source_dir = os.path.join(LOCAL_DIR, subdir)
    if not os.path.isdir(source_dir):
        continue
    for name in sorted(os.listdir(source_dir)):
        if name.endswith(".tmp"):
            continue
        if not (name.endswith(".json") or name.endswith(".md") or name.endswith(".png")):
            continue
        destination = os.path.join(BUNDLE_DIR, subdir, name)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copy2(os.path.join(source_dir, name), destination)

sha_lines = []
for root, dirnames, filenames in os.walk(BUNDLE_DIR):
    for name in sorted(filenames):
        if name == "SHA256SUMS":
            continue
        path = os.path.join(root, name)
        rel = os.path.relpath(path, BUNDLE_DIR)
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        sha_lines.append(digest + "  " + rel)
atomic_write_text(os.path.join(BUNDLE_DIR, "SHA256SUMS"), "\n".join(sha_lines) + "\n")

zip_path = os.path.join(LOCAL_DIR, "Vesuvius_Ink3D_Phase1_bundle.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for root, dirnames, filenames in os.walk(BUNDLE_DIR):
        for name in sorted(filenames):
            path = os.path.join(root, name)
            rel = os.path.relpath(path, BUNDLE_DIR)
            archive.write(path, arcname=rel)
zip_digest = hashlib.sha256(open(zip_path, "rb").read()).hexdigest()
zip_size = os.path.getsize(zip_path)
print("[BUNDLE OK] files", len(sha_lines), "bytes", zip_size)
print("[BUNDLE OK] SHA-256", zip_digest)
print("[BUNDLE OK] best weights remain separate in:",
      os.path.join(DRIVE_ROOT, "best_weights"))
drive_zip = os.path.join(DRIVE_ROOT, "bundle", os.path.basename(zip_path))
os.makedirs(os.path.dirname(drive_zip), exist_ok=True)
tmp = drive_zip + ".tmp"
shutil.copy2(zip_path, tmp)
os.replace(tmp, drive_zip)
SYNCER.stop()
print("[SYNC STOP] background syncer stopped before the final flush")
SYNCER.sync_once()
print("[DRIVE OK] private bundle copy:", drive_zip)
files.download(zip_path)
print("[DONE] browser download triggered for Vesuvius_Ink3D_Phase1_bundle.zip")
'''


def read_bytes(rel):
    with open(os.path.join(ROOT, rel), "rb") as handle:
        return handle.read()


def embedded_files():
    paths = sorted(glob.glob(os.path.join(ROOT, "src", "*.py")))
    rels = [os.path.relpath(path, ROOT) for path in paths]
    rels.append(MANIFEST_REL)
    payload = {}
    for rel in rels:
        payload[rel] = base64.b64encode(read_bytes(rel)).decode("ascii")
    return payload


def build_cells():
    payload = embedded_files()
    cell3 = CELL3_HEAD.replace("__EMBEDDED_B64__", pprint.pformat(payload, width=100))
    return [CELL1, CELL2, cell3, CELL4, CELL5, CELL6, CELL7, CELL8]


def audit_cells(cells):
    assert len(cells) == 8, "notebook must have exactly 8 code cells"
    joined = "\n".join(cells)
    for index, source in enumerate(cells, start=1):
        ast.parse(source)
        for line in source.splitlines():
            stripped = line.lstrip()
            assert not stripped.startswith("%"), "cell " + str(index) + " has a percent magic line"
            assert not stripped.startswith("!"), "cell " + str(index) + " has a bang magic line"
        assert "%" not in source, "cell " + str(index) + " contains a percent character"
        assert "!" not in source, "cell " + str(index) + " contains a bang character"
        assert "github" not in source.lower(), "cell " + str(index) + " references an external code host"
        assert "git clone" not in source, "cell " + str(index) + " clones a repository"
    required = [
        "REQUIRE_GPU = True",
        "ARM_MINUTES = 40",
        "TRAIN_LEVEL = 1",
        "CROP = 96",
        "SEED = 42",
        "AUDIT PASS drift=0",
        "Vesuvius_Ink3D_Phase1",
        "assert_zero_overlap",
        "0.46 mm",
        "thin-slab",
        "zarr==2.18.3",
        "numcodecs<0.16",
        "files.download",
        "torch.bfloat16",
        "masked_scribble_loss",
        "scribble_bootstrap_ci",
        "stratified_fpr",
        "constant_crop_border_stats",
        "ARM_CONFIGS",
        "best_weights",
        "SYNCER.start(180)",
        "[RESUME RESTORE] restored",
        "SYNCER.stop()",
        "BATCH = 4",
        "BASE_LR = 3e-4",
        "CHECKPOINT_SECONDS = 300.0",
        "zero_raw_uniform",
        "val_1667",
        "per_scroll_breakdown",
        "crop=CROP",
    ]
    for needed in required:
        assert needed in joined, "missing required string: " + needed
    payload = embedded_files()
    for rel, encoded in payload.items():
        decoded = base64.b64decode(encoded)
        assert decoded == read_bytes(rel), "embedded payload is not byte-identical: " + rel
    print("NOTEBOOK AUDIT PASS: 8 cells, ast.parse clean, zero magic characters,")
    print("zero external clone strings, embedded sources byte-identical")


def write_notebook(cells):
    notebook_cells = []
    for source in cells:
        notebook_cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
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
