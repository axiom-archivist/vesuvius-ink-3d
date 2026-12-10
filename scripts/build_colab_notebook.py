"""Build the self-contained Colab Pro (L4) Phase-0 notebook + bundle zip.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Outputs:
  dist/Vesuvius_Ink3D_Phase0_L4.ipynb       (exactly 7 pure-Python code cells)
  dist/vesuvius_ink3d_colab_bundle.zip      (notebook + src + manifest + README)

Self-audit performed here before writing anything:
  * every cell passes ast.parse
  * no cell contains a line starting with an IPython magic marker, and
    (stricter) no "%" or "!" character anywhere in any cell
  * no external repository clone / download strings in any cell
  * required guard strings present (GPU guard, Drive path, audit gate,
    2.5 mm guard, disjoint-box assertion)

Run:  python3 scripts/build_colab_notebook.py
"""

import ast
import hashlib
import json
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_FILES = [
    "src/structure_tensor_3d.py",
    "src/model_ink3d.py",
    "src/eval_and_audit.py",
    "src/probe_vesuvius_s3.py",
]
MANIFEST_REL = "docs/VERIFIED_S3_MANIFEST.json"
OUT_IPYNB = os.path.join(ROOT, "dist", "Vesuvius_Ink3D_Phase0_L4.ipynb")
OUT_ZIP = os.path.join(ROOT, "dist", "vesuvius_ink3d_colab_bundle.zip")

CELL1 = r'''# Vesuvius Ink in 3D - Phase-0 Calibration + Wave-1 Training (Colab Pro L4)
# Author: Yassir Essai <yassirarchivist@proton.me> | MIT License
# HOW TO RUN: Runtime menu -> Change runtime type -> GPU (L4). Then run cells
# 1 to 7 in order. Work is checkpointed privately to your Google Drive under
# MyDrive/Vesuvius_Ink3D_Checkpoints. This notebook has exactly 7 code cells.
import os
import shutil
import subprocess
import sys
import time

REQUIRE_GPU = True
WAVE_MINUTES = 60

import torch

print("torch version:", torch.__version__)
if REQUIRE_GPU and not torch.cuda.is_available():
    raise SystemExit(
        "GPU REQUIRED: this notebook aborts if Colab attaches a CPU runtime. "
        "Set Runtime -> Change runtime type -> GPU (L4) and restart, then rerun."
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

# Install ONLY the missing Zarr/S3/TIFF stack. Never reinstall numpy, scipy,
# or matplotlib after importing torch: that breaks Colab precompiled ABI.
DEPS = [
    "zarr==2.18.3",
    "numcodecs<0.16",
    "s3fs",
    "tifffile",
]
print("Installing runtime dependencies:", " ".join(DEPS))
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + DEPS)
print("[DEPS OK] install finished")
'''

CELL2 = r'''# Cell 2 - Private Google Drive mount + checkpoint syncer + resume support
# All outputs stay in your private Drive folder. Nothing is shared publicly.
import os
import shutil
import threading
import time

from google.colab import drive

drive.mount("/content/drive", force_remount=False)
CKPT_DIR = "/content/drive/MyDrive/Vesuvius_Ink3D_Checkpoints"
LOCAL_DIR = "/content/vesuvius_work"
for sub in ["data", "checkpoints", "cards", "bundle"]:
    os.makedirs(os.path.join(LOCAL_DIR, sub), exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
print("[DRIVE OK] private checkpoint dir:", CKPT_DIR)

_state_cache = {}
_sync_lock = threading.Lock()


def _sync_to_drive_locked():
    copied = 0
    for dirpath, dirnames, filenames in os.walk(LOCAL_DIR):
        # Never sync raw data slabs (hundreds of MB) or partial tmp writes.
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", "data")]
        for name in filenames:
            if name.endswith(".tmp"):
                continue
            src = os.path.join(dirpath, name)
            rel = os.path.relpath(src, LOCAL_DIR)
            try:
                stamp = os.stat(src)
            except OSError:
                continue
            key = (stamp.st_mtime, stamp.st_size)
            if _state_cache.get(rel) == key:
                continue
            dst = os.path.join(CKPT_DIR, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                shutil.copy2(src, dst)
                _state_cache[rel] = key
                copied += 1
            except OSError as exc:
                print("sync skipped", rel, exc)
    if copied:
        print("[SYNC OK] copied files:", copied)
    return copied


def sync_to_drive():
    # Thread-safe: the background sync thread and foreground checkpoint
    # saves can never interleave copies of the same file.
    with _sync_lock:
        return _sync_to_drive_locked()


_stop_event = threading.Event()


def _sync_loop():
    while not _stop_event.wait(180):
        try:
            sync_to_drive()
        except Exception as exc:
            print("sync error (will retry):", exc)


_sync_thread = threading.Thread(target=_sync_loop, daemon=True)
_sync_thread.start()
print("[SYNC OK] incremental syncer started (every 180 seconds)")

STATE = {}
resume_path = os.path.join(CKPT_DIR, "checkpoints", "last.pt")
if os.path.exists(resume_path):
    STATE["resume_checkpoint"] = resume_path
    print("[RESUME OK] found existing checkpoint:", resume_path)
else:
    print("[RESUME OK] no prior checkpoint found - fresh Phase-0 run")
'''

CELL3_TEMPLATE = r'''# Cell 3 - Unpack embedded verified code, run the zero-trust audit on GPU
# No real scroll bytes are downloaded until the audit passes.
import json
import os
import subprocess
import sys

EMBEDDED_FILES = __EMBEDDED_FILES_REPR__

for rel, content in EMBEDDED_FILES.items():
    dest = os.path.join(LOCAL_DIR, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as handle:
        handle.write(content)
print("[UNPACK OK] embedded files written under", LOCAL_DIR)

SRC_DIR = os.path.join(LOCAL_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

manifest_path = os.path.join(LOCAL_DIR, "docs", "VERIFIED_S3_MANIFEST.json")
with open(manifest_path, encoding="utf-8") as handle:
    MANIFEST = json.load(handle)
STATE["manifest"] = MANIFEST
pair = MANIFEST["primary_phase0_pair"]
print("[MANIFEST OK] primary volume:", pair["volume_s3_uri"])
print("[MANIFEST OK] primary ink-3d:", pair["ink_s3_uri"])
print("[MANIFEST OK] level", pair["training_level"], "shape", pair["training_shape_zyx"],
      "effective voxel um", pair["effective_voxel_um"])

audit = subprocess.run(
    [sys.executable, os.path.join(SRC_DIR, "eval_and_audit.py"), "--audit"],
    capture_output=True, text=True,
)
print(audit.stdout)
if audit.returncode not in (0,):
    print(audit.stderr[-3000:])
    raise SystemExit("AUDIT FAILED - refusing to download scroll bytes.")
if "AUDIT PASS drift=0" not in audit.stdout:
    raise SystemExit("AUDIT GATE FAILED - expected AUDIT PASS drift=0 in output.")
print("[AUDIT OK] AUDIT PASS drift=0 confirmed before any download")
'''

CELL4 = r'''# Cell 4 - Byte-range OME-Zarr slab streamer (anonymous S3, no credentials)
# Downloads ONLY the targeted slab onto the fast local SSD. The ink slab is
# scanned first so we pick a slab that actually contains ink signal; the CT
# volume slab is downloaded once, for that same origin only.
import time

import numpy as np
import s3fs
import zarr
from zarr.storage import FSStore

from eval_and_audit import assert_zero_overlap
from model_ink3d import assert_crop_within_2p5mm

pair = STATE["manifest"]["primary_phase0_pair"]
LEVEL = int(pair["training_level"])
VOXEL_UM = float(pair["effective_voxel_um"])
CROP_GUARD_SIZES = [128, 96]
for crop_size in CROP_GUARD_SIZES:
    used_um = assert_crop_within_2p5mm((crop_size, crop_size, crop_size), VOXEL_UM)
    print("[GUARD OK] crop", crop_size, "at", VOXEL_UM, "um =", round(used_um, 1), "um (limit 2500.0)")

SLAB = [int(v) for v in pair["slab_size_zyx"]]
BUCKET_URI = "s3://vesuvius-challenge-open-data/"
fs = s3fs.S3FileSystem(anon=True)


def open_level_array(zarr_path, level=None):
    lvl = LEVEL if level is None else int(level)
    store = FSStore(BUCKET_URI + zarr_path.rstrip("/") + "/" + str(lvl), fs=fs)
    return zarr.open_array(store, mode="r")


def read_slab(arr, origin, size):
    slices = tuple(slice(int(origin[i]), int(origin[i]) + int(size[i])) for i in range(3))
    return arr[slices]


t_start = time.time()
ink_arr = open_level_array(pair["ink_path"])
vol_arr = open_level_array(pair["volume_path"])
expected_shape = tuple(int(v) for v in pair["training_shape_zyx"])
print("[ZARR OK] ink shape/chunks:", ink_arr.shape, ink_arr.chunks)
print("[ZARR OK] volume shape/chunks:", vol_arr.shape, vol_arr.chunks)
assert tuple(ink_arr.shape) == expected_shape, "ink shape mismatch vs manifest"
assert tuple(vol_arr.shape) == expected_shape, "volume shape mismatch vs manifest"

# Train/val half definitions are fixed BEFORE scanning: a slab is only
# accepted when BOTH halves carry teacher-positive ink (frac over 10 of
# 255 at least 0.0005 in the train half and in the val half).
z_len = int(SLAB[0])
guard_vox = int(z_len * 0.10)
half_vox = int(z_len * 0.45)

# Fast coarse Level-5 ink scout: level 5 is 8x downsampled relative to the
# level-2 training grid, so probing 64x128x128 blocks costs seconds. The
# densest scout regions are mapped (times 8) into level-2 slab origins and
# prepended ahead of the static manifest candidates.
scout_origins = []
try:
    ink5_arr = open_level_array(pair["ink_path"], 5)
    scale_5_to_2 = int(2 ** (5 - LEVEL))
    print("[SCOUT OK] level-5 ink shape:", ink5_arr.shape, "scale to train level:", scale_5_to_2)
    scout_blocks = []
    for z5 in [400, 800, 1200, 1600, 2000]:
        for y5 in [256, 512, 768]:
            for x5 in [256, 512, 768]:
                blk = read_slab(ink5_arr, [z5, y5, x5], [64, 128, 128])
                blk_frac = float((blk > 10).mean()) if blk.size > 0 else 0.0
                scout_blocks.append((blk_frac, [z5, y5, x5]))
    scout_blocks.sort(key=lambda item: item[0], reverse=True)
    for blk_frac, o5 in scout_blocks[:6]:
        if blk_frac == 0.0:
            break
        origin2 = [int(o5[i] * scale_5_to_2) for i in range(3)]
        for ax in range(3):
            origin2[ax] = int(min(max(origin2[ax], 0), expected_shape[ax] - SLAB[ax]))
        print("[SCOUT OK] block", o5, "frac over 10:", round(blk_frac, 6), "-> level-2 origin", origin2)
        if origin2 not in scout_origins:
            scout_origins.append(origin2)
except Exception as exc:
    print("[SCOUT WARN] level-5 scout failed, falling back to static candidates:", exc)

candidate_origins = []
for origin in scout_origins:
    candidate_origins.append([int(v) for v in origin])
for cand in pair["candidate_slabs"]:
    static_origin = [int(v) for v in cand["origin_zyx"]]
    if static_origin not in candidate_origins:
        candidate_origins.append(static_origin)
print("[SLAB SCAN] candidates to try (scout first):", candidate_origins)

chosen = None
best = None
seen_origins = set()
for origin in candidate_origins:
    origin_key = tuple(origin)
    if origin_key in seen_origins:
        continue
    seen_origins.add(origin_key)
    ink_slab_try = read_slab(ink_arr, origin, SLAB)
    train_frac = float((ink_slab_try[:half_vox] > 10).mean())
    val_frac = float((ink_slab_try[half_vox + guard_vox:] > 10).mean())
    frac_pos = float((ink_slab_try > 0).mean())
    score = min(train_frac, val_frac)
    print("[SLAB SCAN] origin", origin, "train-half frac:", round(train_frac, 6),
          "val-half frac:", round(val_frac, 6), "overall frac>0:", round(frac_pos, 6))
    if best is None or score > best[0]:
        best = (score, origin, ink_slab_try, train_frac, val_frac)
    if train_frac >= 0.0005 and val_frac >= 0.0005:
        chosen = (origin, ink_slab_try, train_frac, val_frac)
        print("[SLAB OK] slab with ink in BOTH halves found, stopping scan")
        break

if chosen is None:
    raise SystemExit(
        "No slab with teacher ink in BOTH train and val halves (best min-half frac: "
        + str(round(best[0], 6) if best is not None else None)
        + "). Add origins to docs/VERIFIED_S3_MANIFEST.json candidate_slabs and rerun."
    )
SLAB_ORIGIN, ink_slab, chosen_train_frac, chosen_val_frac = chosen
print("[SLAB OK] chosen train-half frac:", round(chosen_train_frac, 6),
      "val-half frac:", round(chosen_val_frac, 6))
vol_slab = read_slab(vol_arr, SLAB_ORIGIN, SLAB)
print("[SLAB OK] origin:", SLAB_ORIGIN, "size:", SLAB)
print("[SLAB OK] volume bytes:", int(vol_slab.nbytes), "ink bytes:", int(ink_slab.nbytes))
print("[SLAB OK] ink frac>0:", round(float((ink_slab > 0).mean()), 6))

np.save(os.path.join(LOCAL_DIR, "data", "vol_slab.npy"), vol_slab)
np.save(os.path.join(LOCAL_DIR, "data", "ink_slab.npy"), ink_slab)

# Disjoint train/val boxes carved from the slab along z, with a guard gap.
box_yx = ((SLAB_ORIGIN[1], SLAB_ORIGIN[1] + SLAB[1]), (SLAB_ORIGIN[2], SLAB_ORIGIN[2] + SLAB[2]))
TRAIN_BOX = ((SLAB_ORIGIN[0], SLAB_ORIGIN[0] + half_vox), box_yx[0], box_yx[1])
VAL_BOX = ((SLAB_ORIGIN[0] + half_vox + guard_vox, SLAB_ORIGIN[0] + z_len), box_yx[0], box_yx[1])
assert_zero_overlap([TRAIN_BOX], [VAL_BOX], guard=32)
print("[HOLDOUT OK] train box:", TRAIN_BOX)
print("[HOLDOUT OK] val box:  ", VAL_BOX, "(zero overlap verified)")

STATE.update({
    "voxel_um": VOXEL_UM,
    "level": LEVEL,
    "slab_origin": SLAB_ORIGIN,
    "slab_size": SLAB,
    "half_vox": half_vox,
    "guard_vox": guard_vox,
    "train_box": TRAIN_BOX,
    "val_box": VAL_BOX,
    "ink_frac_positive": float((ink_slab > 0).mean()),
    "ink_train_half_frac": float(chosen_train_frac),
    "ink_val_half_frac": float(chosen_val_frac),
})
sync_to_drive()
print("[CELL4 OK] elapsed seconds:", round(time.time() - t_start, 1))
'''

CELL5 = r'''# Cell 5 - Phase-0 calibration training wave on Ink3DNet (bf16, L4 GPU)
# Trains strictly inside the train bounding box. Labels are the verified
# PHercParis4 ink-3d teacher predictions (threshold > 10 of 255), NOT human
# ground truth. Wave length is time-boxed by WAVE_MINUTES from Cell 1.
import json
import math
import os
import time

import numpy as np
import torch

from eval_and_audit import dice_at_threshold
from model_ink3d import Ink3DNet, assert_crop_within_2p5mm, combined_loss

CROP = 96
BATCH = 2
BASE_WIDTH = 24
LR0 = 1e-3
INK_THRESHOLD = 10
device = torch.device("cuda")
VOXEL_UM = float(STATE["voxel_um"])
used_um = assert_crop_within_2p5mm((CROP, CROP, CROP), VOXEL_UM)
print("[TRAIN OK] crop", CROP, "voxels =", round(used_um, 1), "um at", VOXEL_UM, "um/voxel")

vol_slab = np.load(os.path.join(LOCAL_DIR, "data", "vol_slab.npy"))
ink_slab = np.load(os.path.join(LOCAL_DIR, "data", "ink_slab.npy"))
half_vox = int(STATE["half_vox"])
vol_train = vol_slab[:half_vox]
label_train = (ink_slab[:half_vox] > INK_THRESHOLD).astype(np.float32)
print("[TRAIN OK] train sub-volume shape:", vol_train.shape,
      "teacher-positive frac:", round(float(label_train.mean()), 6))

rng = np.random.default_rng(7)
pos_coords = np.argwhere(label_train > 0)
print("[TRAIN OK] teacher-positive voxels:", int(len(pos_coords)))
if len(pos_coords) > 300000:
    pick = rng.choice(len(pos_coords), 300000, replace=False)
    pos_coords = pos_coords[pick]


def sample_crop():
    if len(pos_coords) > 0 and rng.random() < 0.7:
        center = pos_coords[int(rng.integers(0, len(pos_coords)))]
        origin = center - (CROP // 2) + rng.integers(-CROP // 2, CROP // 2 + 1, size=3)
    else:
        origin = np.array([int(rng.integers(0, s - CROP + 1)) for s in vol_train.shape])
    for ax in range(3):
        hi = int(vol_train.shape[ax] - CROP)
        origin[ax] = int(min(max(int(origin[ax]), 0), hi))
    z0, y0, x0 = int(origin[0]), int(origin[1]), int(origin[2])
    v = vol_train[z0 : z0 + CROP, y0 : y0 + CROP, x0 : x0 + CROP].astype(np.float32) / 255.0
    lab = label_train[z0 : z0 + CROP, y0 : y0 + CROP, x0 : x0 + CROP]
    for ax in range(3):
        if rng.random() < 0.5:
            v = np.flip(v, axis=ax)
            lab = np.flip(lab, axis=ax)
    perm = tuple(int(p) for p in rng.permutation(3))
    v = np.transpose(v, perm)
    lab = np.transpose(lab, perm)
    return np.ascontiguousarray(v), np.ascontiguousarray(lab)


def sample_positive_crop():
    # Sanity probe crop must contain teacher ink, so best checkpoint
    # selection can never be based on an empty crop.
    for attempt in range(50):
        cand_v, cand_l = sample_crop()
        if float(cand_l.sum()) > 0:
            return cand_v, cand_l
    raise SystemExit("Could not sample a positive probe crop from the train box.")


model = Ink3DNet(base=BASE_WIDTH, voxel_um=VOXEL_UM, use_checkpointing=True)
print("[MODEL OK] Ink3DNet parameters:", model.count_parameters())
model = model.to(device)
STATE["model_config"] = {"base": BASE_WIDTH, "voxel_um": VOXEL_UM, "crop": CROP}

resume_path = STATE.get("resume_checkpoint")
resumed_step = 0
if resume_path is not None and os.path.exists(resume_path):
    ckpt = torch.load(resume_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    resumed_step = int(ckpt.get("step", 0))
    print("[RESUME OK] loaded step", resumed_step)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR0, weight_decay=1e-4)
wave_seconds = int(WAVE_MINUTES) * 60
deadline = time.time() + wave_seconds
t0 = time.time()
step = int(resumed_step)
since_save = 0
since_print = 0
best_probe_dice = -1.0
last_loss = None

probe_v_np, probe_l_np = sample_positive_crop()
assert float(probe_l_np.sum()) > 0, "probe crop must contain positive ink voxels"
print("[TRAIN OK] probe crop positive voxels:", int(probe_l_np.sum()))


def save_checkpoint(name, dice_value):
    # Atomic write (tmp file plus os.replace) so the background Drive sync
    # thread can never copy a partially written checkpoint or metrics file.
    path = os.path.join(LOCAL_DIR, "checkpoints", name)
    tmp_path = path + ".tmp"
    torch.save({"model": model.state_dict(), "step": step, "probe_dice": dice_value,
                "config": STATE["model_config"]}, tmp_path)
    os.replace(tmp_path, path)
    metrics = {
        "step": step,
        "train_loss": last_loss,
        "probe_dice_train_box": dice_value,
        "best_probe_dice_train_box": best_probe_dice,
        "wave_minutes": WAVE_MINUTES,
        "crop_voxels": CROP,
        "crop_um": used_um,
        "voxel_um": VOXEL_UM,
        "train_box": STATE["train_box"],
        "elapsed_seconds": round(time.time() - t0, 1),
        "label_note": "PHercParis4 ink-3d teacher predictions, threshold over 10",
    }
    metrics_path = os.path.join(LOCAL_DIR, "checkpoints", "metrics.json")
    metrics_tmp = metrics_path + ".tmp"
    with open(metrics_tmp, "w") as handle:
        json.dump(metrics, handle, indent=2)
    os.replace(metrics_tmp, metrics_path)
    sync_to_drive()
    return metrics


model.train()
while time.time() < deadline:
    frac_time = 1.0 - (deadline - time.time()) / float(wave_seconds)
    lr_now = LR0 * 0.5 * (1.0 + math.cos(math.pi * min(frac_time, 1.0))) + 1e-6
    for group in optimizer.param_groups:
        group["lr"] = lr_now
    xs = []
    ys = []
    for _ in range(BATCH):
        crop_v, crop_l = sample_crop()
        xs.append(crop_v)
        ys.append(crop_l)
    x_batch = torch.from_numpy(np.stack(xs))[:, None].to(device)
    y_batch = torch.from_numpy(np.stack(ys))[:, None].to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x_batch)
        loss = combined_loss(logits, y_batch)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step += 1
    since_save += 1
    since_print += 1
    last_loss = float(loss.detach().cpu())
    if since_print >= 25:
        since_print = 0
        print("[TRAIN] step", step, "loss", round(last_loss, 4),
              "lr", f"{lr_now:.2e}", "elapsed min", round((time.time() - t0) / 60.0, 1))
    if since_save >= 100:
        since_save = 0
        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                probe_logits = model(torch.from_numpy(probe_v_np)[None, None].to(device))
            probe_prob = torch.sigmoid(probe_logits.float())[0, 0].cpu().numpy()
        probe_dice = dice_at_threshold(probe_l_np, probe_prob, 0.5)
        if probe_dice > best_probe_dice:
            best_probe_dice = float(probe_dice)
            save_checkpoint("best.pt", float(probe_dice))
        save_checkpoint("last.pt", float(probe_dice))
        print("[CKPT OK] step", step, "probe dice (train box sanity):", round(float(probe_dice), 4))
        model.train()

save_checkpoint("last.pt", best_probe_dice)
STATE["train_steps"] = step
STATE["best_probe_dice_train_box"] = best_probe_dice
STATE["train_metrics_path"] = os.path.join(LOCAL_DIR, "checkpoints", "metrics.json")
print("[TRAIN OK] finished steps:", step, "best train-box probe dice:", round(best_probe_dice, 4))
print("[TRAIN OK] formal held-out validation runs next in Cell 6")
'''

CELL6 = r'''# Cell 6 - Strict held-out validation + anti-hallucination audit
# Inference runs ONLY on the zero-overlap validation box (plus an empty
# negative-control crop inside it). Metrics below are measured against the
# PHercParis4 ink-3d TEACHER labels, not human ground truth.
import json
import os

import numpy as np
import torch

from eval_and_audit import (
    assert_zero_overlap,
    dice_at_threshold,
    render_visual_card,
    sliding_window_predict,
    voxel_metrics,
)
from model_ink3d import Ink3DNet

device = torch.device("cuda")
assert_zero_overlap([STATE["train_box"]], [STATE["val_box"]], guard=32)
print("[HOLDOUT OK] disjoint boxes re-verified before validation")

vol_slab = np.load(os.path.join(LOCAL_DIR, "data", "vol_slab.npy"))
ink_slab = np.load(os.path.join(LOCAL_DIR, "data", "ink_slab.npy"))
half_vox = int(STATE["half_vox"])
guard_vox = int(STATE["guard_vox"])
vol_val = vol_slab[half_vox + guard_vox:]
ink_val = ink_slab[half_vox + guard_vox:]
label_val = (ink_val > 10).astype(np.uint8)
print("[VAL OK] held-out sub-volume shape:", vol_val.shape,
      "teacher-positive frac:", round(float(label_val.mean()), 6))

cfg = STATE["model_config"]
model = Ink3DNet(base=int(cfg["base"]), voxel_um=float(cfg["voxel_um"]), use_checkpointing=False)
ckpt_path = os.path.join(LOCAL_DIR, "checkpoints", "best.pt")
if not os.path.exists(ckpt_path):
    ckpt_path = os.path.join(LOCAL_DIR, "checkpoints", "last.pt")
ckpt = torch.load(ckpt_path, map_location=device)
model.load_state_dict(ckpt["model"])
model = model.to(device)
model.eval()
print("[VAL OK] loaded checkpoint:", ckpt_path, "step:", ckpt.get("step"))

prob_val = sliding_window_predict(
    model, vol_val.astype(np.float32) / 255.0, device="cuda", crop=96, stride=48
)
print("[VAL OK] prediction shape:", prob_val.shape,
      "range:", round(float(prob_val.min()), 4), round(float(prob_val.max()), 4))

# Sampled ROC/PR metrics (exact ranks on a deterministic 4M-voxel sample);
# Dice at 0.5 below is computed on the full held-out volume.
rng_val = np.random.default_rng(3)
flat_label = label_val.ravel()
flat_prob = prob_val.ravel()
dice_full = dice_at_threshold(label_val, prob_val, 0.5)
if int(flat_label.sum()) == 0:
    # Degenerate val slab: ROC/PR are undefined, warn clearly instead of crashing.
    print("[VAL WARN] held-out slab has ZERO teacher-positive voxels; "
          "ROC/PR-AUC are undefined. Dice at 0.5 is 0 by convention here. "
          "Rerun Cell 4 with a scout slab that carries val-half ink.")
    sample_metrics = {
        "roc_auc": 0.0,
        "pr_auc_average_precision": 0.0,
        "best_dice": float(dice_full),
        "best_threshold": 0.5,
    }
elif flat_label.size > 4000000:
    idx = rng_val.choice(flat_label.size, 4000000, replace=False)
    # Guarantee at least one positive and one negative in the sample.
    if int(flat_label[idx].sum()) == 0:
        pos_pool = np.flatnonzero(flat_label > 0)
        idx = np.concatenate([idx, pos_pool[:16]])
    if int(flat_label[idx].sum()) == int(idx.size):
        neg_pool = np.flatnonzero(flat_label == 0)
        idx = np.concatenate([idx, neg_pool[:16]])
    if int(flat_label[idx].sum()) == 0 or int(flat_label[idx].sum()) == int(idx.size):
        sample_metrics = voxel_metrics(flat_label, flat_prob)
    else:
        sample_metrics = voxel_metrics(flat_label[idx], flat_prob[idx])
else:
    sample_metrics = voxel_metrics(flat_label, flat_prob)
print("[VAL OK] sampled ROC-AUC:", round(sample_metrics["roc_auc"], 4),
      "PR-AUC:", round(sample_metrics["pr_auc_average_precision"], 4))
print("[VAL OK] full-volume Dice at 0.5:", round(float(dice_full), 4),
      "best sampled Dice:", round(sample_metrics["best_dice"], 4),
      "at threshold:", sample_metrics["best_threshold"])

# Negative control: an ink-free 96^3 crop from inside the val box.
CROP = 96
neg_source = "empty-papyrus crop inside val box"
neg_label = None
neg_vol = None
for z0 in range(0, vol_val.shape[0] - CROP + 1, CROP):
    if neg_label is not None:
        break
    for y0 in range(0, vol_val.shape[1] - CROP + 1, CROP):
        if neg_label is not None:
            break
        for x0 in range(0, vol_val.shape[2] - CROP + 1, CROP):
            cand = label_val[z0 : z0 + CROP, y0 : y0 + CROP, x0 : x0 + CROP]
            if int(cand.sum()) == 0:
                neg_label = cand
                neg_vol = vol_val[z0 : z0 + CROP, y0 : y0 + CROP, x0 : x0 + CROP]
                break
if neg_label is None:
    neg_source = "constant mean-intensity synthetic empty crop (no empty real crop found)"
    neg_vol = np.full((CROP, CROP, CROP), int(vol_val.mean()), dtype=np.uint8)
    neg_label = np.zeros((CROP, CROP, CROP), dtype=np.uint8)
with torch.no_grad():
    neg_logits = model(torch.from_numpy(neg_vol.astype(np.float32) / 255.0)[None, None].to(device))
    neg_prob = torch.sigmoid(neg_logits.float())[0, 0].cpu().numpy()
neg_mean = float(neg_prob.mean())
neg_frac_halluc = float((neg_prob > 0.5).mean())
print("[NEGCTRL OK] source:", neg_source)
print("[NEGCTRL OK] mean prob on empty crop:", round(neg_mean, 5),
      "fraction prob over 0.5:", round(neg_frac_halluc, 5))

# Axis-permuted null: in-plane 90-degree rotation (axes 1 and 2, keeping
# the (174, 768, 768) shape) must hurt Dice badly if alignment is real.
prob_perm = np.rot90(prob_val, k=1, axes=(1, 2))
dice_perm = dice_at_threshold(label_val, prob_perm, 0.5)
print("[NULL OK] axis-rotated null Dice:", round(float(dice_perm), 4), "vs aligned:", round(float(dice_full), 4))

VOXEL_UM = float(STATE["voxel_um"])
card_path = os.path.join(LOCAL_DIR, "cards", "val_visual_card.png")
render_visual_card(
    vol_val.astype(np.float32) / 255.0, label_val, prob_val, VOXEL_UM, card_path,
    title="Phase-0 held-out (teacher=ink-3d v3)",
    box=STATE["val_box"],
)
neg_card = os.path.join(LOCAL_DIR, "cards", "negative_control_card.png")
render_visual_card(
    neg_vol.astype(np.float32) / 255.0, neg_label, neg_prob, VOXEL_UM, neg_card,
    title="Negative control: " + neg_source,
)
print("[CARD OK]", card_path)
print("[CARD OK]", neg_card)

val_metrics = {
    "roc_auc_sampled": sample_metrics["roc_auc"],
    "pr_auc_sampled": sample_metrics["pr_auc_average_precision"],
    "dice_at_0p5_full": float(dice_full),
    "best_dice_sampled": sample_metrics["best_dice"],
    "best_threshold_sampled": sample_metrics["best_threshold"],
    "dice_axis_permuted_null": float(dice_perm),
    "negative_control_source": neg_source,
    "negative_control_mean_prob": neg_mean,
    "negative_control_frac_prob_over_0p5": neg_frac_halluc,
    "n_voxels_val": int(label_val.size),
    "n_positive_val": int(label_val.sum()),
    "val_box": STATE["val_box"],
    "train_box": STATE["train_box"],
    "label_note": "teacher = PHercParis4 ink-3d v3 predictions; not human ground truth",
}
with open(os.path.join(LOCAL_DIR, "checkpoints", "val_metrics.json"), "w") as handle:
    json.dump(val_metrics, handle, indent=2)
STATE["val_metrics"] = val_metrics
sync_to_drive()
print("[CELL6 OK] validation metrics written and synced to private Drive")
'''

CELL7 = r'''# Cell 7 - Package the Phase-0 bundle to private Drive + browser download
import hashlib
import json
import os
import shutil
import zipfile

_stop_event.set()
sync_to_drive()

pair = STATE["manifest"]["primary_phase0_pair"]
val_metrics = STATE["val_metrics"]
train_metrics = {}
train_metrics_path = STATE.get("train_metrics_path")
if train_metrics_path is not None and os.path.exists(train_metrics_path):
    with open(train_metrics_path) as handle:
        train_metrics = json.load(handle)

summary_lines = [
    "# Vesuvius Ink3D Phase-0 bundle summary",
    "",
    "Author: Yassir Essai <yassirarchivist@proton.me> | MIT License",
    "",
    "## Verified source data",
    "- Volume: " + pair["volume_s3_uri"],
    "- Ink teacher: " + pair["ink_s3_uri"],
    "- Level: " + str(STATE["level"]) + " effective voxel um: " + str(STATE["voxel_um"]),
    "- Slab origin (z,y,x): " + str(STATE["slab_origin"]) + " size: " + str(STATE["slab_size"]),
    "- Ink-positive fraction in slab: " + f"{STATE['ink_frac_positive']:.6f}",
    "",
    "## Holdout law",
    "- Train box: " + str(STATE["train_box"]),
    "- Val box: " + str(STATE["val_box"]),
    "- Zero voxel overlap verified by assert_zero_overlap (guard 32).",
    "",
    "## Training (Wave-1 calibration)",
    "- Steps: " + str(STATE.get("train_steps")),
    "- Best train-box probe Dice (sanity only): " + str(STATE.get("best_probe_dice_train_box")),
    "- Crop: " + str(train_metrics.get("crop_voxels")) + " voxels = "
    + str(train_metrics.get("crop_um")) + " um (limit 2500.0 um).",
    "",
    "## Held-out validation (against ink-3d TEACHER labels)",
    "- ROC-AUC (4M voxel sample): " + str(round(val_metrics["roc_auc_sampled"], 4)),
    "- PR-AUC (4M voxel sample): " + str(round(val_metrics["pr_auc_sampled"], 4)),
    "- Dice at 0.5 (full volume): " + str(round(val_metrics["dice_at_0p5_full"], 4)),
    "- Axis-rotated null Dice: " + str(round(val_metrics["dice_axis_permuted_null"], 4)),
    "- Negative control source: " + val_metrics["negative_control_source"],
    "- Negative control mean prob: " + str(round(val_metrics["negative_control_mean_prob"], 5)),
    "- Negative control frac prob over 0.5: " + str(round(val_metrics["negative_control_frac_prob_over_0p5"], 5)),
    "",
    "## Label honesty",
    "Labels are PHercParis4 ink-3d v3 teacher predictions, not human ground",
    "truth. Detached-fragment CT volumes (PHercParis2Fr47, PHerc51Cr4Fr8) are",
    "not in the open-data bucket (legacy volpkg URLs only) and are Phase-1 work.",
    "",
    "## Compliance",
    "- Inference input: single 3D CT crop, max side times voxel um within 2500.0.",
    "- Output: direct volumetric ink probability, no surface segmentation.",
]
summary_path = os.path.join(LOCAL_DIR, "bundle", "SUMMARY.md")
with open(summary_path, "w") as handle:
    handle.write("\n".join(summary_lines) + "\n")

bundle_dir = os.path.join(LOCAL_DIR, "bundle")
copy_sources = [
    os.path.join(LOCAL_DIR, "checkpoints", "metrics.json"),
    os.path.join(LOCAL_DIR, "checkpoints", "val_metrics.json"),
    os.path.join(LOCAL_DIR, "cards", "val_visual_card.png"),
    os.path.join(LOCAL_DIR, "cards", "negative_control_card.png"),
    os.path.join(LOCAL_DIR, "docs", "VERIFIED_S3_MANIFEST.json"),
]
for src_path in copy_sources:
    if os.path.exists(src_path):
        shutil.copy2(src_path, os.path.join(bundle_dir, os.path.basename(src_path)))

meta_path = os.path.join(bundle_dir, "checkpoint_metadata.json")
with open(meta_path, "w") as handle:
    json.dump({
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "slab_origin": STATE["slab_origin"],
        "train_box": STATE["train_box"],
        "val_box": STATE["val_box"],
    }, handle, indent=2)

sha_lines = []
for name in sorted(os.listdir(bundle_dir)):
    if name == "SHA256SUMS":
        continue
    full = os.path.join(bundle_dir, name)
    digest = hashlib.sha256()
    with open(full, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    sha_lines.append(digest.hexdigest() + "  " + name)
with open(os.path.join(bundle_dir, "SHA256SUMS"), "w") as handle:
    handle.write("\n".join(sha_lines) + "\n")

drive_zip = os.path.join(CKPT_DIR, "Vesuvius_Ink3D_Phase0_bundle.zip")
with zipfile.ZipFile(drive_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for name in sorted(os.listdir(bundle_dir)):
        archive.write(os.path.join(bundle_dir, name), arcname=name)
print("[BUNDLE OK] private Drive zip:", drive_zip,
      "bytes:", os.path.getsize(drive_zip))

local_zip = "/content/Vesuvius_Ink3D_Phase0_bundle.zip"
shutil.copy2(drive_zip, local_zip)

from google.colab import files

files.download(local_zip)
print("[DONE] Phase-0 bundle saved privately in MyDrive/Vesuvius_Ink3D_Checkpoints")
print("[DONE] browser download triggered for Vesuvius_Ink3D_Phase0_bundle.zip")
'''


def read_text(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as handle:
        return handle.read()


def build_cells():
    embedded = {}
    for rel in SRC_FILES:
        embedded[rel] = read_text(rel)
    embedded[MANIFEST_REL] = read_text(MANIFEST_REL)
    cell3 = CELL3_TEMPLATE.replace("__EMBEDDED_FILES_REPR__", repr(embedded))
    return [CELL1, CELL2, cell3, CELL4, CELL5, CELL6, CELL7]


def audit_cells(cells):
    assert len(cells) == 7, "notebook must have exactly 7 code cells"
    joined = "\n".join(cells)
    for idx, source in enumerate(cells, start=1):
        ast.parse(source)
        for line in source.splitlines():
            stripped = line.lstrip()
            assert not stripped.startswith("%"), "cell " + str(idx) + " has a percent magic line"
            assert not stripped.startswith("!"), "cell " + str(idx) + " has a bang magic line"
        assert "%" not in source, "cell " + str(idx) + " contains a percent character"
        assert "!" not in source, "cell " + str(idx) + " contains a bang character"
        assert "github" not in source.lower(), "cell " + str(idx) + " references an external code host"
        assert "git clone" not in source, "cell " + str(idx) + " clones a repository"
    for needed in [
        "REQUIRE_GPU = True",
        "Vesuvius_Ink3D_Checkpoints",
        "[DRIVE OK]",
        "AUDIT PASS drift=0",
        "assert_zero_overlap",
        "2500.0",
        "torch.bfloat16",
        "s3://vesuvius-challenge-open-data/",
        "WAVE_MINUTES = 60",
        "files.download",
        "is_iso",
        "_sync_lock",
        "sample_positive_crop",
        "os.replace",
        "numcodecs<0.16",
        "SCOUT",
        "train_frac",
        "val_metrics[\"pr_auc_sampled\"]",
    ]:
        assert needed in joined, "missing required string: " + needed
    assert 'val_metrics["pr_auc_average_precision"]' not in joined, (
        "Cell 7 KeyError regression: val_metrics pr_auc_average_precision lookup present"
    )
    print("NOTEBOOK AUDIT PASS: 7 cells, ast.parse clean, zero magic characters, "
          "zero external clone strings")


def write_notebook(cells):
    nb_cells = []
    for source in cells:
        nb_cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source.splitlines(keepends=True),
        })
    notebook = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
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


def write_zip():
    readme = os.path.join(ROOT, "README.md")
    manifest_abs = os.path.join(ROOT, MANIFEST_REL)
    info_date = (2026, 12, 10, 0, 0, 0)

    def add(archive, local_path, arcname):
        info = zipfile.ZipInfo(arcname, date_time=info_date)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        with open(local_path, "rb") as handle:
            archive.writestr(info, handle.read())

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        add(archive, OUT_IPYNB, "Vesuvius_Ink3D_Phase0_L4.ipynb")
        for rel in SRC_FILES:
            add(archive, os.path.join(ROOT, rel), rel)
        add(archive, os.path.join(ROOT, "scripts", "build_colab_notebook.py"),
            "scripts/build_colab_notebook.py")
        add(archive, manifest_abs, MANIFEST_REL)
        if os.path.exists(readme):
            add(archive, readme, "README.md")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    cells = build_cells()
    audit_cells(cells)
    write_notebook(cells)
    write_zip()
    print("Wrote " + OUT_IPYNB + " bytes=" + str(os.path.getsize(OUT_IPYNB))
          + " sha256=" + sha256_of(OUT_IPYNB))
    print("Wrote " + OUT_ZIP + " bytes=" + str(os.path.getsize(OUT_ZIP))
          + " sha256=" + sha256_of(OUT_ZIP))


if __name__ == "__main__":
    main()
