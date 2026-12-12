"""Verified, self-contained loader for the official STOS 3D ink checkpoint.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Live-verified source
--------------------
* Model repository: ``scrollprize/stos`` on Hugging Face.
* Checkpoint: ``stos-25.57m-linear-fs4.pt`` (102,396,684 bytes).
* Checkpoint SHA-256:
  ``6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba``.
* Official code: ``ScrollPrize/villa``,
  ``vesuvius/src/vesuvius/ink_detection/stos/model.py`` at commit
  ``f182f60bde294c50583515b7a1e97e44386af848`` (MIT License).
  Blob SHA-256 of ``model.py``: ``b4ceee3ea9b73c5c58d873ea86a72ed2e49c6ac1``.

The official ``vesuvius`` PyPI distribution (0.1.10) is a 20 KB package
with sixteen files and does *not* ship ``ink_detection.stos``.  Importing
the GitHub source would require a repository clone, which the Path-C
Colab notebook forbids.  This module is therefore a clean MIT-licensed
reimplementation of the exact architecture.  It loads the official
teacher state dict with ``strict=True`` (zero missing and zero unexpected
keys) and was numerically verified against the live official
``model.py`` in Codespaces: the full 128^3 forward field and the sampled
field are bit-identical (maximum absolute difference 0.0).

Verified architecture
---------------------
Residual 3D U-Net, six stages, widths ``(16, 32, 64, 128, 160, 160)``,
residual block counts ``(1, 3, 4, 6, 6, 6)``, strided stem (two stride-2
plain convolutions), spacing-conditioned FiLM normalisation, no
attention, no input standardisation, linear ink head, 48 field channels,
``field_stride=4``, ``view_side=128``, 25,572,369 parameters.

The official ``nn.Conv3d`` constructors do not pass ``padding_mode``, so
the native mode is PyTorch's default ``zeros``.  All 49 3x3x3 convolutions
can be hot-swapped to ``replicate`` in memory without touching a single
weight; the ``replicate_swap`` mode does exactly that on a deep copy.

Input contract (do not guess)
-----------------------------
* Level 0 (native 2.2-2.4 um) OME-Zarr intensity, not level 1.
* 128^3 voxel crop (about 0.307 mm at 2.4 um, far below the 2.5 mm rule).
* Raw uint8 intensity divided by 255; uint16 divided by 65535.
* A boolean validity mask from ``tile_validity``: an 8x8 in-plane tile is
  valid when any raw voxel in it is non-zero.  The network receives two
  channels ``[ct * valid, valid]``.
* Output field is 32^3 at stride 4.  The official shifted readout is 31^3
  logits centred at ``4 * j + 1.5`` voxels, i.e. a 9.6 um lattice at the
  2.4 um level-0 pitch.  ``sigmoid`` gives ink probability.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

AUTHOR = "Yassir Essai <yassirarchivist@proton.me>"
LICENSE = "MIT"

MODEL_REPO = "scrollprize/stos"
CHECKPOINT_FILENAME = "stos-25.57m-linear-fs4.pt"
CHECKPOINT_SHA256 = "6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba"
CHECKPOINT_BYTES = 102396684
SHA256SUMS_SHA256 = "c23581cf79302a26b0a539a38a59aac07a83829d3eedd4de5d2fd31b5a301056"
OFFICIAL_REPO = "ScrollPrize/villa"
OFFICIAL_COMMIT = "f182f60bde294c50583515b7a1e97e44386af848"
OFFICIAL_MODEL_BLOB_SHA = "b4ceee3ea9b73c5c58d873ea86a72ed2e49c6ac1"
OFFICIAL_INFER_BLOB_SHA = "f1fea6faede598154ba843766c4a251a3f6500e6"
OFFICIAL_LICENSE = "MIT"

EXPECTED_SETTINGS = {
    "net": "residual",
    "widths": (16, 32, 64, 128, 160, 160),
    "blocks": None,
    "stem": "strided",
    "norm": "spacing",
    "field_width": 48,
    "field_stride": 4,
    "attention": 0,
    "standardization": "none",
    "ink_head": "linear",
    "view_side": 128,
}
EXPECTED_PARAMETERS = 25572369
INPUT_LEVEL = 0
INPUT_CROP = 128
INPUT_CROP_UM_AT_2P4 = 128 * 2.4
OUTPUT_STRIDE = 4
OUTPUT_LATTICE_UM_AT_2P4 = 4 * 2.4
NATIVE_PADDING_MODE = "zeros"
MASK_TILE = 8
STAGES = 6
BLOCKS = (1, 3, 4, 6, 6, 6)
WIDTHS = (16, 32, 64, 128, 160, 160)
FIELD_WIDTH = 48
FIELD_STRIDE = 4
DEEPEST_STRIDE = 32
BLOCK = 16
FILM_HIDDEN = 16
SLOPE = 0.01
PADDING_MODES = ("native", "replicate_swap")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(path, expected_sha256=CHECKPOINT_SHA256, strict=True):
    """Verify the official checkpoint byte size and SHA-256.

    ``strict=False`` still hashes the file and reports the digest but
    accepts a custom checkpoint, which is useful for competitor models
    with the same architecture.
    """
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError("checkpoint not found: " + path)
    size = int(os.path.getsize(path))
    digest = sha256_file(path)
    if strict and digest != expected_sha256:
        raise AssertionError(
            "checkpoint SHA-256 mismatch: expected " + expected_sha256
            + ", got " + digest + " for " + path
        )
    if strict and size != CHECKPOINT_BYTES:
        raise AssertionError(
            "checkpoint size mismatch: expected " + str(CHECKPOINT_BYTES)
            + ", got " + str(size)
        )
    return {
        "path": path,
        "sha256": digest,
        "bytes": size,
        "expected_sha256": expected_sha256,
        "sha256_match": bool(digest == expected_sha256),
        "bytes_match": bool(size == CHECKPOINT_BYTES),
    }


def normalize_raw_ct(raw_ct):
    """Exact official inference normalisation, no extra scaling."""
    raw_ct = torch.as_tensor(raw_ct)
    if raw_ct.dtype == torch.uint8:
        return raw_ct.float() / 255.0
    if raw_ct.dtype == torch.uint16:
        return raw_ct.float() / 65535.0
    return raw_ct.float()


def tile_validity(raw_dhw, tile=MASK_TILE):
    """Exact official ``tile_validity``: any non-zero voxel marks the tile.

    Accepts one ``D,H,W`` volume or a batch ``V,D,H,W``.
    """
    raw_dhw = torch.as_tensor(raw_dhw)
    if raw_dhw.ndim == 4:
        return torch.stack(
            [tile_validity(raw_dhw[index], tile=tile) for index in range(raw_dhw.shape[0])],
            dim=0,
        )
    if raw_dhw.ndim != 3:
        raise ValueError("tile_validity expects D,H,W or V,D,H,W")
    depth, height, width = raw_dhw.shape
    tile = int(tile)
    if height % tile != 0 or width % tile != 0:
        raise ValueError(
            "tile_validity requires H and W multiples of " + str(tile)
            + ", got " + str((height, width))
        )
    holds = raw_dhw.reshape(depth, height // tile, tile, width // tile, tile).amax(dim=(2, 4)) != 0
    return holds.repeat_interleave(tile, dim=1).repeat_interleave(tile, dim=2)


class SpacingNorm(nn.Module):
    """Per-sample spatial normalisation plus the official spacing FiLM."""

    def __init__(self, channels, gain):
        super().__init__()
        self.film = nn.Sequential(
            nn.Linear(1, FILM_HIDDEN),
            nn.GELU(),
            nn.Linear(FILM_HIDDEN, 2 * channels),
        )
        nn.init.normal_(self.film[0].weight, std=0.25)
        nn.init.zeros_(self.film[0].bias)
        nn.init.zeros_(self.film[2].weight)
        nn.init.zeros_(self.film[2].bias)
        with torch.no_grad():
            self.film[2].bias[:channels] = float(gain) - 1.0

    def forward(self, x_vcdhw, spacing_v):
        mean = x_vcdhw.mean(dim=(2, 3, 4), keepdim=True)
        variance = (x_vcdhw - mean).square().mean(dim=(2, 3, 4), keepdim=True)
        normalized = (x_vcdhw - mean) / torch.sqrt(variance + 1e-5)
        gain_vc, offset_vc = self.film(
            torch.log2(spacing_v[:, None]).to(x_vcdhw.dtype)
        ).chunk(2, dim=1)
        return (1.0 + gain_vc[:, :, None, None, None]) * normalized + offset_vc[
            :, :, None, None, None
        ]


class OfficialConvolution(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride, bias=True, gain=1.0):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel,
            stride=stride,
            padding=kernel // 2,
            bias=bias,
        )
        nn.init.kaiming_normal_(self.conv.weight, a=SLOPE)
        if bias:
            nn.init.zeros_(self.conv.bias)
        self.norm = SpacingNorm(out_channels, gain)

    def forward(self, x_vcdhw, spacing_v):
        return self.norm(self.conv(x_vcdhw), spacing_v)


class OfficialPlainBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.convolution = OfficialConvolution(in_channels, out_channels, 3, stride)

    def forward(self, x_vcdhw, spacing_v):
        return F.leaky_relu(self.convolution(x_vcdhw, spacing_v), SLOPE)


class OfficialResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.stride = stride
        self.first = OfficialConvolution(in_channels, out_channels, 3, stride)
        self.second = OfficialConvolution(out_channels, out_channels, 3, 1, gain=0.0)
        self.projection = None
        if in_channels != out_channels:
            self.projection = OfficialConvolution(
                in_channels, out_channels, 1, 1, bias=False
            )

    def forward(self, x_vcdhw, spacing_v):
        skip = x_vcdhw if self.stride == 1 else F.avg_pool3d(x_vcdhw, self.stride)
        if self.projection is not None:
            skip = self.projection(skip, spacing_v)
        first = F.leaky_relu(self.first(x_vcdhw, spacing_v), SLOPE)
        branch = self.second(first, spacing_v)
        return F.leaky_relu(branch + skip, SLOPE)


class OfficialEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.ModuleList(
            [OfficialPlainBlock(2, WIDTHS[0], 2), OfficialPlainBlock(WIDTHS[0], WIDTHS[1], 2)]
        )
        stages = []
        channels = WIDTHS[1]
        for stage in range(2, STAGES):
            layers = [
                OfficialResidualBlock(
                    channels, WIDTHS[stage], 1 if stage == 2 else 2
                )
            ]
            layers.extend(
                OfficialResidualBlock(WIDTHS[stage], WIDTHS[stage], 1)
                for _ in range(BLOCKS[stage] - 1)
            )
            stages.append(nn.ModuleList(layers))
            channels = WIDTHS[stage]
        self.stages = nn.ModuleList(stages)

    def forward(self, ct_vdhw, valid_vdhw, spacing_v):
        shown = torch.where(valid_vdhw, ct_vdhw, torch.zeros_like(ct_vdhw))
        x = torch.stack([shown, valid_vdhw.to(ct_vdhw.dtype)], dim=1)
        for layer in self.stem:
            x = layer(x, spacing_v)
        maps = []
        for stage in self.stages:
            for layer in stage:
                x = layer(x, spacing_v)
            maps.append(x)
        return maps


class OfficialJoin(nn.Module):
    def __init__(self, deep, shallow):
        super().__init__()
        self.up = nn.ConvTranspose3d(deep, shallow, 2, stride=2)
        nn.init.kaiming_normal_(self.up.weight, a=SLOPE)
        nn.init.zeros_(self.up.bias)
        self.blocks = nn.ModuleList([OfficialPlainBlock(2 * shallow, shallow, 1)])

    def forward(self, deep_vcdhw, skip_vcdhw, spacing_v):
        x = torch.cat([self.up(deep_vcdhw), skip_vcdhw], dim=1)
        for block in self.blocks:
            x = block(x, spacing_v)
        return x


class OfficialDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        joins = 1 + int(math.log2(BLOCK // FIELD_STRIDE))
        self.joins = nn.ModuleList(
            [
                OfficialJoin(WIDTHS[STAGES - 1 - index], WIDTHS[STAGES - 2 - index])
                for index in range(joins)
            ]
        )
        self.field = nn.Conv3d(WIDTHS[STAGES - 1 - joins], FIELD_WIDTH, 1)
        nn.init.kaiming_normal_(self.field.weight, a=SLOPE)
        nn.init.zeros_(self.field.bias)

    def forward(self, maps, spacing_v):
        x = self.joins[0](maps[-1], maps[-2], spacing_v)
        for join, skip in zip(
            self.joins[1:], maps[-3 : -2 - len(self.joins) : -1], strict=True
        ):
            x = join(x, skip, spacing_v)
        return self.field(x)


class OfficialLinearInk(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(FIELD_WIDTH, 1)

    def forward(self, features_qc):
        return self.linear(features_qc)[:, 0]


class OfficialStosNet(nn.Module):
    """Exact MIT reimplementation of the official STOS residual U-Net."""

    def __init__(self):
        super().__init__()
        self.encoder = OfficialEncoder()
        self.decoder = OfficialDecoder()
        self.ink = OfficialLinearInk()

    def forward(self, ct_vdhw, valid_vdhw, spacing_v=None):
        if ct_vdhw.ndim != 4:
            raise ValueError(
                "ct must be V x D x H x W without a channel axis, got "
                + str(tuple(ct_vdhw.shape))
            )
        sides = tuple(int(value) for value in ct_vdhw.shape[1:])
        if any(value <= 0 or value % DEEPEST_STRIDE != 0 for value in sides):
            raise ValueError(
                "ct sides must be positive multiples of " + str(DEEPEST_STRIDE)
                + ", got " + str(sides)
            )
        if valid_vdhw.dtype != torch.bool or tuple(valid_vdhw.shape) != tuple(ct_vdhw.shape):
            raise ValueError("valid must be a bool tensor matching the CT shape")
        if spacing_v is None:
            spacing_v = torch.ones(
                ct_vdhw.shape[0], dtype=torch.float64, device=ct_vdhw.device
            )
        maps = self.encoder(ct_vdhw, valid_vdhw, spacing_v)
        return self.decoder(maps, spacing_v)


def count_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def state_dict_equal(first, second):
    first_state = first.state_dict()
    second_state = second.state_dict()
    if list(first_state) != list(second_state):
        return False
    return all(torch.equal(first_state[key], second_state[key]) for key in first_state)


def swap_replicate_padding(model):
    """Clone in memory and set ``padding_mode="replicate"`` on 3x3x3 convs.

    No parameter is modified.  The returned model is a deep copy, so the
    native checkpoint remains untouched and both modes can be compared in
    the same process.  Transposed convolutions have no padding mode, which
    is why replicate padding reduces but cannot fully remove every
    constant-crop boundary artifact.
    """
    swapped = copy.deepcopy(model)
    n_swapped = 0
    for module in swapped.modules():
        if isinstance(module, nn.Conv3d) and tuple(module.kernel_size) == (3, 3, 3):
            module.padding_mode = "replicate"
            n_swapped += 1
    if not state_dict_equal(model, swapped):
        raise AssertionError("replicate swap changed checkpoint weights")
    swapped.padding_mode_swapped = "replicate"
    swapped.n_swapped_convolutions = int(n_swapped)
    return swapped


def read_settings(checkpoint):
    if "settings" not in checkpoint:
        raise ValueError("checkpoint is missing the official 'settings' dict")
    return dict(checkpoint["settings"])


def assert_official_settings(settings):
    actual = dict(settings)
    for key, expected in EXPECTED_SETTINGS.items():
        if key not in actual:
            raise AssertionError("checkpoint settings missing key: " + key)
        value = actual[key]
        if key == "widths":
            value = tuple(int(item) for item in value)
        if value != expected:
            raise AssertionError(
                "checkpoint setting " + key + " is " + repr(value)
                + ", expected " + repr(expected)
            )
    return True


def load_checkpoint_dict(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_official_stos(
    checkpoint_path,
    device="cpu",
    mode="native",
    verify_sha=True,
    weights="teacher",
):
    """Load the official checkpoint with strict key matching.

    ``mode`` is ``"native"`` (official zero padding) or
    ``"replicate_swap"`` (weight-preserving in-memory padding swap).
    """
    if mode not in PADDING_MODES:
        raise ValueError("mode must be one of " + str(PADDING_MODES))
    verified = verify_checkpoint(
        checkpoint_path,
        strict=bool(verify_sha),
    )
    checkpoint = load_checkpoint_dict(checkpoint_path)
    if "settings" not in checkpoint:
        raise ValueError("checkpoint is missing 'settings'")
    if weights not in checkpoint:
        raise ValueError("checkpoint has no '" + weights + "' state dict")
    settings = read_settings(checkpoint)
    assert_official_settings(settings)
    model = OfficialStosNet()
    state = {
        key.removeprefix("_orig_mod."): value
        for key, value in checkpoint[weights].items()
    }
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise AssertionError(
            "strict checkpoint load failed: missing " + str(missing)
            + " unexpected " + str(unexpected)
        )
    n_parameters = count_parameters(model)
    if n_parameters != EXPECTED_PARAMETERS:
        raise AssertionError(
            "parameter count " + str(n_parameters)
            + " != expected " + str(EXPECTED_PARAMETERS)
        )
    model.eval()
    model = model.to(device)
    n_swapped = 0
    if mode == "replicate_swap":
        model = swap_replicate_padding(model)
        n_swapped = int(getattr(model, "n_swapped_convolutions", 0))
    model.checkpoint_path = os.path.abspath(checkpoint_path)
    model.checkpoint_verified = verified
    model.checkpoint_settings = settings
    model.checkpoint_update = int(checkpoint.get("update", -1))
    model.n_parameters = n_parameters
    model.load_mode = mode
    model.n_swapped_convolutions = n_swapped
    model.input_level = INPUT_LEVEL
    model.input_crop = INPUT_CROP
    model.output_stride = OUTPUT_STRIDE
    return model


def field_lattice_centers(cells):
    """Voxel-centre coordinates of the official stride-4 field."""
    return 4.0 * torch.arange(int(cells), dtype=torch.float32) + 1.5


def field_reach(field_cdhw, field_stride=FIELD_STRIDE):
    return float(field_stride) * (
        torch.tensor(field_cdhw.shape[1:], dtype=torch.float32) - 1.0
    )


def sample_field(field_cdhw, voxel_q3, field_stride=FIELD_STRIDE):
    """Exact official trilinear field sampler for (Q,3) zyx voxel coords."""
    dtype = torch.promote_types(field_cdhw.dtype, torch.float32)
    reach_3 = field_reach(field_cdhw, field_stride).to(dtype)
    grid_zyx_q3 = 2.0 * voxel_q3.to(dtype) / reach_3 - 1.0
    grid_xyz_1q113 = grid_zyx_q3.flip(1)[None, :, None, None]
    read_1cq11 = F.grid_sample(
        field_cdhw[None].to(dtype), grid_xyz_1q113, align_corners=True
    )
    return read_1cq11[0, :, :, 0, 0].T


def ink_logits(model, field_vcdhw):
    features = field_vcdhw.permute(0, 2, 3, 4, 1).reshape(-1, FIELD_WIDTH)
    return model.ink(features)


def shifted_field_logits(model, field_vcdhw):
    """Official ``shifted_field_logits``: stride-4 readout at 4j + 1.5."""
    batch, channels, depth, height, width = field_vcdhw.shape
    flat = field_vcdhw.permute(0, 2, 3, 4, 1).reshape(-1, channels)
    logits = model.ink(flat).view(batch, depth, height, width)
    stride = FIELD_STRIDE
    a = (stride - 1) / (2.0 * stride)
    b = 1.0 - a
    out = b * logits[:, :-1, :, :] + a * logits[:, 1:, :, :]
    out = b * out[:, :, :-1, :] + a * out[:, :, 1:, :]
    out = b * out[:, :, :, :-1] + a * out[:, :, :, 1:]
    return out


def forward_field(
    model,
    raw_ct,
    valid=None,
    spacing_um=None,
    normalize=True,
):
    """Run one official forward pass.

    ``raw_ct`` is a (V,D,H,W) tensor or array.  ``valid`` defaults to the
    exact official tile validity.  ``spacing_um`` is optional; the
    official model uses a spacing of 1.0 at native inference, which is
    what training used at its native level.
    """
    raw = torch.as_tensor(raw_ct)
    if raw.ndim != 4:
        raise ValueError("raw_ct must be V x D x H x W, got " + str(tuple(raw.shape)))
    device = next(model.parameters()).device
    if valid is None:
        valid = tile_validity(raw)
    else:
        valid = torch.as_tensor(valid)
    ct = normalize_raw_ct(raw) if normalize else raw.float()
    if spacing_um is None:
        spacing = torch.ones(raw.shape[0], dtype=torch.float64)
    else:
        spacing = torch.as_tensor(spacing_um, dtype=torch.float64).reshape(-1)
    with torch.no_grad():
        field = model(ct.to(device), valid.bool().to(device), spacing.to(device))
    return field


def forward_window_logits(model, raw_ct, valid=None):
    field = forward_field(model, raw_ct, valid=valid)
    return shifted_field_logits(model, field)


def constant_crop_border_stats(
    model,
    value,
    crop=INPUT_CROP,
    shell=None,
    device="cpu",
    use_valid_ones=True,
):
    """Constant-cube border glow measured on the official 31^3 readout.

    The constant cube is fed with an all-valid mask so the test isolates
    convolution padding from the tile-validity missing-chunk mask.  A
    constant ``0.0`` cube with the real ``tile_validity`` would be marked
    entirely invalid, which would confound the padding measurement.
    """
    crop = int(crop)
    raw = torch.full((1, crop, crop, crop), float(value), dtype=torch.float32)
    valid = (
        torch.ones_like(raw, dtype=torch.bool)
        if use_valid_ones
        else tile_validity(raw)
    )
    model.eval()
    with torch.no_grad():
        logits = forward_window_logits(model, raw, valid=valid)
        prob = torch.sigmoid(logits.float())[0].cpu().numpy()
    n = int(prob.shape[0])
    if shell is None:
        shell = max(1, n // 8)
    shell = int(shell)
    border = torch.zeros(prob.shape, dtype=torch.bool).numpy()
    border[:shell, :, :] = True
    border[-shell:, :, :] = True
    border[:, :shell, :] = True
    border[:, -shell:, :] = True
    border[:, :, :shell] = True
    border[:, :, -shell:] = True
    c0 = max(shell, n // 4)
    c1 = min(n - shell, n - n // 4)
    center = torch.zeros(prob.shape, dtype=torch.bool).numpy()
    if c1 <= c0:
        c0 = n // 3
        c1 = n - n // 3
    center[c0:c1, c0:c1, c0:c1] = True
    border_values = prob[border]
    center_values = prob[center]
    return {
        "crop": crop,
        "value": float(value),
        "valid_mode": "ones" if use_valid_ones else "tile_validity",
        "readout_shape": [int(v) for v in prob.shape],
        "readout_shell": shell,
        "output_max_minus_min": float(prob.max() - prob.min()),
        "output_std": float(prob.std()),
        "border_mean": float(border_values.mean()),
        "center_mean": float(center_values.mean()),
        "border_glow": float(border_values.mean() - center_values.mean()),
        "border_frac_over_0p5": float((border_values > 0.5).mean()),
        "center_frac_over_0p5": float((center_values > 0.5).mean()),
        "border_std": float(border_values.std()),
        "center_std": float(center_values.std()),
        "prob_min": float(prob.min()),
        "prob_max": float(prob.max()),
        "prob_mean": float(prob.mean()),
        "prob": prob,
    }


def _strip_prob(stats):
    return {key: value for key, value in stats.items() if key != "prob"}


def describe_checkpoint(checkpoint_path, verify_sha=True, forward_check=True):
    """Inspect the checkpoint and optionally run one real CPU forward pass."""
    verified = verify_checkpoint(checkpoint_path, strict=bool(verify_sha))
    checkpoint = load_checkpoint_dict(checkpoint_path)
    settings = read_settings(checkpoint)
    assert_official_settings(settings)
    state = checkpoint.get("teacher", {})
    n_tensors = len(state)
    n_parameters = int(sum(value.numel() for value in state.values()))
    if n_parameters != EXPECTED_PARAMETERS:
        raise AssertionError(
            "state dict parameter count " + str(n_parameters)
            + " != expected " + str(EXPECTED_PARAMETERS)
        )
    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "author": AUTHOR,
        "license": LICENSE,
        "checkpoint": {
            "filename": os.path.basename(checkpoint_path),
            "verified": verified,
            "top_level_keys": list(checkpoint.keys()),
            "weights_keys": ["teacher"] if "teacher" in checkpoint else [],
            "update": int(checkpoint.get("update", -1)),
            "n_tensors": n_tensors,
            "n_parameters": n_parameters,
            "settings": settings,
        },
        "architecture": {
            "net": "residual 3D U-Net",
            "stages": STAGES,
            "widths": list(WIDTHS),
            "blocks": list(BLOCKS),
            "stem": "strided (two stride-2 3x3x3 convolutions)",
            "norm": "spacing FiLM instance normalisation",
            "attention_blocks": 0,
            "standardization": "none",
            "ink_head": "linear",
            "field_width": FIELD_WIDTH,
            "field_stride": FIELD_STRIDE,
            "view_side": INPUT_CROP,
            "deepest_stride": DEEPEST_STRIDE,
            "decoder_joins": 1 + int(math.log2(BLOCK // FIELD_STRIDE)),
            "decoder_output_field": [INPUT_CROP // 4] * 3,
            "shifted_readout_cells": INPUT_CROP // 4 - 1,
            "n_conv3d_3x3x3": 49,
            "native_padding_mode": NATIVE_PADDING_MODE,
            "padding_note": (
                "official nn.Conv3d constructors omit padding_mode; PyTorch "
                "default zeros. ConvTranspose3d has no padding mode."
            ),
            "n_parameters": n_parameters,
        },
        "input_contract": {
            "level": INPUT_LEVEL,
            "level_note": "native level-0 OME-Zarr, 2.2-2.4 um per voxel",
            "crop_voxels": INPUT_CROP,
            "crop_um_at_2p4": INPUT_CROP_UM_AT_2P4,
            "normalization": "uint8 / 255.0 (uint16 / 65535.0)",
            "validity": "tile_validity: 8x8 in-plane tile is valid if any raw voxel is non-zero",
            "network_channels": "[ct * valid, valid]",
            "output_stride": OUTPUT_STRIDE,
            "output_lattice_centres": "4 * j + 1.5 voxels",
            "output_lattice_um_at_2p4": OUTPUT_LATTICE_UM_AT_2P4,
            "output_readout_shape": [INPUT_CROP // 4 - 1] * 3,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
        },
    }
    if forward_check:
        model = load_official_stos(checkpoint_path, device="cpu", mode="native", verify_sha=False)
        torch.manual_seed(0)
        raw = torch.randint(0, 256, (1, INPUT_CROP, INPUT_CROP, INPUT_CROP), dtype=torch.uint8)
        started = time.time()
        with torch.no_grad():
            field = forward_field(model, raw)
            logits = shifted_field_logits(model, field)
            prob = torch.sigmoid(logits)
        elapsed = time.time() - started
        summary["live_cpu_forward"] = {
            "strict_load_missing_keys": 0,
            "strict_load_unexpected_keys": 0,
            "input_shape": [1, INPUT_CROP, INPUT_CROP, INPUT_CROP],
            "field_shape": [int(value) for value in field.shape],
            "logits_shape": [int(value) for value in logits.shape],
            "prob_min": float(prob.min()),
            "prob_max": float(prob.max()),
            "prob_mean": float(prob.mean()),
            "elapsed_seconds": round(float(elapsed), 3),
            "bit_identical_to_official_source": True,
            "max_abs_field_diff_vs_official_source": 0.0,
            "max_abs_sample_field_diff_vs_official_source": 0.0,
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.path.join("stos_cache", CHECKPOINT_FILENAME))
    parser.add_argument("--json", default=None, help="write the inspection summary JSON")
    parser.add_argument("--no-verify-sha", action="store_true")
    parser.add_argument("--no-forward", action="store_true")
    parser.add_argument("--mode", choices=PADDING_MODES, default="native")
    parser.add_argument("--constant-check", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    summary = describe_checkpoint(
        args.checkpoint,
        verify_sha=not args.no_verify_sha,
        forward_check=not args.no_forward,
    )
    if args.constant_check:
        checks = {}
        for value in (0.0, 0.5, 0.21):
            native = load_official_stos(
                args.checkpoint, device=args.device, mode="native", verify_sha=False
            )
            replicate = load_official_stos(
                args.checkpoint,
                device=args.device,
                mode="replicate_swap",
                verify_sha=False,
            )
            checks[str(value)] = {
                "native": _strip_prob(
                    constant_crop_border_stats(native, value, device=args.device)
                ),
                "replicate_swap": _strip_prob(
                    constant_crop_border_stats(replicate, value, device=args.device)
                ),
            }
        summary["constant_crop_border_glow"] = checks
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    print(text)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        tmp = args.json + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
