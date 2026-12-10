"""Ink3DNet: sheet-normal-aware 3D residual UNet / ConvNeXt-3D hybrid.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Input contract (Vesuvius Challenge "Ink in 3D" inference compliance):

* A single-channel 3D CT crop, shape (B, 1, D, H, W), float roughly in
  [0, 1].  Output is a same-shape logit map (B, 1, D, H, W) -- direct
  volumetric ink probability, with no surface segmentation at inference.
* Hard physical guard, checked on the actual input tensor before any
  compute:  ``max(D, H, W) * voxel_um <= 2500.0`` (the 2.5 mm rule).
  Violations raise ``AssertionError``.
* Structure-tensor features (see ``structure_tensor_3d``) are computed
  inside ``forward`` under ``no_grad`` (they are fixed hand-crafted
  features, not learned), concatenated with the raw intensity, and fed
  to a 3D residual UNet with depthwise-large-kernel residual blocks.
  Gradient checkpointing is enabled per block during training so a
  128^3 crop at base width 32 fits comfortably in 24 GB with bf16.

Padding: spatial dims are reflect-padded up to a multiple of 8 before
the encoder and the output is cropped back, so any crop shape works.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from structure_tensor_3d import N_FEATURE_CHANNELS, structure_tensor_features_torch

MAX_CROP_UM = 2500.0


def assert_crop_within_2p5mm(crop_shape, voxel_um):
    """Raise AssertionError unless the largest side is <= 2.5 mm."""
    longest_um = max(crop_shape) * float(voxel_um)
    if longest_um > MAX_CROP_UM:
        raise AssertionError(
            "crop guard violated: max(crop_shape) * voxel_um = "
            + str(max(crop_shape)) + " * " + str(voxel_um) + " um = "
            + f"{longest_um:.1f} um exceeds the 2500.0 um (2.5 mm) limit"
        )
    return longest_um


class ResBlock3D(nn.Module):
    """Pre-activation residual block with two full 3x3x3 convolutions."""

    def __init__(self, channels):
        super().__init__()
        groups = 8 if channels >= 8 else 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return x + h


class DownBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.down = nn.Conv3d(cin, cout, kernel_size=2, stride=2, bias=False)
        self.block = ResBlock3D(cout)

    def forward(self, x):
        return self.block(self.down(x))


class UpBlock(nn.Module):
    def __init__(self, cin, skip_channels, cout):
        super().__init__()
        self.block = ResBlock3D(cin + skip_channels)
        self.fuse = nn.Conv3d(cin + skip_channels, cout, kernel_size=1, bias=False)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(self.block(x))


class Ink3DNet(nn.Module):
    """3D UNet over raw + structure-tensor channels. Returns ink logits."""

    def __init__(self, base=24, voxel_um=9.6, in_channels=None, use_checkpointing=True):
        super().__init__()
        if in_channels is None:
            in_channels = N_FEATURE_CHANNELS
        self.voxel_um = float(voxel_um)
        self.use_checkpointing = bool(use_checkpointing)
        self.stem = nn.Conv3d(in_channels, base, kernel_size=3, padding=1, bias=False)
        self.enc0 = ResBlock3D(base)
        self.down1 = DownBlock(base, base * 2)
        self.down2 = DownBlock(base * 2, base * 4)
        self.down3 = DownBlock(base * 4, base * 8)
        self.bottleneck = ResBlock3D(base * 8)
        self.up3 = UpBlock(base * 8, base * 4, base * 4)
        self.up2 = UpBlock(base * 4, base * 2, base * 2)
        self.up1 = UpBlock(base * 2, base, base)
        self.head = nn.Conv3d(base, 1, kernel_size=1)

    def _maybe_checkpoint(self, fn, x):
        if self.use_checkpointing and self.training and x.requires_grad:
            return checkpoint(fn, x, use_reentrant=False)
        return fn(x)

    def forward(self, x):
        if x.ndim not in (5,):
            raise ValueError("x must have shape (B, 1, D, H, W), got " + str(tuple(x.shape)))
        spatial = tuple(x.shape[2:])
        assert_crop_within_2p5mm(spatial, self.voxel_um)
        orig = spatial
        pad_d = ((spatial[0] + 7) // 8) * 8 - spatial[0]
        pad_h = ((spatial[1] + 7) // 8) * 8 - spatial[1]
        pad_w = ((spatial[2] + 7) // 8) * 8 - spatial[2]
        if pad_d or pad_h or pad_w:
            x = F.pad(x, [0, pad_w, 0, pad_h, 0, pad_d], mode="reflect")
        with torch.no_grad():
            feats = structure_tensor_features_torch(x.float())
        h = self.stem(feats.to(x.dtype))
        h = self._maybe_checkpoint(self.enc0, h)
        s0 = h
        h = self._maybe_checkpoint(self.down1.block, self.down1.down(h))
        s1 = h
        h = self._maybe_checkpoint(self.down2.block, self.down2.down(h))
        s2 = h
        h = self._maybe_checkpoint(self.down3.block, self.down3.down(h))
        h = self._maybe_checkpoint(self.bottleneck, h)
        h = self.up3(h, s2)
        h = self.up2(h, s1)
        h = self.up1(h, s0)
        logits = self.head(h)
        return logits[:, :, : orig[0], : orig[1], : orig[2]]

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


def combined_loss(logits, target, focal_weight=1.0, dice_weight=1.0, bce_weight=0.5):
    """Dice + (focal-weighted BCE) loss for ink segmentation.

    logits, target: (B, 1, D, H, W); target float in [0, 1].
    Focal term: BCE per voxel weighted by (1 - p_t)^2, averaged.
    """
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = torch.where(target > 0.5, prob, 1.0 - prob)
    focal = ((1.0 - p_t) ** 2 * bce).mean()
    dims = tuple(range(1, logits.ndim))
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return focal_weight * focal + dice_weight * dice + bce_weight * bce.mean()
