"""Ink3DNet: sheet-normal-aware 3D residual UNet with a controlled padding arm.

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
  Set ``use_structure_tensor=False`` for the raw-intensity-only arms.
  Gradient checkpointing is enabled per block during training so a
  96^3 crop at base width 24 fits comfortably in 24 GB with bf16.

Padding is an explicit experimental variable:

* ``padding_mode="replicate"``: every 3x3x3 convolution sees a replicated
  border, so a constant input produces a spatially constant output with
  no border glow.
* ``padding_mode="zeros"``: every 3x3x3 convolution sees zero padding,
  reproducing the legacy border-glow behaviour and serving as the exact
  controlled baseline for the three-arm ablation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from structure_tensor_3d import N_FEATURE_CHANNELS, structure_tensor_features_torch

MAX_CROP_UM = 2500.0
PADDING_MODES = ("replicate", "zeros")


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


def _pad_spatial(x, pad=1, mode="replicate"):
    """Pad the three spatial dims by ``pad`` on both sides."""
    if mode not in PADDING_MODES:
        raise ValueError("padding mode must be one of " + str(PADDING_MODES))
    pads = [pad, pad, pad, pad, pad, pad]
    if mode == "replicate":
        return F.pad(x, pads, mode="replicate")
    return F.pad(x, pads, mode="constant", value=0.0)


class ResBlock3D(nn.Module):
    """Pre-activation residual block with two 3x3x3 convolutions.

    ``padding_mode`` is either ``"replicate"`` (constant-volume invariant)
    or ``"zeros"`` (legacy zero-padding baseline).  The two variants have
    identical parameter shapes, so Arm 1 and Arm 2 form an exact
    controlled ablation.
    """

    def __init__(self, channels, padding_mode="replicate"):
        super().__init__()
        if padding_mode not in PADDING_MODES:
            raise ValueError("padding mode must be one of " + str(PADDING_MODES))
        self.padding_mode = padding_mode
        if channels % 8 == 0:
            groups = 8
        elif channels % 4 == 0:
            groups = 4
        elif channels % 2 == 0:
            groups = 2
        else:
            groups = 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=0, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=0, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.act(self.norm1(x))
        h = self.conv1(_pad_spatial(h, 1, self.padding_mode))
        h = self.act(self.norm2(h))
        h = self.conv2(_pad_spatial(h, 1, self.padding_mode))
        return x + h


class DownBlock(nn.Module):
    def __init__(self, cin, cout, padding_mode="replicate"):
        super().__init__()
        self.down = nn.Conv3d(cin, cout, kernel_size=2, stride=2, bias=False)
        self.block = ResBlock3D(cout, padding_mode=padding_mode)

    def forward(self, x):
        return self.block(self.down(x))


class UpBlock(nn.Module):
    def __init__(self, cin, skip_channels, cout, padding_mode="replicate"):
        super().__init__()
        self.block = ResBlock3D(cin + skip_channels, padding_mode=padding_mode)
        self.fuse = nn.Conv3d(cin + skip_channels, cout, kernel_size=1, bias=False)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(self.block(x))


class Ink3DNet(nn.Module):
    """3D UNet over raw intensity plus optional structure-tensor channels."""

    def __init__(
        self,
        base=24,
        voxel_um=9.6,
        in_channels=None,
        use_checkpointing=True,
        padding_mode="replicate",
        use_structure_tensor=True,
    ):
        super().__init__()
        if padding_mode not in PADDING_MODES:
            raise ValueError("padding mode must be one of " + str(PADDING_MODES))
        self.padding_mode = padding_mode
        self.use_structure_tensor = bool(use_structure_tensor)
        if in_channels is None:
            in_channels = N_FEATURE_CHANNELS if self.use_structure_tensor else 1
        if self.use_structure_tensor and int(in_channels) not in (1, N_FEATURE_CHANNELS):
            raise ValueError("structure-tensor mode requires 1 or 7 input channels")
        if not self.use_structure_tensor and int(in_channels) not in (1,):
            raise ValueError("raw-intensity mode requires exactly 1 input channel")
        self.in_channels = int(in_channels)
        self.voxel_um = float(voxel_um)
        self.use_checkpointing = bool(use_checkpointing)
        self.stem = nn.Conv3d(self.in_channels, base, kernel_size=3, padding=0, bias=False)
        self.enc0 = ResBlock3D(base, padding_mode=padding_mode)
        self.down1 = DownBlock(base, base * 2, padding_mode=padding_mode)
        self.down2 = DownBlock(base * 2, base * 4, padding_mode=padding_mode)
        self.down3 = DownBlock(base * 4, base * 8, padding_mode=padding_mode)
        self.bottleneck = ResBlock3D(base * 8, padding_mode=padding_mode)
        self.up3 = UpBlock(base * 8, base * 4, base * 4, padding_mode=padding_mode)
        self.up2 = UpBlock(base * 4, base * 2, base * 2, padding_mode=padding_mode)
        self.up1 = UpBlock(base * 2, base, base, padding_mode=padding_mode)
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
            pads = [0, pad_w, 0, pad_h, 0, pad_d]
            if self.padding_mode == "replicate":
                x = F.pad(x, pads, mode="replicate")
            else:
                x = F.pad(x, pads, mode="constant", value=0.0)
        if self.use_structure_tensor:
            with torch.no_grad():
                feats = structure_tensor_features_torch(x.float())
            feats = feats.to(x.dtype)
        else:
            feats = x
        h = self.stem(_pad_spatial(feats, 1, self.padding_mode))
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


def masked_scribble_loss(
    logits,
    target,
    valid_mask,
    pos_weight=2.0,
    focal_weight=1.0,
    dice_weight=1.0,
    bce_weight=0.5,
):
    """Focal-weighted BCE plus masked soft-Dice over labelled scribble voxels.

    ``valid_mask > 0.5`` marks voxels that carry a human scribble label;
    unlabelled background voxels are ignored completely and are never
    treated as negatives.  ``target`` is 1 for ink and 0 for a negative
    scribble class (no_ink, verso, verso_fibre, air).

    Empty-valid and empty-positive batches are safe: an empty valid mask
    returns a zero loss that still has a finite (zero) gradient, and an
    all-negative valid batch uses the standard soft-Dice denominator with
    a smoothing constant, so no reciprocal of zero is ever evaluated.
    """
    if tuple(logits.shape) != tuple(target.shape):
        raise ValueError(
            "logits and target must share a shape, got "
            + str(tuple(logits.shape)) + " and " + str(tuple(target.shape))
        )
    if tuple(logits.shape) != tuple(valid_mask.shape):
        raise ValueError(
            "valid_mask must match logits shape, got "
            + str(tuple(valid_mask.shape)) + " and " + str(tuple(logits.shape))
        )
    valid = valid_mask > 0.5
    if not bool(valid.any()):
        return logits.sum() * 0.0
    logits_v = logits[valid].float()
    target_v = target.to(logits_v.dtype)[valid]
    weight = torch.as_tensor(pos_weight, dtype=logits_v.dtype, device=logits_v.device)
    bce = F.binary_cross_entropy_with_logits(
        logits_v, target_v, reduction="none", pos_weight=weight
    )
    prob = torch.sigmoid(logits_v)
    p_t = torch.where(target_v > 0.5, prob, 1.0 - prob)
    focal = ((1.0 - p_t) ** 2 * bce).mean()
    inter = (prob * target_v).sum()
    denom = prob.sum() + target_v.sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return focal_weight * focal + dice_weight * dice + bce_weight * bce.mean()
