"""Sheet-normal-aware 3D structure-tensor features for Vesuvius CT volumes.

Author: Yassir Essai <yassirarchivist@proton.me> | MIT License.

Two independent implementations of the same feature stack:

* ``structure_tensor_features_numpy`` -- pure NumPy/SciPy, used for the
  zero-trust audit in ``eval_and_audit.py`` and for offline inspection.
* ``structure_tensor_features_torch`` -- GPU-ready, used inside
  ``Ink3DNet``.  Eigenvalues of the symmetric 3x3 structure tensor are
  computed with the closed-form trigonometric method (see
  ``symmetric_eigenvalues_3x3_torch``), verified against
  ``torch.linalg.eigvalsh`` by the audit.

Channel order (identical in both implementations), input expected to be a
single-channel float volume roughly in the range [0, 1]:

0. raw intensity (as given)
1. Gaussian-smoothed intensity (sigma = 1 voxel)
2. planarity: (lambda2 - lambda1) / (lambda3 + eps) with eigenvalues
   sorted ascending lambda1 <= lambda2 <= lambda3.  Peaks when the local
   gradient energy is spread over two directions (a sheet / fibre plane),
   near zero for a single normal direction or for flat background.
3. fractional anisotropy: (lambda3 - lambda1) / (lambda1+lambda2+lambda3+eps)
4. gradient magnitude of the smoothed volume
5. Laplacian of the smoothed volume (phase-contrast edge enhancement)
6. Z-local mean-subtracted intensity: raw minus a running mean along z
   with a window of 9 voxels (removes slow z drift, keeps sheet-local signal)

``structure_tensor_features_numpy`` returns an array of shape (C, D, H, W).
``structure_tensor_features_torch`` returns a tensor of shape (B, C, D, H, W).
"""

import numpy as np

EPS = 1e-6
N_FEATURE_CHANNELS = 7
CHANNEL_NAMES = (
    "raw",
    "smoothed",
    "planarity",
    "fractional_anisotropy",
    "gradient_magnitude",
    "laplacian",
    "z_local_mean_subtracted",
)


def _sorted_eigenvalues_numpy(txx, txy, txz, tyy, tyz, tzz):
    """Ascending eigenvalues of stacked symmetric 3x3 matrices, NumPy path."""
    shape = txx.shape
    mat = np.empty(shape + (3, 3), dtype=np.float64)
    mat[..., 0, 0] = txx
    mat[..., 0, 1] = txy
    mat[..., 0, 2] = txz
    mat[..., 1, 0] = txy
    mat[..., 1, 1] = tyy
    mat[..., 1, 2] = tyz
    mat[..., 2, 0] = txz
    mat[..., 2, 1] = tyz
    mat[..., 2, 2] = tzz
    eig = np.linalg.eigvalsh(mat.reshape(-1, 3, 3)).reshape(shape + (3,))
    return eig[..., 0], eig[..., 1], eig[..., 2]


def structure_tensor_features_numpy(volume, sigma=1.0):
    """Compute the 7-channel structure-tensor stack for one 3D volume.

    Parameters
    ----------
    volume : np.ndarray, shape (D, H, W), float, roughly in [0, 1].
    sigma : Gaussian smoothing scale in voxels.

    Returns
    -------
    np.ndarray, shape (7, D, H, W), float32.
    """
    from scipy.ndimage import gaussian_filter, laplace, uniform_filter

    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim not in (3,):
        raise ValueError("volume must be 3D (D, H, W), got shape " + str(vol.shape))
    smoothed = gaussian_filter(vol, sigma=sigma, mode="nearest")
    gz, gy, gx = np.gradient(smoothed)
    comps = {}
    for name, arr in (
        ("xx", gx * gx), ("xy", gx * gy), ("xz", gx * gz),
        ("yy", gy * gy), ("yz", gy * gz), ("zz", gz * gz),
    ):
        comps[name] = gaussian_filter(arr, sigma=sigma, mode="nearest")
    lam1, lam2, lam3 = _sorted_eigenvalues_numpy(
        comps["xx"], comps["xy"], comps["xz"],
        comps["yy"], comps["yz"], comps["zz"],
    )
    lam1 = np.maximum(lam1, 0.0)
    lam2 = np.maximum(lam2, 0.0)
    lam3 = np.maximum(lam3, 0.0)
    planarity = (lam2 - lam1) / (lam3 + EPS)
    anisotropy = (lam3 - lam1) / (lam1 + lam2 + lam3 + EPS)
    grad_mag = np.sqrt(gx * gx + gy * gy + gz * gz)
    lap = laplace(smoothed, mode="nearest")
    z_mean = uniform_filter(vol, size=(9, 1, 1), mode="nearest")
    z_local = vol - z_mean
    out = np.stack(
        [vol, smoothed, planarity, anisotropy, grad_mag, lap, z_local], axis=0
    ).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Torch path
# ---------------------------------------------------------------------------

def symmetric_eigenvalues_3x3_torch(a11, a12, a13, a22, a23, a33):
    """Ascending eigenvalues of symmetric 3x3 matrices, closed form.

    Entries are tensors of identical shape; matrices are
    [[a11, a12, a13], [a12, a22, a23], [a13, a23, a33]].
    Trigonometric method (Kopp 2008): stable for repeated eigenvalues.
    Returns (lambda1, lambda2, lambda3) ascending.  Isotropic/flat voxels
    (p2 == 0, e.g. constant air) are masked cleanly: every eigenvalue is
    q (the mean diagonal), so planarity and anisotropy are exactly zero
    there instead of a spurious clamped-p artifact.
    """
    import torch

    p1 = a12 * a12 + a13 * a13 + a23 * a23
    q = (a11 + a22 + a33) / 3.0
    p2 = (a11 - q) ** 2 + (a22 - q) ** 2 + (a33 - q) ** 2 + 2.0 * p1
    is_iso = p2 <= 1e-12
    p = torch.sqrt(torch.where(is_iso, torch.ones_like(p2), p2 / 6.0))
    det_b = (
        (a11 - q) * ((a22 - q) * (a33 - q) - a23 * a23)
        - a12 * (a12 * (a33 - q) - a23 * a13)
        + a13 * (a12 * a23 - (a22 - q) * a13)
    ) / (p * p * p)
    phi_arg = torch.clamp(det_b / 2.0, min=-1.0, max=1.0)
    phi = torch.acos(phi_arg) / 3.0
    eig_hi = torch.where(is_iso, q, q + 2.0 * p * torch.cos(phi))
    eig_lo = torch.where(is_iso, q, q + 2.0 * p * torch.cos(phi + 2.0 * np.pi / 3.0))
    eig_mid = torch.where(is_iso, q, 3.0 * q - eig_hi - eig_lo)
    return eig_lo, eig_mid, eig_hi


def _gaussian_kernel1d(sigma, radius, device, dtype):
    import torch

    xs = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(xs * xs) / (2.0 * sigma * sigma))
    k = k / k.sum()
    return k


def _separable_smooth(x, sigma):
    """Gaussian-smooth each channel of x (B, C, D, H, W) separably."""
    import torch
    import torch.nn.functional as F

    radius = 2
    c = x.shape[1]
    k = _gaussian_kernel1d(sigma, radius, x.device, x.dtype)
    for dim in (2, 3, 4):
        shape = [1, 1, 1, 1, 1]
        shape[dim] = k.numel()
        weight = k.view(*shape).repeat(c, 1, 1, 1, 1)
        pad = [0, 0, 0, 0, 0, 0]
        pos = (4 - dim) * 2
        pad[pos] = radius
        pad[pos + 1] = radius
        x = F.conv3d(F.pad(x, pad, mode="replicate"), weight, groups=c)
    return x


def _central_gradients(x):
    """Central differences along D, H, W for x (B, 1, D, H, W)."""
    import torch.nn.functional as F

    grads = []
    for dim in (2, 3, 4):
        pad = [0, 0, 0, 0, 0, 0]
        pos = (4 - dim) * 2
        pad[pos] = 1
        pad[pos + 1] = 1
        xp = F.pad(x, pad, mode="replicate")
        hi = [slice(None)] * 5
        lo = [slice(None)] * 5
        hi[dim] = slice(2, None)
        lo[dim] = slice(None, -2)
        grads.append((xp[tuple(hi)] - xp[tuple(lo)]) * 0.5)
    return grads  # [gz, gy, gx]


def structure_tensor_features_torch(x, sigma=1.0):
    """Torch version of the 7-channel stack. x: (B, 1, D, H, W) float."""
    import torch
    import torch.nn.functional as F

    if x.ndim not in (5,) or x.shape[1] not in (1,):
        raise ValueError("x must have shape (B, 1, D, H, W), got " + str(tuple(x.shape)))
    smoothed = _separable_smooth(x, sigma)
    gz, gy, gx = _central_gradients(smoothed)
    prods = torch.cat(
        [gx * gx, gx * gy, gx * gz, gy * gy, gy * gz, gz * gz], dim=1
    )
    prods = _separable_smooth(prods, sigma)
    lam1, lam2, lam3 = symmetric_eigenvalues_3x3_torch(
        prods[:, 0], prods[:, 1], prods[:, 2],
        prods[:, 3], prods[:, 4], prods[:, 5],
    )
    lam1 = torch.clamp(lam1, min=0.0)
    lam2 = torch.clamp(lam2, min=0.0)
    lam3 = torch.clamp(lam3, min=0.0)
    planarity = (lam2 - lam1) / (lam3 + EPS)
    anisotropy = (lam3 - lam1) / (lam1 + lam2 + lam3 + EPS)
    grad_mag = torch.sqrt(gx * gx + gy * gy + gz * gz)
    lap_kernel = torch.zeros(1, 1, 3, 3, 3, device=x.device, dtype=x.dtype)
    lap_kernel[0, 0, 1, 1, 1] = -6.0
    for idx in ((0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)):
        lap_kernel[0, 0, idx[0], idx[1], idx[2]] = 1.0
    lap = F.conv3d(
        F.pad(smoothed, [1, 1, 1, 1, 1, 1], mode="replicate"), lap_kernel
    )
    z_kernel = torch.full((1, 1, 9, 1, 1), 1.0 / 9.0, device=x.device, dtype=x.dtype)
    z_mean = F.conv3d(F.pad(x, [0, 0, 0, 0, 4, 4], mode="replicate"), z_kernel)
    z_local = x - z_mean
    return torch.cat(
        [x, smoothed, planarity.unsqueeze(1), anisotropy.unsqueeze(1),
         grad_mag, lap, z_local],
        dim=1,
    )
