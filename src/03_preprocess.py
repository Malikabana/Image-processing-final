#!/usr/bin/env python3
"""
Step 3: Image-Processing Baseline (Section 6 of Proposal).
Implements all 5 preprocessing steps with modular toggles for Ablation Experiment E1:
  1. Same-season pairing (Sep-Oct median composites)
  2. Cloud & shadow masking (Sentinel-2 SCL)
  3. Radiometric normalization (Pseudo-Invariant Feature linear matching of Date 2 -> Date 1)
  4. Spectral indices (NDVI for crops, NBR for burned/bare land, and their differences)
  5. Frequency-domain texture (local 2D FFT spectral anisotropy + 8-filter Gabor bank)

Also generates before/after visual figures for the report when run as a script.
"""

from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import gabor_kernel
from scipy.ndimage import convolve

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PATCH_DIR = DATA_DIR / "patches"
DRY_DIR = DATA_DIR / "patches_dry"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Step 3: Radiometric normalization (PIF regression: Date 2 -> Date 1)
# ---------------------------------------------------------------------------
def radiometric_normalize(before: np.ndarray, after: np.ndarray, pif_quantile: float = 0.35) -> np.ndarray:
    """
    Relative radiometric normalization of Date 2 ('after') to Date 1 ('before')
    using Pseudo-Invariant Features (PIFs): the lowest-change pixels (rock, bare soil,
    unchanged cover) fit a per-band linear gain/offset to remove sun-angle & dust shift.
    """
    diff_mag = np.linalg.norm(after - before, axis=0)
    thresh = np.quantile(diff_mag, pif_quantile)
    pif = diff_mag <= thresh
    if pif.sum() < 200:
        pif = np.ones_like(diff_mag, dtype=bool)

    normed = np.empty_like(after, dtype=np.float32)
    for c in range(before.shape[0]):
        x = after[c][pif]
        y = before[c][pif]
        sx, sy = float(np.std(x)), float(np.std(y))
        mx, my = float(np.mean(x)), float(np.mean(y))
        if sx > 1e-5:
            gain = np.clip(sy / sx, 0.5, 2.0)
            offset = my - gain * mx
            normed[c] = np.clip(gain * after[c] + offset, 0.0, 1.0)
        else:
            normed[c] = after[c]
    return normed


# ---------------------------------------------------------------------------
# Step 4: Spectral indices (NDVI, NBR)
# ---------------------------------------------------------------------------
def compute_ndvi(img: np.ndarray) -> np.ndarray:
    """NDVI = (NIR - Red) / (NIR + Red). Bands: [B, G, R, NIR, SWIR1, SWIR2]."""
    return ((img[3] - img[2]) / (img[3] + img[2] + 1e-6)).astype(np.float32)


def compute_nbr(img: np.ndarray) -> np.ndarray:
    """NBR = (NIR - SWIR2) / (NIR + SWIR2) for burned & bare land."""
    return ((img[3] - img[5]) / (img[3] + img[5] + 1e-6)).astype(np.float32)


# ---------------------------------------------------------------------------
# Step 5: Frequency-domain texture (Local 2D FFT + Gabor filter bank)
# ---------------------------------------------------------------------------
_GABOR_KERNELS = None


def _get_gabor_kernels():
    global _GABOR_KERNELS
    if _GABOR_KERNELS is None:
        kernels = []
        for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            for freq in (0.12, 0.25):
                k = np.real(gabor_kernel(freq, theta=theta, sigma_x=2.0, sigma_y=2.0)).astype(np.float32)
                k -= k.mean()
                kernels.append(k)
        _GABOR_KERNELS = kernels
    return _GABOR_KERNELS


def gabor_texture_energy(gray: np.ndarray) -> np.ndarray:
    """Mean Gabor filter bank response energy across 4 orientations x 2 frequencies."""
    acc = np.zeros_like(gray, dtype=np.float32)
    for k in _get_gabor_kernels():
        resp = cv2.filter2D(gray, cv2.CV_32F, k)
        acc += np.abs(resp)
    return (acc / len(_get_gabor_kernels())).astype(np.float32)


def local_fft_anisotropy(gray: np.ndarray, win: int = 32, stride: int = 16) -> np.ndarray:
    """
    Sliding-window 2D FFT power-spectrum feature:
    Measures ratio of high-frequency structured peak energy to total non-DC energy.
    Farmed fields with regular rows/edges produce distinct oriented FFT peaks;
    abandoned/natural scrub produces a flatter, more isotropic spectrum.
    """
    H, W = gray.shape
    out = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    hann = np.outer(np.hanning(win), np.hanning(win)).astype(np.float32)

    yy, xx = np.ogrid[:win, :win]
    cy, cx = win // 2, win // 2
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mid_ring = (rad >= 3) & (rad <= win // 2 - 2)

    for y in range(0, H - win + 1, stride):
        for x in range(0, W - win + 1, stride):
            patch = gray[y : y + win, x : x + win]
            patch = (patch - patch.mean()) * hann
            mag = np.abs(np.fft.fftshift(np.fft.fft2(patch))) ** 2
            ring = mag[mid_ring]
            # Peakiness (max / mean in mid-frequency ring) captures periodic row structure
            score = float(np.percentile(ring, 95) / (np.mean(ring) + 1e-8)) if ring.size else 0.0
            out[y : y + win, x : x + win] += score
            cnt[y : y + win, x : x + win] += 1.0

    cnt = np.maximum(cnt, 1.0)
    feat = out / cnt
    # Normalize smoothly to [0, 1] range
    return np.clip(feat / 10.0, 0.0, 1.0).astype(np.float32)


def compute_texture_features(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (gabor_energy, fft_peakiness) on the NIR+Red luminance channel."""
    gray = (0.5 * img[3] + 0.5 * img[2]).astype(np.float32)
    return gabor_texture_energy(gray), local_fft_anisotropy(gray)


# ---------------------------------------------------------------------------
# Unified preprocessing pipeline (with ablation toggles for E1, E3, E5)
# ---------------------------------------------------------------------------
def build_feature_stack(
    before: np.ndarray,
    after: np.ndarray,
    use_rad_norm: bool = True,
    use_indices: bool = True,
    use_texture: bool = True,
) -> dict[str, np.ndarray]:
    """
    Returns aligned preprocessed tensors for both classical methods (A, B) and Siamese U-Net (C1, C2).
    """
    a_proc = radiometric_normalize(before, after) if use_rad_norm else after.copy()

    feats_b = [before]
    feats_a = [a_proc]

    ndvi_b, ndvi_a = compute_ndvi(before), compute_ndvi(a_proc)
    nbr_b, nbr_a = compute_nbr(before), compute_nbr(a_proc)
    if use_indices:
        feats_b.extend([ndvi_b[None], nbr_b[None]])
        feats_a.extend([ndvi_a[None], nbr_a[None]])

    if use_texture:
        gab_b, fft_b = compute_texture_features(before)
        gab_a, fft_a = compute_texture_features(a_proc)
        feats_b.extend([gab_b[None], fft_b[None]])
        feats_a.extend([gab_a[None], fft_a[None]])
    else:
        gab_b = gab_a = fft_b = fft_a = None

    fb = np.concatenate(feats_b, axis=0).astype(np.float32)
    fa = np.concatenate(feats_a, axis=0).astype(np.float32)

    return {
        "before": fb,
        "after": fa,
        "diff": (fa - fb).astype(np.float32),
        "after_norm": a_proc,
        "d_ndvi": (ndvi_a - ndvi_b).astype(np.float32),
        "d_nbr": (nbr_a - nbr_b).astype(np.float32),
        "gabor_diff": None if gab_a is None else np.abs(gab_a - gab_b).astype(np.float32),
        "fft_diff": None if fft_a is None else np.abs(fft_a - fft_b).astype(np.float32),
    }


def generate_preprocessing_figures():
    """Produce before/after figures for Section 6 of the report using real downloaded patches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(PATCH_DIR.glob("*.npz"))
    if not files:
        print("No patches found yet; run 02_download_sentinel2.py first.")
        return

    sample = np.load(files[0])
    b, a = sample["before"], sample["after"]
    out = build_feature_stack(b, a, use_rad_norm=True, use_indices=True, use_texture=True)

    # Fig 2: Radiometric normalization histogram before vs after
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160)
    axes[0].hist(b[3].ravel(), bins=60, alpha=0.55, label="Date 1 (Before)", color="#2563eb", density=True)
    axes[0].hist(a[3].ravel(), bins=60, alpha=0.55, label="Date 2 (Raw)", color="#dc2626", density=True)
    axes[0].set_title("Before Radiometric Normalization (NIR)")
    axes[0].set_xlabel("Reflectance")
    axes[0].legend(fontsize=8)

    axes[1].hist(b[3].ravel(), bins=60, alpha=0.55, label="Date 1 (Before)", color="#2563eb", density=True)
    axes[1].hist(out["after_norm"][3].ravel(), bins=60, alpha=0.55, label="Date 2 (PIF Normalized)", color="#0d9488", density=True)
    axes[1].set_title("After PIF Radiometric Normalization (NIR)")
    axes[1].set_xlabel("Reflectance")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig02_radiometric_norm.png", dpi=160)
    plt.close(fig)

    # Fig 3: Frequency-domain texture (2D FFT spectrum + Gabor energy difference)
    gray_b = 0.5 * b[3] + 0.5 * b[2]
    gray_a = 0.5 * out["after_norm"][3] + 0.5 * out["after_norm"][2]
    spec_b = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray_b - gray_b.mean()))))
    spec_a = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray_a - gray_a.mean()))))

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), dpi=160)
    axes[0].imshow(spec_b, cmap="magma")
    axes[0].set_title("Date 1: 2D FFT Log-Spectrum", fontsize=9)
    axes[1].imshow(spec_a, cmap="magma")
    axes[1].set_title("Date 2: 2D FFT Log-Spectrum", fontsize=9)
    axes[2].imshow(out["gabor_diff"], cmap="inferno")
    axes[2].set_title("|Δ Gabor Texture Energy|", fontsize=9)
    axes[3].imshow(out["fft_diff"], cmap="viridis")
    axes[3].set_title("|Δ Local 2D FFT Anisotropy|", fontsize=9)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig03_fft_gabor_texture.png", dpi=160)
    plt.close(fig)
    print(f"Saved preprocessing figures in {FIG_DIR}")


if __name__ == "__main__":
    generate_preprocessing_figures()
