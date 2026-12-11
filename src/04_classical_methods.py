#!/usr/bin/env python3
"""
Step 4: Classical Change Detection Methods (A & B) and Full Evaluation Metrics (Section 7).

Methods:
  A. Change Vector Analysis (CVA) + Otsu automatic threshold + morphological opening/closing
  B. PCA on local difference blocks + 2-cluster k-means (Celik, 2009)

Metrics (excluding Uncertain pixels where gt == 2):
  - Dice (F1), IoU, Precision, Recall
  - False-Change Rate (FPR on unchanged pixels)
  - HD95: 95th-percentile Hausdorff distance in meters (10 m/pixel)
"""

from __future__ import annotations
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.filters import threshold_otsu
from skimage.morphology import binary_closing, binary_opening, disk
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------------
# Method A: Change Vector Analysis + Otsu + Morphology
# ---------------------------------------------------------------------------
def predict_cva_otsu(diff_stack: np.ndarray, min_mag_floor: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """
    diff_stack: (C, H, W) float32 feature difference (Date 2 - Date 1).
    Returns: (binary_mask [H, W] uint8 {0,1}, continuous_score [H, W] float32).
    """
    # Standardize each channel gently so bands, indices, and texture contribute cleanly
    C, H, W = diff_stack.shape
    scaled = np.zeros_like(diff_stack, dtype=np.float32)
    for c in range(C):
        ch = diff_stack[c]
        s = float(np.std(ch))
        scaled[c] = ch / (s + 1e-6) if s > 1e-4 else ch

    mag = np.linalg.norm(diff_stack, axis=0).astype(np.float32)
    score = np.linalg.norm(scaled, axis=0).astype(np.float32)

    if float(score.max() - score.min()) < 1e-6:
        return np.zeros((H, W), dtype=np.uint8), score

    t_otsu = float(threshold_otsu(score))
    # Require both Otsu exceedance and a minimal physical reflectance change floor
    raw_mask = (score >= t_otsu) & (mag >= min_mag_floor)
    # Morphological opening (remove isolated speckle) then closing (fill small holes)
    clean = binary_opening(raw_mask, disk(1))
    clean = binary_closing(clean, disk(2))
    return clean.astype(np.uint8), score


# ---------------------------------------------------------------------------
# Method B: PCA on Local Difference Blocks + k-means (Celik, 2009)
# ---------------------------------------------------------------------------
def predict_pca_kmeans(
    diff_stack: np.ndarray,
    block_size: int = 4,
    n_components: int = 6,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Following Celik (2009):
    Partition difference image into h x h local blocks -> PCA -> 2-cluster k-means.
    Cluster with higher mean absolute change magnitude is assigned to 'Changed'.
    """
    C, H, W = diff_stack.shape
    mag = np.linalg.norm(diff_stack, axis=0).astype(np.float32)

    # Pad to multiple of block_size if needed
    pad_h = (block_size - H % block_size) % block_size
    pad_w = (block_size - W % block_size) % block_size
    if pad_h or pad_w:
        arr = np.pad(diff_stack, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    else:
        arr = diff_stack

    _, Hp, Wp = arr.shape
    bh, bw = Hp // block_size, Wp // block_size

    # Reshape into (bh*bw, C * block_size * block_size)
    blocks = (
        arr.reshape(C, bh, block_size, bw, block_size)
        .transpose(1, 3, 0, 2, 4)
        .reshape(bh * bw, C * block_size * block_size)
    )
    # Standardize features
    blocks = (blocks - blocks.mean(axis=0, keepdims=True)) / (blocks.std(axis=0, keepdims=True) + 1e-6)

    n_comp = min(n_components, blocks.shape[0], blocks.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    Z = pca.fit_transform(blocks)

    km = KMeans(n_clusters=2, n_init=10, random_state=seed)
    labels = km.fit_predict(Z)

    # Map block labels back to pixel grid
    label_grid = labels.reshape(bh, bw)
    mask_up = np.repeat(np.repeat(label_grid, block_size, axis=0), block_size, axis=1)[:H, :W]

    # Identify which cluster corresponds to higher mean change magnitude
    m0 = float(mag[mask_up == 0].mean()) if (mask_up == 0).any() else 0.0
    m1 = float(mag[mask_up == 1].mean()) if (mask_up == 1).any() else 0.0
    changed_cluster = 1 if m1 >= m0 else 0
    mask = (mask_up == changed_cluster).astype(np.uint8)

    # Clean isolated single-block noise slightly
    mask = binary_opening(mask.astype(bool), disk(1)).astype(np.uint8)
    return mask, mag


# ---------------------------------------------------------------------------
# Evaluation Metrics (Section 7: Dice, IoU, Precision, Recall, HD95, FCR)
# ---------------------------------------------------------------------------
def compute_hd95_meters(pred: np.ndarray, gt: np.ndarray, pixel_size_m: float = 10.0) -> float:
    """95th-percentile symmetric Hausdorff distance between binary masks, in meters."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        # Max diagonal penalty when one mask is empty and the other is non-empty
        return float(np.hypot(*p.shape) * pixel_size_m)

    dt_p = distance_transform_edt(~p)
    dt_g = distance_transform_edt(~g)
    d_p_to_g = dt_g[p]
    d_g_to_p = dt_p[g]
    all_d = np.concatenate([d_p_to_g, d_g_to_p])
    return float(np.percentile(all_d, 95) * pixel_size_m)


def evaluate_mask(pred: np.ndarray, gt: np.ndarray, pixel_size_m: float = 10.0) -> dict[str, float]:
    """
    Evaluate binary pred {0,1} against 3-class reference mask gt {0=unchanged, 1=changed, 2=uncertain}.
    Uncertain pixels (gt == 2) are strictly excluded from scoring.
    """
    valid = gt != 2
    p = (pred[valid] > 0).astype(np.uint8)
    g = (gt[valid] == 1).astype(np.uint8)

    tp = int(((p == 1) & (g == 1)).sum())
    fp = int(((p == 1) & (g == 0)).sum())
    fn = int(((p == 0) & (g == 1)).sum())
    tn = int(((p == 0) & (g == 0)).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    fcr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    p_clean = np.where(valid, pred > 0, False)
    g_clean = np.where(valid, gt == 1, False)
    hd95 = compute_hd95_meters(p_clean, g_clean, pixel_size_m=pixel_size_m)

    return {
        "dice": round(float(dice), 4),
        "iou": round(float(iou), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "fcr": round(float(fcr), 4),
        "hd95_m": round(float(hd95), 1),
        "changed_pct_pred": round(float(p.mean() * 100.0), 3),
        "changed_pct_gt": round(float(g.mean() * 100.0), 3),
    }
