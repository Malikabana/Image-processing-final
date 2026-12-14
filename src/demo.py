"""Live-demo CLI for change detection.

Usage:
    python src/demo.py PATH_TO_PAIR.npz --method cva --threshold auto
    python src/demo.py PATH_TO_PAIR.npz --method pca --block 5 --components 4
    python src/demo.py PATH_TO_PAIR.npz --method siamese --model results/fcsiamdiff_ndvi_c1.pt --threshold 0.5

Produces a side-by-side figure saved as figures/demo_out.png and prints the
vegetation-loss percentage and mean NDVI drop.

Tweak these parameters live:
    --threshold   : raise to shrink detections, lower to grow
    --morph       : morphology disk radius (0 to disable)
    --block       : PCA block size
    --components  : PCA components kept
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.filters import threshold_otsu
from skimage.morphology import closing, disk, opening
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

EPS = 1e-6
BAND_B, BAND_G, BAND_R, BAND_NIR, BAND_SWIR1, BAND_SWIR2 = range(6)


def ndvi(bands):
    return (bands[BAND_NIR] - bands[BAND_R]) / (bands[BAND_NIR] + bands[BAND_R] + EPS)


def to_rgb(bands, gain=3.0):
    rgb = np.stack([bands[2], bands[1], bands[0]], axis=-1)
    return np.clip(rgb * gain, 0, 1)


def predict_cva(before, after, threshold, morph):
    mag = np.sqrt(((after.astype(np.float32) - before.astype(np.float32)) ** 2).sum(axis=0))
    thr = threshold_otsu(mag) if threshold == "auto" else float(threshold)
    mask = mag > thr
    if morph > 0:
        mask = opening(mask, disk(morph))
        mask = closing(mask, disk(morph))
    return mask.astype(np.uint8), float(thr)


def predict_pca(before, after, block, components, morph):
    diff = after.astype(np.float32) - before.astype(np.float32)
    C, H, W = diff.shape
    pad = block // 2
    dp = np.pad(diff, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    X = (np.lib.stride_tricks.sliding_window_view(dp, (block, block), axis=(1, 2))
         .transpose(1, 2, 0, 3, 4).reshape(H * W, -1))
    red = PCA(n_components=min(components, X.shape[1]), random_state=42).fit_transform(X)
    km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(red)
    changed = int(np.argmax(np.linalg.norm(km.cluster_centers_, axis=1)))
    mask = (km.labels_ == changed).reshape(H, W).astype(np.uint8)
    if morph > 0:
        mask = closing(mask, disk(morph))
    return mask


def predict_siamese(before, after, model_path, threshold, morph):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")

    class Conv(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.n = nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
            )
        def forward(self, x): return self.n(x)

    class FCSD(nn.Module):
        def __init__(self, c=6, b=16):
            super().__init__()
            self.e1, self.e2, self.e3, self.e4 = Conv(c, b), Conv(b, b * 2), Conv(b * 2, b * 4), Conv(b * 4, b * 8)
            self.p = nn.MaxPool2d(2)
            self.u3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2); self.d3 = Conv(b * 8, b * 4)
            self.u2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2); self.d2 = Conv(b * 4, b * 2)
            self.u1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2);     self.d1 = Conv(b * 2, b)
            self.h = nn.Conv2d(b, 1, 1)
        def enc(self, x):
            s1 = self.e1(x); s2 = self.e2(self.p(s1))
            s3 = self.e3(self.p(s2)); s4 = self.e4(self.p(s3))
            return s1, s2, s3, s4
        def forward(self, x1, x2):
            a1, a2, a3, a4 = self.enc(x1); b1, b2, b3, b4 = self.enc(x2)
            x = F.relu(self.u3(torch.abs(a4 - b4)))
            x = self.d3(torch.cat([x, torch.abs(a3 - b3)], 1))
            x = F.relu(self.u2(x))
            x = self.d2(torch.cat([x, torch.abs(a2 - b2)], 1))
            x = F.relu(self.u1(x))
            x = self.d1(torch.cat([x, torch.abs(a1 - b1)], 1))
            return self.h(x)

    m = FCSD().to(DEVICE)
    m.load_state_dict(torch.load(model_path, map_location=DEVICE))
    m.eval()
    with torch.no_grad():
        b = torch.from_numpy(before).float().unsqueeze(0).to(DEVICE)
        a = torch.from_numpy(after).float().unsqueeze(0).to(DEVICE)
        probs = torch.sigmoid(m(b, a)).squeeze().cpu().numpy()
    mask = (probs > float(threshold)).astype(np.uint8)
    if morph > 0:
        mask = closing(mask, disk(morph))
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pair", help="path to a PAIR_XXX.npz file")
    ap.add_argument("--method", choices=["cva", "pca", "siamese"], default="cva")
    ap.add_argument("--threshold", default="auto",
                    help="cva/siamese threshold (float or 'auto' for cva)")
    ap.add_argument("--morph", type=int, default=2, help="morphology disk radius")
    ap.add_argument("--block", type=int, default=5, help="pca block size")
    ap.add_argument("--components", type=int, default=4, help="pca components")
    ap.add_argument("--model", default="results/fcsiamdiff_ndvi_c1.pt",
                    help="siamese model checkpoint")
    ap.add_argument("--out", default="figures/demo_out.png")
    args = ap.parse_args()

    d = np.load(args.pair)
    before, after = d["before"], d["after"]

    if args.method == "cva":
        mask, thr = predict_cva(before, after, args.threshold, args.morph)
        info = f"CVA+Otsu  threshold={thr:.3f}  morph={args.morph}"
    elif args.method == "pca":
        mask = predict_pca(before, after, args.block, args.components, args.morph)
        info = f"PCA+kmeans  block={args.block}  components={args.components}  morph={args.morph}"
    else:
        mask = predict_siamese(before, after, args.model, args.threshold, args.morph)
        info = f"Siamese  threshold={args.threshold}  morph={args.morph}"

    ndvi_drop = ndvi(before) - ndvi(after)
    vegloss_pct = 100 * mask.mean()
    mean_drop = float(ndvi_drop.mean())

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(to_rgb(before));          axes[0].set_title("before");                 axes[0].axis("off")
    axes[1].imshow(to_rgb(after));           axes[1].set_title("after");                  axes[1].axis("off")
    axes[2].imshow(ndvi_drop, cmap="RdYlGn_r", vmin=-0.4, vmax=0.4)
    axes[2].set_title(f"NDVI drop (mean {mean_drop:.3f})"); axes[2].axis("off")
    axes[3].imshow(mask, cmap="gray")
    axes[3].set_title(f"predicted change ({vegloss_pct:.1f}%)"); axes[3].axis("off")
    fig.suptitle(info)
    plt.tight_layout()
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"{info}  |  vegloss={vegloss_pct:.1f}%  mean NDVI drop={mean_drop:+.3f}")
    print(f"figure saved to {args.out}")


if __name__ == "__main__":
    main()
