#!/usr/bin/env python3
"""
Step 2: Download 10-meter Sentinel-2 Level-2A before/after image pairs (256 x 256 px = 2.56 km)
using the public AWS Earth Search STAC API (zero login required).

Key optimizations:
- Uses Cloud-Optimized GeoTIFF (COG) windowed reads via rasterio.warp.reproject so only the
  exact 256x256 pixel patch is fetched over HTTP (~1-2 MB per pair instead of 800 MB per scene).
- Applies Sentinel-2 SCL cloud & shadow masking and builds a late-rainy-season (Sep-Oct)
  median composite for both year_before (Y-1) and year_after (Y+1).
- Also fetches a dry-season (Feb-Mar) composite for the first 10 pairs for Experiment E2
  (mixed-season vs. same-season comparison).
- Saves compressed .npz patches + blind RGB/NDVI/NBR side-by-side PNG previews.
"""

from __future__ import annotations
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Speed up Cloud-Optimized GeoTIFF (COG) windowed HTTP reads on AWS S3
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF,.tiff")
os.environ.setdefault("VSI_CACHE", "TRUE")

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PATCH_DIR = DATA_DIR / "patches"
DRY_DIR = DATA_DIR / "patches_dry"
PREV_DIR = DATA_DIR / "previews"
for d in (PATCH_DIR, DRY_DIR, PREV_DIR):
    d.mkdir(parents=True, exist_ok=True)

STAC_URL = "https://earth-search.aws.element84.com/v1"
BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]
PATCH_PX = 256
RES_M = 10.0
HALF_M = (PATCH_PX * RES_M) / 2.0  # 1280 m each side -> 2560 m total
# SCL classes to mask out: 0=NoData, 1=Saturated, 3=CloudShadow, 8=CloudMed, 9=CloudHigh, 10=Cirrus
BAD_SCL = {0, 1, 3, 8, 9, 10}


def utm_epsg_for_lonlat(lon: float, lat: float) -> str:
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def target_grid(lat: float, lon: float):
    dst_crs = utm_epsg_for_lonlat(lon, lat)
    tf = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    cx, cy = tf.transform(lon, lat)
    minx, miny, maxx, maxy = cx - HALF_M, cy - HALF_M, cx + HALF_M, cy + HALF_M
    dst_transform = from_bounds(minx, miny, maxx, maxy, PATCH_PX, PATCH_PX)
    return dst_crs, dst_transform


def read_band_window(href: str, dst_crs: str, dst_transform, is_scl: bool = False) -> np.ndarray:
    dst = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint16 if is_scl else np.float32)
    resamp = Resampling.nearest if is_scl else Resampling.bilinear
    with rasterio.open(href) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resamp,
        )
    return dst


def fetch_season_composite(
    catalog: Client,
    lat: float,
    lon: float,
    year: int,
    season: str = "wet",
    max_scenes: int = 2,
):
    """Fetch cloud-masked median composite for late rainy season (Sep-Oct) or dry season (Feb-Mar)."""
    dst_crs, dst_transform = target_grid(lat, lon)
    buf = 0.015
    bbox = [lon - buf, lat - buf, lon + buf, lat + buf]

    if season == "wet":
        windows = [f"{year}-09-01/{year}-10-31", f"{year}-08-15/{year}-11-15"]
    else:
        windows = [f"{year}-02-01/{year}-03-31", f"{year}-01-15/{year}-04-15"]

    items = []
    for win in windows:
        search = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=win,
            query={"eo:cloud_cover": {"lt": 55}},
            max_items=12,
        )
        items = list(search.items())
        if len(items) >= 2:
            break

    if not items:
        return None, 0.0, 0

    # Sort clearest first
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100.0))
    chosen = items[:max_scenes]

    stacks = []
    masks = []
    for it in chosen:
        assets = it.assets
        if not all(b in assets for b in BANDS) or "scl" not in assets:
            continue
        try:
            scl = read_band_window(assets["scl"].href, dst_crs, dst_transform, is_scl=True)
            valid = ~np.isin(scl, list(BAD_SCL))
            if valid.mean() < 0.25:
                continue
            band_arrs = []
            for b in BANDS:
                arr = read_band_window(assets[b].href, dst_crs, dst_transform, is_scl=False)
                # Sentinel-2 L2A DN -> reflectance [0, 1]
                # Handle post-2022 processing baseline 04.00 (+1000 offset) gently via clip
                arr = np.clip(arr / 10000.0, 0.0, 1.0)
                band_arrs.append(arr)
            img = np.stack(band_arrs, axis=0)  # (6, H, W)
            # Also mark zero-reflectance nodata pixels invalid
            valid = valid & (img.sum(axis=0) > 0.01)
            stacks.append(img)
            masks.append(valid)
        except Exception:
            continue

    if not stacks:
        return None, 0.0, 0

    arr_stack = np.stack(stacks, axis=0)  # (N, 6, H, W)
    mask_stack = np.stack(masks, axis=0)  # (N, H, W)
    # Apply mask as NaN then nanmedian
    masked = np.where(mask_stack[:, None, :, :], arr_stack, np.nan)
    with np.errstate(all="ignore"):
        comp = np.nanmedian(masked, axis=0).astype(np.float32)

    valid_any = np.any(mask_stack, axis=0)
    valid_pct = float(valid_any.mean())
    # Fill rare residual NaNs with per-band median
    for c in range(6):
        med = float(np.nanmedian(comp[c])) if np.isfinite(comp[c]).any() else 0.0
        comp[c] = np.where(np.isfinite(comp[c]), comp[c], med)

    return comp, valid_pct, len(stacks)


def save_preview_png(before: np.ndarray, after: np.ndarray, out_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def to_rgb(x):
        rgb = np.stack([x[2], x[1], x[0]], axis=-1)
        p2, p98 = np.percentile(rgb, 2), np.percentile(rgb, 98)
        return np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0.0, 1.0)

    def ndvi(x):
        return (x[3] - x[2]) / (x[3] + x[2] + 1e-6)

    def nbr(x):
        return (x[3] - x[5]) / (x[3] + x[5] + 1e-6)

    d_ndvi = ndvi(after) - ndvi(before)
    d_nbr = nbr(after) - nbr(before)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), dpi=130)
    axes[0].imshow(to_rgb(before))
    axes[0].set_title("Date 1 (Before)", fontsize=9)
    axes[1].imshow(to_rgb(after))
    axes[1].set_title("Date 2 (After)", fontsize=9)
    axes[2].imshow(d_ndvi, cmap="RdYlGn", vmin=-0.35, vmax=0.35)
    axes[2].set_title("ΔNDVI (Red = loss)", fontsize=9)
    axes[3].imshow(d_nbr, cmap="RdBu", vmin=-0.35, vmax=0.35)
    axes[3].set_title("ΔNBR (Red = burn/bare)", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def process_one_pair(row: dict, blind_id: str, fetch_dry: bool = False) -> dict:
    pid = row["pair_id"]
    out_npz = PATCH_DIR / f"{pid}.npz"
    if out_npz.exists():
        return {"pair_id": pid, "status": "cached"}

    lat, lon = float(row["lat"]), float(row["lon"])
    yb, ya = int(row["year_before"]), int(row["year_after"])

    b_img = a_img = None
    b_val = a_val = 0.0
    b_n = a_n = 0
    for attempt in range(3):
        try:
            catalog = Client.open(STAC_URL)
            b_img, b_val, b_n = fetch_season_composite(catalog, lat, lon, yb, season="wet")
            a_img, a_val, a_n = fetch_season_composite(catalog, lat, lon, ya, season="wet")
            if b_img is not None and a_img is not None:
                break
        except Exception:
            time.sleep(2 * (attempt + 1))

    if b_img is None or a_img is None:
        return {"pair_id": pid, "status": "failed", "b_n": b_n, "a_n": a_n}

    np.savez_compressed(
        out_npz,
        before=b_img,
        after=a_img,
        valid_before=np.float32(b_val),
        valid_after=np.float32(a_val),
        lat=np.float64(lat),
        lon=np.float64(lon),
        year_before=np.int32(yb),
        year_after=np.int32(ya),
    )

    save_preview_png(
        b_img, a_img, PREV_DIR / f"{blind_id}.png",
        f"{blind_id}  ({yb} Sep-Oct -> {ya} Sep-Oct)  valid={min(b_val, a_val)*100:.0f}%"
    )

    if fetch_dry:
        dry_npz = DRY_DIR / f"{pid}_dry.npz"
        if not dry_npz.exists():
            d_img, d_val, d_n = fetch_season_composite(catalog, lat, lon, ya, season="dry")
            if d_img is not None:
                np.savez_compressed(dry_npz, dry_after=d_img, valid_dry=np.float32(d_val))

    return {
        "pair_id": pid,
        "status": "ok",
        "valid_before": round(b_val, 3),
        "valid_after": round(a_val, 3),
        "n_before": b_n,
        "n_after": a_n,
    }


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    master = pd.read_csv(DATA_DIR / "pairs_master.csv")
    blind = pd.read_csv(DATA_DIR / "pairs_blind.csv")
    blind_map = dict(zip(blind["pair_id"], blind["blind_id"]))

    if limit:
        master = master.head(limit)

    print(f"Downloading 10m Sentinel-2 L2A composites for {len(master)} pairs via AWS Earth Search...")
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(process_one_pair, row.to_dict(), blind_map[row["pair_id"]], idx < 10): row["pair_id"]
            for idx, (_, row) in enumerate(master.iterrows())
        }
        done = 0
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            results.append(res)
            if done % 5 == 0 or done == len(master) or res["status"] == "failed":
                print(f"  [{done:2d}/{len(master)}] {res['pair_id']} -> {res['status']}  ({time.time()-t0:.1f}s)", flush=True)

    df_res = pd.DataFrame(results)
    df_res.to_csv(DATA_DIR / "download_log.csv", index=False)
    ok_n = int(df_res["status"].isin(["ok", "cached"]).sum())
    print(f"\nDONE in {time.time()-t0:.1f}s: {ok_n}/{len(master)} pairs ready in {PATCH_DIR}")


if __name__ == "__main__":
    main()
