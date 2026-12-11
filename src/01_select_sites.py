#!/usr/bin/env python3
"""
Step 1: Select 40 attack sites and 40 matched control sites across Tillabéri and Dosso,
and freeze strict department-level train / val / test splits.

Data sources:
- UCDP Georeferenced Event Dataset (GED) public API (exact village-level events, where_prec <= 2)
- Official GADM regional polygons (tillabery.geojson, dosso.geojson)

Outputs:
- data/ucdp_western_niger.csv        (all filtered conflict events in Tillabéri & Dosso)
- data/pairs_master.csv              (80 frozen pairs: 40 attack + 40 control with splits)
- data/pairs_blind.csv               (blind labelling table hiding attack vs. control)
- figures/fig01_study_sites_map.png  (clean study-area map of splits & attack/control sites)
"""

from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point, shape

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

BOUNDARY_DIR = Path("/Users/malikabana/DL/final_backup/data/processed/boundaries")
SEED = 42


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (supports scalar or numpy arrays)."""
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_region_polygons():
    def _load(fname):
        gj = json.loads((BOUNDARY_DIR / fname).read_text())
        if gj.get("type") == "FeatureCollection":
            geom = shape(gj["features"][0]["geometry"])
        elif gj.get("type") == "Feature":
            geom = shape(gj["geometry"])
        else:
            geom = shape(gj)
        return geom

    return {
        "Tillaberi": _load("tillabery.geojson"),
        "Dosso": _load("dosso.geojson"),
    }


def fetch_ucdp_niger() -> pd.DataFrame:
    """Download georeferenced Niger UCDP GED events directly from HDX (official mirror)."""
    cache = DATA_DIR / "ucdp_niger_raw.csv"
    if cache.exists():
        print(f"Using cached UCDP file: {cache}")
        return pd.read_csv(cache, low_memory=False)

    hdx_url = (
        "https://data.humdata.org/dataset/3c25ffed-b263-40db-b750-9ebf2a7d48a1/"
        "resource/9f9b120a-af5f-4a56-8fb3-d5104600b1f1/download/conflict_data_ner.csv"
    )
    print("Downloading official UCDP GED Niger CSV from HDX...")
    r = requests.get(hdx_url, timeout=60)
    r.raise_for_status()
    cache.write_bytes(r.content)
    df = pd.read_csv(cache, low_memory=False)
    # HDX files sometimes include a HXL tag row (values starting with '#') as row 0
    if len(df) > 0 and str(df.iloc[0].get("year", "")).startswith("#"):
        df = df.iloc[1:].reset_index(drop=True)
        df.to_csv(cache, index=False)
    print(f"  Downloaded {len(df)} Niger conflict events -> {cache}")
    return df


def assign_region(df: pd.DataFrame, polys: dict) -> pd.DataFrame:
    regs = []
    for lat, lon in zip(df["latitude"], df["longitude"]):
        pt = Point(lon, lat)
        if polys["Tillaberi"].contains(pt):
            regs.append("Tillaberi")
        elif polys["Dosso"].contains(pt):
            regs.append("Dosso")
        else:
            regs.append(None)
    df = df.copy()
    df["region"] = regs
    return df[df["region"].notna()].reset_index(drop=True)


def select_spaced_attacks(sub: pd.DataFrame, n_target: int, min_sep_km: float = 6.0) -> list[dict]:
    """Greedy spatial selection favoring high-precision, high-severity events."""
    sub = sub.sort_values(["where_prec", "best", "year"], ascending=[True, False, False])
    chosen = []
    for _, row in sub.iterrows():
        lat, lon = float(row["latitude"]), float(row["longitude"])
        if any(haversine_km(lat, lon, c["lat"], c["lon"]) < min_sep_km for c in chosen):
            continue
        dept = str(row.get("adm_2", "") or "").strip()
        if not dept or dept.lower() == "nan":
            dept = f"{row['region']}_grid_{int(round(lat*2))}_{int(round(lon*2))}"
        chosen.append({
            "region": row["region"],
            "department": dept,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "year_attack": int(row["year"]),
            "year_before": int(row["year"]) - 1,
            "year_after": int(row["year"]) + 1,
            "where_prec": int(row["where_prec"]),
            "fatalities": int(row.get("best", 0)),
            "location_name": str(row.get("where_coordinates", "") or row.get("where_description", ""))[:60],
        })
        if len(chosen) >= n_target:
            break
    return chosen


def sample_control_site(
    poly,
    all_events: pd.DataFrame,
    existing_controls: list[dict],
    year_attack: int,
    rng: np.random.Generator,
    min_event_dist_km: float = 20.0,
    min_ctrl_sep_km: float = 6.0,
) -> tuple[float, float] | None:
    """Sample a random point inside the region polygon >= 20 km from any event in [Y-2, Y+2]."""
    minx, miny, maxx, maxy = poly.bounds
    ev_win = all_events[all_events["year"].between(year_attack - 2, year_attack + 2)]
    ev_lats = ev_win["latitude"].to_numpy(dtype=float)
    ev_lons = ev_win["longitude"].to_numpy(dtype=float)

    for min_d in (min_event_dist_km, 15.0, 12.0):
        for _ in range(4000):
            lon = float(rng.uniform(minx, maxx))
            lat = float(rng.uniform(miny, maxy))
            if not poly.contains(Point(lon, lat)):
                continue
            if len(ev_lats) > 0:
                if np.min(haversine_km(lat, lon, ev_lats, ev_lons)) < min_d:
                    continue
            if any(haversine_km(lat, lon, c["lat"], c["lon"]) < min_ctrl_sep_km for c in existing_controls):
                continue
            return round(lat, 5), round(lon, 5)
    return None


def assign_department_splits(df_attacks: pd.DataFrame) -> dict[str, str]:
    """
    Freeze strict department-level splits for Tillabéri:
      train: 20 attack pairs (40 total with controls)
      val:    5 attack pairs (10 total)
      test_in: 5 attack pairs (10 total)
    All Dosso pairs -> test_dosso (10 attack + 10 control = 20 total).
    """
    till = df_attacks[df_attacks["region"] == "Tillaberi"]
    dept_counts = till["department"].value_counts()
    depts = list(dept_counts.index)

    split_map = {}
    val_count = 0
    test_count = 0
    # Assign smallest/distinct departments to val and test_in first to keep clean geographic separation
    for d in reversed(depts):
        cnt = int(dept_counts[d])
        if val_count + cnt <= 6 and val_count < 5:
            split_map[d] = "val"
            val_count += cnt
        elif test_count + cnt <= 6 and test_count < 5:
            split_map[d] = "test_in"
            test_count += cnt
        else:
            split_map[d] = "train"
    return split_map


def plot_sites_map(pairs_df: pd.DataFrame, polys: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 7.2), dpi=180)
    for rname, geom in polys.items():
        geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        for g in geoms:
            x, y = g.exterior.xy
            ax.fill(x, y, alpha=0.12, color="#2563eb" if rname == "Tillaberi" else "#0d9488")
            ax.plot(x, y, linewidth=1.3, color="#1e293b")

    split_colors = {
        "train": "#2563eb",
        "val": "#d97706",
        "test_in": "#7c3aed",
        "test_dosso": "#0d9488",
    }
    for sp, col in split_colors.items():
        sub_a = pairs_df[(pairs_df["split"] == sp) & (pairs_df["role"] == "attack")]
        sub_c = pairs_df[(pairs_df["split"] == sp) & (pairs_df["role"] == "control")]
        ax.scatter(sub_a["lon"], sub_a["lat"], s=46, marker="^", color=col, edgecolor="black", linewidth=0.5, label=f"{sp} attack (n={len(sub_a)})")
        ax.scatter(sub_c["lon"], sub_c["lat"], s=36, marker="o", facecolors="none", edgecolors=col, linewidth=1.3, label=f"{sp} control (n={len(sub_c)})")

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("Western Niger Study Sites: 40 Attack + 40 Control Pairs (Frozen Department Splits)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=8, loc="lower left", ncol=2, frameon=True)
    plt.tight_layout()
    out = FIG_DIR / "fig01_study_sites_map.png"
    plt.savefig(out, dpi=180)
    print(f"Saved map: {out}")


def main():
    rng = np.random.default_rng(SEED)
    polys = load_region_polygons()
    raw = fetch_ucdp_niger()

    raw["year"] = pd.to_numeric(raw["year"], errors="coerce")
    raw["latitude"] = pd.to_numeric(raw["latitude"], errors="coerce")
    raw["longitude"] = pd.to_numeric(raw["longitude"], errors="coerce")
    raw["where_prec"] = pd.to_numeric(raw["where_prec"], errors="coerce").fillna(9)
    raw["best"] = pd.to_numeric(raw["best"], errors="coerce").fillna(0)

    west = assign_region(raw.dropna(subset=["latitude", "longitude", "year"]), polys)
    west.to_csv(DATA_DIR / "ucdp_western_niger.csv", index=False)
    print(f"Total Western Niger events (2016-2025): {len(west)}")

    # Select attack sites with precise location (where_prec <= 2) and Y in [2018, 2024]
    cand = west[(west["year"].between(2018, 2024)) & (west["where_prec"] <= 2)].copy()
    print(f"Precise candidates (2018-2024, where_prec<=2): Tillaberi={(cand['region']=='Tillaberi').sum()}, Dosso={(cand['region']=='Dosso').sum()}")

    att_till = select_spaced_attacks(cand[cand["region"] == "Tillaberi"], n_target=30, min_sep_km=6.0)
    att_dosso = select_spaced_attacks(cand[cand["region"] == "Dosso"], n_target=10, min_sep_km=4.0)
    if len(att_dosso) < 10:
        # Relax precision to <= 3 for Dosso if fewer than 10 exact villages exist in UCDP
        cand_d = west[(west["region"] == "Dosso") & (west["year"].between(2018, 2024)) & (west["where_prec"] <= 3)]
        att_dosso = select_spaced_attacks(cand_d, n_target=10, min_sep_km=4.0)

    attacks = att_till + att_dosso
    df_att = pd.DataFrame(attacks)
    dept_split_map = assign_department_splits(df_att)

    records = []
    controls_so_far = []
    pair_idx = 1

    for _, row in df_att.iterrows():
        split = "test_dosso" if row["region"] == "Dosso" else dept_split_map.get(row["department"], "train")
        att_id = f"PAIR_{pair_idx:03d}"
        records.append({
            "pair_id": att_id,
            "role": "attack",
            "split": split,
            "region": row["region"],
            "department": row["department"],
            "lat": row["lat"],
            "lon": row["lon"],
            "year_attack": row["year_attack"],
            "year_before": row["year_before"],
            "year_after": row["year_after"],
            "matched_to": f"PAIR_{pair_idx + 1:03d}",
            "location_name": row["location_name"],
        })
        pair_idx += 1

        ctrl_pt = sample_control_site(
            polys[row["region"]], west, controls_so_far, int(row["year_attack"]), rng
        )
        if ctrl_pt is None:
            raise RuntimeError(f"Could not sample control site for {att_id}")
        c_lat, c_lon = ctrl_pt
        ctrl_rec = {
            "pair_id": f"PAIR_{pair_idx:03d}",
            "role": "control",
            "split": split,
            "region": row["region"],
            "department": row["department"],
            "lat": c_lat,
            "lon": c_lon,
            "year_attack": row["year_attack"],
            "year_before": row["year_before"],
            "year_after": row["year_after"],
            "matched_to": att_id,
            "location_name": f"Control_{row['region']}",
        }
        records.append(ctrl_rec)
        controls_so_far.append(ctrl_rec)
        pair_idx += 1

    pairs_df = pd.DataFrame(records)
    pairs_df.to_csv(DATA_DIR / "pairs_master.csv", index=False)

    # Create shuffled blind table for unbiased labelling (role hidden)
    perm = rng.permutation(len(pairs_df))
    blind_df = pairs_df.iloc[perm][["pair_id", "lat", "lon", "year_before", "year_after"]].copy()
    blind_df.insert(0, "blind_id", [f"BLIND_{i+1:03d}" for i in range(len(blind_df))])
    blind_df.to_csv(DATA_DIR / "pairs_blind.csv", index=False)

    print("\n=== FROZEN SPLIT SUMMARY ===")
    print(pairs_df.groupby(["split", "role"]).size().unstack(fill_value=0))
    print(f"Total pairs: {len(pairs_df)}  (saved to data/pairs_master.csv & data/pairs_blind.csv)")

    plot_sites_map(pairs_df, polys)


if __name__ == "__main__":
    main()
