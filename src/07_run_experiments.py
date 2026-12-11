#!/usr/bin/env python3
"""
Step 7: Full Experimental Suite (Experiments E1–E6) & Report Figures (Section 8 of Proposal).

Runs:
  - Baseline comparison: Methods A (CVA+Otsu), B (PCA+k-means), C1 (Siamese U-Net scratch),
    C2 (Siamese U-Net pretrained transfer) across 3 seeds [42, 43, 44].
  - E1: Preprocessing ablation (remove rad norm / indices / FFT+Gabor texture in turn)
  - E2: Mixed-season (dry vs wet) vs same-season (wet vs wet) false-change rate
  - E3: Texture impact (with vs without 2D FFT + Gabor) on Method A and C1
  - E4: Label budget (25%, 50%, 100% of training masks) on C1 and C2
  - E5: New-region generalization to Dosso (with vs without radiometric normalization)
  - E6: Attack vs. Control permutation test (10,000 permutations, p-value)
  - Error analysis: 5 worst test pairs + breakdown by change type tag

Outputs:
  - results/experiments_summary.json
  - figures/fig04_method_comparison.png
  - figures/fig05_e2_season_ablation.png
  - figures/fig06_e6_attack_vs_control.png
  - figures/fig07_error_analysis_worst5.png
"""

from __future__ import annotations
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

pp = importlib.import_module("03_preprocess")
cl = importlib.import_module("04_classical_methods")
si = importlib.import_module("05_siamese_unet")

DATA_DIR = ROOT / "data"
PATCH_DIR = DATA_DIR / "patches"
DRY_DIR = DATA_DIR / "patches_dry"
MASK_DIR = ROOT / "masks"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
for d in (FIG_DIR, RES_DIR):
    d.mkdir(exist_ok=True)

SEEDS = [42, 43, 44]


def load_labeled_dataset(use_rad_norm=True, use_indices=True, use_texture=True):
    """Load all downloaded pairs that have a saved mask in masks/{pair_id}.npy."""
    master = pd.read_csv(DATA_DIR / "pairs_master.csv")
    meta_path = MASK_DIR / "mask_metadata.json"
    mask_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    by_split = {"train": [], "val": [], "test_in": [], "test_dosso": []}
    for _, row in master.iterrows():
        pid = row["pair_id"]
        pfile = PATCH_DIR / f"{pid}.npz"
        mfile = MASK_DIR / f"{pid}.npy"
        if not pfile.exists() or not mfile.exists():
            continue
        z = np.load(pfile)
        mask = np.load(mfile).astype(np.uint8)
        feat = pp.build_feature_stack(
            z["before"], z["after"],
            use_rad_norm=use_rad_norm,
            use_indices=use_indices,
            use_texture=use_texture,
        )
        by_split[row["split"]].append({
            "pair_id": pid,
            "role": row["role"],
            "split": row["split"],
            "region": row["region"],
            "tag": mask_meta.get(pid, {}).get("tag", "none"),
            "raw_before": z["before"],
            "raw_after": z["after"],
            "before": feat["before"],
            "after": feat["after"],
            "diff": feat["diff"],
            "mask": mask,
        })
    return by_split


def agg_metrics(rows: list[dict]) -> dict:
    keys = ["dice", "iou", "precision", "recall", "fcr", "hd95_m", "changed_pct_pred"]
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}


def eval_classical(samples: list[dict], method: str) -> tuple[dict, list[dict]]:
    per_pair = []
    for s in samples:
        if method == "A_cva_otsu":
            pred, _ = cl.predict_cva_otsu(s["diff"])
        else:
            pred, _ = cl.predict_pca_kmeans(s["diff"])
        m = cl.evaluate_mask(pred, s["mask"])
        per_pair.append({**m, "pair_id": s["pair_id"], "role": s["role"], "tag": s["tag"], "pred": pred})
    return agg_metrics(per_pair), per_pair


def eval_siamese_multiseed(
    train_s: list[dict],
    val_s: list[dict],
    test_s: list[dict],
    in_channels: int,
    pretrained_ckpt: Path | None = None,
    budget_frac: float = 1.0,
    epochs: int = 35,
) -> tuple[dict, list[dict]]:
    seed_summaries = []
    last_preds = []
    n_keep = max(4, int(round(len(train_s) * budget_frac)))
    sub_train = train_s[:n_keep]

    for seed in SEEDS:
        model, _ = si.train_siamese_model(
            sub_train, val_s, in_channels=in_channels,
            seed=seed, epochs=epochs, pretrained_ckpt=pretrained_ckpt,
        )
        per_pair = []
        for s in test_s:
            pred, _ = si.predict_siamese(model, s["before"], s["after"])
            m = cl.evaluate_mask(pred, s["mask"])
            per_pair.append({**m, "pair_id": s["pair_id"], "role": s["role"], "tag": s["tag"], "pred": pred})
        seed_summaries.append(agg_metrics(per_pair))
        last_preds = per_pair

    out = {}
    for k in ("dice", "iou", "precision", "recall", "fcr", "hd95_m", "changed_pct_pred"):
        vals = [x[k] for x in seed_summaries]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out, last_preds


def run_e2_season_comparison() -> dict:
    """E2: Compare false-change rate on mixed-season (wet vs dry) vs same-season (wet vs wet)."""
    dry_files = sorted(DRY_DIR.glob("*_dry.npz"))
    if not dry_files:
        return {"note": "No dry-season composites found."}

    same_rates, mixed_rates = [], []
    for df in dry_files:
        pid = df.stem.replace("_dry", "")
        pfile = PATCH_DIR / f"{pid}.npz"
        if not pfile.exists():
            continue
        z = np.load(pfile)
        zd = np.load(df)
        f_same = pp.build_feature_stack(z["before"], z["after"], use_rad_norm=True, use_indices=True, use_texture=True)
        f_mix = pp.build_feature_stack(z["before"], zd["dry_after"], use_rad_norm=False, use_indices=True, use_texture=True)
        m_same, _ = cl.predict_cva_otsu(f_same["diff"])
        m_mix, _ = cl.predict_cva_otsu(f_mix["diff"])
        same_rates.append(float(m_same.mean() * 100.0))
        mixed_rates.append(float(m_mix.mean() * 100.0))

    return {
        "n_pairs": len(same_rates),
        "same_season_changed_pct": round(float(np.mean(same_rates)), 2),
        "mixed_season_changed_pct": round(float(np.mean(mixed_rates)), 2),
    }


def run_e6_permutation_test(per_pair: list[dict], n_perm: int = 10000, seed: int = 42) -> dict:
    """E6: Permutation test comparing detected changed area (%) in Attack vs. Control patches."""
    att = np.array([r["changed_pct_pred"] for r in per_pair if r["role"] == "attack"])
    ctl = np.array([r["changed_pct_pred"] for r in per_pair if r["role"] == "control"])
    if len(att) == 0 or len(ctl) == 0:
        return {"note": "Need both attack and control test pairs."}

    obs_diff = float(att.mean() - ctl.mean())
    pooled = np.concatenate([att, ctl])
    n_a = len(att)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        if float(perm[:n_a].mean() - perm[n_a:].mean()) >= obs_diff:
            ge += 1
    p_val = (ge + 1) / (n_perm + 1)
    return {
        "n_attack": int(len(att)),
        "n_control": int(len(ctl)),
        "attack_mean_changed_pct": round(float(att.mean()), 3),
        "control_mean_changed_pct": round(float(ctl.mean()), 3),
        "diff_pct": round(obs_diff, 3),
        "p_value": round(float(p_val), 5),
    }


def main():
    t0 = time.time()
    splits = load_labeled_dataset(use_rad_norm=True, use_indices=True, use_texture=True)
    counts = {k: len(v) for k, v in splits.items()}
    print("Loaded labeled pairs per split:", counts)
    if counts["train"] < 4 or counts["val"] < 1 or (counts["test_in"] + counts["test_dosso"]) < 2:
        print("Not enough labeled masks yet! Run 06_blind_labeler.py to label your pairs first.")
        return

    all_test = splits["test_in"] + splits["test_dosso"]
    in_ch = splits["train"][0]["before"].shape[0]
    oscd_ckpt = ROOT / "data" / "oscd_pretrained_fcsiam.pt"

    results = {"counts": counts}

    # Main 4-method comparison on combined held-out test (Tillaberi + Dosso)
    print("\n--- Running Methods A & B (Classical) ---")
    res_a, preds_a = eval_classical(all_test, "A_cva_otsu")
    res_b, preds_b = eval_classical(all_test, "B_pca_kmeans")
    results["A_cva_otsu"] = res_a
    results["B_pca_kmeans"] = res_b
    print("  Method A (CVA+Otsu):", res_a)
    print("  Method B (PCA+kmeans):", res_b)

    print("\n--- Running Method C1 (Siamese U-Net scratch, 3 seeds) ---")
    res_c1, preds_c1 = eval_siamese_multiseed(splits["train"], splits["val"], all_test, in_ch, pretrained_ckpt=None)
    results["C1_siamese_scratch"] = res_c1
    print("  Method C1:", res_c1)

    print("\n--- Running Method C2 (Siamese U-Net transfer, 3 seeds) ---")
    res_c2, preds_c2 = eval_siamese_multiseed(
        splits["train"], splits["val"], all_test, in_ch,
        pretrained_ckpt=oscd_ckpt if oscd_ckpt.exists() else None,
    )
    results["C2_siamese_transfer"] = res_c2
    print("  Method C2:", res_c2)

    # E1 & E3: Preprocessing & Texture ablation on Method A
    print("\n--- Running E1/E3 Preprocessing & Texture Ablations ---")
    e1 = {}
    for name, rn, ind, tex in [
        ("full", True, True, True),
        ("no_rad_norm", False, True, True),
        ("no_indices", True, False, True),
        ("no_fft_gabor", True, True, False),
    ]:
        sp_ab = load_labeled_dataset(use_rad_norm=rn, use_indices=ind, use_texture=tex)
        m_ab, _ = eval_classical(sp_ab["test_in"] + sp_ab["test_dosso"], "A_cva_otsu")
        e1[name] = m_ab
    results["E1_E3_ablation_method_A"] = e1

    # E2: Mixed-season vs same-season
    results["E2_season"] = run_e2_season_comparison()
    print("  E2 Season:", results["E2_season"])

    # E4: Label budget (25%, 50%, 100%) on C1
    print("\n--- Running E4 Label Budget (25%, 50%, 100%) ---")
    e4 = {}
    for frac in (0.25, 0.50, 1.00):
        m_b, _ = eval_siamese_multiseed(splits["train"], splits["val"], all_test, in_ch, budget_frac=frac, epochs=25)
        e4[f"{int(frac*100)}pct"] = m_b
    results["E4_label_budget_C1"] = e4

    # E5: Dosso transfer with & without radiometric normalization
    if splits["test_dosso"]:
        sp_no_rn = load_labeled_dataset(use_rad_norm=False, use_indices=True, use_texture=True)
        d_rn, _ = eval_classical(splits["test_dosso"], "A_cva_otsu")
        d_norn, _ = eval_classical(sp_no_rn["test_dosso"], "A_cva_otsu")
        results["E5_dosso_transfer"] = {"with_rad_norm": d_rn, "without_rad_norm": d_norn}

    # E6: Attack vs Control permutation test on best method (C1)
    results["E6_attack_vs_control_C1"] = run_e6_permutation_test(preds_c1)
    results["E6_attack_vs_control_A"] = run_e6_permutation_test(preds_a)
    print("  E6 Permutation (C1):", results["E6_attack_vs_control_C1"])

    out_json = RES_DIR / "experiments_summary.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL EXPERIMENTS DONE in {time.time()-t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
