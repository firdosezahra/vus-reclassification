#!/usr/bin/env python3
"""Retrospective check: how well do the held-out predictions do on variants that were VUS in 2022 and are P/LP or B/LB now?"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

parser = argparse.ArgumentParser()
parser.add_argument("--old", default="~/vus_project/vus_labelled_dataset.csv")
parser.add_argument("--n-boot", type=int, default=1000)
args = parser.parse_args()

old = pd.read_csv(os.path.expanduser(args.old))
old = old[["VariationID", "reclassified", "high_conf", "direction"]].drop_duplicates("VariationID")
oof = pd.read_csv("results/modelC_oof_predictions.csv")
grp = pd.read_csv("data/processed/features_training.csv")[["VariationID", "group"]].drop_duplicates("VariationID")
df = oof.merge(grp, on="VariationID", how="left").merge(old, on="VariationID", how="left")
df["reclassified"] = df["reclassified"].fillna(0).astype(int)
df["high_conf"] = df["high_conf"].fillna(False).astype(bool)

SCORES = {"Variant-level model": "model_C", "ESM-2 score alone": "esm_alone", "REVEL": "REVEL"}
SUBSETS = {
    "Was VUS in 2022, reclassified since (all)": df["reclassified"] == 1,
    "Was VUS in 2022, reclassified since (high confidence)": (df["reclassified"] == 1) & df["high_conf"],
    "All other labelled variants": df["reclassified"] == 0,
}
rng = np.random.default_rng(42)
rows = []
for name, mask in SUBSETS.items():
    sub = df[mask].reset_index(drop=True)
    y = sub["y"].values
    row = {"subset": name, "n": len(sub), "pathogenic": int(y.sum()), "benign": int((1 - y).sum())}
    if len(sub) < 20 or y.min() == y.max():
        rows.append({**row, "note": "too few variants or one class only"})
        continue
    groups = list(sub.groupby("group").indices.values())
    boot = {k: [] for k in SCORES}
    for _ in range(args.n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        for k, col in SCORES.items():
            boot[k].append(roc_auc_score(y[idx], sub[col].values[idx]))
    for k, col in SCORES.items():
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        row[k] = f"{roc_auc_score(y, sub[col]):.3f} ({lo:.3f} to {hi:.3f})"
    rows.append(row)

res = pd.DataFrame(rows).fillna("")
res.to_csv("results/reclassified_check.csv", index=False)
print("AUROC against the CURRENT ClinVar label, with 95% cluster-bootstrap CI\n")
print(res.to_string(index=False))

r = df[df["reclassified"] == 1]
print("\n=== Reclassified variants by gene and current label ===")
print(pd.crosstab(r["Gene"], r["label"]).to_string())
print("\nSaved: results/reclassified_check.csv")
print("Note: this is a retrospective check on held-out predictions, not a prospective test: the model was trained on current labels.")
