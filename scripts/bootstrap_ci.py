#!/usr/bin/env python3
"""Confidence intervals (cluster bootstrap) and per-gene performance: our models vs REVEL."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

oof = pd.read_csv("results/esm_oof_predictions.csv")
grp = pd.read_csv("data/processed/features_training.csv")[["VariationID", "group"]]
df = oof.merge(grp, on="VariationID").reset_index(drop=True)

M1 = "1. amino acid only"
M2 = "2. amino acid + ESM-2"
M4 = "4. amino acid + frequency + ESM-2"
COLS = [M1, M2, M4, "REVEL"]
y = df["y"].values
arr = {c: df[c].values for c in COLS}
idx_by_group = list(df.groupby("group").indices.values())
rng = np.random.default_rng(42)

# Cluster bootstrap: resample whole position windows, so nearby variants stay together
boot = {c: [] for c in COLS}
for _ in range(1000):
    pick = rng.integers(0, len(idx_by_group), len(idx_by_group))
    idx = np.concatenate([idx_by_group[i] for i in pick])
    if y[idx].min() == y[idx].max():
        continue
    for c in COLS:
        boot[c].append(roc_auc_score(y[idx], arr[c][idx]))
boot = {c: np.array(v) for c, v in boot.items()}

rows = []
for c in COLS:
    lo, hi = np.percentile(boot[c], [2.5, 97.5])
    rows.append({"model": c, "AUROC": round(roc_auc_score(y, arr[c]), 3),
                 "95% CI": f"{lo:.3f} to {hi:.3f}"})
print("=== AUROC with 95% confidence intervals (cluster bootstrap, 1000 resamples) ===")
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== Difference in AUROC vs REVEL ===")
for c in [M1, M2, M4]:
    d = boot[c] - boot["REVEL"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{c}: {d.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); better than REVEL in {100 * (d > 0).mean():.1f}% of resamples")

print("\n=== AUROC per gene ===")
rows = []
for g, sub in df.groupby("Gene"):
    row = {"gene": g, "n": len(sub), "pathogenic": int(sub["y"].sum()), "benign": int((1 - sub["y"]).sum())}
    for c in COLS:
        row[c] = round(roc_auc_score(sub["y"], sub[c]), 3) if sub["y"].nunique() == 2 else np.nan
    rows.append(row)
per_gene = pd.DataFrame(rows)
per_gene.to_csv("results/per_gene_auroc.csv", index=False)
print(per_gene.to_string(index=False))
print("\nSaved: results/per_gene_auroc.csv")
