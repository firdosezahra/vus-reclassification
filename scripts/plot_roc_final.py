#!/usr/bin/env python3
"""Final model (variant-level, Model C): save out-of-fold predictions and draw ROC / precision-recall curves."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

SEED = 42
Path("results/figures").mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/processed/features_training.csv")
esm = pd.read_csv("data/processed/esm_features.csv").drop_duplicates("VariationID")
revel = pd.read_csv("data/processed/features_revel.csv")[["VariationID", "REVEL"]].drop_duplicates("VariationID")
df = df.merge(esm, on="VariationID", how="left").merge(revel, on="VariationID", how="left")
df["y"] = (df["label"] == "Pathogenic").astype(int)

FEATURES = ["wt_hydro", "mut_hydro", "delta_hydro", "abs_delta_hydro",
            "wt_volume", "mut_volume", "delta_volume", "abs_delta_volume",
            "wt_charge", "mut_charge", "delta_charge", "abs_delta_charge",
            "wt_is_gly", "wt_is_pro", "mut_is_pro", "ESM_LLR", "ESM_wt_logp"]

oof = np.zeros(len(df))
for tr_i, te_i in GroupKFold(n_splits=5).split(df, df["y"], groups=df["group"]):
    tr = df.iloc[tr_i]
    pos, neg = tr["y"].sum(), (1 - tr["y"]).sum()
    m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=neg / pos,
                      eval_metric="logloss", random_state=SEED, n_jobs=4)
    m.fit(tr[FEATURES], tr["y"])
    oof[te_i] = m.predict_proba(df.iloc[te_i][FEATURES])[:, 1]
df["model_C"] = oof
df["esm_alone"] = -df["ESM_LLR"]
df = df.dropna(subset=["esm_alone", "REVEL"]).reset_index(drop=True)
df[["VariationID", "Gene", "label", "y", "model_C", "esm_alone", "REVEL"]].to_csv(
    "results/modelC_oof_predictions.csv", index=False)

METHODS = [
    ("REVEL", "REVEL (existing tool)", "#7f7f7f", "--"),
    ("esm_alone", "ESM-2 score alone", "#1f77b4", "-"),
    ("model_C", "Variant-level model (final)", "#d62728", "-"),
]

# Figure 1: pooled ROC and precision-recall
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
for col, label, color, ls in METHODS:
    fpr, tpr, _ = roc_curve(df["y"], df[col])
    ax1.plot(fpr, tpr, color=color, ls=ls, lw=2, label=f"{label} (AUROC = {auc(fpr, tpr):.3f})")
    prec, rec, _ = precision_recall_curve(df["y"], df[col])
    ax2.plot(rec, prec, color=color, ls=ls, lw=2,
             label=f"{label} (AUPRC = {average_precision_score(df['y'], df[col]):.3f})")
ax1.plot([0, 1], [0, 1], color="lightgrey", lw=1)
ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (cross-validated predictions)")
ax2.axhline(df["y"].mean(), color="lightgrey", lw=1)
ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
for ax in (ax1, ax2):
    ax.legend(loc="lower right" if ax is ax1 else "lower left", fontsize=8)
    ax.grid(alpha=0.25)
fig.suptitle(f"Pathogenic vs benign missense variants (n = {len(df):,}); pooled across genes", y=1.0)
fig.tight_layout()
fig.savefig("results/figures/roc_pr_pooled_final.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 2: per-gene ROC (the fairer comparison)
genes = sorted(df["Gene"].unique())
ncols = 3
nrows = -(-len(genes) // ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.6 * nrows), squeeze=False)
for ax, gene in zip(axes.ravel(), genes):
    sub = df[df["Gene"] == gene]
    for col, label, color, ls in METHODS:
        fpr, tpr, _ = roc_curve(sub["y"], sub[col])
        ax.plot(fpr, tpr, color=color, ls=ls, lw=2, label=f"{label} ({auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="lightgrey", lw=1)
    ax.set(title=f"{gene} (P = {int(sub['y'].sum())}, B = {int((1 - sub['y']).sum())})",
           xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(alpha=0.25)
for ax in axes.ravel()[len(genes):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig("results/figures/roc_per_gene_final.png", dpi=300, bbox_inches="tight")
print("Saved: results/modelC_oof_predictions.csv")
print("Saved: results/figures/roc_pr_pooled_final.png and results/figures/roc_per_gene_final.png")
