#!/usr/bin/env python3
"""ROC and precision-recall curves (pooled) plus per-gene ROC curves: our models vs REVEL."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

df = pd.read_csv("results/esm_oof_predictions.csv")
Path("results/figures").mkdir(parents=True, exist_ok=True)

MODELS = [
    ("REVEL", "REVEL (existing tool)", "#7f7f7f", "--"),
    ("1. amino acid only", "Amino acid only", "#1f77b4", "-"),
    ("2. amino acid + ESM-2", "Amino acid + ESM-2", "#d62728", "-"),
    ("4. amino acid + frequency + ESM-2", "Amino acid + frequency + ESM-2", "#2ca02c", "-"),
]

# Figure 1: pooled ROC and precision-recall
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
for col, label, color, ls in MODELS:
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
fig.suptitle(f"Pathogenic vs benign missense variants (n = {len(df):,})", y=1.0)
fig.tight_layout()
fig.savefig("results/figures/roc_pr_pooled.png", dpi=300, bbox_inches="tight")

# Figure 2: per-gene ROC, best model vs REVEL
genes = sorted(df["Gene"].unique())
ncols = 3
nrows = -(-len(genes) // ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.6 * nrows), squeeze=False)
for ax, gene in zip(axes.ravel(), genes):
    sub = df[df["Gene"] == gene]
    for col, label, color, ls in [MODELS[0], MODELS[2]]:
        fpr, tpr, _ = roc_curve(sub["y"], sub[col])
        ax.plot(fpr, tpr, color=color, ls=ls, lw=2, label=f"{label} ({auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="lightgrey", lw=1)
    ax.set(title=f"{gene} (P = {int(sub['y'].sum())}, B = {int((1 - sub['y']).sum())})",
           xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
for ax in axes.ravel()[len(genes):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig("results/figures/roc_per_gene.png", dpi=300, bbox_inches="tight")
print("Saved: results/figures/roc_pr_pooled.png and results/figures/roc_per_gene.png")
