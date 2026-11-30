#!/usr/bin/env python3
"""What does the model add over the raw ESM-2 score? Per-gene AUROC: ESM-2 alone vs variant-level model vs REVEL."""
import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_csv("data/processed/features_training.csv")[["VariationID", "Gene", "label"]]
esm = pd.read_csv("data/processed/esm_features.csv")[["VariationID", "ESM_LLR"]].drop_duplicates("VariationID")
df = df.merge(esm, on="VariationID")
df = df[df["ESM_LLR"].notna()].copy()
df["y"] = (df["label"] == "Pathogenic").astype(int)
genes = sorted(df["Gene"].unique())

abl = pd.read_csv("results/ablation_gene_features.csv").set_index("model")
c_name = [m for m in abl.index if m.startswith("C.")][0]
rev_name = [m for m in abl.index if m.startswith("REVEL")][0]

esm_row = {"pooled": roc_auc_score(df["y"], -df["ESM_LLR"])}
for g in genes:
    sub = df[df["Gene"] == g]
    esm_row[g] = roc_auc_score(sub["y"], -sub["ESM_LLR"])
c_row = {"pooled": abl.loc[c_name, "pooled AUROC"], **{g: abl.loc[c_name, g] for g in genes}}
r_row = {"pooled": abl.loc[rev_name, "pooled AUROC"], **{g: abl.loc[rev_name, g] for g in genes}}

table = pd.DataFrame({"ESM-2 score alone": esm_row, "Variant-level model": c_row, "REVEL": r_row}).T
table["n"] = ""
print("=== AUROC (higher is better) ===")
print(table.drop(columns="n").round(3).to_string())
diff = (table.loc["Variant-level model"].drop("n") - table.loc["ESM-2 score alone"].drop("n")).astype(float)
print("\n=== What the model adds over ESM-2 alone (AUROC difference) ===")
print(diff.round(3).to_string())
table.drop(columns="n").round(3).to_csv("results/esm_alone_vs_model.csv")
print("\nSaved: results/esm_alone_vs_model.csv")
