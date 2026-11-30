#!/usr/bin/env python3
"""Check how much the gene identity and position features drive the predictions (ablation)."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

SEED = 42
df = pd.read_csv("data/processed/features_training.csv")
esm = pd.read_csv("data/processed/esm_features.csv").drop_duplicates("VariationID")
revel = pd.read_csv("data/processed/features_revel.csv")[["VariationID", "REVEL"]].drop_duplicates("VariationID")
df = df.merge(esm, on="VariationID", how="left").merge(revel, on="VariationID", how="left")
df["y"] = (df["label"] == "Pathogenic").astype(int)

AA = ["wt_hydro", "mut_hydro", "delta_hydro", "abs_delta_hydro",
      "wt_volume", "mut_volume", "delta_volume", "abs_delta_volume",
      "wt_charge", "mut_charge", "delta_charge", "abs_delta_charge",
      "wt_is_gly", "wt_is_pro", "mut_is_pro"]
GENE = [c for c in df.columns if c.startswith("gene_")]
ESM = ["ESM_LLR", "ESM_wt_logp"]

SETS = {
    "A. current (gene + position + ESM-2)": AA + ["protein_pos"] + GENE + ESM,
    "B. no gene identity": AA + ["protein_pos"] + ESM,
    "C. variant-level only (no gene, no position)": AA + ESM,
}

splits = list(GroupKFold(n_splits=5).split(df, df["y"], groups=df["group"]))
rows = []
for name, feats in SETS.items():
    scores = np.zeros(len(df))
    for tr_i, te_i in splits:
        tr, te = df.iloc[tr_i], df.iloc[te_i]
        pos, neg = tr["y"].sum(), (1 - tr["y"]).sum()
        m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=neg / pos,
                          eval_metric="logloss", random_state=SEED, n_jobs=4)
        m.fit(tr[feats], tr["y"])
        scores[te_i] = m.predict_proba(te[feats])[:, 1]
    row = {"model": name, "pooled AUROC": roc_auc_score(df["y"], scores),
           "pooled AUPRC": average_precision_score(df["y"], scores)}
    for g in sorted(df["Gene"].unique()):
        mk = (df["Gene"] == g).values
        row[g] = roc_auc_score(df.loc[mk, "y"], scores[mk])
    rows.append(row)

row = {"model": "REVEL (existing tool)", "pooled AUROC": roc_auc_score(df["y"], df["REVEL"]),
       "pooled AUPRC": average_precision_score(df["y"], df["REVEL"])}
for g in sorted(df["Gene"].unique()):
    mk = (df["Gene"] == g).values
    row[g] = roc_auc_score(df.loc[mk, "y"], df.loc[mk, "REVEL"])
rows.append(row)

res = pd.DataFrame(rows).round(3)
res.to_csv("results/ablation_gene_features.csv", index=False)
print(res.to_string(index=False))
print("\nSaved: results/ablation_gene_features.csv")
