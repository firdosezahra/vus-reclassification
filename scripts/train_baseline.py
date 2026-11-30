#!/usr/bin/env python3
"""Baseline XGBoost models with position-aware cross-validation, compared with REVEL."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

SEED = 42
df = pd.read_csv("data/processed/features_training.csv")
revel = pd.read_csv("data/processed/features_revel.csv")[["VariationID", "REVEL"]].drop_duplicates("VariationID")
df = df.merge(revel, on="VariationID", how="left")
df["y"] = (df["label"] == "Pathogenic").astype(int)

AA_FEATURES = ["protein_pos", "wt_hydro", "mut_hydro", "delta_hydro", "abs_delta_hydro",
               "wt_volume", "mut_volume", "delta_volume", "abs_delta_volume",
               "wt_charge", "mut_charge", "delta_charge", "abs_delta_charge",
               "wt_is_gly", "wt_is_pro", "mut_is_pro"] + [c for c in df.columns if c.startswith("gene_")]
FREQ_FEATURES = ["AF", "AF_sas", "AF_nfe", "in_gnomad", "seen_sas", "seen_nfe"]

MODELS = {
    "XGBoost: amino acid features only": AA_FEATURES,
    "XGBoost: amino acid + gnomAD frequency": AA_FEATURES + FREQ_FEATURES,
}

gkf = GroupKFold(n_splits=5)
splits = list(gkf.split(df, df["y"], groups=df["group"]))
oof = pd.DataFrame({"VariationID": df["VariationID"], "Gene": df["Gene"], "label": df["label"], "y": df["y"]})
rows = []


def metrics(name, y, score, fold_aucs=None):
    pred = (score >= 0.5).astype(int)
    row = {"model": name, "n": len(y),
           "AUROC": roc_auc_score(y, score),
           "AUPRC": average_precision_score(y, score),
           "MCC": matthews_corrcoef(y, pred),
           "Brier": brier_score_loss(y, score)}
    if fold_aucs:
        row["AUROC fold SD"] = float(np.std(fold_aucs))
    return row


for name, feats in MODELS.items():
    scores = np.zeros(len(df))
    fold_aucs = []
    for train_idx, test_idx in splits:
        tr, te = df.iloc[train_idx], df.iloc[test_idx]
        pos, neg = tr["y"].sum(), (1 - tr["y"]).sum()
        model = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, scale_pos_weight=neg / pos,
                              eval_metric="logloss", random_state=SEED, n_jobs=4)
        model.fit(tr[feats], tr["y"])
        scores[test_idx] = model.predict_proba(te[feats])[:, 1]
        fold_aucs.append(roc_auc_score(te["y"], scores[test_idx]))
    oof[name] = scores
    rows.append(metrics(name, df["y"].values, scores, fold_aucs))

# REVEL benchmark on exactly the same variants (those with a REVEL score)
mask = df["REVEL"].notna()
oof["REVEL"] = df["REVEL"]
rows.append(metrics("REVEL (existing tool)", df.loc[mask, "y"].values, df.loc[mask, "REVEL"].values))

# Fair comparison: our models on the same subset as REVEL
for name in MODELS:
    rows.append(metrics(name + " [REVEL subset]", df.loc[mask, "y"].values, oof.loc[mask, name].values))

res = pd.DataFrame(rows).round(3)
res.to_csv("results/baseline_metrics.csv", index=False)
oof.to_csv("results/baseline_oof_predictions.csv", index=False)
print(f"Variants: {len(df):,} | pathogenic: {df['y'].sum():,} | benign: {(1 - df['y']).sum():,}")
print(f"Cross-validation: 5-fold, grouped by 50-residue position windows ({df['group'].nunique()} groups)\n")
print(res.to_string(index=False))
print("\nSaved: results/baseline_metrics.csv and results/baseline_oof_predictions.csv")
