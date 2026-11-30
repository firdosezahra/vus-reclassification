#!/usr/bin/env python3
"""Final model: variant-level features only (amino acid + ESM-2; no gene identity, no position). Score the VUS."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

SEED = 42
TARGET = 0.95   # required precision (pathogenic-like) or NPV (benign-like) in cross-validated predictions
MIN_N = 20      # minimum number of labelled variants behind a threshold

train = pd.read_csv("data/processed/features_training.csv")
vus = pd.read_csv("data/processed/features_vus.csv")
esm = pd.read_csv("data/processed/esm_features.csv").drop_duplicates("VariationID")
revel = pd.read_csv("data/processed/features_revel.csv")[["VariationID", "REVEL"]].drop_duplicates("VariationID")
train = train.merge(esm, on="VariationID", how="left")
vus = vus.merge(esm, on="VariationID", how="left").merge(revel, on="VariationID", how="left")
train["y"] = (train["label"] == "Pathogenic").astype(int)

FEATURES = ["wt_hydro", "mut_hydro", "delta_hydro", "abs_delta_hydro",
            "wt_volume", "mut_volume", "delta_volume", "abs_delta_volume",
            "wt_charge", "mut_charge", "delta_charge", "abs_delta_charge",
            "wt_is_gly", "wt_is_pro", "mut_is_pro", "ESM_LLR", "ESM_wt_logp"]


def make_model(y):
    pos, neg = y.sum(), (1 - y).sum()
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=neg / pos,
                         eval_metric="logloss", random_state=SEED, n_jobs=4)


# Cross-validated predictions on labelled variants (used only to set thresholds)
s = np.zeros(len(train))
for tr_i, te_i in GroupKFold(n_splits=5).split(train, train["y"], groups=train["group"]):
    m = make_model(train.iloc[tr_i]["y"])
    m.fit(train.iloc[tr_i][FEATURES], train.iloc[tr_i]["y"])
    s[te_i] = m.predict_proba(train.iloc[te_i][FEATURES])[:, 1]
y = train["y"].values


def pathogenic_threshold():
    for t in np.sort(np.unique(s)):
        sel = s >= t
        if sel.sum() >= MIN_N and y[sel].mean() >= TARGET:
            return t, int(sel.sum()), float(y[sel].mean())
    return np.inf, 0, np.nan


def benign_threshold():
    for t in np.sort(np.unique(s))[::-1]:
        sel = s <= t
        if sel.sum() >= MIN_N and (1 - y[sel]).mean() >= TARGET:
            return t, int(sel.sum()), float((1 - y[sel]).mean())
    return -np.inf, 0, np.nan


tp, n_p, prec = pathogenic_threshold()
tb, n_b, npv = benign_threshold()
print(f"Pathogenic-like: score >= {tp:.3f}  (labelled variants above it: {n_p}, precision {prec:.3f})")
print(f"Benign-like:     score <= {tb:.3f}  (labelled variants below it: {n_b}, NPV {npv:.3f})")

# Final model on all labelled variants, then score the VUS
final = make_model(train["y"])
final.fit(train[FEATURES], train["y"])
vus["score"] = final.predict_proba(vus[FEATURES])[:, 1]
vus["call"] = np.select([vus["score"] >= tp, vus["score"] <= tb],
                        ["Pathogenic-like", "Benign-like"], default="Uncertain")

print(f"\nVUS scored: {len(vus):,}")
print(vus["call"].value_counts().to_string())
print("\n=== By gene (count) ===")
print(pd.crosstab(vus["Gene"], vus["call"]).to_string())
print("\n=== By gene (% of that gene's VUS) ===")
print((pd.crosstab(vus["Gene"], vus["call"], normalize="index") * 100).round(1).to_string())
ok = vus["REVEL"].notna()
print(f"\nSpearman correlation with REVEL on VUS: {spearmanr(vus.loc[ok, 'score'], vus.loc[ok, 'REVEL'])[0]:.3f}")

out = vus[["VariationID", "Gene", "protein_pos", "wt", "mut", "score", "call", "REVEL", "ESM_LLR"]]
out = out.sort_values("score", ascending=False)
out.to_csv("results/vus_scored_variant_level.csv", index=False)

old_path = Path("results/vus_scored.csv")
if old_path.exists():
    old = pd.read_csv(old_path)[["VariationID", "call"]].rename(columns={"call": "previous_call"})
    cmp = out.merge(old, on="VariationID", how="left")
    print("\n=== Previous model (with gene identity) vs this model ===")
    print(pd.crosstab(cmp["previous_call"], cmp["call"]).to_string())

print("\n=== Top 10 pathogenic-like VUS ===")
print(out.head(10).round(3).to_string(index=False))
print("\nSaved: results/vus_scored_variant_level.csv")
print("Note: precision and NPV are measured on ClinVar-labelled variants; real VUS are mostly benign, so true precision will differ.")
