#!/usr/bin/env python3
"""Temporal validation: train only on variants that were pathogenic/benign in the 2022 snapshot,
test on variants that were VUS in 2022 and have a pathogenic/benign label now."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

SEED = 42
N_BOOT = 1000

FEATURES = ["wt_hydro", "mut_hydro", "delta_hydro", "abs_delta_hydro",
            "wt_volume", "mut_volume", "delta_volume", "abs_delta_volume",
            "wt_charge", "mut_charge", "delta_charge", "abs_delta_charge",
            "wt_is_gly", "wt_is_pro", "mut_is_pro", "ESM_LLR", "ESM_wt_logp"]

cur_train = pd.read_csv("data/processed/features_training.csv")
cur_vus = pd.read_csv("data/processed/features_vus.csv")
esm = pd.read_csv("data/processed/esm_features.csv").drop_duplicates("VariationID")
revel = pd.read_csv("data/processed/features_revel.csv")[["VariationID", "REVEL"]].drop_duplicates("VariationID")

feat = pd.concat([cur_train, cur_vus]).drop_duplicates("VariationID")
feat = feat.merge(esm, on="VariationID", how="left").merge(revel, on="VariationID", how="left")
feat = feat[["VariationID"] + [c for c in FEATURES if c != "ESM_LLR" and c != "ESM_wt_logp"] + ["ESM_LLR", "ESM_wt_logp", "REVEL"]]

# Training data: labels as they were in the 2022 snapshot
tr22 = pd.read_csv("results_2022/training_set.csv")[["VariationID", "Gene", "protein_pos", "label"]]
tr22["y"] = (tr22["label"] == "Pathogenic").astype(int)
train_all = tr22.merge(feat, on="VariationID", how="inner")
print(f"2022 pathogenic/benign variants: {len(tr22):,}; with features: {len(train_all):,}")

# Test data: VUS in 2022 that are pathogenic/benign in the current snapshot (current label)
vus22 = set(pd.read_csv("results_2022/vus.csv")["VariationID"])
cur = cur_train[["VariationID", "Gene", "label", "group"]]
test = cur[cur["VariationID"].isin(vus22)].merge(feat, on="VariationID", how="inner")
test["y"] = (test["label"] == "Pathogenic").astype(int)
test = test.dropna(subset=["ESM_LLR", "REVEL"]).reset_index(drop=True)
print(f"Test variants (VUS in 2022, classified now): {len(test):,} (pathogenic {int(test['y'].sum())}, benign {int((1 - test['y']).sum())})")
print(test.groupby(["Gene", "label"]).size().unstack(fill_value=0).to_string())

train_all["group"] = train_all["Gene"] + "_" + (train_all["protein_pos"] // 50).astype(str)
train_strict = train_all[~train_all["group"].isin(set(test["group"]))]

rng = np.random.default_rng(SEED)
groups = list(test.groupby("group").indices.values())
y = test["y"].values


def auroc_ci(score):
    boot = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        boot.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{roc_auc_score(y, score):.3f} ({lo:.3f} to {hi:.3f})"


def fit_predict(tr):
    pos, neg = tr["y"].sum(), (1 - tr["y"]).sum()
    m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=neg / pos,
                      eval_metric="logloss", random_state=SEED, n_jobs=4)
    m.fit(tr[FEATURES], tr["y"])
    return m.predict_proba(test[FEATURES])[:, 1]


rows = []
for name, tr in [("Trained on 2022 labels", train_all),
                 ("Trained on 2022 labels, excluding training variants in the same 50-residue windows as test variants", train_strict)]:
    if len(tr) < 50 or tr["y"].nunique() < 2:
        rows.append({"setting": name, "n_train": len(tr), "n_test": len(test),
                     "Variant-level model": "skipped: too few training variants"})
        continue
    rows.append({"setting": name, "n_train": len(tr), "n_test": len(test),
                 "Variant-level model": auroc_ci(fit_predict(tr))})
base = {"ESM-2 score alone": auroc_ci(-test["ESM_LLR"].values), "REVEL": auroc_ci(test["REVEL"].values)}
for r in rows:
    r.update(base)

res = pd.DataFrame(rows)
res.to_csv("results/temporal_validation.csv", index=False)
print("\nAUROC against the CURRENT label (95% cluster-bootstrap CI)\n")
print(res.to_string(index=False))
print("\nSaved: results/temporal_validation.csv")
print("Note: REVEL and labs' reclassification decisions are not independent, so this test may favour REVEL.")
