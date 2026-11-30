#!/usr/bin/env python3
"""Per-gene cluster-bootstrap confidence intervals: which AUROC differences are real?"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

SEED = 42
N_BOOT = 1000

df = pd.read_csv("data/processed/features_training.csv")
esm = pd.read_csv("data/processed/esm_features.csv").drop_duplicates("VariationID")
revel = pd.read_csv("data/processed/features_revel.csv")[["VariationID", "REVEL"]].drop_duplicates("VariationID")
df = df.merge(esm, on="VariationID", how="left").merge(revel, on="VariationID", how="left")
df["y"] = (df["label"] == "Pathogenic").astype(int)

FEATURES = ["wt_hydro", "mut_hydro", "delta_hydro", "abs_delta_hydro",
            "wt_volume", "mut_volume", "delta_volume", "abs_delta_volume",
            "wt_charge", "mut_charge", "delta_charge", "abs_delta_charge",
            "wt_is_gly", "wt_is_pro", "mut_is_pro", "ESM_LLR", "ESM_wt_logp"]

# Cross-validated predictions of the variant-level model (same grouped splits as before)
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
df = df.dropna(subset=["esm_alone", "REVEL"])

COMPARISONS = {
    "ESM-2 alone vs REVEL": ("esm_alone", "REVEL"),
    "Variant-level model vs REVEL": ("model_C", "REVEL"),
    "Variant-level model vs ESM-2 alone": ("model_C", "esm_alone"),
}
rng = np.random.default_rng(SEED)
rows = []
for gene in sorted(df["Gene"].unique()):
    sub = df[df["Gene"] == gene].reset_index(drop=True)
    y = sub["y"].values
    groups = list(sub.groupby("group").indices.values())
    boot = {k: [] for k in COMPARISONS}
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        for name, (a, b) in COMPARISONS.items():
            boot[name].append(roc_auc_score(y[idx], sub[a].values[idx]) - roc_auc_score(y[idx], sub[b].values[idx]))
    for name, (a, b) in COMPARISONS.items():
        obs = roc_auc_score(y, sub[a]) - roc_auc_score(y, sub[b])
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        rows.append({"gene": gene, "comparison": name, "AUROC difference": round(obs, 3),
                     "95% CI": f"{lo:+.3f} to {hi:+.3f}", "clear (CI excludes 0)": "yes" if (lo > 0 or hi < 0) else "no",
                     "pathogenic": int(y.sum()), "benign": int((1 - y).sum())})

res = pd.DataFrame(rows)
res.to_csv("results/gene_bootstrap_differences.csv", index=False)
print("Positive difference = the first method is better. 'clear' = confidence interval does not include 0.\n")
print(res.to_string(index=False))
print("\nSaved: results/gene_bootstrap_differences.csv")
