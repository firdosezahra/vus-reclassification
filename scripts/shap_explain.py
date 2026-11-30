#!/usr/bin/env python3
"""SHAP explanations for the final variant-level model: global importance and VUS case studies."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from xgboost import XGBClassifier

SEED = 42
Path("results/figures").mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/processed/features_training.csv")
vus = pd.read_csv("data/processed/features_vus.csv")
esm = pd.read_csv("data/processed/esm_features.csv").drop_duplicates("VariationID")
train = train.merge(esm, on="VariationID", how="left")
vus = vus.merge(esm, on="VariationID", how="left")
train["y"] = (train["label"] == "Pathogenic").astype(int)

FEATURES = ["wt_hydro", "mut_hydro", "delta_hydro", "abs_delta_hydro",
            "wt_volume", "mut_volume", "delta_volume", "abs_delta_volume",
            "wt_charge", "mut_charge", "delta_charge", "abs_delta_charge",
            "wt_is_gly", "wt_is_pro", "mut_is_pro", "ESM_LLR", "ESM_wt_logp"]

pos, neg = train["y"].sum(), (1 - train["y"]).sum()
model = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=neg / pos,
                      eval_metric="logloss", random_state=SEED, n_jobs=4)
model.fit(train[FEATURES], train["y"])
booster = model.get_booster()


def explain(X):
    c = booster.predict(xgb.DMatrix(X, feature_names=list(X.columns)), pred_contribs=True)
    return shap.Explanation(values=c[:, :-1], base_values=c[:, -1], data=X.values, feature_names=list(X.columns))

# Global importance (values are in log-odds of 'pathogenic')
sv = explain(train[FEATURES])
imp = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv.values).mean(axis=0)})
imp = imp.sort_values("mean_abs_shap", ascending=False).round(3)
imp.to_csv("results/shap_importance.csv", index=False)
print("=== Mean |SHAP| per feature (labelled variants) ===")
print(imp.to_string(index=False))

plt.figure()
shap.plots.beeswarm(sv, max_display=len(FEATURES), show=False)
plt.tight_layout()
plt.savefig("results/figures/shap_beeswarm.png", dpi=300, bbox_inches="tight")
plt.close()
plt.figure()
shap.plots.bar(sv, max_display=len(FEATURES), show=False)
plt.tight_layout()
plt.savefig("results/figures/shap_bar.png", dpi=300, bbox_inches="tight")
plt.close()

# Case studies: top 3 pathogenic-like VUS, plus the pathogenic-like VUS with the lowest REVEL score
scored = pd.read_csv("results/vus_scored_variant_level.csv")
path = scored[scored["call"] == "Pathogenic-like"].sort_values("score", ascending=False)
cases = path.head(3).copy()
cases["case"] = ["top 1", "top 2", "top 3"][:len(cases)]
disagree = path.dropna(subset=["REVEL"]).sort_values("REVEL").head(1).copy()
disagree["case"] = "disagrees with REVEL"
cases = pd.concat([cases, disagree]).drop_duplicates("VariationID").reset_index(drop=True)
X = cases[["VariationID"]].merge(vus, on="VariationID", how="left")
sv_cases = explain(X[FEATURES])

print("\n=== Case studies ===")
for i, row in cases.iterrows():
    name = f"{row['Gene']} p.{row['wt']}{int(row['protein_pos'])}{row['mut']}"
    print(f"{row['case']}: {name} | model score {row['score']:.3f} | REVEL {row['REVEL']:.3f} | ESM_LLR {row['ESM_LLR']:.2f}")
    plt.figure()
    shap.plots.waterfall(sv_cases[i], max_display=10, show=False)
    plt.title(f"{name} (model score {row['score']:.3f}, REVEL {row['REVEL']:.2f})", fontsize=10)
    plt.savefig(f"results/figures/shap_case_{i + 1}.png", dpi=300, bbox_inches="tight")
    plt.close()

print("\nSaved: results/shap_importance.csv and figures in results/figures/ (shap_beeswarm, shap_bar, shap_case_1..)")
