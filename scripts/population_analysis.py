#!/usr/bin/env python3
"""Descriptive population analysis: how are variants seen in South Asian (SAS) vs European (NFE) gnomAD data classified in ClinVar?"""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

g = pd.read_csv("data/processed/features_gnomad.csv")
sas = g["AF_sas"] > 0
nfe = g["AF_nfe"] > 0
g["category"] = np.select(
    [sas & nfe, sas & ~nfe, ~sas & nfe],
    ["Seen in both SAS and NFE", "SAS only", "NFE only"],
    default="Not seen in SAS or NFE",
)

counts = pd.crosstab(g["category"], g["label"])[["Pathogenic", "Benign", "VUS"]]
counts["total"] = counts.sum(axis=1)
pct = (counts[["Pathogenic", "Benign", "VUS"]].div(counts["total"], axis=0) * 100).round(1)
pct.columns = ["% Pathogenic", "% Benign", "% VUS"]
table = pd.concat([counts, pct], axis=1).reindex(
    ["Seen in both SAS and NFE", "SAS only", "NFE only", "Not seen in SAS or NFE"])
table.to_csv("results/population_categories.csv")
print("=== ClinVar class by where the variant is seen in gnomAD ===")
print(table.to_string())


def compare(label, a, b):
    ra, rb = table.loc[a], table.loc[b]
    odds, p = fisher_exact([[ra[label], ra["total"] - ra[label]], [rb[label], rb["total"] - rb[label]]])
    print(f"{label}: {a} vs {b}: {100 * ra[label] / ra['total']:.1f}% vs {100 * rb[label] / rb['total']:.1f}% "
          f"| odds ratio {odds:.2f} | Fisher p = {p:.3g}")


print("\n=== Fisher exact tests ===")
compare("VUS", "SAS only", "NFE only")
compare("Benign", "SAS only", "NFE only")
compare("VUS", "SAS only", "Seen in both SAS and NFE")

print("\nNote: gnomAD has far fewer South Asian than European samples, so 'not seen in SAS' does not mean absent from South Asians.")
print("Saved: results/population_categories.csv")
