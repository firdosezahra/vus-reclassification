#!/usr/bin/env python3
"""Build an ANNOVAR input file from Day 1 results."""
from pathlib import Path

import pandas as pd

train = pd.read_csv("results/training_set.csv")
vus = pd.read_csv("results/vus.csv")
df = pd.concat([train, vus], ignore_index=True)

for col in ["Chromosome", "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF"]:
    df = df[df[col].notna()]
df = df[(df["ReferenceAlleleVCF"].str.len() == 1) & (df["AlternateAlleleVCF"].str.len() == 1)]
df = df[df["ReferenceAlleleVCF"].isin(list("ACGT")) & df["AlternateAlleleVCF"].isin(list("ACGT"))]

df["PositionVCF"] = df["PositionVCF"].astype(int)
out = pd.DataFrame({
    "chr": df["Chromosome"].astype(str),
    "start": df["PositionVCF"],
    "end": df["PositionVCF"],
    "ref": df["ReferenceAlleleVCF"],
    "alt": df["AlternateAlleleVCF"],
    "VariationID": df["VariationID"],
    "label": df["label"],
    "Gene": df["Gene"],
})

Path("data/processed").mkdir(parents=True, exist_ok=True)
out.to_csv("data/processed/all_variants.avinput", sep="\t", header=False, index=False)

print(f"Variants written: {len(out):,}")
print(out["label"].value_counts().to_string())
print("Saved: data/processed/all_variants.avinput")
