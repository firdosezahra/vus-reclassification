#!/usr/bin/env python3
"""Build the feature table for modelling (amino acid features + gnomAD features)."""
import numpy as np
import pandas as pd

AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
       "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
       "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
HYDRO = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
         "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
         "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8, "E": 138.4,
          "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9,
          "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}
CHARGE = {aa: 0 for aa in HYDRO}
CHARGE.update({"D": -1, "E": -1, "K": 1, "R": 1})

clin = pd.read_csv("results/all_missense.csv", low_memory=False)
gn = pd.read_csv("data/processed/features_gnomad.csv").drop_duplicates("VariationID")
gn = gn[["VariationID", "AF", "AF_sas", "AF_nfe"]]
df = clin.merge(gn, on="VariationID", how="inner")

df["wt"] = df["ref_aa"].map(AA3)
df["mut"] = df["alt_aa"].map(AA3)
df = df[df["wt"].notna() & df["mut"].notna()].copy()

for name, table in [("hydro", HYDRO), ("volume", VOLUME), ("charge", CHARGE)]:
    df[f"wt_{name}"] = df["wt"].map(table)
    df[f"mut_{name}"] = df["mut"].map(table)
    df[f"delta_{name}"] = df[f"mut_{name}"] - df[f"wt_{name}"]
    df[f"abs_delta_{name}"] = df[f"delta_{name}"].abs()
df["wt_is_gly"] = (df["wt"] == "G").astype(int)
df["wt_is_pro"] = (df["wt"] == "P").astype(int)
df["mut_is_pro"] = (df["mut"] == "P").astype(int)

# gnomAD features (kept as separate group so we can train with and without them)
df["in_gnomad"] = df["AF"].notna().astype(int)
df["seen_sas"] = (df["AF_sas"] > 0).astype(int)
df["seen_nfe"] = (df["AF_nfe"] > 0).astype(int)

# Gene one-hot
for g in ["BRCA1", "BRCA2", "TP53", "MLH1", "MSH2"]:
    df[f"gene_{g}"] = (df["Gene"] == g).astype(int)

# Position-aware groups: 50-residue windows within each gene
df["group"] = df["Gene"] + "_" + (df["protein_pos"] // 50).astype(str)

keep = ["VariationID", "Gene", "label", "stars", "protein_pos", "group", "wt", "mut",
        "AF", "AF_sas", "AF_nfe", "in_gnomad", "seen_sas", "seen_nfe"] + \
       [c for c in df.columns if c.startswith(("wt_", "mut_", "delta_", "abs_delta_", "gene_"))
        and c not in ("wt", "mut")]
df = df[keep]

train = df[df["label"].isin(["Pathogenic", "Benign"]) & (df["stars"] >= 1)]
vus = df[df["label"] == "VUS"]
train.to_csv("data/processed/features_training.csv", index=False)
vus.to_csv("data/processed/features_vus.csv", index=False)

print(f"Training variants: {len(train):,}")
print(train["label"].value_counts().to_string())
print(f"VUS variants: {len(vus):,}")
print(f"Position groups (for cross-validation): {train['group'].nunique()}")
print("Saved: data/processed/features_training.csv and features_vus.csv")
