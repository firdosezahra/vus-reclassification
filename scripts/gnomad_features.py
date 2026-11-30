#!/usr/bin/env python3
"""Merge gnomAD frequencies with labels and report coverage per class."""
import numpy as np
import pandas as pd

df = pd.read_csv("data/processed/annotated.hg38_multianno.txt", sep="\t", low_memory=False)

# The last three columns are the extras carried through: VariationID, label, Gene
df = df.rename(columns={df.columns[-3]: "VariationID", df.columns[-2]: "label", df.columns[-1]: "Gene"})


def col(name):
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index)


# Use exome frequency, and fall back to genome where exome is missing
for tag in ["AF", "AF_sas", "AF_nfe"]:
    df[tag] = col(f"gnomad41_exome_{tag}").fillna(col(f"gnomad41_genome_{tag}"))

out = df[["VariationID", "label", "Gene", "Chr", "Start", "Ref", "Alt", "AF", "AF_sas", "AF_nfe"]]
out.to_csv("data/processed/features_gnomad.csv", index=False)

print(f"Total variants: {len(out):,}\n")
rows = []
for lab, g in out.groupby("label"):
    rows.append({
        "label": lab,
        "n": len(g),
        "% with gnomAD AF": round(100 * g["AF"].notna().mean(), 1),
        "% seen in SAS": round(100 * (g["AF_sas"] > 0).mean(), 1),
        "% seen in NFE": round(100 * (g["AF_nfe"] > 0).mean(), 1),
        "median AF (if seen)": g["AF"][g["AF"] > 0].median(),
    })
print(pd.DataFrame(rows).to_string(index=False))
print("\nSaved: data/processed/features_gnomad.csv")
