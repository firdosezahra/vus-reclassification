#!/usr/bin/env python3
"""Extract REVEL scores and report coverage per class."""
import pandas as pd

df = pd.read_csv("data/processed/revel_annotated.hg38_multianno.txt", sep="\t", low_memory=False)
df = df.rename(columns={df.columns[-3]: "VariationID", df.columns[-2]: "label", df.columns[-1]: "Gene"})

revel_col = [c for c in df.columns if c.lower().startswith("revel")][0]
df["REVEL"] = pd.to_numeric(df[revel_col], errors="coerce")

out = df[["VariationID", "label", "Gene", "REVEL"]].drop_duplicates("VariationID")
out.to_csv("data/processed/features_revel.csv", index=False)

print(f"Total variants: {len(out):,}\n")
summary = out.groupby("label").agg(n=("REVEL", "size"),
                                   with_REVEL=("REVEL", lambda s: round(100 * s.notna().mean(), 1)),
                                   median_REVEL=("REVEL", "median")).reset_index()
summary = summary.rename(columns={"with_REVEL": "% with REVEL"})
print(summary.to_string(index=False))
print("\nCoverage by gene (% with REVEL):")
print(out.groupby("Gene")["REVEL"].apply(lambda s: round(100 * s.notna().mean(), 1)).to_string())
print("\nSaved: data/processed/features_revel.csv")
