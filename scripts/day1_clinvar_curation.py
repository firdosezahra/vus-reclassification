#!/usr/bin/env python3
"""Day 1: Curate ClinVar missense variants for hereditary cancer genes."""
import argparse
import re
from pathlib import Path

import pandas as pd

GENES = ["BRCA1", "BRCA2", "TP53", "MLH1", "MSH2"]
MISSENSE_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
NEEDED_COLS = [
    "VariationID", "GeneSymbol", "Name", "Type", "ClinicalSignificance",
    "ReviewStatus", "Assembly", "Chromosome", "PositionVCF",
    "ReferenceAlleleVCF", "AlternateAlleleVCF", "LastEvaluated",
]


def review_stars(status):
    s = str(status).lower()
    if "practice guideline" in s:
        return 4
    if "expert panel" in s:
        return 3
    if "multiple submitters, no conflicts" in s:
        return 2
    if "single submitter" in s or "conflicting" in s:
        return 1
    return 0


def clinical_label(sig):
    base = re.split(r"[;,]", str(sig).lower())[0].strip()
    if base in ("pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"):
        return "Pathogenic"
    if base in ("benign", "likely benign", "benign/likely benign"):
        return "Benign"
    if base == "uncertain significance":
        return "VUS"
    return None


def pick_gene(symbol):
    for g in str(symbol).split(";"):
        if g in GENES:
            return g
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--min-class", type=int, default=30)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Reading ClinVar file (this can take a minute)...")
    df = pd.read_csv(args.input, sep="\t", usecols=lambda c: c in NEEDED_COLS,
                     low_memory=False)
    missing = [c for c in NEEDED_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing expected columns: {missing}")
    print(f"Total ClinVar rows: {len(df):,}")

    df = df[(df["Assembly"] == "GRCh38") & (df["Type"] == "single nucleotide variant")].copy()
    df["Gene"] = df["GeneSymbol"].apply(pick_gene)
    df = df[df["Gene"].notna()].copy()
    print(f"GRCh38 SNVs in target genes: {len(df):,}")

    parts = df["Name"].str.extract(MISSENSE_RE)
    df["ref_aa"], df["protein_pos"], df["alt_aa"] = parts[0], parts[1], parts[2]
    df = df[df["ref_aa"].notna() & (df["alt_aa"] != "Ter") & (df["ref_aa"] != df["alt_aa"])].copy()
    df["protein_pos"] = df["protein_pos"].astype(int)
    print(f"Missense variants: {len(df):,}")

    df["label"] = df["ClinicalSignificance"].apply(clinical_label)
    df["stars"] = df["ReviewStatus"].apply(review_stars)
    df = df[df["label"].notna()].copy()

    df = df.sort_values("stars", ascending=False).drop_duplicates(
        subset=["Chromosome", "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF"])

    training = df[(df["label"].isin(["Pathogenic", "Benign"])) & (df["stars"] >= 1)]
    vus = df[df["label"] == "VUS"]

    df.to_csv(outdir / "all_missense.csv", index=False)
    training.to_csv(outdir / "training_set.csv", index=False)
    vus.to_csv(outdir / "vus.csv", index=False)

    summary = (df.assign(stars_ge1=df["stars"] >= 1, stars_ge2=df["stars"] >= 2)
                 .groupby(["Gene", "label"])
                 .agg(total=("label", "size"),
                      stars_ge1=("stars_ge1", "sum"),
                      stars_ge2=("stars_ge2", "sum"))
                 .reset_index())
    summary.to_csv(outdir / "summary_counts.csv", index=False)

    print("\n=== Counts per gene and class ===")
    print(summary.to_string(index=False))

    print("\n=== Feasibility check (training set, >= 1 star) ===")
    counts = training.groupby(["Gene", "label"]).size().unstack(fill_value=0)
    for gene in GENES:
        p = int(counts.loc[gene, "Pathogenic"]) if gene in counts.index and "Pathogenic" in counts else 0
        b = int(counts.loc[gene, "Benign"]) if gene in counts.index and "Benign" in counts else 0
        flag = "OK" if min(p, b) >= args.min_class else "LOW - consider pooling or dropping this gene"
        print(f"{gene:6s} pathogenic={p:4d} benign={b:4d}  {flag}")

    print(f"\nTotal training variants: {len(training):,}")
    print(f"Total VUS (application set): {len(vus):,}")
    print(f"Files saved in: {outdir.resolve()}")


if __name__ == "__main__":
    main()
