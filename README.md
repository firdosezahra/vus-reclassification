# Variant-level ESM-2 scoring of missense VUS in hereditary cancer genes

A machine-learning pipeline that uses a protein language model (ESM-2) and a supervised classifier to separate pathogenic from benign missense variants in BRCA1, BRCA2, TP53, MLH1 and MSH2, benchmarks it against REVEL, and prioritises variants of uncertain significance (VUS) for expert review.

BSc Bioinformatics final-year project, Garden City University. Author: Zahra Firdose. Status: one-week scaled-down version completed (28 November 2026). Research use only; not for clinical use.

## Question

Can a protein language model (ESM-2), alone or with simple amino acid features, classify pathogenic vs benign missense variants in BRCA1, BRCA2, TP53, MLH1 and MSH2 as well as REVEL, and how many VUS can be prioritised for expert review?

## Results at a glance

| Output | Result |
| --- | --- |
| Labelled training variants (ClinVar, >= 1 star) | 2,615 (929 pathogenic, 1,686 benign) |
| VUS scored | 9,573 |
| Pathogenic-like calls (candidates for review) | 695 |
| Benign-like calls (candidates for review) | 2,245 |
| Uncertain (no call) | 6,633 |
| Temporal validation: variants that were VUS in Nov 2022 and are now classified | 317 |
| Temporal AUROC, variant-level model | 0.852 (95% CI 0.797 to 0.917) |
| Temporal AUROC, REVEL | 0.904 (95% CI 0.858 to 0.942) |
| VUS with no South Asian or European gnomAD frequency evidence | 82.7% |

The calls on VUS are prioritisation candidates for expert curation, not clinical reclassifications. The temporal check is the pipeline's validation: a model trained only on 2022 labels was tested on variants that later moved from VUS to a definite classification. [TODO: add precision / NPV at the chosen thresholds from results/reclassified_check.csv and results/summary_counts.csv.]

## AI/ML and statistical modeling approach

- **Protein language model features.** ESM-2 (esm2_t30_150M_UR50D) is used zero-shot: the log-likelihood ratio of the mutant vs the reference residue at each position, with no fine-tuning.
- **Supervised model.** [TODO: model type from scripts/train_with_esm.py] trained on the ESM-2 score, amino acid substitution features, gnomAD population-frequency features and position groups.
- **Leakage control.** Cross-validation is 5-fold grouped by 50-residue position windows, so neighbouring variants never sit in both train and test.
- **Gene-prior ablation.** Adding gene identity as a feature raised pooled AUROC from 0.913 to 0.947 through class prior alone, so the final model uses variant-level features only.
- **Uncertainty.** Bootstrap 95% confidence intervals for per-gene AUROC differences and for the temporal validation.
- **Time-split validation.** Train on the November 2022 ClinVar snapshot, test on variants that were VUS then and are classified now.
- **Interpretability.** SHAP explanations (global beeswarm and four case studies); ESM-2 features dominate.
- **Baselines.** REVEL, a baseline model without ESM-2, and the ESM-2 score alone.

## Data

- ClinVar variant_summary, downloaded 21 November 2026 (GRCh38 missense SNVs); November 2022 snapshot used for temporal validation
- gnomAD v4.1 exome and genome frequencies via ANNOVAR hg38 (South Asian and non-Finnish European)
- REVEL via ANNOVAR hg38 (benchmark)
- UniProt canonical protein sequences (P38398, P51587, P04637, P40692, P43246)

## Pipeline

1. scripts/day1_clinvar_curation.py: curate labels and VUS set
2. scripts/make_avinput.py: build ANNOVAR input
3. ANNOVAR gnomAD annotation, then scripts/gnomad_features.py
4. ANNOVAR REVEL annotation, then scripts/revel_features.py
5. scripts/build_features.py: amino acid features, gnomAD features, position groups
6. ESM-2 (esm2_t30_150M_UR50D) log-likelihood ratio, run on Google Colab, output data/processed/esm_features.csv
7. scripts/train_baseline.py, scripts/train_with_esm.py: first model comparison
8. scripts/ablation_gene.py, scripts/gene_bootstrap.py, scripts/esm_alone_vs_model.py, scripts/bootstrap_ci.py: gene-prior check and per-gene confidence intervals
9. scripts/population_analysis.py: South Asian vs European gnomAD analysis
10. scripts/score_vus_variant_level.py: score VUS with the final model
11. scripts/shap_explain.py: SHAP explanations
12. scripts/plot_roc_final.py: final ROC curves
13. scripts/reclassified_check.py and scripts/temporal_validation.py: checks on variants that were VUS in 2022

## Main results

Per-gene AUROC, 5-fold cross-validation grouped by 50-residue position windows:

| Gene  | ESM-2 score alone | Variant-level model | REVEL |
| ----- | ----------------- | ------------------- | ----- |
| BRCA1 | 0.915             | 0.920               | 0.913 |
| BRCA2 | 0.909             | 0.929               | 0.908 |
| MLH1  | 0.915             | 0.921               | 0.804 |
| MSH2  | 0.932             | 0.926               | 0.919 |
| TP53  | 0.847             | 0.839               | 0.972 |

- A zero-shot ESM-2 score is comparable to REVEL in BRCA1, BRCA2 and MSH2, better in MLH1 (only 39 benign variants) and clearly worse in TP53 (bootstrap 95% confidence intervals in results/gene_bootstrap_differences.csv).
- The supervised model adds no clearly measurable gain over the raw ESM-2 score in any gene.
- Temporal validation: trained only on variants labelled pathogenic or benign in the November 2022 ClinVar snapshot (982 variants with features) and tested on 317 variants that were VUS in 2022 and are classified now. AUROC 0.852 (95% CI 0.797 to 0.917) for the variant-level model, 0.853 for the ESM-2 score alone and 0.904 (0.858 to 0.942) for REVEL; the intervals overlap (results/temporal_validation.csv).
- 82.7% of VUS (7,932 of 9,587) have no frequency evidence in South Asian or European gnomAD data. [TODO: reconcile 9,587 with the 9,573 VUS scored.]
- South Asian-only variants are more often VUS than variants seen in both populations (65.0% vs 28.4%), but not more often than European-only variants (65.0% vs 70.1%).

## Figures

[![Per-gene ROC curves](results/figures/roc_per_gene_final.png)](results/figures/roc_per_gene_final.png)

*Per-gene ROC curves: REVEL, ESM-2 score alone and the variant-level model (5-fold position-grouped cross-validation). MLH1 has only 39 benign variants.*

[![Pooled ROC and precision-recall curves](results/figures/roc_pr_pooled_final.png)](results/figures/roc_pr_pooled_final.png)

*ROC and precision-recall curves pooled across the five genes.*

[![SHAP summary](results/figures/shap_beeswarm.png)](results/figures/shap_beeswarm.png)

*SHAP summary for the final model: the ESM-2 features dominate.*

## Limitations

- ClinVar has no ancestry labels; population groups are gnomAD frequency proxies and gnomAD has far fewer South Asian samples.
- MLH1 has only 39 benign variants; TP53 performance is clearly below REVEL.
- REVEL training data may overlap with ClinVar labels, and REVEL is a general tool while the model is trained on these genes.
- The temporal check uses one 2022 snapshot and only 317 test variants (MLH1 has no benign test variants), and labs may have used REVEL when reclassifying, which can favour REVEL. There is no external test set, and only the 150M-parameter ESM-2 model was used.
- Precision and NPV thresholds are measured on labelled variants, whose pathogenic fraction is higher than among VUS.
- Predicted probabilities are not calibrated.

## How to run

```
conda env create -f environment.yml
conda activate vus-project
python scripts/day1_clinvar_curation.py --input data/raw/variant_summary.txt.gz --outdir results
```

Then follow the pipeline order above. ANNOVAR (with gnomAD v4.1 and REVEL for hg38) must be installed separately, and ESM-2 features are generated on Google Colab (GPU) and saved as data/processed/esm_features.csv. 
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/firdosezahra/vus-reclassification/blob/main/notebooks/esm2_llr.ipynb)
