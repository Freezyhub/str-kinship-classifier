# Model card - STR kinship classifier

## Overview

| | |
| --- | --- |
| **Task** | Multi-class classification of the biological relationship between two people from their autosomal STR profiles |
| **Classes** | parent_child, full_sibs, half_sibs, avuncular, unrelated |
| **Input** | 24 STR loci, two alleles per locus per person, reduced to 16 pair-level features |
| **Output** | A predicted class and a probability over all five classes |
| **Candidates** | SVM (RBF), XGBoost, LightGBM, MLP, TabNet, GATv2 graph attention network |
| **Final model** | Chosen by the declared selection rule; recorded in `artifacts/model_card.json` |
| **Status** | Research demonstration. **Not validated for forensic or legal use** |

## Intended use

Demonstrating a methods comparison: whether learned models on aggregated
locus-comparison features can recover kinship, and how that compares with the
classical likelihood ratio. It is a portfolio and teaching artefact.

**Out of scope:** casework, court, immigration testing, disaster victim
identification, or any decision affecting a real person. The model has never
seen a real profile.

## Training data

Simulated. Profiles are generated under Mendelian inheritance from per-locus
allele ranges resembling commercial STR kits, then paired into the five
relationship classes with families as the unit of generation.

What the simulation does **not** reproduce: allele drop-out and drop-in,
stutter, degraded or partial profiles, mixtures, mutation between generations,
population substructure, linkage between nearby markers, and the correlation
structure of real allele frequency distributions.

Because of this the reported accuracy is an **upper bound**. Real-sample
performance would be lower, and by an unknown margin. The comparison *between*
models remains meaningful, since every model saw the same data.

## Features

Per locus: IBS count (0, 1, 2), opposing-homozygote flag, parent-child
compatibility flag, minimum and best allele gap. Aggregated across 24 loci into
16 features: six counts, four proportions, four gap statistics, and two
housekeeping counts.

Two caveats recorded during the feature audit:

- `total_loci` and `missing_loci` are constant on complete data and carry no
  information.
- `pc_inconsistent_loci` is identical to `count_ibs0` by construction
  (r = 1.000). Both are retained for fidelity to the original work, but SHAP
  attribution splits credit between them arbitrarily and should be read as one
  feature, not two.

## Evaluation

One family-grouped held-out test split (20%), plus stratified family-grouped
cross-validation folds computed once and reused by every model. Scaling is
fitted inside each fold. No family appears on both sides of any split.

Metrics: weighted F1 (primary), accuracy, macro ROC AUC, PR AUC, multiclass
Brier score and top-label ECE for calibration, plus fit and predict time.

Significance is tested rather than assumed: Wilcoxon signed-rank on fold
scores, McNemar's exact test on test predictions.

The chosen model is also benchmarked against the **classical kinship likelihood
ratio** on the same test pairs (notebook Section 17), with allele frequencies
estimated from the training split only. Both methods are scored on four classes,
with half siblings and avuncular merged, because the LR assigns them identical
coefficients and cannot separate them even in principle.

## Selection rule

Declared in the notebook before any model is trained:

1. Highest mean cross-validated F1 leads.
2. Any model within one standard deviation of the leader counts as **tied**.
3. Ties break on, in order: stability (lower fold variance), calibration
   (lower Brier score), explainability (exact SHAP attribution preferred over
   sampled approximation), then cost (fit and inference time).

Fixing the rule in advance is what stops the result from being chosen after
the fact.

## Known limitations

- **Half siblings and avuncular pairs are not separable.** Their Cotterman
  coefficients are identical (k0 = 0.5, k1 = 0.5, k2 = 0). No method using
  unlinked autosomal STRs alone can tell them apart, this model included. Most
  of the confusion matrix's error mass sits there.
- Five classes only; real casework includes grandparent-grandchild, cousins
  and more distant relationships.
- Single simulated population; no theta correction for substructure.
- Loci assumed independent.
- Probabilities are calibrated on simulated data, so a reported 90% means 90%
  *in the simulation*, not in casework.

## Reproducing

Seed 42 throughout. `notebooks/STR_Kinship_Research.ipynb` runs the full
comparison and writes the artifacts; `scripts/make_demo_artifacts.py` builds
the small demo model committed to this repository.

The artifacts committed here are tagged `demo_artifacts: true` in
`artifacts/model_card.json` and the app labels them on every page, so demo
output cannot be mistaken for research results.
