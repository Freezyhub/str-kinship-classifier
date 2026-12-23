"""What the paper reports, as data.

Every figure here is lifted from "Explainable Machine Learning for STR-based
Kinship Classification with SciBERT-Supported Report Drafting" (Akande,
Hewage, Ogunlola, Adesola, Samuel and Oladiran, University of Greater
Manchester). Nothing is estimated, rounded differently or recomputed: if a
number appears on this page it appears in the paper.

This matters because the app also produces numbers of its own, from a model
trained here on simulated profiles. The two must never be mixed, so they are
kept in separate modules and labelled separately wherever both are shown.
"""

from typing import Dict, List

import pandas as pd

TITLE = ("Explainable Machine Learning for STR-based Kinship Classification "
         "with SciBERT-Supported Report Drafting")
AUTHORS = ("Afeez Oluwaseun Akande, Pradeep Hewage, Ogunlola John Olalere, "
           "Adedeji Edward Adesola, Daniel Ndifreke Samuel and "
           "Oluwatosin Henry Oladiran")
INSTITUTION = "University of Greater Manchester, Bolton, England"

# --------------------------------------------------------------------------
# Headline figures
# --------------------------------------------------------------------------

HEADLINES = [
    ("98.75%", "Best test accuracy", "XGBoost, LightGBM and TabNet alike"),
    ("8", "Architectures compared", "on one shared feature set"),
    ("24", "Autosomal STR loci", "13 CODIS core plus 11"),
    ("93.0%", "SciBERT report accuracy", "eleven-class conclusion selection"),
]

# --------------------------------------------------------------------------
# Table I, verbatim
# --------------------------------------------------------------------------

MODEL_TABLE = pd.DataFrame(
    [
        ("XGBoost", 98.27, 98.75, 98.75, 98.75, 98.87, 99.81, 99.75),
        ("LightGBM", 97.94, 98.75, 98.75, 98.75, 98.87, 99.85, 99.70),
        ("TabNet", 98.12, 98.75, 98.75, 98.75, 98.87, 99.58, 99.65),
        ("SVM", 97.17, 98.125, 98.12, 98.125, 98.38, 99.66, 99.66),
        ("MLP", 97.48, 98.125, 98.12, 98.125, 98.38, 99.94, 99.84),
        ("GAT", 97.33, 98.125, 98.12, 98.125, 98.38, 99.47, 99.54),
        ("LSTM-XGBoost (hybrid)", 96.69, 96.875, 96.85, 96.875, 96.91, 99.47, 99.31),
        ("LSTM (standalone)", 97.18, 95.00, 94.99, 95.00, 95.44, 99.00, 99.83),
    ],
    columns=["Model", "CV F1 (weighted)", "Accuracy", "F1 (weighted)",
             "Recall (weighted)", "Precision (weighted)", "ROC-AUC (macro)",
             "PR-AUC (micro)"],
)

# --------------------------------------------------------------------------
# What SHAP found
# --------------------------------------------------------------------------

SHAP_FEATURES = [
    ("count_ibs0", "Loci sharing no allele", "unrelated"),
    ("count_ibs1", "Loci sharing one allele", "half siblings"),
    ("count_pc_compatible", "Loci consistent with parent-child", "unrelated"),
    ("count_ibs2", "Loci sharing both alleles", "full siblings"),
    ("prop_ibs1", "Share of loci sharing one allele", "avuncular"),
    ("std_best_gap", "Spread of the closest allele distances", "half siblings"),
    ("mean_best_gap", "Mean closest allele distance", "half siblings"),
    ("mean_min_gap", "Mean smallest allele distance", "half siblings"),
    ("prop_ibs2", "Share of loci sharing both alleles", "full siblings"),
    ("std_min_gap", "Spread of smallest allele distances", "half siblings"),
    ("pc_inconsistent_loci", "Loci breaking parent-child compatibility",
     "parent-child"),
    ("count_opp_homozygotes", "Both homozygous, different alleles", "unrelated"),
    ("prop_opp_homozygotes", "Share of opposing homozygotes", "unrelated"),
    ("prop_ibs0", "Share of loci sharing no allele", "unrelated"),
    ("missing_loci", "Loci not typed", "none"),
    ("total_loci", "Loci on the panel", "none"),
]

SHAP_NOTE = (
    "Order and dominant class are read from the paper's own figure, which is "
    "reproduced above. The paper prints no table of SHAP values, so no "
    "numbers are quoted here: the figure is the record, and inventing "
    "magnitudes to redraw it would add nothing the source supports."
)

SHAP_FINDING = (
    "The four features at the top are the ones a forensic analyst weighs by "
    "hand - how many loci share no allele, one allele, both alleles, and how "
    "many are consistent with a parent-child transmission. That the model "
    "leans on these rather than on incidental correlations is the argument "
    "that its accuracy rests on biologically coherent reasoning."
)

SHAP_PER_CLASS = (
    "The stacked colours carry a second finding. No single feature decides "
    "every class: **count_ibs2** is almost entirely full-sibling evidence, "
    "**count_ibs0** and **count_pc_compatible** are what separate unrelated "
    "pairs, and **count_ibs1** is where the half-sibling and avuncular "
    "classes live - which is precisely the pair the method cannot tell apart. "
    "The two features at the bottom, `missing_loci` and `total_loci`, "
    "contribute nothing at all: with a complete 24-locus panel they never "
    "vary, so the model correctly ignores them."
)

# --------------------------------------------------------------------------
# The paper's own figures
# --------------------------------------------------------------------------

FIGURES = {
    "pipeline": (
        "figures/pipeline.png",
        "The study's workflow, from STR genotype data through exploratory "
        "analysis and feature engineering to eight models, selection, "
        "explainability and the SciBERT report.",
    ),
    "table1": (
        "figures/table1.png",
        "Table I as printed: classification performance of all eight models "
        "on the STR kinship test set.",
    ),
    "shap_importance": (
        "figures/shap-importance.png",
        "Mean absolute SHAP value per feature for XGBoost, split by the "
        "relationship class each contribution supports.",
    ),
    "shap_interactions": (
        "figures/shap-interactions.png",
        "SHAP interaction values among the five strongest features.",
    ),
}


# --------------------------------------------------------------------------
# The pipeline, stage by stage
# --------------------------------------------------------------------------

STAGES = [
    ("Simulate", "1,600 synthetic profiles over 24 loci, built from published "
                 "allele frequencies under Mendelian inheritance and "
                 "Hardy-Weinberg assumptions."),
    ("Pair", "800 balanced pairwise comparisons across five relationship "
             "categories, split at whole-pedigree level so no family appears "
             "in both training and test."),
    ("Engineer", "17 features encoding the reasoning an analyst applies by "
                 "hand: IBS counts, opposing homozygotes, parent-child "
                 "compatibility and allelic gaps."),
    ("Train", "Eight architectures under one 80:20 split with five-fold "
              "group-aware cross-validation."),
    ("Benchmark", "A classical likelihood ratio computed independently for "
                  "the same test pairs, hypothesis by hypothesis."),
    ("Explain", "SHAP TreeExplainer on 200 background instances, giving both "
                "global and per-prediction attributions."),
    ("Draft", "A fine-tuned SciBERT classifier selects one of eleven "
              "relationship-and-conclusion templates for analyst review."),
]

# --------------------------------------------------------------------------
# Methodology
# --------------------------------------------------------------------------

LOCI = ("CSF1PO, D10S1248, D12S391, D13S317, D16S539, D18S51, D19S433, "
        "D1S1656, D21S11, D22S1045, D2S1338, D2S441, D3S1358, D5S818, "
        "D6S1043, D7S820, D8S1179, FGA, Penta D, Penta E, SE33, TH01, "
        "TPOX, vWA")

DATASET_FACTS = [
    ("Profiles simulated", "1,600"),
    ("Pairwise comparisons", "800, balanced"),
    ("Loci per profile", "24 autosomal STR"),
    ("Relationship categories", "Parent-child, full sibling, half sibling, "
                                "avuncular, unrelated"),
    ("Split", "80:20, five-fold group-aware cross-validation"),
    ("Test pairs", "160, of which 158 were classified correctly"),
    ("Leakage control", "Partitioned at whole-pedigree level; an automated "
                        "audit confirmed no individual, founder or family "
                        "identifier crossed partitions"),
    ("Fitted on training data only", "Feature scaling, feature selection and "
                                     "hyperparameter tuning"),
    ("Ethics", "No human subjects. Exemption confirmed via Form RE1, "
               "University of Greater Manchester"),
]

MODEL_INPUTS = [
    ("SVM, XGBoost, LightGBM, MLP, TabNet", "The 17 aggregate engineered "
                                            "features"),
    ("LSTM", "A sequence of 24 loci with 9 comparison features each, ordered "
             "alphabetically by locus name"),
    ("GAT", "Each locus a node with 9-dimensional attributes; edges fully "
            "connected in both directions with self-loops"),
    ("LSTM-XGBoost hybrid", "The LSTM's 128-dimensional embedding fed to "
                            "XGBoost as input"),
]

SCIBERT_FACTS = [
    ("Base checkpoint", "allenai/scibert_scivocab_uncased"),
    ("Task", "Eleven-class classification over combined relationship and "
             "conclusion categories"),
    ("Learning rate", "3 x 10^-5"),
    ("Epochs", "6"),
    ("Validation macro F1", "86.2%"),
    ("Test accuracy", "93.0%"),
    ("Test macro F1", "88.6%"),
    ("Test weighted F1", "90.8%"),
    ("The one class it missed", "The inconclusive full-sibling outcome, "
                                "ambiguous even for expert analysts"),
]

LIMITATIONS = [
    "The data are synthetic and carry no allele drop-out, stutter, partial "
    "degradation or genotyping error, so the accuracies are an upper bound "
    "rather than an estimate of casework performance.",
    "Mutation, population substructure and null alleles were not modelled, "
    "which restricts the evaluation to idealised single-source profiles.",
    "Training profiles were generated from one population-specific frequency "
    "database, so the findings demonstrate in-distribution feasibility, not "
    "population-independent validity.",
    "The pipeline has not been evaluated on independent populations, "
    "laboratory-generated profiles, degraded samples or operational casework.",
    "The SciBERT module occasionally produces awkward phrasing that an "
    "analyst must correct before use.",
]

FUTURE_WORK = [
    "Validate against real forensic casework.",
    "Extend to X-STR, SNP and next-generation sequencing markers to "
    "strengthen distant-relationship inference.",
    "Add uncertainty quantification and cross-population validation to "
    "improve calibration and international transferability.",
]

CONCLUSION = (
    "The study demonstrates the technical feasibility of applying explainable "
    "machine learning to idealised, synthetically generated autosomal STR "
    "comparisons. It establishes a proof of concept, not a validated "
    "alternative to forensic likelihood-ratio analysis."
)

LR_FINDING = (
    "Comparing the best classifier against LR-based hypothesis testing on the "
    "same test pairs showed strong concordance: the predicted class "
    "consistently aligned with the hypothesis the LR favoured. The practical "
    "distinction is scope. The likelihood ratio weighs one hypothesis against "
    "an alternative at a time and needs a population-specific allele "
    "frequency database; the trained classifier separates five categories at "
    "once and does not consult that database at inference time."
)


def related_work() -> List[Dict[str, str]]:
    """The studies the paper positions itself against."""
    return [
        {"Study": "Khalid and Nafea", "Task": "Paternity, 15 loci, Iraqi families",
         "Reported": "99.3%", "Scope": "Binary parent-child"},
        {"Study": "Khalid and Khamiss", "Task": "Missing-person identification",
         "Reported": "99.7%", "Scope": "One relationship category"},
        {"Study": "Sorgic et al.", "Task": "Detecting incestuous relations",
         "Reported": "90.05%", "Scope": "Several hypotheses"},
        {"Study": "This paper", "Task": "Five categories, 24 loci",
         "Reported": "98.75%", "Scope": "Multi-class, explained, reported"},
    ]
