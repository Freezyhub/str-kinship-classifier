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


# ---------------------------------------------------------------------------
# The narrative.
#
# This prose used to sit inline in views/research.py. It lives here because
# there are now two renderings of it - the Streamlit page and the static
# project page that scripts/make_project_page.py writes - and prose kept in
# two places is prose that disagrees with itself within a month. The two
# differ in layout, which is proper: they are different media. They do not
# differ in what they say.
# ---------------------------------------------------------------------------

ARCHITECTURES = [
    ("SVM", "A classical kernel-based baseline."),
    ("XGBoost", "Gradient-boosted trees tuned for non-linear feature "
                "interactions."),
    ("LightGBM", "The second gradient-boosting family, for comparison."),
    ("MLP", "Two hidden layers, dropout and batch normalisation - the "
            "feed-forward neural baseline."),
    ("TabNet", "Attention-based, built for tabular data, with interpretable "
               "sequential feature selection in its design."),
    ("LSTM", "Applied to locus-ordered sequences, to test whether recurrent "
             "modelling uncovers inter-locus dependencies."),
    ("LSTM-XGBoost", "The LSTM reused purely as an embedding generator, "
                     "feeding XGBoost."),
    ("GAT", "Each locus a graph node joined by learned attention weights, "
            "letting the network weigh pairwise locus relationships."),
]

FUNNEL = [
    ("1,600", "simulated profiles"),
    ("800", "balanced pairs"),
    ("5", "relationship categories"),
    ("160", "held-out test pairs"),
    ("158", "classified correctly"),
]

FEATURE_GROUPS = [
    ("Identity-by-state counts and proportions",
     "how many loci show zero, one or two shared alleles."),
    ("Opposing homozygote counts",
     "loci where both individuals are homozygous for different alleles, a "
     "pattern that argues strongly against relatedness."),
    ("Parent-child compatibility indicators",
     "whether an alleged parent and child share at least one allele at every "
     "locus, encoding the Mendelian constraint directly into the feature "
     "space."),
    ("Allelic gap statistics",
     "how close allele sizes are, letting the models use graded similarity "
     "rather than exact matches alone."),
]

NARRATIVE = {
    "problem_1":
        "Kinship testing on short tandem repeats underpins parentage "
        "disputes, immigration cases, disaster victim identification and "
        "sexual assault investigations. The likelihood ratio that courts rely "
        "on depends on a population-specific allele frequency database, and "
        "many laboratories - particularly in low-resource regions - cannot "
        "readily obtain or afford one. Where a database is absent, outdated, "
        "or borrowed from a demographically distant population, the resulting "
        "figures rest on a weaker foundation.",
    "problem_2":
        "A second obstacle is trust. A classifier that returns a "
        "relationship label without any account of its reasoning is hard to "
        "defend under cross-examination, and courts have grown wary of opaque "
        "algorithmic output in evidentiary contexts.",
    "built":
        "An end-to-end pipeline addressing three pressure points together - "
        "classification accuracy, explainability and reporting automation - "
        "which the paper notes no single prior study brings together.",
    "prior_work":
        "The higher single-relationship figures above were obtained on binary "
        "tasks. Separating five categories at once is a harder problem, which "
        "accounts for the modestly lower ceiling here.",
    "design":
        "A quantitative, positivist design: kinship classification treated as "
        "an empirically testable problem, with standardised replicable "
        "metrics rather than subjective judgement as the basis for comparing "
        "models. Consent and privacy constraints around human genetic case "
        "data drove the decision to simulate profiles rather than collect "
        "them.",
    "panel":
        "24 autosomal loci - the 13 original CODIS core loci together with "
        "D10S1248, D12S391, D19S433, D1S1656, D22S1045, D2S1338, D2S441, "
        "D6S1043, Penta D, Penta E and SE33.",
    "features_intro":
        "17 features derived from the reasoning a forensic analyst applies "
        "manually, rather than raw genotypes fed straight into each model:",
    "features_note":
        "Computed identically for all eight models, so the comparison is "
        "fair.",
    "lr_benchmark":
        "A classical LR was computed independently for the same test pairs "
        "using the same allele frequency data, one relationship hypothesis at "
        "a time against the unrelated alternative. Per-locus indices combine "
        "multiplicatively across the 24 loci under linkage equilibrium, in "
        "log space for numerical stability, and the posterior follows from "
        "Bayes' theorem at a 1:1 prior - the convention absent case-specific "
        "prior information.",
    "lr_formula_note":
        "This is the arithmetic the Relationship testing page runs.",
    "architectures_intro":
        "Trained and compared under an 80:20 train-test split with five-fold "
        "group-aware cross-validation.",
    "inputs_intro":
        "The eight did not all consume the same tensor, though all derive "
        "from the same genotype pairs:",
    "explainability_intro":
        "SHAP values came from a TreeExplainer fitted on 200 background "
        "training instances, giving both global summaries and per-prediction "
        "attributions. The reporting stage closes the pipeline:",
    "scibert_warning":
        "**SciBERT classifies; it does not write.** It reads a flattened "
        "string of the case facts and returns one of eleven "
        "relationship-and-conclusion labels by argmax. That label selects a "
        "hand-written template, which is then filled. Every word of the "
        "conclusion was written by the researchers. All generated text is a "
        "proposal requiring analyst review, not a finished report.",
    "axis_note":
        "The axis starts at 94%, not zero, because the eight accuracies span "
        "95.00% to 98.75% and would otherwise be indistinguishable. Read the "
        "gaps, not the absolute bar lengths.",
    "results_1":
        "XGBoost, LightGBM and TabNet each reached **98.75%** accuracy - 158 "
        "of the 160 test pairs. XGBoost took the strongest overall result, "
        "while TabNet matched it with built-in interpretability the boosted "
        "trees do not share. SVM, MLP and GAT clustered at 98.125%; the "
        "highest ROC-AUC of all eight, 99.94%, went to the MLP.",
    "results_2":
        "The standalone LSTM was weakest at **95.00%**, consistent with the "
        "expectation that recurrent architectures suit genuinely sequential "
        "data and STR loci carry no inherent order. Reused as a feature "
        "extractor inside the hybrid, the same network rose to 96.875% - its "
        "value lies in representation learning, not end-to-end prediction.",
    "results_3":
        "The GAT gained comparatively little from explicit graph modelling, "
        "which suggests the engineered IBS and compatibility features had "
        "already captured most of the relational signal.",
    "interactions_note":
        "The off-diagonal panels show where one feature changes what another "
        "is worth. `count_pc_compatible` against `count_ibs0` is the "
        "clearest: once a pair already fails Mendelian compatibility at "
        "several loci, further loci sharing no allele add little - the "
        "exclusion has already been made.",
    "lr_caption":
        "Rebuilding that benchmark turned up two errors in the per-locus "
        "index formulas. What correcting them changes is measured on the "
        "project page; it does not alter the finding above.",
    "report_drafting":
        "The fine-tuned SciBERT reached **93.0%** test accuracy, a macro F1 "
        "of 88.6% and a weighted F1 of 90.8%, with perfect per-class "
        "precision and recall for most relationship-outcome categories. The "
        "one label it never got right was the inconclusive full-sibling "
        "outcome - a class that is inherently ambiguous even for expert "
        "analysts.",
    "ethics":
        "The work involved no human subjects, animal subjects or human "
        "tissue. Ethical exemption was confirmed via the University of "
        "Greater Manchester's Form RE1 Research Ethics Checklist, reviewed by "
        "the School/Centre Research Ethics Officer. All STR profiles were "
        "synthetically generated, with likelihood-ratio calculations drawing "
        "on published population allele-frequency data.",
}


# ---------------------------------------------------------------------------
# The project page's own prose
#
# home.py renders these in Streamlit and scripts/make_project_page.py renders
# them as a static page. They live here for the same reason NARRATIVE does:
# the moment the same sentence exists in two files, the two drift, and the
# reader meets whichever copy happens to be in front of them.
# ---------------------------------------------------------------------------
PROJECT_LEDE = (
    "This site is a **means of testing that research**, not a second study. "
    "The index arithmetic, the 24 loci, the five categories and the "
    "conclusion templates are the study's own. Open **Relationship testing** "
    "to run a pair through it, or **The research** for what the paper found."
)

GLANCE = [
    ("Question", "Can a classifier separate five kinship categories from "
                 "24 autosomal STR loci, explain itself, and draft its own "
                 "conclusion?"),
    ("Why it matters", "The likelihood ratio courts rely on needs a "
                       "population-specific allele frequency database. Many "
                       "laboratories, particularly in low-resource regions, "
                       "cannot readily obtain or afford one."),
    ("Data", "1,600 simulated profiles forming 800 balanced pairs, split at "
             "whole-pedigree level"),
    ("Models", "Eight architectures on one shared feature set"),
    ("Best result", "XGBoost: 98.75% test accuracy, 98.75% weighted F1"),
    ("Explainability", "SHAP TreeExplainer; the top features are the ones an "
                       "analyst would weigh by hand"),
    ("Reporting", "A fine-tuned SciBERT classifier selects one of eleven "
                  "conclusion templates, at 93.0% accuracy"),
    ("Benchmark", "Strong concordance with a classical likelihood ratio "
                  "computed on the same pairs"),
]

CAVEATS_LEDE = (
    "Every row below is a limit on what the numbers on this site mean. They "
    "are stated here rather than repeated above each form."
)

# The app's own "Model in this app" row names whichever bundle is loaded, so
# it is built at runtime in home.py and cannot live in this list. The static
# page states the demo case, which is what a visitor who has not replaced
# artifacts/ will meet.
MODEL_CAVEAT_STATIC = (
    "**Demo model.** The interface ships with a small model trained here on "
    "simulated profiles so that it works out of the box. Its accuracy is "
    "**not** the paper's 98.75%: that figure belongs to the study's own "
    "XGBoost model, trained in the research notebook. Replace the files in "
    "`artifacts/` with the notebook's output to see it."
)

CAVEATS = [
    ("Data", "Every profile behind this work was **simulated**, not "
             "collected. Simulated profiles carry no allele drop-out, "
             "stutter, degradation or genotyping error, so every accuracy "
             "quoted is an upper bound rather than an estimate of casework "
             "performance."),
    ("Model in this app", MODEL_CAVEAT_STATIC),
    ("Population", "Every per-locus index is weighted by allele frequencies "
                   "from one population database. Against a different "
                   "population the arithmetic stays correct and the numbers "
                   "change."),
    ("Generalisation", "The pipeline has not been evaluated on independent "
                       "populations, laboratory-generated profiles, degraded "
                       "samples, mutation events or operational casework."),
    ("Conclusion text", "The wording is one of the study's eleven fixed "
                        "templates. In the research a fine-tuned SciBERT "
                        "classifier selects which one; in the app the "
                        "selection is made from the computed index, so the "
                        "conclusion can never contradict the table above it."),
    ("Status", "A **proof of concept and a methods demonstration**. Not "
               "validated for forensic or legal use, not accredited, and not "
               "to be relied upon for any decision about a real "
               "relationship."),
]

FIGURE_PROVENANCE = (
    "Figures on **The research** page are the paper's. Figures on the project "
    "page are this repository's own. They are never mixed."
)

# The sidebar, in the app's own order. app.py names these pages; the static
# site repeats the list so a reader meets the same four words in the same
# order. The slug is the static site's folder.
PAGES = [
    ("project", "Project", "home"),
    ("relationship-testing", "Relationship testing", "biotech"),
    ("research", "The research", "science"),
    ("code", "Code", "code"),
]

SIDEBAR_NOTE = ("Simulated training data. Methods demonstration only - not "
                "validated for forensic casework.")

RESEARCH_TABS = [
    ("", "Summary"),
    ("methodology", "Methodology"),
    ("architecture", "Architecture"),
    ("results", "Results"),
    ("limitations", "Limitations"),
]
