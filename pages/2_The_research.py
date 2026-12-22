"""The research, explained from the paper.

Five tabs, in the order a reader needs them: what was asked, how it was done,
what was built, what came out, and what none of it yet supports. A sixth tab
holds this app's own rebuilt numbers, kept apart from the paper's so the two
can never be read as one set of results.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from kinship import infographics as G
from kinship import research as RS
from kinship import ui

bundle = ui.get_bundle()
ui.sidebar_about(bundle)

st.title("The research")
st.caption(RS.TITLE)

summary, methodology, architecture, results, rebuilt, limits = st.tabs(
    ["Summary", "Methodology", "Architecture", "Results",
     "Reproduced here", "Limitations"])


@st.cache_data(show_spinner=False)
def _load_csv(name):
    """A measurement written into artifacts/ by a script, or None if the
    script has not been run."""
    import os

    from kinship import model_io

    path = os.path.join(model_io.ARTIFACT_DIR, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def two_column_table(rows, left="", right="  "):
    frame = pd.DataFrame(rows, columns=[left, right])
    st.table(frame.set_index(left))


# ---------------------------------------------------------------------------
with summary:
    st.markdown("#### The problem")
    st.markdown(
        "Kinship testing on short tandem repeats underpins parentage "
        "disputes, immigration cases, disaster victim identification and "
        "sexual assault investigations. The likelihood ratio that courts rely "
        "on depends on a population-specific allele frequency database, and "
        "many laboratories - particularly in low-resource regions - cannot "
        "readily obtain or afford one. Where a database is absent, outdated, "
        "or borrowed from a demographically distant population, the resulting "
        "figures rest on a weaker foundation."
    )
    st.markdown(
        "A second obstacle is trust. A classifier that returns a "
        "relationship label without any account of its reasoning is hard to "
        "defend under cross-examination, and courts have grown wary of opaque "
        "algorithmic output in evidentiary contexts."
    )

    st.markdown("#### What was built")
    st.html(G.tiles(RS.HEADLINES))
    st.markdown("")
    st.markdown(
        "An end-to-end pipeline addressing three pressure points together - "
        "classification accuracy, explainability and reporting automation - "
        "which the paper notes no single prior study brings together."
    )
    st.html(G.pipeline(RS.STAGES))

    st.markdown("#### Where it sits among prior work")
    st.dataframe(pd.DataFrame(RS.related_work()), hide_index=True,
                 use_container_width=True)
    st.caption(
        "The higher single-relationship figures above were obtained on binary "
        "tasks. Separating five categories at once is a harder problem, which "
        "accounts for the modestly lower ceiling here."
    )

    st.markdown("#### Conclusion")
    st.info(RS.CONCLUSION)

# ---------------------------------------------------------------------------
with methodology:
    st.markdown("#### Design")
    st.markdown(
        "A quantitative, positivist design: kinship classification treated as "
        "an empirically testable problem, with standardised replicable "
        "metrics rather than subjective judgement as the basis for comparing "
        "models. Consent and privacy constraints around human genetic case "
        "data drove the decision to simulate profiles rather than collect "
        "them."
    )

    st.markdown("#### The dataset")
    st.html(G.funnel([
        ("1,600", "simulated profiles"),
        ("800", "balanced pairs"),
        ("5", "relationship categories"),
        ("160", "held-out test pairs"),
        ("158", "classified correctly"),
    ]))
    st.markdown("")
    two_column_table(RS.DATASET_FACTS)

    st.markdown("#### The panel")
    st.markdown(
        "24 autosomal loci - the 13 original CODIS core loci together with "
        "D10S1248, D12S391, D19S433, D1S1656, D22S1045, D2S1338, D2S441, "
        "D6S1043, Penta D, Penta E and SE33."
    )
    st.code(RS.LOCI, language=None)

    st.markdown("#### Feature engineering")
    st.markdown(
        "17 features derived from the reasoning a forensic analyst applies "
        "manually, rather than raw genotypes fed straight into each model:"
    )
    st.markdown(
        "- **Identity-by-state counts and proportions** - how many loci show "
        "zero, one or two shared alleles.\n"
        "- **Opposing homozygote counts** - loci where both individuals are "
        "homozygous for different alleles, a pattern that argues strongly "
        "against relatedness.\n"
        "- **Parent-child compatibility indicators** - whether an alleged "
        "parent and child share at least one allele at every locus, encoding "
        "the Mendelian constraint directly into the feature space.\n"
        "- **Allelic gap statistics** - how close allele sizes are, letting "
        "the models use graded similarity rather than exact matches alone."
    )
    st.caption("Computed identically for all eight models, so the comparison "
               "is fair.")

    st.markdown("#### The likelihood ratio benchmark")
    st.markdown(
        "A classical LR was computed independently for the same test pairs "
        "using the same allele frequency data, one relationship hypothesis at "
        "a time against the unrelated alternative. Per-locus indices combine "
        "multiplicatively across the 24 loci under linkage equilibrium, in "
        "log space for numerical stability, and the posterior follows from "
        "Bayes' theorem at a 1:1 prior - the convention absent case-specific "
        "prior information."
    )
    st.latex(r"\log_{10} C = \sum_{i=1}^{24} \log_{10}(\text{index}_i)")
    st.latex(r"P(\text{posterior}) = \frac{C \times \text{prior}}"
             r"{(C \times \text{prior}) + (1 - \text{prior})}")
    st.caption("This is the arithmetic the Relationship testing page runs.")

# ---------------------------------------------------------------------------
with architecture:
    st.markdown("#### Eight architectures, one protocol")
    st.markdown(
        "Trained and compared under an 80:20 train-test split with five-fold "
        "group-aware cross-validation."
    )
    two_column_table([
        ("SVM", "A classical kernel-based baseline."),
        ("XGBoost", "Gradient-boosted trees tuned for non-linear feature "
                    "interactions."),
        ("LightGBM", "The second gradient-boosting family, for comparison."),
        ("MLP", "Two hidden layers, dropout and batch normalisation - the "
                "feed-forward neural baseline."),
        ("TabNet", "Attention-based, built for tabular data, with "
                   "interpretable sequential feature selection in its design."),
        ("LSTM", "Applied to locus-ordered sequences, to test whether "
                 "recurrent modelling uncovers inter-locus dependencies."),
        ("LSTM-XGBoost", "The LSTM reused purely as an embedding generator, "
                         "feeding XGBoost."),
        ("GAT", "Each locus a graph node joined by learned attention weights, "
                "letting the network weigh pairwise locus relationships."),
    ], left="Model")

    st.markdown("#### What each model actually received")
    st.markdown(
        "The eight did not all consume the same tensor, though all derive "
        "from the same genotype pairs:"
    )
    two_column_table(RS.MODEL_INPUTS, left="Models")

    st.markdown("#### Explainability and report drafting")
    st.markdown(
        "SHAP values came from a TreeExplainer fitted on 200 background "
        "training instances, giving both global summaries and per-prediction "
        "attributions. The reporting stage closes the pipeline:"
    )
    two_column_table(RS.SCIBERT_FACTS)
    st.warning(
        "**SciBERT classifies; it does not write.** It reads a flattened "
        "string of the case facts and returns one of eleven "
        "relationship-and-conclusion labels by argmax. That label selects a "
        "hand-written template, which is then filled. Every word of the "
        "conclusion was written by the researchers. All generated text is a "
        "proposal requiring analyst review, not a finished report.",
        icon="\N{INFORMATION SOURCE}")

# ---------------------------------------------------------------------------
with results:
    st.caption("Every figure in this tab is **reported in the paper**.")

    st.markdown("#### Comparative performance")
    st.plotly_chart(G.model_comparison(RS.MODEL_TABLE),
                    use_container_width=True)
    st.caption(
        "The axis starts at 94%, not zero, because the eight accuracies span "
        "95.00% to 98.75% and would otherwise be indistinguishable. Read the "
        "gaps, not the absolute bar lengths."
    )

    with st.expander("Table I in full"):
        st.dataframe(RS.MODEL_TABLE.style.format(
            {column: "{:.2f}%" for column in RS.MODEL_TABLE.columns[1:]}),
            hide_index=True, use_container_width=True)

    st.markdown(
        "XGBoost, LightGBM and TabNet each reached **98.75%** accuracy - 158 "
        "of the 160 test pairs. XGBoost took the strongest overall result, "
        "while TabNet matched it with built-in interpretability the boosted "
        "trees do not share. SVM, MLP and GAT clustered at 98.125%; the "
        "highest ROC-AUC of all eight, 99.94%, went to the MLP."
    )
    st.markdown(
        "The standalone LSTM was weakest at **95.00%**, consistent with the "
        "expectation that recurrent architectures suit genuinely sequential "
        "data and STR loci carry no inherent order. Reused as a feature "
        "extractor inside the hybrid, the same network rose to 96.875% - its "
        "value lies in representation learning, not end-to-end prediction."
    )
    st.markdown(
        "The GAT gained comparatively little from explicit graph modelling, "
        "which suggests the engineered IBS and compatibility features had "
        "already captured most of the relational signal."
    )

    st.markdown("#### What drove the predictions")
    st.plotly_chart(G.shap_ranking(RS.SHAP_FEATURES), use_container_width=True)
    st.caption(RS.SHAP_NOTE)
    st.markdown(
        "The ranking mirrors the logic an analyst applies when weighing "
        "allele sharing and Mendelian compatibility by hand, which supports "
        "the argument that the accuracy rests on biologically coherent "
        "reasoning rather than incidental correlation."
    )

    st.markdown("#### Against the likelihood ratio")
    st.markdown(RS.LR_FINDING)
    st.caption(
        "Rebuilding that benchmark turned up two errors in the per-locus "
        "index formulas. What correcting them changes is measured in the "
        "**Reproduced here** tab; it does not alter the finding above."
    )

    st.markdown("#### Report drafting")
    st.markdown(
        "The fine-tuned SciBERT reached **93.0%** test accuracy, a macro F1 "
        "of 88.6% and a weighted F1 of 90.8%, with perfect per-class "
        "precision and recall for most relationship-outcome categories. The "
        "one label it never got right was the inconclusive full-sibling "
        "outcome - a class that is inherently ambiguous even for expert "
        "analysts."
    )

# ---------------------------------------------------------------------------
with rebuilt:
    st.caption("Every figure in this tab is **reproduced here**, by a model "
               "trained in this repository. None of it is from the paper.")

    if not bundle.ready:
        st.error("No model is loaded, so there is nothing to show.")
    else:
        if bundle.is_demo:
            st.warning(
                "These are **demo artefacts** - a model trained on simulated "
                "profiles so the interface works out of the box, on a far "
                "smaller run than the study. The gap between these numbers "
                "and the paper's is the gap between a demonstration and the "
                "research, not a contradiction of it.",
                icon="\N{WARNING SIGN}")

        metrics = bundle.card.get("test_metrics", {})
        if metrics:
            st.html(G.tiles([
                ("%.1f%%" % (100 * metrics.get("Accuracy", 0)),
                 "Test accuracy", "five classes, held out"),
                ("%.3f" % metrics.get("F1_weighted", 0),
                 "Weighted F1", "this model"),
                ("%.3f" % metrics.get("ROC_AUC", 0),
                 "ROC-AUC (macro)", "this model"),
                (bundle.model_name, "Model", "selected here"),
            ]))
            st.markdown("")

        if bundle.per_class is not None:
            st.markdown("#### Per class")
            st.dataframe(bundle.per_class, hide_index=True,
                         use_container_width=True)
            st.caption(
                "Precision is how often a prediction of that class is right; "
                "recall is how many of that class were found. Half-sibling "
                "and avuncular pairs are the hard cases - they share identical "
                "IBD coefficients, so no amount of autosomal STR evidence "
                "fully separates them."
            )

        if bundle.results is not None:
            with st.expander("All models rebuilt here"):
                st.dataframe(bundle.results, hide_index=True,
                             use_container_width=True)

    # -----------------------------------------------------------------
    # What correcting the index arithmetic changed
    # -----------------------------------------------------------------
    overall = _load_csv("correction_overall.csv")
    by_class = _load_csv("correction_by_class.csv")
    moves = _load_csv("correction_moves.csv")

    if overall is not None and by_class is not None:
        st.markdown("---")
        st.markdown("#### What correcting the index arithmetic changed")
        st.markdown(
            "Porting the per-locus formulas out of the notebook turned up two "
            "errors: the parent-child index at PQ vs PQ was exactly 1/2 too "
            "large, and the half-sibling index at P vs P was the reciprocal "
            "of the right answer. Both are corrected, and both are recorded "
            "in `kinship.paternity.FORMULA_NOTES`."
        )
        st.markdown(
            "The study's benchmark compares the **favoured** hypothesis with "
            "the model's prediction, so what matters is not whether the "
            "indices moved - they did - but whether the ordering of the "
            "hypotheses moved with them. Scoring the same pairs both ways:"
        )

        row = overall[overall["Set"] == "All pairs"].iloc[0]
        st.html(G.tiles([
            ("%.1f%%" % (100 * row["Changed share"]),
             "Pairs that changed", "%d of %d" % (row["Changed"], row["Pairs"])),
            ("%.3f" % row["Accuracy before"], "LR accuracy before",
             "notebook's formulas"),
            ("%.3f" % row["Accuracy after"], "LR accuracy after",
             "corrected"),
            ("%d / %d" % (row["Wrong to right"], row["Right to wrong"]),
             "Wrong to right / back", "of the pairs that changed"),
        ]))
        st.markdown("")
        st.markdown(
            "So about 95%% of pairs are unaffected, and the study's "
            "qualitative finding - strong concordance between the two "
            "approaches - holds either way. The movement is concentrated "
            "almost entirely in one class."
        )

        st.plotly_chart(G.correction_effect(by_class),
                        use_container_width=True)
        st.caption(
            "Axis clipped at 0.65. Second-degree recognition improves by 8.5 "
            "points, which is where the half-sibling error was doing its "
            "damage: a suppressed second-degree score let the full-sibling "
            "hypothesis win pairs it should have lost."
        )

        if moves is not None and len(moves):
            with st.expander("Where the favoured hypothesis moved"):
                st.dataframe(moves, hide_index=True,
                             use_container_width=True)

        st.info(
            "These are profiles simulated here, under this frequency table "
            "and this simulator's assumptions - not a rerun of the study's "
            "own 800 pairs. The direction and rough magnitude carry over; "
            "the exact figures do not. Regenerate them with "
            "`python scripts/measure_correction.py`.",
            icon="\N{INFORMATION SOURCE}")

# ---------------------------------------------------------------------------
with limits:
    st.markdown("#### What these findings do not support")
    for item in RS.LIMITATIONS:
        st.markdown("- " + item)

    st.markdown("#### Where the work goes next")
    for item in RS.FUTURE_WORK:
        st.markdown("- " + item)

    st.markdown("#### Ethics")
    st.markdown(
        "The work involved no human subjects, animal subjects or human "
        "tissue. Ethical exemption was confirmed via the University of "
        "Greater Manchester's Form RE1 Research Ethics Checklist, reviewed by "
        "the School/Centre Research Ethics Officer. All STR profiles were "
        "synthetically generated, with likelihood-ratio calculations drawing "
        "on published population allele-frequency data."
    )
