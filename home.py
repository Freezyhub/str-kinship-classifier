"""The project page: what the study is, and every standing caveat.

This is where the study is summarised and where every standing caveat is
stated, once, in a table a reader can take in at a glance. The other pages
assume it has been read: that is the trade for keeping warning banners off the
testing form.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import streamlit as st

from kinship import infographics as G
from kinship import research as RS
from kinship import ui

bundle = ui.get_bundle()
ui.sidebar_about(bundle)

st.title("STR kinship classification")
st.markdown(
    "Given the 24-locus STR profiles of two people, decide how they are "
    "related - **parent-child**, **full siblings**, **half siblings**, "
    "**avuncular** or **unrelated** - compute the per-locus index behind that "
    "decision, and draft the conclusion."
)
st.caption("%s - %s" % (RS.AUTHORS, RS.INSTITUTION))

st.html(G.tiles(RS.HEADLINES))

st.markdown("")
st.markdown(
    "This site is a **means of testing that research**, not a second study. "
    "The index arithmetic, the 24 loci, the five categories and the "
    "conclusion templates are the study's own. Open **Relationship testing** "
    "to run a pair through it, or **The research** for what the paper found."
)

# ---------------------------------------------------------------------------
# What the study is
# ---------------------------------------------------------------------------
st.markdown("### The study at a glance")

summary = pd.DataFrame(
    [
        ("Question", "Can a classifier separate five kinship categories from "
                     "24 autosomal STR loci, explain itself, and draft its own "
                     "conclusion?"),
        ("Why it matters", "The likelihood ratio courts rely on needs a "
                           "population-specific allele frequency database. "
                           "Many laboratories, particularly in low-resource "
                           "regions, cannot readily obtain or afford one."),
        ("Data", "1,600 simulated profiles forming 800 balanced pairs, split "
                 "at whole-pedigree level"),
        ("Models", "Eight architectures on one shared feature set"),
        ("Best result", "XGBoost: 98.75% test accuracy, 98.75% weighted F1"),
        ("Explainability", "SHAP TreeExplainer; the top features are the ones "
                           "an analyst would weigh by hand"),
        ("Reporting", "A fine-tuned SciBERT classifier selects one of eleven "
                      "conclusion templates, at 93.0% accuracy"),
        ("Benchmark", "Strong concordance with a classical likelihood ratio "
                      "computed on the same pairs"),
    ],
    columns=["", "  "],
)
st.table(summary.set_index(""))

# ---------------------------------------------------------------------------
# The caveats, in one place
# ---------------------------------------------------------------------------
st.markdown("### What this is not")
st.markdown(
    "Every row below is a limit on what the numbers on this site mean. They "
    "are stated here rather than repeated above each form."
)

demo_row = (
    "**Demo model.** `%s`, trained here on simulated profiles so the "
    "interface works out of the box. It reaches %s five-class accuracy - "
    "**not** the paper's 98.75%%. Replace the files in `artifacts/` with the "
    "research notebook's output to see the study's own model."
    % (bundle.model_name,
       "%.1f%%" % (100 * bundle.card.get("test_metrics", {}).get("Accuracy", 0))
       if bundle.ready else "no")
) if bundle.ready and bundle.is_demo else (
    "**Model.** %s, loaded from `artifacts/`." % bundle.model_name
    if bundle.ready else
    "**No model is loaded**, so no prediction can be made. The index "
    "arithmetic still works."
)

caveats = pd.DataFrame(
    [
        ("Data", "Every profile behind this work was **simulated**, not "
                 "collected. Simulated profiles carry no allele drop-out, "
                 "stutter, degradation or genotyping error, so every accuracy "
                 "quoted is an upper bound rather than an estimate of "
                 "casework performance."),
        ("Model in this app", demo_row),
        ("Population", "Every per-locus index is weighted by allele "
                       "frequencies from one population database. Against a "
                       "different population the arithmetic stays correct and "
                       "the numbers change."),
        ("Generalisation", "The pipeline has not been evaluated on "
                           "independent populations, laboratory-generated "
                           "profiles, degraded samples, mutation events or "
                           "operational casework."),
        ("Conclusion text", "The wording is one of the study's eleven fixed "
                            "templates. In the research a fine-tuned SciBERT "
                            "classifier selects which one; here the selection "
                            "is made from the computed index, so the "
                            "conclusion can never contradict the table above "
                            "it."),
        ("Status", "A **proof of concept and a methods demonstration**. Not "
                   "validated for forensic or legal use, not accredited, and "
                   "not to be relied upon for any decision about a real "
                   "relationship."),
    ],
    columns=["", "  "],
)
st.table(caveats.set_index(""))

# ---------------------------------------------------------------------------
# How the pieces fit
# ---------------------------------------------------------------------------
st.markdown("### How the pipeline fits together")
st.html(G.pipeline(RS.STAGES))

st.markdown("")
st.caption(
    "Figures throughout this site are labelled either *reported in the paper* "
    "or *reproduced here*. They are never mixed."
)
