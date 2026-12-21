"""STR Kinship Classifier - home page."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from kinship import ui

ui.setup("Overview")
bundle = ui.get_bundle()
ui.sidebar_about(bundle)

st.title("Kinship classification from STR profiles")
st.markdown(
    "Given the 24-locus STR profiles of two people, predict how they are "
    "related: **parent-child**, **full siblings**, **half siblings**, "
    "**avuncular** (uncle/aunt to nephew/niece) or **unrelated**."
)

ui.simulated_data_banner()

# ------------------------------------------------------------------ headline
metrics = bundle.card.get("test_metrics", {}) if bundle.ready else {}
col1, col2, col3, col4 = st.columns(4)
col1.metric("Model", bundle.model_name if bundle.ready else "-")
col2.metric("Test accuracy",
            "%.1f%%" % (100 * metrics["Accuracy"]) if metrics else "-")
col3.metric("Weighted F1", "%.3f" % metrics["F1_weighted"] if metrics else "-")
col4.metric("ROC AUC (macro)", "%.3f" % metrics["ROC_AUC"] if metrics else "-")

if not bundle.ready:
    st.caption("Figures appear once a trained model is loaded. See the Model results page.")

st.markdown("---")

# ------------------------------------------------------------------ the idea
left, right = st.columns([3, 2])

with left:
    st.subheader("How it works")
    st.markdown(
        """
Two profiles are compared **locus by locus**, and the comparisons are
aggregated into 16 features that describe the pattern of allele sharing
across the whole panel:

- **IBS counts** - at each locus, how many of the two alleles the pair shares
  (0, 1 or 2). The distribution of these counts across 24 loci is the main
  signal: a parent and child share at least one allele at *every* locus, while
  unrelated people share none at many of them.
- **Opposing homozygotes** - both people homozygous for different alleles.
  Mendelian inheritance makes this impossible for a true parent-child pair, so
  it is a strong exclusion signal.
- **Allele gaps** - the numeric distance between repeat counts, which carries
  weak extra information when alleles are not shared outright.

A classifier is then trained on those features. Six model families were
compared on one shared protocol; the comparison and the selection rule are on
the **Model results** page.
        """
    )

with right:
    st.subheader("Pipeline")
    st.graphviz_chart(
        """
digraph {
    rankdir=TB;
    node [shape=box style="rounded,filled" fillcolor="#eef2f7"
          color="#1f6fb2" fontname="Helvetica" fontsize=10];
    edge [color="#8aa4bf"];
    a [label="Two STR profiles\\n24 loci, 2 alleles each"];
    b [label="Per-locus comparison\\nIBS, opposing homozygotes, gaps"];
    c [label="16 pair-level features"];
    d [label="Classifier\\n(selected on grouped CV)"];
    e [label="Relationship + probabilities" fillcolor="#fdf0d0" color="#f2a900"];
    a -> b -> c -> d -> e;
}
        """,
        use_container_width=True,
    )

st.markdown("---")

# ------------------------------------------------------------------ pages
st.subheader("What you can do here")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("#### Predict")
    st.markdown(
        "Enter two profiles, or load a simulated example, and get a predicted "
        "relationship with probabilities and a per-locus breakdown."
    )
with c2:
    st.markdown("#### Model vs likelihood ratio")
    st.markdown(
        "Compare the model against the classical kinship index computed from "
        "population allele frequencies - the established forensic method, and "
        "the real baseline this work should be measured against."
    )
with c3:
    st.markdown("#### Model results")
    st.markdown(
        "All six models side by side, the rule used to pick the final one, "
        "and the calibration and error analysis behind it."
    )

st.markdown("---")

# ------------------------------------------------------------------ the catch
st.subheader("The honest limits")
st.markdown(
    """
- **Avuncular and half siblings are not separable here.** Both are
  second-degree relationships sharing on average one quarter of their genome,
  so their expected allele-sharing across 24 STR loci is nearly identical.
  They differ only in the *variance* of sharing, which this many markers cannot
  resolve. Every error the model makes is concentrated in this pair, and the
  classical likelihood ratio cannot separate them either - the two share the
  same IBD coefficients, so no method based on unlinked autosomal STRs can.
- **The test set is small**, around 20 pairs per minority class, so per-class
  figures move several points on a single misclassification.
- **The data is simulated**, so these numbers measure how well the models
  recover a generative process, not how they would perform on evidence.
    """
)
