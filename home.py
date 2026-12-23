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
import streamlit.components.v1 as components

from kinship import card as C
from kinship import infographics as G
from kinship import research as RS
from kinship import ui

bundle = ui.get_bundle()
ui.sidebar_disclaimer()

@st.cache_data(show_spinner=False)
def _load_csv(name):
    """A measurement written into artifacts/ by a script, or None when the
    script has not been run."""
    from kinship import model_io

    path = os.path.join(model_io.ARTIFACT_DIR, name)
    return pd.read_csv(path) if os.path.exists(path) else None


# ---------------------------------------------------------------------------
# The card opens the page
#
# It carries the title, the one-paragraph statement of the problem, the
# pipeline and the headline figures, so the page does not repeat any of them
# underneath: what used to be st.title, the lede and the tiles is the card
# now. Same card as docs/card/index.html, built from kinship/card.py.
#
# components.html, not st.html: the latter strips SVG and drops a <style>
# block carrying data URIs, which between them take the logos and then the
# whole design. The frame also keeps the card's CSS off Streamlit's own
# furniture.
# ---------------------------------------------------------------------------
# scrolling=True is deliberate: see EMBED_HEIGHT for why the frame is sized
# for the wide case and allowed to scroll on a narrow one rather than clip.
components.html(C.document(standalone=False), height=C.EMBED_HEIGHT,
                scrolling=True)

st.caption("%s - %s" % (RS.AUTHORS, RS.INSTITUTION))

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

# ---------------------------------------------------------------------------
# What correcting the index arithmetic changed
# ---------------------------------------------------------------------------
overall = _load_csv("correction_overall.csv")
by_class = _load_csv("correction_by_class.csv")
moves = _load_csv("correction_moves.csv")

if overall is not None and by_class is not None:
    st.markdown("### What correcting the index arithmetic changed")
    st.markdown(
        "Porting the per-locus formulas out of the research notebook turned "
        "up two errors: the parent-child index at PQ vs PQ was exactly 1/2 "
        "too large, and the half-sibling index at P vs P was the reciprocal "
        "of the right answer. Both are corrected here, and both are recorded "
        "in `kinship.paternity.FORMULA_NOTES`."
    )
    st.markdown(
        "The study's likelihood-ratio benchmark compares the **favoured** "
        "hypothesis with the model's prediction, which is an argmax - so the "
        "question is not whether the indices moved, but whether the ordering "
        "of the hypotheses moved with them. Scoring the same pairs both ways:"
    )

    row = overall[overall["Set"] == "All pairs"].iloc[0]
    st.html(G.tiles([
        ("%.1f%%" % (100 * row["Changed share"]), "Pairs that changed",
         "%d of %d" % (row["Changed"], row["Pairs"])),
        ("%.3f" % row["Accuracy before"], "LR accuracy before",
         "notebook's formulas"),
        ("%.3f" % row["Accuracy after"], "LR accuracy after", "corrected"),
        ("%d / %d" % (row["Wrong to right"], row["Right to wrong"]),
         "Wrong to right / back", "of the pairs that changed"),
    ]))
    st.markdown("")
    st.markdown(
        "So about 95% of pairs are unaffected, and the study's qualitative "
        "finding - strong concordance between the two approaches - holds "
        "either way. The movement is concentrated almost entirely in one "
        "class."
    )

    st.plotly_chart(G.correction_effect(by_class), use_container_width=True)
    st.caption(
        "Axis clipped at 0.65. Second-degree recognition improves by 8.5 "
        "points, which is where the half-sibling error was doing its damage: "
        "a suppressed second-degree score had been losing pairs to the "
        "full-sibling hypothesis."
    )

    if moves is not None and len(moves):
        with st.expander("Where the favoured hypothesis moved"):
            st.dataframe(moves, hide_index=True, use_container_width=True)

    st.info(
        "These are profiles simulated here, under this frequency table and "
        "this simulator's assumptions - not a rerun of the study's own 800 "
        "pairs. The direction and rough magnitude carry over; the exact "
        "figures do not. Regenerate them with "
        "`python scripts/measure_correction.py`.",
        icon="\N{INFORMATION SOURCE}")

st.markdown("")
st.caption(
    "Figures on **The research** page are the paper's. Figures here are this "
    "repository's own. They are never mixed."
)
