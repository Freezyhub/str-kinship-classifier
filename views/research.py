"""The research, explained from the paper.

Five tabs, in the order a reader needs them: what was asked, how it was done,
what was built, what came out, and what none of it yet supports. Nothing here is
this app's own output: every figure on this page is the paper's, and the
numbers produced by the model running in this repository live on the project
page instead, so the two can never be read as one set of results.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from kinship import infographics as G
from kinship import research as RS
from kinship import ui

ui.sidebar_disclaimer()

st.title("The research")
st.caption(RS.TITLE)

summary, methodology, architecture, results, limits = st.tabs(
    ["Summary", "Methodology", "Architecture", "Results", "Limitations"])


FIGURE_ROOT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "docs")


def figure(key, width="stretch"):
    """One of the paper's own figures, with its caption.

    width defaults to "stretch" rather than None: Streamlit rejects None
    outright, and a figure that raises takes the whole tab down with it.
    """
    path, caption = RS.FIGURES[key]
    full = os.path.join(FIGURE_ROOT, path)
    if not os.path.exists(full):
        return
    st.image(full, caption=caption, width=width)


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
    st.markdown(RS.NARRATIVE["problem_1"])
    st.markdown(RS.NARRATIVE["problem_2"])

    st.markdown("#### What was built")
    st.html(G.tiles(RS.HEADLINES))
    st.markdown("")
    st.markdown(RS.NARRATIVE["built"])
    st.html(G.pipeline(RS.STAGES))
    st.markdown("")
    with st.expander("The workflow as the paper draws it"):
        figure("pipeline")

    st.markdown("#### Where it sits among prior work")
    st.dataframe(pd.DataFrame(RS.related_work()), hide_index=True,
                 use_container_width=True)
    st.caption(RS.NARRATIVE["prior_work"])

    st.markdown("#### Conclusion")
    st.info(RS.CONCLUSION)

# ---------------------------------------------------------------------------
with methodology:
    st.markdown("#### Design")
    st.markdown(RS.NARRATIVE["design"])

    st.markdown("#### The dataset")
    st.html(G.funnel(RS.FUNNEL))
    st.markdown("")
    two_column_table(RS.DATASET_FACTS)

    st.markdown("#### The panel")
    st.markdown(RS.NARRATIVE["panel"])
    st.code(RS.LOCI, language=None)

    st.markdown("#### Feature engineering")
    st.markdown(RS.NARRATIVE["features_intro"])
    st.markdown("\n".join("- **%s** - %s" % group
                          for group in RS.FEATURE_GROUPS))
    st.caption(RS.NARRATIVE["features_note"])

    st.markdown("#### The likelihood ratio benchmark")
    st.markdown(RS.NARRATIVE["lr_benchmark"])
    st.latex(r"\log_{10} C = \sum_{i=1}^{24} \log_{10}(\text{index}_i)")
    st.latex(r"P(\text{posterior}) = \frac{C \times \text{prior}}"
             r"{(C \times \text{prior}) + (1 - \text{prior})}")
    st.caption(RS.NARRATIVE["lr_formula_note"])

# ---------------------------------------------------------------------------
with architecture:
    st.markdown("#### Eight architectures, one protocol")
    st.markdown(RS.NARRATIVE["architectures_intro"])
    two_column_table(RS.ARCHITECTURES, left="Model")

    st.markdown("#### What each model actually received")
    st.markdown(RS.NARRATIVE["inputs_intro"])
    two_column_table(RS.MODEL_INPUTS, left="Models")

    st.markdown("#### Explainability and report drafting")
    st.markdown(RS.NARRATIVE["explainability_intro"])
    two_column_table(RS.SCIBERT_FACTS)
    st.warning(RS.NARRATIVE["scibert_warning"], icon="\N{INFORMATION SOURCE}")

# ---------------------------------------------------------------------------
with results:
    st.caption("Every figure in this tab is **reported in the paper**.")

    st.markdown("#### Comparative performance")
    st.plotly_chart(G.model_comparison(RS.MODEL_TABLE),
                    use_container_width=True)
    st.caption(RS.NARRATIVE["axis_note"])

    with st.expander("Table I in full"):
        st.dataframe(RS.MODEL_TABLE.style.format(
            {column: "{:.2f}%" for column in RS.MODEL_TABLE.columns[1:]}),
            hide_index=True, use_container_width=True)
        st.caption("Transcribed from the paper. The printed table:")
        figure("table1")

    st.markdown(RS.NARRATIVE["results_1"])
    st.markdown(RS.NARRATIVE["results_2"])
    st.markdown(RS.NARRATIVE["results_3"])

    st.markdown("#### What drove the predictions")
    figure("shap_importance")
    st.markdown(RS.SHAP_FINDING)
    st.markdown(RS.SHAP_PER_CLASS)

    with st.expander("Every feature, in the order SHAP put them"):
        st.dataframe(
            pd.DataFrame(RS.SHAP_FEATURES,
                         columns=["Feature", "What it counts",
                                  "Class it mostly supports"]),
            hide_index=True, use_container_width=True)
        st.caption(RS.SHAP_NOTE)

    with st.expander("How the top features interact"):
        figure("shap_interactions")
        st.markdown(RS.NARRATIVE["interactions_note"])

    st.markdown("#### Against the likelihood ratio")
    st.markdown(RS.LR_FINDING)
    st.caption(RS.NARRATIVE["lr_caption"])

    st.markdown("#### Report drafting")
    st.markdown(RS.NARRATIVE["report_drafting"])

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
with limits:
    st.markdown("#### What these findings do not support")
    for item in RS.LIMITATIONS:
        st.markdown("- " + item)

    st.markdown("#### Where the work goes next")
    for item in RS.FUTURE_WORK:
        st.markdown("- " + item)

    st.markdown("#### Ethics")
    st.markdown(RS.NARRATIVE["ethics"])
