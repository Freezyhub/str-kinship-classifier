"""Streamlit helpers shared by the pages."""
from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# Allow `import kinship` when Streamlit runs a file inside pages/.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from kinship import features as F          # noqa: E402
from kinship import lr as LR               # noqa: E402
from kinship import model_io, simulate     # noqa: E402

PRIMARY = "#1f6fb2"
ACCENT = "#f2a900"

RELATIONSHIP_LABELS = {
    "parent_child": "Parent-child",
    "full_sibs": "Full siblings",
    "half_sibs": "Half siblings",
    "avuncular": "Avuncular (uncle/aunt)",
    "unrelated": "Unrelated",
}


def setup(title: str, icon: str = "dna") -> None:
    st.set_page_config(page_title="STR Kinship Classifier - " + title,
                       page_icon="\N{DNA DOUBLE HELIX}", layout="wide")


@st.cache_resource(show_spinner=False)
def get_bundle(directory: Optional[str] = None):
    return model_io.load_bundle(directory or model_io.ARTIFACT_DIR)


def active_loci(bundle) -> list:
    """Loci the model was trained on, falling back to the standard panel."""
    return list(bundle.loci) if bundle.loci else list(simulate.DEFAULT_LOCI)


def simulated_data_banner() -> None:
    st.warning(
        "**Trained on simulated data.** Every profile behind this model was "
        "generated, not collected. Simulated profiles have no allele drop-out, "
        "stutter, degradation or genotyping error, so the accuracy below is an "
        "upper bound and not an estimate of casework performance. This is a "
        "methods demonstration and is not validated for forensic use.",
        icon="\N{WARNING SIGN}",
    )


def model_status(bundle) -> bool:
    """Show whether a model is loaded. Returns True when predictions can run."""
    if bundle.ready:
        label = bundle.model_name
        if bundle.is_demo:
            st.info(
                "Running on **demo artefacts** - a model trained here on "
                "simulated profiles so the interface can be explored. Replace "
                "the files in `artifacts/` with the research notebook's output "
                "to see the real results.",
                icon="\N{INFORMATION SOURCE}",
            )
        else:
            st.success("Model loaded: **%s**" % label, icon="\N{WHITE HEAVY CHECK MARK}")
        return True

    st.error(
        "**No trained model is loaded.** Run the research notebook, then copy "
        "its output files into `artifacts/`:\n\n"
        "- `best_model_pipeline.joblib`\n- `label_encoder.joblib`\n"
        "- `model_card.json`\n- `results_all_models.csv`\n\n"
        "Or run `python scripts/make_demo_artifacts.py` to build a demo model "
        "from simulated data.",
        icon="\N{HEAVY EXCLAMATION MARK SYMBOL}",
    )
    for err in bundle.errors:
        st.caption("- " + err)
    return False


def sidebar_about(bundle) -> None:
    with st.sidebar:
        st.markdown("### Model")
        if bundle.ready:
            st.markdown("**%s**" % bundle.model_name)
            metrics = bundle.card.get("test_metrics", {})
            if metrics:
                st.metric("Test accuracy", "%.1f%%" % (100 * metrics.get("Accuracy", 0)))
                st.metric("Weighted F1", "%.3f" % metrics.get("F1_weighted", 0))
        else:
            st.caption("not loaded")

        st.markdown("---")
        st.caption(
            "Simulated training data. Methods demonstration only - not "
            "validated for forensic casework."
        )


# ----------------------------------------------------------------- allele grid
def allele_grid(loci: Sequence[str], key_prefix: str,
                prefill: Optional[Tuple[Dict, Dict]] = None) -> Tuple[Dict, Dict]:
    """Editable table of alleles for two people. Returns two profile dicts."""
    p1_pre, p2_pre = prefill if prefill else ({}, {})

    rows = []
    for locus in loci:
        a = p1_pre.get(locus, (None, None))
        b = p2_pre.get(locus, (None, None))
        rows.append({
            "Locus": locus,
            "P1 allele 1": _blank(a[0]), "P1 allele 2": _blank(a[1]),
            "P2 allele 1": _blank(b[0]), "P2 allele 2": _blank(b[1]),
        })

    frame = pd.DataFrame(rows)
    edited = st.data_editor(
        frame,
        key=key_prefix + "_editor",
        hide_index=True,
        use_container_width=True,
        height=min(560, 38 * len(loci) + 40),
        disabled=["Locus"],
        column_config={
            "Locus": st.column_config.TextColumn("Locus", width="small"),
            "P1 allele 1": st.column_config.NumberColumn("P1 a", format="%g", step=0.1),
            "P1 allele 2": st.column_config.NumberColumn("P1 b", format="%g", step=0.1),
            "P2 allele 1": st.column_config.NumberColumn("P2 a", format="%g", step=0.1),
            "P2 allele 2": st.column_config.NumberColumn("P2 b", format="%g", step=0.1),
        },
    )

    p1, p2 = {}, {}
    for _, row in edited.iterrows():
        locus = row["Locus"]
        p1[locus] = (row["P1 allele 1"], row["P1 allele 2"])
        p2[locus] = (row["P2 allele 1"], row["P2 allele 2"])
    return p1, p2


def _blank(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(value)


def profiles_complete(p1: Dict, p2: Dict) -> int:
    """How many loci have all four alleles present."""
    count = 0
    for locus in p1:
        values = list(p1.get(locus, (None, None))) + list(p2.get(locus, (None, None)))
        if all(v is not None and not (isinstance(v, float) and np.isnan(v)) for v in values):
            count += 1
    return count


def pair_features(p1: Dict, p2: Dict, loci: Sequence[str]) -> pd.Series:
    row = F.profiles_to_row(p1, p2, loci)
    return pd.Series(F.extract_features(row, loci))


def probability_chart(frame: pd.DataFrame):
    """Horizontal bar chart of class probabilities."""
    import plotly.express as px

    display = frame.copy()
    display["Label"] = display["Relationship"].map(
        lambda r: RELATIONSHIP_LABELS.get(r, r))
    fig = px.bar(display.iloc[::-1], x="Probability", y="Label", orientation="h",
                 text=display.iloc[::-1]["Probability"].map("{:.1%}".format))
    fig.update_traces(marker_color=PRIMARY, textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_range=[0, 1.12], height=260, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="", yaxis_title="", showlegend=False,
                      xaxis_tickformat=".0%")
    return fig
