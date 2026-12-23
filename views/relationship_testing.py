"""One page: allele calls in, a formal relationship report out.

The flow follows the specification exactly - the allele table, the alleged
relationship directly beneath it, one submit button, and then the whole
result on this same page: per-locus index on the right, combined index,
probability of relatedness, the model's own prediction. Nothing is split
across tabs or further pages.

The index arithmetic is in kinship/paternity.py and the report layout in
kinship/report.py; this file is the interface between them.
"""

import datetime
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kinship import features as F  # noqa: E402
from kinship import paternity as P  # noqa: E402
from kinship import report as R  # noqa: E402
from kinship import simulate  # noqa: E402
from kinship import ui  # noqa: E402


GRID_KEY = "case_grid"
RESULT_KEY = "case_result"
FRAME_KEY = "case_freq_frame"    # an uploaded frequency table, if any
TABLE_KEY = "case_freq_name"     # its name, for the report
WARN_KEY = "case_freq_warnings"  # what was odd about it


@st.cache_resource(show_spinner=False)
def load_frequencies():
    return P.AlleleFrequencies.from_csv()


def _f(value):
    """Blank stays blank; anything else becomes a number the editor accepts."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(value)


def _profiles(frame):
    """Split the edited grid back into two profile dicts."""
    p1, p2 = {}, {}
    for _, row in frame.iterrows():
        locus = row["Locus"]
        p1[locus] = (row["P1 A"], row["P1 B"])
        p2[locus] = (row["P2 A"], row["P2 B"])
    return p1, p2


st.title("Relationship testing")
st.caption(
    "Enter the allele calls, choose the alleged relationship, and submit. "
    "The report appears below on this page."
)

bundle = ui.get_bundle()
loci = ui.active_loci(bundle)

# The standing notices about simulated data and demo artefacts live on the
# project page, where they can be read once rather than repeated above every
# form. What stays here is the one message this page cannot work without: a
# missing model is a broken page, not a disclaimer.
model_ready = bundle.ready
if not model_ready:
    ui.model_status(bundle)

# ---------------------------------------------------------------------------
# Which population the allele frequencies come from
# ---------------------------------------------------------------------------
with st.expander("Population frequency table - %s"
                 % st.session_state.get(TABLE_KEY, P.SHIPPED_TABLE_NAME)):
    st.caption(
        "Every index on the report is weighted by how common each allele is "
        "in the reference population, so the table in use changes every "
        "number below. Supply your own with the columns Loci, Allele and "
        "Frequency."
    )
    upload = st.file_uploader("Frequency table (CSV)", type=["csv"],
                              key="freq_upload")
    if upload is not None and st.button("Use this table"):
        try:
            frame = pd.read_csv(upload)
        except Exception as exc:
            st.error("That file could not be read as CSV: %s" % exc)
        else:
            errors, warnings = P.inspect_frequency_table(frame, loci)
            if errors:
                # Refuse rather than score against a table we know is broken.
                for message in errors:
                    st.error(message)
            else:
                st.session_state[FRAME_KEY] = frame
                st.session_state[TABLE_KEY] = upload.name
                st.session_state[WARN_KEY] = warnings
                st.session_state[RESULT_KEY] = None
                st.rerun()

    if st.session_state.get(FRAME_KEY) is not None:
        if st.button("Go back to the supplied table"):
            for key in (FRAME_KEY, TABLE_KEY, WARN_KEY):
                st.session_state.pop(key, None)
            st.session_state[RESULT_KEY] = None
            st.rerun()

try:
    custom = st.session_state.get(FRAME_KEY)
    freqs = P.AlleleFrequencies(custom) if custom is not None else load_frequencies()
except Exception as exc:  # pragma: no cover - surfaced in the interface
    st.error("The population frequency table could not be loaded, so no index "
             "can be computed: %s" % exc)
    st.stop()

for message in st.session_state.get(WARN_KEY, []):
    st.warning(message)

if st.session_state.get(FRAME_KEY) is None:
    uncovered = [locus for locus in loci if not freqs.covers(locus)]
    if uncovered:
        st.warning("These loci have no entry in the frequency table and will "
                   "be skipped: " + ", ".join(uncovered))

# ---------------------------------------------------------------------------
# Case details and example loading
# ---------------------------------------------------------------------------
with st.expander("Names (optional - they appear on the report)"):
    d1, d2 = st.columns(2)
    person1 = d1.text_input("Person 1", key="case_person1")
    person2 = d2.text_input("Person 2", key="case_person2")

    st.markdown("---")
    e1, e2 = st.columns([2, 1])
    example = e1.selectbox(
        "Load a simulated pair instead of typing one",
        ["-"] + list(simulate.RELATIONSHIPS),
        format_func=lambda r: ui.RELATIONSHIP_LABELS.get(r, r) if r != "-" else "-",
    )
    e2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if e2.button("Load example", use_container_width=True, disabled=example == "-"):
        p1_ex, p2_ex = simulate.simulate_pair(
            example, loci, seed=int(np.random.randint(0, 2 ** 31)))
        st.session_state[RESULT_KEY] = None
        st.session_state[GRID_KEY + "_prefill"] = (p1_ex, p2_ex)
        st.session_state.pop(GRID_KEY + "_editor", None)
        st.rerun()

# ---------------------------------------------------------------------------
# The allele table
# ---------------------------------------------------------------------------
st.markdown("#### Allele calls")
st.caption(
    "Two alleles per person per locus; a homozygous locus takes the same "
    "value twice. A locus left blank is skipped rather than guessed, and the "
    "Index column fills in when you submit."
)

p1_pre, p2_pre = st.session_state.get(GRID_KEY + "_prefill", ({}, {}))
last = st.session_state.get(RESULT_KEY)
index_by_locus = last["index_by_locus"] if last else {}

rows = []
for locus in loci:
    a = p1_pre.get(locus, (None, None))
    b = p2_pre.get(locus, (None, None))
    rows.append({
        "Locus": locus,
        "P1 A": _f(a[0]), "P1 B": _f(a[1]),
        "P2 A": _f(b[0]), "P2 B": _f(b[1]),
        "Index": index_by_locus.get(locus, ""),
    })

edited = st.data_editor(
    pd.DataFrame(rows),
    key=GRID_KEY + "_editor",
    hide_index=True,
    use_container_width=True,
    height=min(640, 36 * len(loci) + 40),
    disabled=["Locus", "Index"],
    column_config={
        "Locus": st.column_config.TextColumn("Locus", width="small"),
        "P1 A": st.column_config.NumberColumn("P1 A", format="%g", step=0.1),
        "P1 B": st.column_config.NumberColumn("P1 B", format="%g", step=0.1),
        "P2 A": st.column_config.NumberColumn("P2 A", format="%g", step=0.1),
        "P2 B": st.column_config.NumberColumn("P2 B", format="%g", step=0.1),
        "Index": st.column_config.TextColumn("Index", width="medium"),
    },
)

genotypes = P.genotypes_from_frame(edited, loci)
typed = sum(1 for g1, g2 in genotypes.values() if g1 is not None and g2 is not None)

# ---------------------------------------------------------------------------
# Alleged relationship, directly beneath the table, then submit
# ---------------------------------------------------------------------------
c1, c2, c3 = st.columns([2, 1, 1])
alleged = c1.selectbox(
    "Alleged relationship", P.ALLEGED_RELATIONSHIPS,
    help="This chooses which set of per-locus index formulas is applied.",
)
prior = c2.number_input(
    "Prior probability", min_value=0.01, max_value=0.99, value=0.50, step=0.05,
    help="The probability assumed before the DNA is considered. 0.50 is the "
         "convention and is stated on the report.",
)
c3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
submitted = c3.button("Submit", type="primary", use_container_width=True,
                      disabled=typed == 0)

st.caption("%d of %d loci complete." % (typed, len(loci)))

if submitted:
    result = P.combined_index(genotypes, alleged, freqs, loci=loci, prior=prior)

    formatted = {}
    for _, row in result.table.iterrows():
        value = row["Index"]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            formatted[row["Locus"]] = "" if row["Status"] == "not typed" else "NA"
        else:
            formatted[row["Locus"]] = "%.4f" % value

    prediction = None
    if model_ready:
        p1, p2 = _profiles(edited)
        row = F.profiles_to_row(p1, p2, loci)
        series = pd.Series(F.extract_features(row, loci))[F.FEATURE_NAMES]
        raw = bundle.predict_one(series)
        prediction = {
            "label": raw["label"],
            "label_display": ui.RELATIONSHIP_LABELS.get(raw["label"], raw["label"]),
            "confidence": raw["confidence"],
            "metrics": bundle.class_metrics(raw["label"]),
            "probabilities": raw["probabilities"].to_dict("records"),
            # The conclusion template has a slot for what drove the call. The
            # research fills it from SHAP; the IBS counts are the same four
            # features SHAP ranked highest, already computed here.
            "features": {name: series[name] for name in
                         ("count_ibs0", "count_ibs1", "count_ibs2")
                         if name in series.index},
        }

    st.session_state[RESULT_KEY] = {
        "index_by_locus": formatted,
        "result": result,
        "prediction": prediction,
        "case": {"person1": person1, "person2": person2,
                 "population": st.session_state.get(TABLE_KEY)},
        "date": datetime.date.today(),
    }
    st.rerun()

# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
state = st.session_state.get(RESULT_KEY)
if not state:
    st.stop()

result = state["result"]
prediction = state["prediction"]

if result.relationship != alleged or result.prior != prior:
    st.info("The alleged relationship or prior has changed since this report "
            "was produced. Press **Submit** to recalculate.")

st.markdown("---")
st.html(R.STYLE + R.render_html(result, state["case"], prediction))

st.download_button(
    "Download this report",
    R.standalone_document(result, state["case"], prediction),
    file_name="relationship_report_%s.html" % state["date"].isoformat(),
    mime="text/html",
)

# The model's full probability spread sits under the report rather than in
# it: a report states a conclusion, and five competing probabilities are
# working material for the analyst, not part of the finding.
if prediction is not None:
    with st.expander("Model probabilities across all five classes"):
        frame = pd.DataFrame(prediction["probabilities"])
        frame["Relationship"] = frame["Relationship"].map(
            lambda r: ui.RELATIONSHIP_LABELS.get(r, r))
        st.dataframe(
            frame, hide_index=True, use_container_width=True,
            column_config={"Probability": st.column_config.ProgressColumn(
                "Probability", min_value=0.0, max_value=1.0, format="%.3f")},
        )
        alleged_class = P.RELATIONSHIP_TO_CLASS[result.relationship]
        if prediction["label"] != alleged_class:
            st.caption(
                "The model names a different relationship from the one "
                "alleged. The index and the model answer different questions: "
                "the index tests one hypothesis against unrelatedness, while "
                "the model chooses among all five."
            )
