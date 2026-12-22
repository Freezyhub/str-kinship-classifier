"""One screen: alleles in, per-locus index, combined index, probability, ML.

This is the Streamlit rebuild of the original Colab comparison cell
(notebooks/original_colab/colab_cells.py, cell 23). The layout follows it
deliberately - locus rows with an index to the right, an alleged
relationship that chooses the formulas, then the combined index and the
probability, then the model's own answer underneath.
"""

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kinship import features as F  # noqa: E402
from kinship import paternity as P  # noqa: E402
from kinship import simulate  # noqa: E402
from kinship import ui  # noqa: E402

ui.setup("Case analysis")

GRID_KEY = "case_grid"
RESULT_KEY = "case_result"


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


@st.cache_resource(show_spinner=False)
def load_frequencies():
    return P.AlleleFrequencies.from_csv()


st.title("Case analysis")
st.caption(
    "Enter two profiles, choose the alleged relationship, and compare the "
    "classical index with the model's prediction on the same alleles."
)

ui.simulated_data_banner()

bundle = ui.get_bundle()
model_ready = ui.model_status(bundle)
loci = ui.active_loci(bundle)

try:
    freqs = load_frequencies()
except Exception as exc:  # pragma: no cover - surfaced in the interface
    st.error(
        "The population frequency table could not be loaded, so no index can "
        "be computed: %s" % exc
    )
    st.stop()

uncovered = [locus for locus in loci if not freqs.covers(locus)]
if uncovered:
    st.warning(
        "These loci have no entry in the frequency table and will be skipped "
        "in the index: " + ", ".join(uncovered)
    )

# ---------------------------------------------------------------------------
# The alleged relationship and the prior
# ---------------------------------------------------------------------------
st.markdown("#### The hypothesis being tested")

left, middle, right = st.columns([2, 1, 2])
with left:
    alleged = st.selectbox(
        "Alleged relationship",
        P.ALLEGED_RELATIONSHIPS,
        help="This chooses which set of per-locus formulas is applied.",
    )
with middle:
    prior = st.number_input(
        "Prior", min_value=0.01, max_value=0.99, value=0.50, step=0.05,
        help="The probability assumed before the DNA is considered. "
             "0.5 is the conventional choice and the one the notebook used.",
    )
with right:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    example = st.selectbox(
        "Load a simulated example", ["-"] + list(simulate.RELATIONSHIPS),
        label_visibility="collapsed",
    )
    if st.button("Load example", use_container_width=True, disabled=example == "-"):
        p1_ex, p2_ex = simulate.simulate_pair(
            example, loci, seed=int(np.random.randint(0, 2 ** 31)))
        st.session_state[RESULT_KEY] = None
        st.session_state[GRID_KEY + "_prefill"] = (p1_ex, p2_ex)
        st.session_state["case_truth"] = example
        st.session_state.pop(GRID_KEY + "_editor", None)
        st.rerun()

st.caption(
    "The index answers one question: how much more probable are these two "
    "profiles if the pair are %s than if they are unrelated? It cannot tell "
    "you which relationship is most likely - that is what the model below "
    "attempts." % alleged.lower()
)

# ---------------------------------------------------------------------------
# The allele grid, with the index column on the right
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Alleles")
st.caption(
    "Two alleles per person per locus. A homozygous locus takes the same "
    "value twice. Leave a locus blank and it is skipped rather than guessed."
)

prefill = st.session_state.get(GRID_KEY + "_prefill", ({}, {}))
p1_pre, p2_pre = prefill

last = st.session_state.get(RESULT_KEY)
index_by_locus = {}
if last is not None and last["alleged"] == alleged:
    index_by_locus = last["index_by_locus"]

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
    height=min(620, 36 * len(loci) + 40),
    disabled=["Locus", "Index"],
    column_config={
        "Locus": st.column_config.TextColumn("Locus", width="small"),
        "P1 A": st.column_config.NumberColumn("P1 A", format="%g", step=0.1),
        "P1 B": st.column_config.NumberColumn("P1 B", format="%g", step=0.1),
        "P2 A": st.column_config.NumberColumn("P2 A", format="%g", step=0.1),
        "P2 B": st.column_config.NumberColumn("P2 B", format="%g", step=0.1),
        "Index": st.column_config.TextColumn(
            "Index", width="medium",
            help="The per-locus index for the alleged relationship, filled "
                 "in when you run the comparison."),
    },
)

genotypes = P.genotypes_from_frame(edited, loci)
typed = sum(1 for g1, g2 in genotypes.values() if g1 is not None and g2 is not None)
st.caption("%d of %d loci complete." % (typed, len(loci)))

run = st.button("Compare ML vs LR", type="primary", disabled=typed == 0)

if run:
    result = P.combined_index(genotypes, alleged, freqs, loci=loci, prior=prior)
    formatted = {}
    for _, row in result.table.iterrows():
        value = row["Index"]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            formatted[row["Locus"]] = "" if row["Status"] == "not typed" else "NA"
        else:
            formatted[row["Locus"]] = "%.4f" % value

    ml = None
    if model_ready:
        p1, p2 = _profiles(edited)
        row = F.profiles_to_row(p1, p2, loci)
        series = pd.Series(F.extract_features(row, loci))[F.FEATURE_NAMES]
        prediction = bundle.predict_one(series)
        ml = {
            "label": prediction["label"],
            "confidence": prediction["confidence"],
            "probabilities": prediction["probabilities"].to_dict("records"),
        }

    st.session_state[RESULT_KEY] = {
        "alleged": alleged,
        "index_by_locus": formatted,
        "combined": result.combined,
        "probability": result.probability,
        "used_loci": result.used_loci,
        "skipped_loci": result.skipped_loci,
        "exclusions": result.exclusions,
        "log10": result.log10_combined,
        "prior": prior,
        "ml": ml,
    }
    st.rerun()

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
result = st.session_state.get(RESULT_KEY)
if result is None:
    st.stop()

if result["alleged"] != alleged:
    st.info(
        "The alleged relationship changed since this was last run. Press "
        "**Compare ML vs LR** to score the pair as %s." % alleged.lower()
    )

st.markdown("---")
st.markdown("### The classical index")

combined = result["combined"]
probability = result["probability"]

if combined is None:
    st.warning(
        "No locus could be used. Both alleles of both people are needed at "
        "a locus, and the alleles must appear in the frequency table."
    )
elif result["exclusions"]:
    st.error(
        "**Exclusion.** %d locus/loci are incompatible with an alleged %s: %s. "
        "The combined index is 0 and the probability is 0, whatever the "
        "remaining loci show."
        % (len(result["exclusions"]), alleged.lower(),
           ", ".join(result["exclusions"]))
    )
else:
    # The metric cards clip a long value, so they carry a short form and the
    # exact figures go in the line underneath - a truncated likelihood ratio
    # is worse than no card at all.
    a, b, c = st.columns(3)
    a.metric("Combined index", "%.3g" % combined)
    b.metric("Probability", P.format_probability(probability, cap=4))
    c.metric("Loci used", "%d of %d" % (result["used_loci"], len(loci)))

    st.markdown(
        "Combined index **%.6g**  \u00b7  probability **%s**"
        % (combined, P.format_probability(probability))
    )
    if result["log10"] is not None:
        st.caption(
            "log\u2081\u2080 index %.4f \u00b7 prior %.2f \u00b7 %d loci skipped."
            % (result["log10"], result["prior"], result["skipped_loci"])
        )

    if combined < 1:
        st.caption(
            "A combined index below 1 means the profiles are *less* probable "
            "under the alleged relationship than under unrelatedness."
        )

st.caption(
    "The per-locus values are in the Index column above. An index of 0 at "
    "any locus is an exclusion; 'NA' means the locus could not be scored."
)

# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("### The model's prediction")

ml = result["ml"]
if ml is None:
    st.info(
        "No trained model is loaded, so only the classical index is shown. "
        "Run `python scripts/make_demo_artifacts.py` to build a demo model."
    )
else:
    predicted = ml["label"]
    left, right = st.columns([1, 1])
    with left:
        st.markdown(
            "<div style='font-size:1.6rem;font-weight:600;color:%s'>%s</div>"
            % (ui.PRIMARY, ui.RELATIONSHIP_LABELS.get(predicted, predicted)),
            unsafe_allow_html=True,
        )
        st.caption("Model confidence: %.1f%%" % (100 * ml["confidence"]))
    with right:
        frame = pd.DataFrame(ml["probabilities"])
        frame["Relationship"] = frame["Relationship"].map(
            lambda r: ui.RELATIONSHIP_LABELS.get(r, r))
        st.dataframe(frame, hide_index=True, use_container_width=True,
                     column_config={"Probability": st.column_config.ProgressColumn(
                         "Probability", min_value=0.0, max_value=1.0,
                         format="%.3f")})

    # ---- Do the two agree? ----
    st.markdown("---")
    st.markdown("### Comparison")

    alleged_class = P.RELATIONSHIP_TO_CLASS[result["alleged"]]
    supports = combined is not None and combined > 1
    agrees = predicted == alleged_class

    summary = pd.DataFrame([
        {"": "Alleged relationship", "Value": result["alleged"]},
        {"": "Combined index",
         "Value": "-" if combined is None else "%.6g" % combined},
        {"": "Probability",
         "Value": P.format_probability(probability)},
        {"": "Model prediction",
         "Value": ui.RELATIONSHIP_LABELS.get(predicted, predicted)},
        {"": "Model confidence", "Value": "%.1f%%" % (100 * ml["confidence"])},
    ])
    st.dataframe(summary, hide_index=True, use_container_width=True)

    if combined is None:
        st.info(
            "The index could not be computed, so there is nothing to compare "
            "the model against on this pair."
        )
    elif agrees and supports:
        st.success(
            "**They agree.** The index supports the alleged relationship and "
            "the model names the same one."
        )
    elif agrees and not supports:
        st.warning(
            "**Mixed.** The model names the alleged relationship, but the "
            "index does not support it over unrelatedness. Worth examining "
            "the per-locus column before relying on either."
        )
    elif not agrees and supports:
        st.warning(
            "**Mixed.** The index supports the alleged relationship while "
            "the model names %s instead."
            % ui.RELATIONSHIP_LABELS.get(predicted, predicted).lower()
        )
    else:
        st.info(
            "**They agree that the alleged relationship is not supported.** "
            "The index is at or below 1 and the model names %s."
            % ui.RELATIONSHIP_LABELS.get(predicted, predicted).lower()
        )

    if {alleged_class, predicted} == {"half_sibs", "avuncular"}:
        st.caption(
            "Half siblings and avuncular pairs share identical IBD "
            "coefficients, so no method using unlinked autosomal STRs can "
            "separate them. A disagreement here is expected, not a fault."
        )

st.caption(
    "Simulated data and a research prototype. Not validated for forensic or "
    "legal use, and no result here is a casework conclusion."
)
