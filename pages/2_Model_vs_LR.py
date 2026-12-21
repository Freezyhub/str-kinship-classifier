"""Compare the model's answer with the classical likelihood-ratio index."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import streamlit as st

from kinship import features as F
from kinship import lr as LR
from kinship import simulate, ui

ui.setup("Model vs LR")
bundle = ui.get_bundle()
ui.sidebar_about(bundle)

st.title("Model vs likelihood ratio")
st.markdown(
    "The **likelihood ratio** is the established forensic method: it asks how "
    "much more probable the observed genotypes are if the two people are "
    "related in a stated way than if they are unrelated. It is computed from "
    "population allele frequencies and involves no machine learning at all, "
    "which makes it the real baseline for this project."
)

with st.expander("How the likelihood ratio is computed"):
    st.markdown(LR.__doc__)

ready = ui.model_status(bundle)
loci = ui.active_loci(bundle)

# ------------------------------------------------------- allele frequencies
st.markdown("---")
st.subheader("1. Population allele frequencies")

freq_file = st.file_uploader(
    "Upload a frequency table (CSV). Either columns `locus, allele, frequency`, "
    "or alleles in the first column with one column per locus.",
    type=["csv"], key="freqs",
)

freqs = None
if freq_file is not None:
    try:
        freqs = LR.AlleleFrequencies.from_dataframe(pd.read_csv(freq_file),
                                                    freq_file.name)
        st.success("Loaded frequencies for %d loci from %s."
                   % (len(freqs.loci), freq_file.name))
    except Exception as exc:
        st.error(str(exc))

if freqs is None:
    st.info(
        "No frequency file supplied, so frequencies are being **estimated from "
        "a simulated reference set**. Estimated frequencies are noisy, and the "
        "resulting likelihood ratios are indicative only - a published "
        "population table for the relevant population should be used for "
        "anything real.",
        icon="\N{INFORMATION SOURCE}",
    )

    @st.cache_data(show_spinner=False)
    def _fallback_frequencies(locus_tuple):
        reference = simulate.simulate_dataset(n_families=150, loci=list(locus_tuple),
                                              seed=7)
        return LR.AlleleFrequencies.from_genotypes(reference, list(locus_tuple))

    freqs = _fallback_frequencies(tuple(loci))

missing_loci = sorted(set(loci) - set(freqs.loci))
if missing_loci:
    st.warning(
        "No frequencies for: %s. Alleles at these loci fall back to a floor "
        "frequency of %.4f, which weakens the ratio."
        % (", ".join(missing_loci), LR.MIN_FREQ)
    )

# ------------------------------------------------------------------ profiles
st.markdown("---")
st.subheader("2. The two profiles")

c1, c2 = st.columns([2, 3])
with c1:
    example_kind = st.selectbox(
        "Load a simulated example",
        ["parent_child", "full_sibs", "half_sibs", "avuncular", "unrelated"],
        format_func=lambda r: ui.RELATIONSHIP_LABELS.get(r, r),
        key="lr_example_kind",
    )
with c2:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if st.button("Load example", use_container_width=True, key="lr_load"):
        p1, p2 = simulate.simulate_pair(example_kind, loci,
                                        seed=int(np.random.randint(0, 2 ** 31)))
        st.session_state["lr_prefill"] = (p1, p2)
        st.session_state["lr_truth"] = example_kind
        st.session_state.pop("lr_editor", None)
        st.rerun()

if st.session_state.get("lr_truth"):
    st.caption("Loaded a simulated **%s** pair."
               % ui.RELATIONSHIP_LABELS.get(st.session_state["lr_truth"],
                                            st.session_state["lr_truth"]))

p1, p2 = ui.allele_grid(loci, "lr", st.session_state.get("lr_prefill"))
usable = ui.profiles_complete(p1, p2)
st.caption("%d of %d loci complete." % (usable, len(loci)))

# ------------------------------------------------------------------ compare
st.markdown("---")
st.subheader("3. Compare")

alleged = st.selectbox(
    "Alleged relationship (the hypothesis the likelihood ratio is testing)",
    ["parent_child", "full_sibs", "half_sibs", "avuncular"],
    format_func=lambda r: ui.RELATIONSHIP_LABELS.get(r, r),
)

if st.button("Compare model and likelihood ratio", type="primary"):
    if usable == 0:
        st.error("Enter alleles for at least one locus.")
        st.stop()

    lr_result = LR.pair_lr(p1, p2, freqs, loci, alleged)
    ranked = LR.all_relationship_lrs(p1, p2, freqs, loci)

    left, right = st.columns(2)

    # ---------------------------------------------------------- LR column
    with left:
        st.markdown("### Likelihood ratio")
        st.caption("Hypothesis: **%s** versus unrelated"
                   % ui.RELATIONSHIP_LABELS.get(alleged, alleged))

        if lr_result["excluded"]:
            st.error("**Excluded.** At least one locus is impossible under this "
                     "hypothesis.")
        else:
            st.metric("log10 LR", "%.2f" % lr_result["log10_lr"])
            st.markdown("**%s**" % lr_result["verdict"])
            if lr_result["log10_lr"] > 0:
                st.caption(
                    "The genotypes are about 10^%.1f times more probable if the "
                    "two are %s than if they are unrelated."
                    % (lr_result["log10_lr"],
                       ui.RELATIONSHIP_LABELS.get(alleged, alleged).lower())
                )

        st.caption("%d loci used." % lr_result["loci_used"])

        if alleged in LR.INDISTINGUISHABLE:
            st.info(
                "Half siblings and avuncular pairs have identical IBD "
                "coefficients, so this ratio is the same for both. The "
                "likelihood ratio cannot tell them apart either.",
                icon="\N{INFORMATION SOURCE}",
            )

    # ------------------------------------------------------- model column
    with right:
        st.markdown("### Model")
        if not ready:
            st.caption("No model loaded.")
        else:
            feats = ui.pair_features(p1, p2, loci)
            result = bundle.predict_one(feats)
            st.markdown("## %s"
                        % ui.RELATIONSHIP_LABELS.get(result["label"], result["label"]))
            st.progress(min(1.0, result["confidence"]))
            st.caption("Confidence: %.1f%%" % (100 * result["confidence"]))
            st.plotly_chart(ui.probability_chart(result["probabilities"]),
                            use_container_width=True)

    # ------------------------------------------------------------ verdict
    st.markdown("---")
    st.markdown("### Do they agree?")

    if ready:
        lr_best = ranked.iloc[0]["Relationship"]
        model_best = result["label"]

        if model_best == "unrelated":
            if ranked.iloc[0]["log10 LR"] <= 0:
                st.success("Both point away from a relationship.")
            else:
                st.warning(
                    "The model says unrelated, but the likelihood ratio favours "
                    "**%s**. Worth examining the per-locus table below."
                    % ui.RELATIONSHIP_LABELS.get(lr_best, lr_best)
                )
        elif model_best == lr_best or {model_best, lr_best} <= LR.INDISTINGUISHABLE:
            st.success(
                "They agree: both favour **%s**.%s"
                % (ui.RELATIONSHIP_LABELS.get(lr_best, lr_best),
                   "  (Half-sibling and avuncular are interchangeable here.)"
                   if {model_best, lr_best} <= LR.INDISTINGUISHABLE else "")
            )
        else:
            st.warning(
                "They disagree. The model says **%s**; the strongest likelihood "
                "ratio is for **%s**."
                % (ui.RELATIONSHIP_LABELS.get(model_best, model_best),
                   ui.RELATIONSHIP_LABELS.get(lr_best, lr_best))
            )

        st.caption(
            "The two answer different questions. The likelihood ratio weighs "
            "one stated hypothesis against being unrelated, using population "
            "frequencies, so a rare shared allele counts for more than a common "
            "one. The model picks the most probable class from patterns it "
            "learned, and does not use allele frequencies at all. Disagreement "
            "is informative rather than a sign that one is broken."
        )

    st.markdown("#### Likelihood ratio for every hypothesis")
    display = ranked.copy()
    display["Relationship"] = display["Relationship"].map(
        lambda r: ui.RELATIONSHIP_LABELS.get(r, r))
    display["log10 LR"] = display["log10 LR"].map(
        lambda v: "excluded" if v == float("-inf") else "%.2f" % v)
    display["Interpretation"] = ranked["log10 LR"].map(LR.interpret_lr)
    st.dataframe(display[["Relationship", "log10 LR", "Loci used", "Interpretation"]],
                 use_container_width=True, hide_index=True)

    with st.expander("Per-locus contributions to the likelihood ratio"):
        table = lr_result["breakdown"].copy()
        table["LR"] = table["LR"].map(
            lambda v: "-" if v is None else ("0 (exclusion)" if v == 0 else "%.3f" % v))
        table["log10 LR"] = table["log10 LR"].map(
            lambda v: "-" if v is None else ("-inf" if v == float("-inf") else "%.3f" % v))
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption(
            "Values above 1 support the relationship at that locus, values "
            "below 1 argue against it, and the combined ratio is their product."
        )
