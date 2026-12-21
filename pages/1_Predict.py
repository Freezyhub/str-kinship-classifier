"""Enter two STR profiles and predict the relationship."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import streamlit as st

from kinship import features as F
from kinship import simulate, ui

ui.setup("Predict")
bundle = ui.get_bundle()
ui.sidebar_about(bundle)

st.title("Predict a relationship")
ready = ui.model_status(bundle)
loci = ui.active_loci(bundle)

# ------------------------------------------------------------------ controls
st.markdown("#### Load a profile pair")
c1, c2, c3 = st.columns([2, 2, 3])

with c1:
    example_kind = st.selectbox(
        "Simulated example",
        ["parent_child", "full_sibs", "half_sibs", "avuncular", "unrelated"],
        format_func=lambda r: ui.RELATIONSHIP_LABELS.get(r, r),
    )
with c2:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if st.button("Load example", use_container_width=True):
        p1, p2 = simulate.simulate_pair(example_kind, loci,
                                        seed=int(np.random.randint(0, 2 ** 31)))
        st.session_state["prefill"] = (p1, p2)
        st.session_state["truth"] = example_kind
        st.session_state.pop("predict_editor", None)
        st.rerun()
with c3:
    uploaded = st.file_uploader(
        "or upload a CSV of pairs (same columns as the training data)",
        type=["csv"], key="batch_upload",
    )

if st.session_state.get("truth"):
    st.caption(
        "Loaded a simulated **%s** pair. The true relationship is known here, "
        "so you can check the prediction against it."
        % ui.RELATIONSHIP_LABELS.get(st.session_state["truth"], st.session_state["truth"])
    )

# ------------------------------------------------------------------ batch mode
if uploaded is not None:
    st.markdown("---")
    st.subheader("Batch prediction")
    try:
        batch = pd.read_csv(uploaded)
    except Exception as exc:
        st.error("Could not read that CSV: %s" % exc)
        st.stop()

    file_loci = F.detect_loci(batch.columns)
    if not file_loci:
        st.error(
            "No STR columns found. Expected columns named like "
            "`CSF1PO_a_p1`, `CSF1PO_b_p1`, `CSF1PO_a_p2`, `CSF1PO_b_p2`."
        )
        st.stop()

    missing = sorted(set(loci) - set(file_loci))
    if missing:
        st.warning("These loci are missing and will count as missing data: %s"
                   % ", ".join(missing))

    if not ready:
        st.stop()

    feats = F.features_frame(batch, loci)
    proba = bundle.predict_proba(feats)
    pred_idx = proba.argmax(axis=1)

    out = pd.DataFrame({
        "pair_id": batch.get("pair_id", pd.Series(range(1, len(batch) + 1))),
        "predicted": [bundle.class_names[i] for i in pred_idx],
        "confidence": proba.max(axis=1),
    })
    for i, name in enumerate(bundle.class_names):
        out["P(%s)" % name] = proba[:, i]

    if "relationship_type" in batch.columns:
        out.insert(1, "actual", batch["relationship_type"].values)
        accuracy = float((out["actual"] == out["predicted"]).mean())
        st.metric("Accuracy on this file", "%.1f%%" % (100 * accuracy))

    st.dataframe(out, use_container_width=True, hide_index=True)
    st.download_button("Download predictions", out.to_csv(index=False).encode(),
                       "kinship_predictions.csv", "text/csv")
    st.stop()

# ------------------------------------------------------------------ the grid
st.markdown("---")
st.markdown("#### Alleles")
st.caption(
    "One row per locus. Leave a row blank to treat that locus as missing - "
    "the model handles partial profiles, and the count of usable loci is "
    "reported with the result."
)

prefill = st.session_state.get("prefill")
p1, p2 = ui.allele_grid(loci, "predict", prefill)

usable = ui.profiles_complete(p1, p2)
st.caption("%d of %d loci complete." % (usable, len(loci)))

go = st.button("Predict relationship", type="primary", disabled=not ready)

# ------------------------------------------------------------------ result
if go:
    if usable == 0:
        st.error("Enter alleles for at least one locus.")
        st.stop()
    if usable < 10:
        st.warning(
            "Only %d loci are complete. Predictions from very partial profiles "
            "are unreliable, because the model was trained on complete ones."
            % usable
        )

    feats = ui.pair_features(p1, p2, loci)
    result = bundle.predict_one(feats)

    st.markdown("---")
    left, right = st.columns([2, 3])

    with left:
        st.markdown("### Prediction")
        st.markdown(
            "## %s" % ui.RELATIONSHIP_LABELS.get(result["label"], result["label"]))
        st.progress(min(1.0, result["confidence"]))
        st.caption("Model confidence: %.1f%%" % (100 * result["confidence"]))

        truth = st.session_state.get("truth")
        if truth:
            if truth == result["label"]:
                st.success("Matches the simulated truth (%s)."
                           % ui.RELATIONSHIP_LABELS.get(truth, truth))
            else:
                st.error("Simulated truth was **%s**."
                         % ui.RELATIONSHIP_LABELS.get(truth, truth))
                if {truth, result["label"]} == {"half_sibs", "avuncular"}:
                    st.caption(
                        "These two are second-degree relationships with the "
                        "same expected allele sharing. No method based on "
                        "unlinked autosomal STRs separates them reliably."
                    )

        if result["confidence"] < 0.6:
            st.info(
                "Low confidence. The probabilities beside this show which "
                "relationships the model could not rule out.",
                icon="\N{INFORMATION SOURCE}",
            )

    with right:
        st.markdown("### Probabilities")
        st.plotly_chart(ui.probability_chart(result["probabilities"]),
                        use_container_width=True)

    # ------------------------------------------------------------- evidence
    st.markdown("---")
    st.markdown("### What drove this")

    ibs = {
        "Loci sharing 0 alleles": int(feats["count_ibs0"]),
        "Loci sharing 1 allele": int(feats["count_ibs1"]),
        "Loci sharing 2 alleles": int(feats["count_ibs2"]),
        "Opposing homozygotes": int(feats["count_opp_homozygotes"]),
        "Parent-child compatible loci": int(feats["count_pc_compatible"]),
        "Loci used": int(feats["total_loci"]),
    }
    cols = st.columns(len(ibs))
    for col, (label, value) in zip(cols, ibs.items()):
        col.metric(label, value)

    if feats["count_opp_homozygotes"] > 0:
        st.caption(
            "%d opposing homozygote(s) found. Each one is Mendelian evidence "
            "against a parent-child relationship."
            % int(feats["count_opp_homozygotes"])
        )
    if feats["count_ibs0"] == 0 and feats["total_loci"] > 0:
        st.caption(
            "The pair shares at least one allele at every usable locus, which "
            "is what a true parent-child relationship requires."
        )

    with st.expander("Per-locus breakdown"):
        row = F.profiles_to_row(p1, p2, loci)
        st.dataframe(F.describe_pair(row, loci), use_container_width=True,
                     hide_index=True)

    with st.expander("The 16 features the model saw"):
        st.dataframe(
            pd.DataFrame({"Feature": feats.index, "Value": feats.values})
              .assign(Value=lambda d: d["Value"].map(lambda v: round(float(v), 4))),
            use_container_width=True, hide_index=True,
        )
