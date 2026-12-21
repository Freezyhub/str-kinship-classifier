"""The six-model comparison and the evidence behind the selection."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from kinship import ui

ui.setup("Model results")
bundle = ui.get_bundle()
ui.sidebar_about(bundle)

st.title("Model results")
st.markdown(
    "Six model families were trained on **one shared protocol**: the same "
    "family-grouped test split, the same cross-validation folds computed once "
    "and reused by every model, and scaling fitted inside each fold so nothing "
    "leaks. The final model was chosen by a rule fixed before any model ran."
)

ui.simulated_data_banner()

results = bundle.results
if results is None or results.empty:
    st.warning(
        "No comparison table found. Run the research notebook and copy "
        "`results_all_models.csv` (and `fold_scores.csv`) into `artifacts/`.",
        icon="\N{WARNING SIGN}",
    )
    st.stop()

st.markdown("---")

# ------------------------------------------------------------------ protocol
with st.expander("The protocol, and why it matters", expanded=False):
    st.markdown(
        """
**Family-grouped splitting.** Relatives share genetic information, so two
pairs from the same family on opposite sides of a split would leak the answer.
Every split here is grouped by family, never by row - both the held-out test
set and the cross-validation folds inside the training set.

**Frozen folds.** The fold indices were computed once and reused by every
model, so a difference between two models cannot come from a lucky partition.

**No leakage from scaling.** Standardisation is fitted on each fold's training
part only, never on the full dataset.

**Equal tuning budget, with one exception.** The four scikit-learn models each
got 20 sampled hyper-parameter configurations. TabNet and GATv2 got 5, because
each fit is far more expensive. That favours the first four, so a weak result
for a deep model may reflect the smaller search rather than the architecture.

**The test set played no part in selection.** It was scored once per model to
give an unbiased estimate for the model already chosen on cross-validation
evidence.
        """
    )

# ------------------------------------------------------------------ table
st.subheader("All six models" if len(results) >= 6 else f"Models compared ({len(results)})")

ranked = results.sort_values("CV_F1_mean", ascending=False).reset_index(drop=True)

pretty = ranked.copy()
rename = {
    "CV_F1_mean": "CV F1 (mean)", "CV_F1_std": "CV F1 (sd)", "F1_weighted": "Test F1",
    "ROC_AUC": "ROC AUC", "PR_AUC": "PR AUC", "Brier": "Brier", "ECE": "ECE",
    "Fit_seconds": "Fit (s)", "Pred_seconds": "Predict (s)",
}
pretty = pretty.rename(columns=rename)
show_cols = ["Model"] + [c for c in ["CV F1 (mean)", "CV F1 (sd)", "Accuracy",
                                     "Test F1", "ROC AUC", "PR AUC", "Brier",
                                     "ECE", "Fit (s)"] if c in pretty.columns]

st.dataframe(
    pretty[show_cols].style.format(
        {c: "{:.4f}" for c in show_cols if c not in ("Model", "Fit (s)")}
    ).format({"Fit (s)": "{:.1f}"}).background_gradient(
        subset=[c for c in ["CV F1 (mean)", "Test F1", "ROC AUC"] if c in show_cols],
        cmap="Blues",
    ),
    use_container_width=True, hide_index=True,
)
st.caption("Ordered by the primary criterion - mean cross-validation F1 - not by test score.")

# ------------------------------------------------------------------ charts
c1, c2 = st.columns(2)

with c1:
    st.markdown("#### Cross-validation vs test")
    melted = ranked.melt(id_vars="Model", value_vars=["CV_F1_mean", "F1_weighted"],
                         var_name="Measure", value_name="F1")
    melted["Measure"] = melted["Measure"].map(
        {"CV_F1_mean": "CV (mean)", "F1_weighted": "Test"})
    low = float(min(melted["F1"].min() - 0.02, 0.98))
    fig = px.bar(melted, x="Model", y="F1", color="Measure", barmode="group",
                 color_discrete_sequence=[ui.PRIMARY, ui.ACCENT])
    fig.update_layout(yaxis_range=[max(0, low), 1.005], height=360,
                      margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Weighted F1",
                      xaxis_title="", legend_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "A test score far above the CV mean is a small-sample effect, not a "
        "sign the model improved: the test set here holds about 160 pairs."
    )

with c2:
    st.markdown("#### Stability across folds")
    folds = bundle.fold_scores
    if folds is not None and not folds.empty:
        cols = [c for c in folds.columns if c.lower() != "fold"]
        long = folds[cols].melt(var_name="Model", value_name="F1")
        order = [m for m in ranked["Model"] if m in cols]
        fig = px.box(long, x="Model", y="F1", points="all",
                     category_orders={"Model": order},
                     color_discrete_sequence=[ui.PRIMARY])
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                          yaxis_title="Weighted F1 per fold", xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Spread matters as much as the mean. A model that wins on average "
            "but swings widely across folds is the riskier choice."
        )
    else:
        st.info("`fold_scores.csv` not found, so per-fold spread cannot be shown.")

# ------------------------------------------------------------------ calibration
if {"Brier", "ECE"} <= set(ranked.columns):
    st.markdown("---")
    st.subheader("Calibration")
    st.markdown(
        "A model that reports 95% confidence should be right about 95% of the "
        "time. Where a probability is communicated alongside a conclusion this "
        "matters as much as the label, and the two do not always go together - "
        "a model can rank cases well while being systematically overconfident."
    )
    cal = ranked[["Model", "Brier", "ECE"]].melt(id_vars="Model", var_name="Measure",
                                                 value_name="Error")
    fig = px.bar(cal, x="Error", y="Model", color="Measure", barmode="group",
                 orientation="h", color_discrete_sequence=[ui.PRIMARY, ui.ACCENT])
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Lower is better", yaxis_title="", legend_title="")
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ selection
st.markdown("---")
st.subheader("How the final model was chosen")

st.markdown(
    """
The rule was declared **before any model was run**, so the choice could not be
rationalised afterwards from whichever number looked best.

**Primary criterion** - highest mean weighted F1 across the frozen folds.
Weighted F1 rather than accuracy, because half the pairs are `unrelated` and
accuracy rewards a model that leans on the majority class.

**Tie-break** - if two models are within one standard deviation of each other
they count as tied, and the winner is decided in this order:

1. **Stability** - lower spread across folds.
2. **Calibration** - lower Brier score.
3. **Explainability** - exact SHAP attribution preferred over approximation.
4. **Cost** - lower training and inference time.
    """
)

if bundle.ready:
    leader = ranked.iloc[0]
    band = leader["CV_F1_mean"] - leader["CV_F1_std"]
    tied = ranked[ranked["CV_F1_mean"] >= band]

    st.markdown("**Applied to these results:**")
    st.markdown(
        "- Leader on CV F1: **%s** (%.4f, sd %.4f)\n"
        "- Tie band: CV F1 at or above **%.4f**\n"
        "- Within the band: %s\n"
        "- Selected: **%s**"
        % (leader["Model"], leader["CV_F1_mean"], leader["CV_F1_std"], band,
           ", ".join(tied["Model"]), bundle.model_name)
    )
    if bundle.card.get("best_params"):
        with st.expander("Hyper-parameters of the selected model"):
            st.json(bundle.card["best_params"])

# ------------------------------------------------------------------ caveat
st.markdown("---")
st.subheader("Are these differences real?")
st.markdown(
    """
With scores this close the honest question is not which model scored highest,
but whether the gap is distinguishable from noise. The notebook reports two
tests: a Wilcoxon signed-rank test across the fold scores, and McNemar's test
on the held-out predictions.

Both have little power here. Ten folds is few, the fold training sets overlap
heavily so the fold scores are not independent, and the test set produces only
a handful of disagreements between the top models. In practice the models at
the top of this table should be treated as **statistically indistinguishable**,
which is exactly why the tie-break criteria above carry the decision rather
than the raw score.
    """
)

# ----------------------------------------------- likelihood-ratio benchmark
st.markdown("---")
st.subheader("Does it beat the classical method?")

st.markdown(
    """
Comparing six models with each other says nothing about whether any of them
improves on what forensic laboratories already do. The **likelihood ratio** is
that baseline: no learning, no training data, just population allele
frequencies and Mendelian inheritance.

Three things make the comparison fair:

- Allele frequencies are estimated from the **training split only**, so the
  baseline is never handed test information.
- Both methods are scored on **four classes**, with half siblings and avuncular
  merged. The likelihood ratio gives those two identical coefficients and
  cannot separate them even in principle, so marking it wrong for that would
  penalise a distinction it never claims to make.
- The likelihood ratio is a hypothesis test, not a classifier, so it is given
  an explicit decision rule: the best-supported hypothesis wins, and a pair is
  called unrelated when no hypothesis beats that baseline.

Because the hardest distinction has been removed, both numbers here read higher
than the five-class scores above. They are comparable with each other, not with
the table at the top of this page.
    """
)

if not bundle.has_benchmark:
    st.info(
        "No benchmark found. The research notebook writes `lr_benchmark.csv` "
        "alongside the other artefacts in Section 17; copy it into the "
        "artefact folder to see the comparison here."
    )
else:
    bench = bundle.lr_benchmark.copy()

    cols = st.columns(len(bench))
    for col, (_, row) in zip(cols, bench.iterrows()):
        col.metric(row["Method"], "%.1f%%" % (100 * row["Accuracy"]),
                   help="Accuracy on %d held-out pairs, four collapsed classes."
                        % int(row["N"]))

    display_cols = ["Method", "Accuracy", "F1_weighted", "F1_macro"]
    st.dataframe(
        bench[[c for c in display_cols if c in bench.columns]]
        .round(4).set_index("Method"),
        use_container_width=True,
    )

    # Per-class F1, where the two methods actually differ.
    class_cols = [c for c in bench.columns if c.startswith("F1_")
                  and c not in ("F1_weighted", "F1_macro")]
    if class_cols:
        tidy = bench.melt(id_vars="Method", value_vars=class_cols,
                          var_name="Class", value_name="F1")
        tidy["Class"] = tidy["Class"].str.replace("F1_", "", regex=False)
        tidy["Class"] = tidy["Class"].map(
            lambda c: {"second_degree": "Second degree",
                       "parent_child": "Parent-child",
                       "full_sibs": "Full siblings",
                       "unrelated": "Unrelated"}.get(c, c))
        fig = px.bar(tidy, x="Class", y="F1", color="Method", barmode="group",
                     color_discrete_sequence=[ui.PRIMARY, ui.ACCENT],
                     title="Per-class F1: learned model against the likelihood ratio")
        fig.update_layout(height=360, yaxis_range=[0, 1.05],
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # State the outcome in words rather than leaving the reader to infer it.
    model_row = bench.iloc[0]
    lr_row = bench.iloc[1]
    gap = model_row["F1_weighted"] - lr_row["F1_weighted"]
    if abs(gap) < 0.01:
        verdict = ("The two are level on this test set. With a few hundred pairs "
                   "a gap this small is not evidence that either method is better.")
    elif gap > 0:
        verdict = ("The model is ahead by %.3f weighted F1 here - on simulated data "
                   "drawn from the same process it was trained on, which the "
                   "likelihood ratio never saw." % gap)
    else:
        verdict = ("The likelihood ratio is ahead by %.3f weighted F1. It uses "
                   "allele rarity, which the 16 features do not: they count how "
                   "many alleles are shared, not how unusual those alleles are."
                   % abs(gap))
    st.markdown("**%s**" % verdict)

    st.caption(
        "A win here is not a claim about casework. The model is scored on the "
        "distribution it was trained on; the likelihood ratio was derived from "
        "population genetics decades before this dataset existed. Neither can "
        "separate half siblings from avuncular pairs."
    )
