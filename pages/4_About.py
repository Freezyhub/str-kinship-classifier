"""Method, limitations and provenance."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from kinship import ui

ui.setup("About")
bundle = ui.get_bundle()
ui.sidebar_about(bundle)

st.title("About this project")

st.markdown(
    """
A methods study on classifying the relationship between two people from their
24-locus STR profiles, using the kind of marker panel routinely used in
forensic identification.

The question it asks is narrow and practical: **how far can a classifier get
using only the pattern of allele sharing across a standard panel, and how does
that compare with the classical likelihood-ratio approach?**
    """
)

ui.simulated_data_banner()

st.markdown("---")
st.subheader("Method")
st.markdown(
    """
1. **Per-locus comparison.** The two profiles are compared at each locus:
   how many alleles are shared (IBS 0, 1 or 2), whether the pair are opposing
   homozygotes, whether the locus is compatible with parent-child inheritance,
   and the numeric gaps between allele repeat counts.

2. **Aggregation.** Those comparisons are summarised into 16 pair-level
   features - counts, proportions, and the mean and spread of the gaps.

3. **Evaluation protocol.** One family-grouped held-out test set, and
   stratified family-grouped cross-validation folds computed once and shared by
   every model. Scaling is fitted inside each fold. Nothing about a family
   appears on both sides of any split.

4. **Model comparison.** Six families - SVM, XGBoost, LightGBM, an MLP, TabNet
   and a GATv2 graph attention network - trained under that one protocol. The
   graph model is given the per-locus detail directly rather than the
   aggregates, as a test of whether aggregation discards useful structure.

5. **Selection.** By a rule declared before any model ran, applied to
   cross-validation evidence only. The test set was scored once per model, for
   reporting rather than for choosing.

6. **Explanation.** SHAP attribution on the selected model, exact for tree
   models and sampled otherwise.
    """
)

st.markdown("---")
st.subheader("Limitations")
st.markdown(
    """
- **The data is simulated.** Results measure how well the models recover a
  generative process. Real profiles bring allele drop-out and drop-in, stutter,
  degraded and mixed samples, genotyping error and population substructure,
  none of which are present here.
- **The test set is small** - roughly 160 pairs, about 20 per minority class.
  One misclassification moves a per-class F1 by several points.
- **Avuncular and half siblings cannot be separated.** They are both
  second-degree relationships with identical IBD coefficients, so their
  expected allele sharing is the same. They differ only in the variance of
  sharing, which 24 unlinked markers cannot resolve. This is a limit of the
  panel, and it applies equally to the classical likelihood ratio.
- **Top models are statistically indistinguishable.** Their differences are
  within the noise of this sample size.
- **The deep models were tuned less** than the others, so their ranking is not
  a clean architectural comparison.
- **No external validation.** Everything comes from one generated dataset.
    """
)

st.markdown("---")
st.subheader("Next steps")
st.markdown(
    """
- **Degradation testing** - inject allele drop-out and genotyping error at
  realistic rates and measure how quickly performance falls away. This is the
  single most informative experiment remaining, because robustness to missing
  and erroneous alleles is what separates a method that works on paper from one
  that works on evidence.
- **Repeated nested cross-validation**, replacing the single split with an
  interval estimate.
- **Systematic comparison against the likelihood ratio** across a whole test
  set, rather than pair by pair as on the comparison page.
- **Probability calibration** on a validation split, if the probabilities are
  to be reported directly.
    """
)

st.markdown("---")
st.subheader("Intended use")
st.error(
    "**Not for forensic or legal use.** This is a demonstration of method, "
    "trained on simulated data and validated on nothing else. It must not be "
    "used to support any real identification, relationship claim or legal "
    "proceeding. Real kinship analysis requires validated software, accredited "
    "laboratory procedures, population-appropriate allele frequencies and "
    "expert interpretation.",
    icon="\N{HEAVY EXCLAMATION MARK SYMBOL}",
)

if bundle.ready and bundle.card:
    st.markdown("---")
    st.subheader("Model card")
    st.json(bundle.card)
