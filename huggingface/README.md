---
title: STR Kinship Classifier
emoji: 🧬
colorFrom: blue
colorTo: yellow
sdk: streamlit
app_file: app.py
pinned: false
license: mit
short_description: Predict kinship from STR profiles, and compare it with the forensic likelihood ratio
tags:
  - forensics
  - bioinformatics
  - genetics
  - classification
  - streamlit
---

# STR kinship classification

Given two 24-locus autosomal STR profiles, predict the biological relationship
between the two people — parent-child, full siblings, half siblings, avuncular
(uncle/aunt to nephew/niece), or unrelated — and compare that prediction with
the **likelihood ratio** that forensic laboratories already use.

> ⚠️ **The data is simulated and this is not a forensic tool.**
> Every profile behind this model was generated under Mendelian inheritance,
> not collected. The simulation has no allele drop-out, stutter, mutation,
> mixtures or population substructure, so the accuracy shown here is an **upper
> bound**, not an estimate of casework performance. **Not validated for
> forensic or legal use.** Nothing here should inform a decision about a real
> person.

## Try it

1. **Predict** — load a simulated example pair, or type alleles in yourself,
   and get a relationship with calibrated probabilities plus the identity-by-state
   evidence behind the call.
2. **Model vs LR** — score the same pair both ways and see whether the learned
   model and the classical method agree.
3. **Model results** — all six candidate models, their fold variance, their
   calibration, and the selection rule applied in the open.

You can also upload a CSV of pairs on the Predict page for batch scoring.

## The limit worth knowing about

Half siblings and avuncular pairs have **identical** Cotterman coefficients
(k0 = 0.5, k1 = 0.5, k2 = 0). With unlinked autosomal STRs they cannot be
separated — not by this model, not by the likelihood ratio, not by any method
using this evidence alone. Try it on the **Model vs LR** page: both hypotheses
return the same number, to every decimal place.

Most of the model's residual error sits in exactly that cell. That is the
mathematics showing through, not a bug.

## Method

Each locus is compared (alleles shared, opposing homozygotes, parent-child
compatibility, allele gaps), the 24 comparisons are aggregated into 16
pair-level features, and a classifier is trained on those. Splits are grouped
by **family**, so no relative appears on both sides of any split. Six model
families compete under one protocol, and the winner is chosen by a rule written
down before any of them are trained.

Full write-up, notebook and tests: **[GitHub repository](https://github.com/Freezyhub/str-kinship-classifier)**

## Licence

MIT.
