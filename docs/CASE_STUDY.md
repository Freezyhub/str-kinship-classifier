# Can a model read kinship from an STR profile?

**Role:** sole author - simulation, features, modelling, evaluation, interface
**Stack:** Python, scikit-learn, XGBoost, LightGBM, PyTorch (TabNet, PyG GATv2), SHAP, Streamlit
**Code:** [repository root](../README.md) · [research notebook](../notebooks/STR_Kinship_Research.ipynb) · [model card](MODEL_CARD.md)

---

## The problem

Forensic laboratories answer kinship questions with a **likelihood ratio**: how
much more probable are these two profiles if the pair are, say, siblings than
if they are strangers? It is principled, it is defensible in court, and it
requires something awkward - a population allele frequency table, and a stated
hypothesis to test.

The question this project asks is narrower and more practical: **given only the
pattern of allele sharing across 24 loci, can a classifier name the
relationship directly, with no frequency table and no hypothesis specified in
advance?** And if it can, how does it compare with the method that already
works?

## The data

**800 simulated pairs** across five classes - parent-child, full siblings, half
siblings, avuncular, unrelated - built under Mendelian inheritance from allele
ranges resembling commercial STR kits.

Simulated, and stated as such on every page of the interface. The simulation
has no allele drop-out, no stutter, no mutation, no mixtures and no population
substructure, all of which make real casework harder. **Every accuracy figure
below is therefore an upper bound, not an estimate of casework performance.**
What survives the caveat is the *comparison*: every model saw identical data.

The sampling unit is the **family**, not the pair. Two pairs from one family
share people, so a pair in training and a pair in test drawn from the same
family would let a model recognise an individual rather than learn a
relationship. Every split - the held-out test set and every CV fold - is
grouped by family.

## The features

Each locus is compared, then the 24 comparisons are aggregated into **16
pair-level features**:

| Signal | What it captures |
| --- | --- |
| **IBS counts (0 / 1 / 2)** | How many of the two alleles the pair share at each locus. The core signal: a parent and child share at least one allele at *every* locus, while unrelated people share none at many |
| **Opposing homozygotes** | Both people homozygous for different alleles - a hard exclusion for parent-child |
| **Parent-child compatibility** | Per-locus Mendelian consistency |
| **Allele gaps** | Numeric distance between repeat counts; weak extra information where alleles are not shared outright |

Aggregation is a deliberate bet: it throws away *which* locus did what and
keeps only how much sharing there was. Whether that discards something useful
is a question the modelling answers rather than assumes.

## The models

Six families on one shared protocol: **SVM, XGBoost, LightGBM, MLP, TabNet, and
a GATv2 graph attention network**. The graph model exists specifically to test
the aggregation bet - it reads the 24 loci as nodes rather than as summary
statistics, so if structure is being thrown away it should find it. A negative
result there is a real finding, not a failure.

The protocol is fixed before any model runs:

- One family-grouped held-out test split, and CV folds computed **once** and
  reused by every model, so all six are scored on identical partitions.
- Scaling fitted **inside** each fold, never on the full data.
- Equal tuning budget: 20 sampled configurations each for the four
  scikit-learn models, 5 for TabNet and GATv2 whose fits cost far more - a
  handicap the notebook states rather than hides.
- **A selection rule written down before any results exist:** highest mean CV
  F1 leads; anything within one standard deviation counts as tied; ties break
  on stability, then calibration, then explainability, then cost.

Declaring the rule first is the point. A rule chosen after seeing the table is
not a rule, it is a rationalisation.

## The results

From the original study, which compared the first two of the six:

| | CV F1 (10-fold) | Test accuracy | Test F1 | ROC AUC |
| --- | --- | --- | --- | --- |
| **XGBoost** | **0.981** | **0.988** | **0.987** | 0.998 |
| SVM | 0.972 | 0.981 | 0.981 | 0.997 |

The headline number is not the interesting part. **This is:**

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| parent_child | 1.00 | 1.00 | 1.00 |
| full_sibs | 1.00 | 1.00 | 1.00 |
| unrelated | 1.00 | 1.00 | 1.00 |
| half_sibs | 0.90 | 1.00 | 0.95 |
| **avuncular** | 1.00 | **0.90** | 0.95 |

XGBoost misclassified **two** of 160 test pairs. Both were avuncular pairs
called half siblings. Every other class was perfect.

That is not a defect to tune away - it is the theoretical limit showing up in
the confusion matrix. Half siblings and avuncular pairs have **identical
Cotterman coefficients** (k0 = 0.5, k1 = 0.5, k2 = 0): they share the same
expected proportion of genome, in the same configuration. The likelihood ratio
cannot separate them either, and the interface demonstrates this live - the
same pair returns identical LRs under both hypotheses, to every decimal place.

So the honest reading is not "98.8% accurate". It is: **the model solves the
separable part of the problem essentially completely, and fails exactly where
the mathematics says every method must fail.** Separating those two classes
needs different evidence - linked markers, X-STRs, Y or mitochondrial
haplotypes, or more relatives typed.

## Does it beat the likelihood ratio?

A classifier that cannot be compared with the method it proposes to supplement
is a demo, not a result. So the notebook scores the **same test pairs** with a
classical per-locus kinship LR and puts the two side by side.

Three conditions make the comparison fair rather than flattering:

- **Allele frequencies are estimated from the training families only.** Using
  the whole dataset would hand the baseline information the model never saw,
  and a baseline beaten by cheating is not beaten.
- **Both methods answer the same question.** Half siblings and avuncular pairs
  are collapsed into one `second_degree` class, because neither method can
  separate them - scoring the model on a distinction the LR is not allowed to
  attempt would be rigging the test in the opposite direction.
- **The LR gets an explicit decision rule,** not a judgement call: score the
  pair under each hypothesis, take the best-supported one, and return
  `unrelated` when no hypothesis beats a log₁₀ LR of zero.

On the demo artefacts shipped with the repository - a small model trained on
120 pairs, not the full study - the answer is **no, and not by a margin worth
claiming either way**:

| Method | Accuracy | F1 weighted | F1 macro | second-degree F1 |
| --- | --- | --- | --- | --- |
| XGBoost (demo) | 0.929 | 0.9284 | 0.9388 | 0.860 |
| Likelihood ratio | 0.929 | **0.9296** | **0.9404** | **0.869** |

![Model against the likelihood ratio](screenshots/lr-benchmark.jpg)

Identical accuracy; the LR marginally ahead on both F1 measures. Across 183
pairs a weighted-F1 gap of 0.001 is one pair, which is noise rather
than a difference - the notebook runs McNemar's test on the paired predictions
so the full study can say that with a number attached. Both methods are perfect
on parent-child, and both lose the same ground on second-degree pairs.

**That is the useful finding, not a disappointment.** The claim worth making
about a classifier here was never "it is more accurate" - it is that it reaches
comparable accuracy *without a population frequency table and without a
hypothesis stated in advance*, which is exactly what the LR requires and
precisely what makes the LR expensive to deploy on a new population. A method
that matches the established one while needing less input is interesting. A
method that merely claimed to beat it would invite the first question any
forensic scientist asks: against what baseline?

The verdict line in the app is computed from the gap, so it will report a loss
if the full study produces one. Nothing here is hard-coded to say the model won.

## Three errors in the index arithmetic

Building the casework page meant porting the per-locus index formulas out of
the notebook. They are written piecewise - one expression per genotype
pattern, five patterns per relationship - and each expression is a
simplification of the same underlying quantity:

```
LR = [k0*P(G2) + k1*P(G2 | G1, one allele IBD) + k2*P(G2 | G1, both)] / P(G2)
```

with `(k0, k1, k2)` the probability the pair shares 0, 1 or 2 alleles
identical by descent. **A simplification can be wrong in one cell while the
other four stay right**, which is why the three errors below all survived
review and produced output that looked entirely reasonable.

| Where | Was | Should be |
| --- | --- | --- |
| Parent-child, PQ vs PQ | `(p + q + 2pq) / (4pq)` | `(p + q) / (4pq)` |
| Half siblings, P vs P | `2p / (1 + p)` | `(1 + p) / (2p)` |
| LR benchmark, person 2 homozygous | one-IBD term doubled | not doubled |

The half-sibling case is the clearest. At `p = 0.2` the old expression
returned **0.33 where the index is 3.0** - a locus where both people are
homozygous for the same allele is positive evidence of a shared parent, and it
was being scored nine-fold in the opposite direction. It survived because loci
like that are uncommon across a 24-locus panel: over 200 simulated
half-sibling pairs only 8.3% of loci changed, and the combined index moved by
a median of 1.19x. The totals still pointed the right way, so nothing looked
broken. The worst single pair moved by 1498x.

The parent-child cell was subtler still - exactly 1/2 too large, and because
the half-sibling and avuncular indices are `(PI + 1)/2`, they quietly
inherited half of it. Correcting it lowers **every** combined paternity index,
to a median 0.825 of its former value. The app had been overstating paternity
evidence by up to 2.4x.

I also got one of these wrong myself. My first attempt recorded the
full-sibling formula as divergent, having derived the "correct" value from the
parent-child cell while that was still wrong. The full-sibling expressions
were right all along; my check had inherited the very fault it was looking
for.

**So the guard is no longer algebra.**
`tests/test_against_first_principles.py` recomputes the LR straight from the
IBD coefficients, shares no code with the implementation, and checks all four
relationships over every genotype combination in both orders. Three
independent things now agree: first principles, the identity between the
half-sibling and avuncular indices, and an accredited laboratory's published
report, which the suite reproduces exactly - CRI 0.6705, relatedness 40.1%,
unchanged before and after the corrections.

The lesson is not that the formulas were hard. It is that **a derived
check is worthless if it shares an assumption with the thing it checks**, and
the only way to know is to recompute from a definition that shares nothing.

## What I found rebuilding it

Reworking the original notebook into a research protocol surfaced three
problems worth naming:

1. **A leaked scaler.** `StandardScaler` had been fitted on the full dataset
   before splitting, so test statistics informed training. Fixed by moving
   scaling inside a `Pipeline`. The corrected numbers may come in slightly
   below the original study's figures - which is the point of fixing it.
2. **A duplicated feature.** `pc_inconsistent_loci` is identical to
   `count_ibs0` by construction (r = 1.000). SHAP splits credit between them
   arbitrarily, so importance rankings were quietly misleading. Both are kept
   for fidelity, and both are now documented as one feature.
3. **Two dead features.** `total_loci` and `missing_loci` are constant on
   complete profiles and carry no information at all.

None of these change the conclusion. All three would have changed how the
results were *read*.

## What I built

![Model against likelihood ratio](screenshots/model-vs-lr.jpg)

*A half-sibling pair scored under every hypothesis. Avuncular and half siblings
return the same number, 5.88, because the mathematics cannot tell them apart.*

A **Streamlit interface** so the work can be examined rather than described:
enter or simulate a pair, get a calibrated prediction with the IBS evidence
behind it, then score the same pair with the classical likelihood ratio and see
whether the two methods agree. The model-results page shows all six candidates,
fold variance, calibration, and the selection rule being applied in the open.

Feature engineering lives in one module shared by the notebook and the app. If
the two definitions drifted, the model would be fed columns it was never
trained on and nothing visible would break - so there is one copy, and a test
that fails if the order ever changes.

## What is next

- Run the rebuilt six-model comparison end to end on GPU; TabNet and GATv2 have
  not yet been trained under the corrected protocol.
- **Degrade the simulation on purpose** - drop-out, stutter, mutation - and
  measure how fast accuracy falls. That curve is far more informative than any
  number on clean data.
- Re-run the likelihood-ratio benchmark on the full study rather than the demo
  artefacts; the comparison above is sound in method but thin in sample.
- Validate against a real frequency table, and against real profiles if an
  appropriate dataset can be obtained.

---

*Simulated data throughout. Not validated for forensic or legal use.*
