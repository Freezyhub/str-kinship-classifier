"""Classical likelihood-ratio kinship index.

This is the established forensic method, and the real baseline the machine
learning model should be measured against. It is computed here from population
allele frequencies, independently of the model.

Method
------
Relationships are described by Cotterman's IBD coefficients, the probability
that a pair shares 0, 1 or 2 alleles identical by descent at a locus:

    parent-child  (0,    1,   0   )
    full siblings (0.25, 0.5, 0.25)
    half siblings (0.5,  0.5, 0   )   - also uncle/aunt and grandparent
    unrelated     (1,    0,   0   )

Half siblings, avuncular and grandparent-grandchild share the same IBD
coefficients, so **no method based on unlinked autosomal STRs can separate
them**. That includes this one and the ML model. It is a property of the
marker panel, not of the method.

For one locus, with genotypes G1 and G2 and IBD coefficients (k0, k1, k2):

    P(G1, G2 | k) = k0 P(G1) P(G2) + k1 P(G1) T(G1 -> G2) + k2 P(G1) [G1 = G2]

where T is the chance that G2 arises when one allele is inherited from G1.
The likelihood ratio against the unrelated hypothesis then simplifies to:

    LR = k0 + k1 T(G1 -> G2) / P(G2) + k2 [G1 = G2] / P(G2)

Loci are assumed independent, so the combined LR is the product across loci.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Cotterman IBD coefficients (k0, k1, k2) per relationship.
IBD_COEFFICIENTS: Dict[str, Tuple[float, float, float]] = {
    "parent_child": (0.00, 1.00, 0.00),
    "full_sibs":    (0.25, 0.50, 0.25),
    "half_sibs":    (0.50, 0.50, 0.00),
    "avuncular":    (0.50, 0.50, 0.00),   # identical to half siblings
    "unrelated":    (1.00, 0.00, 0.00),
}

# Relationships the LR cannot tell apart, flagged in the UI.
INDISTINGUISHABLE = {"half_sibs", "avuncular"}

MIN_FREQ = 5e-4   # floor for unseen alleles, so one novel allele cannot zero the LR


class AlleleFrequencies:
    """Population allele frequencies, keyed by locus and allele."""

    def __init__(self, table: Dict[str, Dict[float, float]], source: str = ""):
        self.table = table
        self.source = source

    @property
    def loci(self) -> list[str]:
        return sorted(self.table)

    def freq(self, locus: str, allele) -> float:
        if allele is None or (isinstance(allele, float) and math.isnan(allele)):
            return float("nan")
        locus_table = self.table.get(locus)
        if not locus_table:
            return MIN_FREQ
        return float(locus_table.get(float(allele), MIN_FREQ))

    # ---------------------------------------------------------------- loaders
    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, source: str = "uploaded file") -> "AlleleFrequencies":
        """Accept either long format or wide format.

        Long : columns for locus, allele and frequency, under any reasonable
               spelling (`Locus`/`marker`, `Allele`, `Frequency`/`freq`).
        Wide : first column holds the allele, remaining columns are loci.
        """
        cols = {c.lower().strip(): c for c in df.columns}

        locus_col = _first(cols, ["locus", "marker", "loci", "locus_name"])
        allele_col = _first(cols, ["allele", "alleles", "repeat", "value"])
        freq_col = _first(cols, ["frequency", "freq", "p", "proportion"])

        table: Dict[str, Dict[float, float]] = {}

        if locus_col and allele_col and freq_col:
            for _, row in df.iterrows():
                locus = str(row[locus_col]).strip()
                try:
                    allele = float(row[allele_col])
                    freq = float(row[freq_col])
                except (TypeError, ValueError):
                    continue
                if freq > 0:
                    table.setdefault(locus, {})[allele] = freq
        else:
            # Wide: allele in the first column, one column per locus.
            allele_axis = df.columns[0]
            for locus in df.columns[1:]:
                series = pd.to_numeric(df[locus], errors="coerce")
                alleles = pd.to_numeric(df[allele_axis], errors="coerce")
                entries = {float(a): float(f)
                           for a, f in zip(alleles, series)
                           if pd.notna(a) and pd.notna(f) and f > 0}
                if entries:
                    table[str(locus).strip()] = entries

        if not table:
            raise ValueError(
                "Could not read allele frequencies. Expected either columns "
                "(locus, allele, frequency), or alleles in the first column "
                "with one column per locus."
            )

        return cls(_normalise(table), source)

    @classmethod
    def from_genotypes(cls, df: pd.DataFrame, loci: Sequence[str]) -> "AlleleFrequencies":
        """Estimate frequencies by counting alleles in a genotype dataset.

        A fallback for when no published frequency file is supplied. Estimates
        from a few hundred profiles are noisy, and if the profiles are related
        they are also biased, so a real frequency table is preferable.
        """
        table: Dict[str, Dict[float, float]] = {}
        for locus in loci:
            values = []
            for suffix in ("_a_p1", "_b_p1", "_a_p2", "_b_p2"):
                col = locus + suffix
                if col in df.columns:
                    values.append(pd.to_numeric(df[col], errors="coerce").dropna())
            if not values:
                continue
            allele_series = pd.concat(values)
            counts = allele_series.value_counts()
            total = counts.sum()
            if total:
                table[locus] = {float(a): float(c) / total for a, c in counts.items()}
        return cls(_normalise(table), "estimated from the dataset")


def _first(cols: dict, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in cols:
            return cols[name]
    return None


def _normalise(table: Dict[str, Dict[float, float]]) -> Dict[str, Dict[float, float]]:
    out = {}
    for locus, entries in table.items():
        total = sum(entries.values())
        out[locus] = {a: f / total for a, f in entries.items()} if total > 0 else entries
    return out


# ---------------------------------------------------------------- LR itself
def _genotype_probability(pa: float, pb: float, homozygous: bool) -> float:
    return pa * pa if homozygous else 2.0 * pa * pb


def locus_lr(g1, g2, freqs: AlleleFrequencies, locus: str,
             relationship: str) -> Optional[float]:
    """Likelihood ratio at one locus. None when either genotype is missing."""
    a, b = g1
    c, d = g2
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (a, b, c, d)):
        return None

    a, b, c, d = float(a), float(b), float(c), float(d)
    k0, k1, k2 = IBD_COEFFICIENTS[relationship]

    p_c = freqs.freq(locus, c)
    p_d = freqs.freq(locus, d)
    g2_homozygous = (c == d)
    p_g2 = _genotype_probability(p_c, p_d, g2_homozygous)
    if p_g2 <= 0:
        return None

    # T: probability of observing G2 when one allele is inherited from G1.
    # One allele of G1 is transmitted at random; the other allele of G2 is
    # drawn from the population.
    def transmitted(x: float) -> float:
        if g2_homozygous:
            return freqs.freq(locus, c) if x == c else 0.0
        if x == c:
            return p_d
        if x == d:
            return p_c
        return 0.0

    t = 0.5 * (transmitted(a) + transmitted(b))
    identical = 1.0 if sorted([a, b]) == sorted([c, d]) else 0.0

    return k0 + k1 * (t / p_g2) + k2 * (identical / p_g2)


def pair_lr(p1: Dict[str, tuple], p2: Dict[str, tuple], freqs: AlleleFrequencies,
            loci: Sequence[str], relationship: str) -> dict:
    """Combined LR across loci, plus the per-locus breakdown.

    Returns log10 alongside the raw value, because the combined LR across 24
    loci routinely overflows a float.
    """
    if relationship not in IBD_COEFFICIENTS:
        raise ValueError("Unknown relationship: " + str(relationship))

    rows = []
    log10_total = 0.0
    used = 0
    excluded = False

    for locus in loci:
        value = locus_lr(p1.get(locus, (None, None)), p2.get(locus, (None, None)),
                         freqs, locus, relationship)
        if value is None:
            rows.append({"Locus": locus, "LR": None, "log10 LR": None, "note": "missing"})
            continue

        used += 1
        if value <= 0:
            # Impossible under the hypothesis: an exclusion at this locus.
            excluded = True
            rows.append({"Locus": locus, "LR": 0.0, "log10 LR": float("-inf"),
                         "note": "exclusion"})
            continue

        log10_total += math.log10(value)
        rows.append({"Locus": locus, "LR": value, "log10 LR": math.log10(value), "note": ""})

    breakdown = pd.DataFrame(rows)

    if excluded:
        return {"relationship": relationship, "lr": 0.0, "log10_lr": float("-inf"),
                "loci_used": used, "excluded": True, "breakdown": breakdown,
                "verdict": "Excluded: at least one locus is impossible under this hypothesis."}

    try:
        lr_value = 10.0 ** log10_total
    except OverflowError:
        lr_value = float("inf")

    return {"relationship": relationship, "lr": lr_value, "log10_lr": log10_total,
            "loci_used": used, "excluded": False, "breakdown": breakdown,
            "verdict": interpret_lr(log10_total)}


def all_relationship_lrs(p1: Dict[str, tuple], p2: Dict[str, tuple],
                         freqs: AlleleFrequencies, loci: Sequence[str]) -> pd.DataFrame:
    """LR for every hypothesis, ranked. The basis for comparison with the model."""
    records = []
    for rel in ["parent_child", "full_sibs", "half_sibs", "avuncular"]:
        result = pair_lr(p1, p2, freqs, loci, rel)
        records.append({
            "Relationship": rel,
            "log10 LR": result["log10_lr"],
            "LR": result["lr"],
            "Excluded": result["excluded"],
            "Loci used": result["loci_used"],
        })
    out = pd.DataFrame(records)
    return out.sort_values("log10 LR", ascending=False).reset_index(drop=True)


def interpret_lr(log10_lr: float) -> str:
    """Plain-language reading of a likelihood ratio.

    The wording follows the verbal scales commonly used in forensic reporting.
    These are conventions for communicating a number, not thresholds for a
    conclusion.
    """
    if log10_lr == float("-inf"):
        return "Excluded by at least one locus"
    if log10_lr < -4:
        return "Very strong support for unrelated"
    if log10_lr < -2:
        return "Strong support for unrelated"
    if log10_lr < -1:
        return "Moderate support for unrelated"
    if log10_lr < 0:
        return "Weak support for unrelated"
    if log10_lr < 1:
        return "Weak support for the relationship"
    if log10_lr < 2:
        return "Moderate support for the relationship"
    if log10_lr < 4:
        return "Strong support for the relationship"
    return "Very strong support for the relationship"


def format_lr(lr: float, log10_lr: float) -> str:
    """Readable LR, falling back to scientific notation when it is huge."""
    if log10_lr == float("-inf"):
        return "0 (excluded)"
    if abs(log10_lr) < 6:
        return "%,.1f".replace(",", "") % lr if lr >= 1 else "%.3g" % lr
    return "1e%+.1f" % log10_lr


# ---------------------------------------------------------------------------
# Turning the likelihood ratio into a classifier, so it can be benchmarked
# against the model on the same footing.
#
# The LR is a hypothesis test, not a classifier: it answers "how much does the
# evidence favour THIS relationship over unrelated?", one hypothesis at a time.
# Comparing it with a classifier needs an explicit decision rule, stated here
# rather than buried in a notebook cell.
# ---------------------------------------------------------------------------

# half_sibs and avuncular have identical coefficients, so the LR cannot choose
# between them. Scoring it on a five-class problem would mark it wrong for a
# distinction it never claims to make; both methods are scored on these four.
COLLAPSE = {"half_sibs": "second_degree", "avuncular": "second_degree"}
BENCHMARK_CLASSES = ["full_sibs", "parent_child", "second_degree", "unrelated"]

# The hypotheses the LR actually tests. "unrelated" is the denominator of every
# ratio, so it is not a hypothesis here - it is what losing to zero means.
BENCHMARK_HYPOTHESES = ["parent_child", "full_sibs", "second_degree"]

# second_degree stands in for the two indistinguishable relationships.
_BENCHMARK_IBD = dict(IBD_COEFFICIENTS)
_BENCHMARK_IBD["second_degree"] = IBD_COEFFICIENTS["half_sibs"]


def collapse_label(label: str) -> str:
    """Map a five-class label onto the four benchmark classes."""
    return COLLAPSE.get(label, label)


def classify_pair(p1: Dict[str, tuple], p2: Dict[str, tuple],
                  freqs: AlleleFrequencies, loci: Sequence[str]) -> dict:
    """The LR's own verdict on a pair.

    The best-supported hypothesis wins; when none of them beats the unrelated
    baseline (every log10 LR at or below zero) the pair is called unrelated.
    """
    scores = {}
    for hypothesis in BENCHMARK_HYPOTHESES:
        coefficients = _BENCHMARK_IBD[hypothesis]
        scores[hypothesis] = _log10_lr_with_coefficients(p1, p2, freqs, loci, coefficients)

    best = max(scores, key=lambda k: scores[k])
    label = "unrelated" if scores[best] <= 0 else best
    return {"label": label, "scores": scores, "margin": scores[best]}


def _log10_lr_with_coefficients(p1, p2, freqs, loci, coefficients) -> float:
    """Combined log10 LR for arbitrary (k0, k1, k2). -inf marks an exclusion."""
    k0, k1, k2 = coefficients
    total = 0.0
    for locus in loci:
        g1 = p1.get(locus, (None, None))
        g2 = p2.get(locus, (None, None))
        if any(x is None or pd.isna(x) for x in (*g1, *g2)):
            continue

        a1, a2 = float(g1[0]), float(g1[1])
        b1, b2 = float(g2[0]), float(g2[1])
        pb1, pb2 = freqs.freq(locus, b1), freqs.freq(locus, b2)
        p_g2 = _genotype_probability(pb1, pb2, b1 == b2)
        if p_g2 <= 0:
            continue

        def transmitted(x):
            return 0.5 * ((a1 == x) + (a2 == x))

        if b1 == b2:
            shared_one = 2.0 * transmitted(b1) * pb1
        else:
            shared_one = transmitted(b1) * pb2 + transmitted(b2) * pb1

        identical = 1.0 if sorted([a1, a2]) == sorted([b1, b2]) else 0.0
        value = k0 + k1 * (shared_one / p_g2) + k2 * (identical / p_g2)

        if value <= 0:
            return float("-inf")
        total += math.log10(value)
    return total


def benchmark(pairs: pd.DataFrame, truth: Sequence[str], model_predictions: Sequence[str],
              freqs: AlleleFrequencies, loci: Sequence[str],
              model_name: str = "Model") -> pd.DataFrame:
    """Score a model and the likelihood ratio on the same pairs.

    `pairs` holds raw allele columns, `truth` and `model_predictions` the
    five-class labels; both are collapsed to the four benchmark classes here.
    Returns one row per method with accuracy and F1, plus per-class F1.
    """
    from sklearn.metrics import accuracy_score, f1_score

    from .features import profiles_to_row  # noqa: F401  (kept for symmetry)

    lr_labels = []
    for _, row in pairs.iterrows():
        p1, p2 = _profiles_from_row(row, loci)
        lr_labels.append(classify_pair(p1, p2, freqs, loci)["label"])

    y_true = [collapse_label(t) for t in truth]
    y_model = [collapse_label(p) for p in model_predictions]

    rows = []
    for name, predictions in [(model_name, y_model), ("Likelihood ratio", lr_labels)]:
        per_class = f1_score(y_true, predictions, average=None,
                             labels=BENCHMARK_CLASSES, zero_division=0)
        record = {
            "Method": name,
            "Accuracy": accuracy_score(y_true, predictions),
            "F1_weighted": f1_score(y_true, predictions, average="weighted", zero_division=0),
            "F1_macro": f1_score(y_true, predictions, average="macro", zero_division=0),
            "N": len(y_true),
        }
        for cls, value in zip(BENCHMARK_CLASSES, per_class):
            record["F1_" + cls] = float(value)
        rows.append(record)

    return pd.DataFrame(rows)


def _profiles_from_row(row, loci: Sequence[str]):
    p1, p2 = {}, {}
    for locus in loci:
        p1[locus] = (row.get("%s_a_p1" % locus), row.get("%s_b_p1" % locus))
        p2[locus] = (row.get("%s_a_p2" % locus), row.get("%s_b_p2" % locus))
    return p1, p2
