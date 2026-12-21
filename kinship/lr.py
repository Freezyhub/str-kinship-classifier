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
