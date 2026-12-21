"""Feature engineering for STR kinship classification.

This is the same computation as the research notebook, factored out so the
app and the notebook cannot drift apart. The pair-level output column order
matches `FEATURE_NAMES` below, which is also the order the trained model
expects.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

# Per-locus features, in the order the graph model consumes them.
LOCUS_FEATURE_NAMES = [
    "shared_count", "ibs0", "ibs1", "ibs2",
    "opp_homozygote", "min_gap", "mean_best_gap", "pc_compatible",
]

# Pair-level features, in the order the trained model expects.
FEATURE_NAMES = [
    "count_ibs0", "count_ibs1", "count_ibs2", "count_opp_homozygotes",
    "count_pc_compatible", "pc_inconsistent_loci", "total_loci", "missing_loci",
    "prop_ibs0", "prop_ibs1", "prop_ibs2", "prop_opp_homozygotes",
    "mean_min_gap", "std_min_gap", "mean_best_gap", "std_best_gap",
]

RELATIONSHIPS = ["avuncular", "full_sibs", "half_sibs", "parent_child", "unrelated"]


def detect_loci(columns: Iterable[str]) -> list[str]:
    """Recover locus names from the `<Locus>_a_p1` column convention."""
    return sorted({c[:-5] for c in columns if c.endswith("_a_p1")})


def compute_locus_features(a1, a2, b1, b2) -> Optional[dict]:
    """Compare one locus. Returns None when any allele is missing."""
    if pd.isna(a1) or pd.isna(a2) or pd.isna(b1) or pd.isna(b2):
        return None

    a1, a2, b1, b2 = float(a1), float(a2), float(b1), float(b2)

    alleles_p1 = sorted([a1, a2])
    alleles_p2 = sorted([b1, b2])

    # Shared alleles by multiset intersection.
    shared = 0
    i = j = 0
    while i < 2 and j < 2:
        if alleles_p1[i] == alleles_p2[j]:
            shared += 1
            i += 1
            j += 1
        elif alleles_p1[i] < alleles_p2[j]:
            i += 1
        else:
            j += 1

    opp_hom = 1 if (a1 == a2 and b1 == b2 and a1 != b1) else 0

    diffs = [abs(x - y) for x in alleles_p1 for y in alleles_p2]
    min_gap = min(diffs)
    mean_best_gap = (
        min(abs(a1 - b1), abs(a1 - b2)) + min(abs(a2 - b1), abs(a2 - b2))
        + min(abs(b1 - a1), abs(b1 - a2)) + min(abs(b2 - a1), abs(b2 - a2))
    ) / 4.0

    return {
        "shared_count":   shared,
        "ibs0":           1 if shared == 0 else 0,
        "ibs1":           1 if shared == 1 else 0,
        "ibs2":           1 if shared == 2 else 0,
        "opp_homozygote": opp_hom,
        "min_gap":        min_gap,
        "mean_best_gap":  mean_best_gap,
        "pc_compatible":  1 if shared >= 1 else 0,
    }


def _alleles_from_row(row, locus: str):
    return (row.get(locus + "_a_p1"), row.get(locus + "_b_p1"),
            row.get(locus + "_a_p2"), row.get(locus + "_b_p2"))


def extract_features(row, loci: Sequence[str]) -> dict:
    """Aggregate per-locus comparisons into the 16 pair-level features."""
    counts = {"ibs0": 0, "ibs1": 0, "ibs2": 0, "opp_hom": 0, "pc_compat": 0}
    missing = 0
    total = 0
    min_gaps: list[float] = []
    best_gaps: list[float] = []

    for locus in loci:
        feats = compute_locus_features(*_alleles_from_row(row, locus))
        if feats is None:
            missing += 1
            continue
        total += 1
        counts["ibs0"] += feats["ibs0"]
        counts["ibs1"] += feats["ibs1"]
        counts["ibs2"] += feats["ibs2"]
        counts["opp_hom"] += feats["opp_homozygote"]
        counts["pc_compat"] += feats["pc_compatible"]
        min_gaps.append(feats["min_gap"])
        best_gaps.append(feats["mean_best_gap"])

    if total > 0:
        props = {k: counts[k] / total for k in counts}
        stats = (float(np.mean(min_gaps)), float(np.std(min_gaps)),
                 float(np.mean(best_gaps)), float(np.std(best_gaps)))
    else:
        props = {k: 0.0 for k in counts}
        stats = (np.nan, np.nan, np.nan, np.nan)

    return {
        "count_ibs0":            counts["ibs0"],
        "count_ibs1":            counts["ibs1"],
        "count_ibs2":            counts["ibs2"],
        "count_opp_homozygotes": counts["opp_hom"],
        "count_pc_compatible":   counts["pc_compat"],
        "pc_inconsistent_loci":  counts["ibs0"],
        "total_loci":            total,
        "missing_loci":          missing,
        "prop_ibs0":             props["ibs0"],
        "prop_ibs1":             props["ibs1"],
        "prop_ibs2":             props["ibs2"],
        "prop_opp_homozygotes":  props["opp_hom"],
        "mean_min_gap":          stats[0],
        "std_min_gap":           stats[1],
        "mean_best_gap":         stats[2],
        "std_best_gap":          stats[3],
    }


def extract_locus_matrix(row, loci: Sequence[str]) -> np.ndarray:
    """Per-locus matrix of shape (n_loci, 8); missing loci are zero rows."""
    mat = np.zeros((len(loci), len(LOCUS_FEATURE_NAMES)), dtype=np.float32)
    for k, locus in enumerate(loci):
        feats = compute_locus_features(*_alleles_from_row(row, locus))
        if feats is not None:
            mat[k] = [feats[name] for name in LOCUS_FEATURE_NAMES]
    return mat


def features_frame(df: pd.DataFrame, loci: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Build the pair-level feature matrix for a whole dataframe of pairs."""
    loci = list(loci) if loci is not None else detect_loci(df.columns)
    rows = [extract_features(row, loci) for _, row in df.iterrows()]
    return pd.DataFrame(rows, columns=FEATURE_NAMES, index=df.index)


def profiles_to_row(p1: dict, p2: dict, loci: Sequence[str]) -> pd.Series:
    """Turn two {locus: (allele_a, allele_b)} dicts into one pair row.

    Blank or missing alleles become NaN, which the feature code treats as a
    missing locus rather than a zero.
    """
    row = {}
    for locus in loci:
        a = p1.get(locus, (np.nan, np.nan))
        b = p2.get(locus, (np.nan, np.nan))
        row[locus + "_a_p1"], row[locus + "_b_p1"] = _clean_pair(a)
        row[locus + "_a_p2"], row[locus + "_b_p2"] = _clean_pair(b)
    return pd.Series(row)


def _clean_pair(pair) -> tuple:
    out = []
    for value in (pair[0], pair[1]):
        if value is None or value == "" or (isinstance(value, float) and np.isnan(value)):
            out.append(np.nan)
        else:
            try:
                out.append(float(value))
            except (TypeError, ValueError):
                out.append(np.nan)
    return tuple(out)


def describe_pair(row, loci: Sequence[str]) -> pd.DataFrame:
    """Per-locus breakdown, for showing the user what drove a prediction."""
    records = []
    for locus in loci:
        a1, a2, b1, b2 = _alleles_from_row(row, locus)
        feats = compute_locus_features(a1, a2, b1, b2)
        records.append({
            "Locus": locus,
            "Person 1": _fmt_genotype(a1, a2),
            "Person 2": _fmt_genotype(b1, b2),
            "Shared alleles": "-" if feats is None else feats["shared_count"],
            "Opposing homozygote": "" if feats is None else ("yes" if feats["opp_homozygote"] else ""),
            "PC compatible": "-" if feats is None else ("yes" if feats["pc_compatible"] else "no"),
            "Min gap": "-" if feats is None else round(feats["min_gap"], 2),
        })
    return pd.DataFrame(records)


def _fmt_genotype(a, b) -> str:
    if pd.isna(a) or pd.isna(b):
        return "-"
    return "%g / %g" % (float(a), float(b))
