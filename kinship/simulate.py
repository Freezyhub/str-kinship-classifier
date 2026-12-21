"""Simulated STR pairs, for the example button and the demo artefacts.

Everything produced here is synthetic. It exists so the app can be explored
without real profiles, and so the demo build has something to train on. It is
not a model of real population genetics: alleles are drawn from a rough
frequency spectrum, and there is no mutation, drop-out or stutter.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_LOCI = [
    "CSF1PO", "D10S1248", "D12S391", "D13S317", "D16S539", "D18S51",
    "D19S433", "D1S1656", "D21S11", "D22S1045", "D2S1338", "D2S441",
    "D3S1358", "D5S818", "D6S1043", "D7S820", "D8S1179", "FGA",
    "Penta_D", "Penta_E", "SE33", "TH01", "TPOX", "vWA",
]

# Plausible allele ranges per locus. Approximate, for simulation only.
ALLELE_RANGE = {
    "CSF1PO": (6, 15), "D10S1248": (8, 19), "D12S391": (14, 27), "D13S317": (8, 15),
    "D16S539": (5, 15), "D18S51": (9, 27), "D19S433": (9, 18), "D1S1656": (9, 20),
    "D21S11": (24, 38), "D22S1045": (8, 19), "D2S1338": (15, 28), "D2S441": (9, 17),
    "D3S1358": (12, 20), "D5S818": (7, 16), "D6S1043": (10, 25), "D7S820": (6, 15),
    "D8S1179": (8, 19), "FGA": (17, 30), "Penta_D": (2, 17), "Penta_E": (5, 25),
    "SE33": (6, 35), "TH01": (4, 14), "TPOX": (6, 14), "vWA": (11, 22),
}

RELATIONSHIPS = ["parent_child", "full_sibs", "half_sibs", "avuncular", "unrelated"]


def _allele(rng, locus: str) -> int:
    lo, hi = ALLELE_RANGE.get(locus, (6, 30))
    # A rough bell shape over the range, so common alleles really are common.
    centre = (lo + hi) / 2.0
    spread = max(1.5, (hi - lo) / 5.0)
    value = int(round(rng.normal(centre, spread)))
    return int(np.clip(value, lo, hi))


def random_profile(rng, loci: Sequence[str]) -> Dict[str, Tuple[int, int]]:
    return {locus: tuple(sorted((_allele(rng, locus), _allele(rng, locus))))
            for locus in loci}


def child_profile(rng, parent_a, parent_b, loci) -> Dict[str, Tuple[int, int]]:
    """One allele from each parent, as Mendelian inheritance requires."""
    out = {}
    for locus in loci:
        a = parent_a[locus][rng.integers(0, 2)]
        b = parent_b[locus][rng.integers(0, 2)]
        out[locus] = tuple(sorted((a, b)))
    return out


def sibling_profile(rng, parent_a, parent_b, loci):
    return child_profile(rng, parent_a, parent_b, loci)


def simulate_pair(relationship: str, loci: Optional[Sequence[str]] = None,
                  seed: Optional[int] = None):
    """Generate one pair of profiles with the requested relationship."""
    loci = list(loci) if loci is not None else DEFAULT_LOCI
    rng = np.random.default_rng(seed)

    father = random_profile(rng, loci)
    mother = random_profile(rng, loci)

    if relationship == "parent_child":
        return father, child_profile(rng, father, mother, loci)

    if relationship == "full_sibs":
        return (sibling_profile(rng, father, mother, loci),
                sibling_profile(rng, father, mother, loci))

    if relationship == "half_sibs":
        other_mother = random_profile(rng, loci)
        return (child_profile(rng, father, mother, loci),
                child_profile(rng, father, other_mother, loci))

    if relationship == "avuncular":
        # The uncle is a full sibling of the father; the child is the father's.
        grandfather = random_profile(rng, loci)
        grandmother = random_profile(rng, loci)
        dad = child_profile(rng, grandfather, grandmother, loci)
        uncle = child_profile(rng, grandfather, grandmother, loci)
        return uncle, child_profile(rng, dad, mother, loci)

    return random_profile(rng, loci), random_profile(rng, loci)


def simulate_dataset(n_families: int = 100, loci: Optional[Sequence[str]] = None,
                     seed: int = 0) -> pd.DataFrame:
    """A dataset in the same column layout as the research data."""
    loci = list(loci) if loci is not None else DEFAULT_LOCI
    rng = np.random.default_rng(seed)
    rows = []
    pair_id = 0

    for family in range(1, n_families + 1):
        for relationship in ["parent_child", "full_sibs", "half_sibs", "avuncular"]:
            p1, p2 = simulate_pair(relationship, loci, seed=int(rng.integers(0, 2 ** 31)))
            pair_id += 1
            rows.append(_pair_row(pair_id, "family%d" % family, "family%d" % family,
                                  relationship, p1, p2, loci))

    # Unrelated pairs, drawn across two different families.
    for _ in range(n_families * 4):
        p1, p2 = simulate_pair("unrelated", loci, seed=int(rng.integers(0, 2 ** 31)))
        f1, f2 = rng.choice(np.arange(1, n_families + 1), size=2, replace=False)
        pair_id += 1
        rows.append(_pair_row(pair_id, "family%d" % f1, "family%d" % f2,
                              "unrelated", p1, p2, loci))

    return pd.DataFrame(rows)


def _pair_row(pair_id, fam1, fam2, relationship, p1, p2, loci) -> dict:
    row = {"pair_id": pair_id, "p1_id": fam1 + "_a", "p2_id": fam2 + "_b",
           "relationship_type": relationship}
    for locus in loci:
        row[locus + "_a_p1"], row[locus + "_b_p1"] = p1[locus]
        row[locus + "_a_p2"], row[locus + "_b_p2"] = p2[locus]
    return row
