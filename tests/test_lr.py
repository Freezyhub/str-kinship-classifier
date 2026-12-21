"""The classical likelihood ratio, and the property it cannot escape."""
import math

import pandas as pd
import pytest

from kinship import lr as LR
from kinship import simulate as S


LOCI = ["L1", "L2", "L3"]


def flat_freqs(loci=LOCI, alleles=(10, 11, 12, 13), source="test"):
    table = {locus: {float(a): 1.0 / len(alleles) for a in alleles} for locus in loci}
    return LR.AlleleFrequencies(table, source=source)


# ------------------------------------------------------- IBD coefficients
def test_coefficients_are_a_probability_distribution():
    for name, (k0, k1, k2) in LR.IBD_COEFFICIENTS.items():
        assert k0 + k1 + k2 == pytest.approx(1.0), name
        assert all(k >= 0 for k in (k0, k1, k2)), name


def test_parent_child_always_shares_exactly_one_allele():
    assert LR.IBD_COEFFICIENTS["parent_child"] == (0.0, 1.0, 0.0)


def test_unrelated_shares_nothing():
    assert LR.IBD_COEFFICIENTS["unrelated"] == (1.0, 0.0, 0.0)


def test_half_sibs_and_avuncular_are_identical():
    """The core limitation of the whole project.

    These two relationships have the same Cotterman coefficients, so no
    method using unlinked autosomal STRs can separate them - the classical
    LR included. If this ever stops being true, the claim the app makes on
    every page is wrong.
    """
    assert LR.IBD_COEFFICIENTS["half_sibs"] == LR.IBD_COEFFICIENTS["avuncular"]
    assert {"half_sibs", "avuncular"} == LR.INDISTINGUISHABLE


# -------------------------------------------------------------- locus LR
def test_opposing_homozygotes_exclude_parent_child():
    freqs = flat_freqs()
    value = LR.locus_lr((12, 12), (13, 13), freqs, "L1", "parent_child")
    assert value == 0.0, "no shared allele is a parent-child exclusion"


def test_opposing_homozygotes_do_not_exclude_unrelated():
    freqs = flat_freqs()
    value = LR.locus_lr((12, 12), (13, 13), freqs, "L1", "unrelated")
    assert value == pytest.approx(1.0), "the LR against itself is 1"


def test_sharing_a_rare_allele_is_stronger_evidence_than_a_common_one():
    rare = LR.AlleleFrequencies({"L1": {12.0: 0.01, 13.0: 0.99}})
    common = LR.AlleleFrequencies({"L1": {12.0: 0.50, 13.0: 0.50}})
    g = (12, 12)
    assert (LR.locus_lr(g, g, rare, "L1", "parent_child")
            > LR.locus_lr(g, g, common, "L1", "parent_child"))


def test_unseen_allele_is_floored_not_zeroed():
    freqs = LR.AlleleFrequencies({"L1": {12.0: 1.0}})
    assert freqs.freq("L1", 99) == pytest.approx(LR.MIN_FREQ)
    value = LR.locus_lr((99, 99), (99, 99), freqs, "L1", "parent_child")
    assert value > 0, "one novel allele must not zero the whole LR"


def test_missing_genotype_returns_none():
    freqs = flat_freqs()
    assert LR.locus_lr((None, None), (12, 12), freqs, "L1", "parent_child") is None


# --------------------------------------------------------------- pair LR
def _profile(genotypes, loci=LOCI):
    return dict(zip(loci, genotypes))


def test_combined_lr_is_the_product_of_loci():
    freqs = flat_freqs()
    p1 = _profile([(12, 12), (12, 12), (12, 12)])
    p2 = _profile([(12, 13), (12, 13), (12, 13)])
    result = LR.pair_lr(p1, p2, freqs, LOCI, "parent_child")
    per_locus = LR.locus_lr((12, 12), (12, 13), freqs, "L1", "parent_child")
    assert result["log10_lr"] == pytest.approx(3 * math.log10(per_locus))
    assert result["loci_used"] == 3


def test_one_exclusion_excludes_the_pair():
    freqs = flat_freqs()
    p1 = _profile([(12, 12), (12, 12), (12, 12)])
    p2 = _profile([(12, 13), (12, 13), (10, 10)])   # third locus excludes
    result = LR.pair_lr(p1, p2, freqs, LOCI, "parent_child")
    assert result["excluded"] is True
    assert result["log10_lr"] == float("-inf")


def test_unknown_relationship_is_rejected():
    with pytest.raises(ValueError):
        LR.pair_lr({}, {}, flat_freqs(), LOCI, "second_cousins")


def test_half_sibs_and_avuncular_score_identically_on_real_profiles():
    """The property above, end to end on a simulated pair."""
    loci = S.DEFAULT_LOCI
    p1, p2 = S.simulate_pair("half_sibs", loci, seed=11)
    df = S.simulate_dataset(n_families=10, loci=loci, seed=3)
    freqs = LR.AlleleFrequencies.from_genotypes(df, loci)

    half = LR.pair_lr(p1, p2, freqs, loci, "half_sibs")
    avuncular = LR.pair_lr(p1, p2, freqs, loci, "avuncular")
    assert half["log10_lr"] == pytest.approx(avuncular["log10_lr"])


def test_all_relationship_table_is_ranked():
    loci = S.DEFAULT_LOCI
    p1, p2 = S.simulate_pair("parent_child", loci, seed=5)
    df = S.simulate_dataset(n_families=10, loci=loci, seed=3)
    freqs = LR.AlleleFrequencies.from_genotypes(df, loci)

    table = LR.all_relationship_lrs(p1, p2, freqs, loci)
    scores = table["log10 LR"].tolist()
    assert scores == sorted(scores, reverse=True)
    assert table.iloc[0]["Relationship"] == "parent_child"


# ------------------------------------------------------------ frequencies
def test_frequencies_normalise_to_one():
    df = pd.DataFrame({"locus": ["L1", "L1"], "allele": [12, 13], "frequency": [2.0, 2.0]})
    freqs = LR.AlleleFrequencies.from_dataframe(df)
    assert freqs.freq("L1", 12) == pytest.approx(0.5)


def test_verbal_scale_rises_with_the_evidence():
    weak = LR.interpret_lr(0.5)
    strong = LR.interpret_lr(6.0)
    assert weak != strong
    assert isinstance(strong, str) and strong
