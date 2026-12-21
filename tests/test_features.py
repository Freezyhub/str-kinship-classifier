"""Feature maths, checked against hand-worked genotypes."""
import numpy as np
import pandas as pd
import pytest

from kinship import features as F


# ----------------------------------------------------------------- per locus
def test_identical_heterozygotes_share_two_alleles():
    f = F.compute_locus_features(12, 14, 12, 14)
    assert f["shared_count"] == 2
    assert (f["ibs0"], f["ibs1"], f["ibs2"]) == (0, 0, 1)
    assert f["opp_homozygote"] == 0
    assert f["min_gap"] == 0
    assert f["pc_compatible"] == 1


def test_one_shared_allele():
    f = F.compute_locus_features(12, 14, 14, 16)
    assert f["shared_count"] == 1
    assert (f["ibs0"], f["ibs1"], f["ibs2"]) == (0, 1, 0)
    assert f["pc_compatible"] == 1


def test_no_shared_allele_excludes_parent_child():
    f = F.compute_locus_features(12, 14, 15, 17)
    assert f["shared_count"] == 0
    assert f["ibs0"] == 1
    assert f["pc_compatible"] == 0, "sharing no allele is a parent-child exclusion"


def test_opposing_homozygotes():
    f = F.compute_locus_features(12, 12, 15, 15)
    assert f["opp_homozygote"] == 1
    assert f["ibs0"] == 1


def test_same_homozygote_is_not_opposing():
    f = F.compute_locus_features(12, 12, 12, 12)
    assert f["opp_homozygote"] == 0
    assert f["ibs2"] == 1


def test_shared_count_is_a_multiset_intersection():
    # One person homozygous 12/12, the other heterozygous 12/14: one copy
    # in common, not two.
    f = F.compute_locus_features(12, 12, 12, 14)
    assert f["shared_count"] == 1


def test_allele_order_does_not_matter():
    a = F.compute_locus_features(14, 12, 16, 14)
    b = F.compute_locus_features(12, 14, 14, 16)
    assert a == b


def test_comparison_is_symmetric():
    a = F.compute_locus_features(12, 14, 15, 17)
    b = F.compute_locus_features(15, 17, 12, 14)
    assert a == b


def test_missing_allele_returns_none():
    assert F.compute_locus_features(12, np.nan, 14, 16) is None
    assert F.compute_locus_features(None, 14, 14, 16) is None


def test_min_gap_is_the_closest_pair():
    f = F.compute_locus_features(10, 20, 21, 30)
    assert f["min_gap"] == 1   # 20 against 21


# ---------------------------------------------------------------- pair level
def _row(genotypes_p1, genotypes_p2, loci):
    data = {}
    for locus, (a, b), (c, d) in zip(loci, genotypes_p1, genotypes_p2):
        data["%s_a_p1" % locus] = a
        data["%s_b_p1" % locus] = b
        data["%s_a_p2" % locus] = c
        data["%s_b_p2" % locus] = d
    return pd.Series(data)


def test_feature_names_are_stable():
    """The model is fed positionally. If this list changes, retrain."""
    assert F.FEATURE_NAMES == [
        "count_ibs0", "count_ibs1", "count_ibs2", "count_opp_homozygotes",
        "count_pc_compatible", "pc_inconsistent_loci", "total_loci",
        "missing_loci", "prop_ibs0", "prop_ibs1", "prop_ibs2",
        "prop_opp_homozygotes", "mean_min_gap", "std_min_gap",
        "mean_best_gap", "std_best_gap",
    ]
    assert len(F.FEATURE_NAMES) == 16


def test_counts_add_up_to_the_loci_used():
    loci = ["L1", "L2", "L3"]
    row = _row([(12, 14), (12, 12), (10, 11)],
               [(12, 14), (15, 15), (20, 21)], loci)
    f = F.extract_features(row, loci)
    assert f["count_ibs2"] == 1
    assert f["count_ibs0"] == 2
    assert f["count_ibs0"] + f["count_ibs1"] + f["count_ibs2"] == 3
    assert f["count_opp_homozygotes"] == 1


def test_proportions_match_counts():
    loci = ["L1", "L2", "L3", "L4"]
    row = _row([(12, 14)] * 4, [(12, 14), (12, 16), (20, 22), (12, 14)], loci)
    f = F.extract_features(row, loci)
    used = f["total_loci"]
    assert f["prop_ibs0"] == pytest.approx(f["count_ibs0"] / used)
    assert f["prop_ibs2"] == pytest.approx(f["count_ibs2"] / used)
    assert f["prop_ibs0"] + f["prop_ibs1"] + f["prop_ibs2"] == pytest.approx(1.0)


def test_missing_loci_are_counted_not_crashed_on():
    """`total_loci` counts loci USED, not loci attempted.

    The name is misleading and is kept only because the model was trained on
    it. A locus with any allele missing is skipped: it raises `missing_loci`
    and leaves `total_loci` alone, so the two do not sum to the panel size.
    """
    loci = ["L1", "L2"]
    row = _row([(12, 14), (np.nan, np.nan)], [(12, 14), (12, 14)], loci)
    f = F.extract_features(row, loci)
    assert f["missing_loci"] == 1
    assert f["total_loci"] == 1
    assert f["count_ibs2"] == 1


def test_a_pair_with_nothing_readable_does_not_divide_by_zero():
    loci = ["L1"]
    row = _row([(np.nan, np.nan)], [(np.nan, np.nan)], loci)
    f = F.extract_features(row, loci)
    assert f["total_loci"] == 0
    assert f["missing_loci"] == 1
    assert f["prop_ibs0"] == 0.0
    assert np.isnan(f["mean_min_gap"])


def test_pc_inconsistent_duplicates_ibs0():
    """Documented redundancy: these two features are the same count.

    Kept for fidelity with the original work, but SHAP splits credit between
    them arbitrarily, so they must be read as one feature.
    """
    loci = ["L1", "L2", "L3"]
    row = _row([(12, 14), (12, 12), (10, 11)],
               [(12, 14), (15, 15), (20, 21)], loci)
    f = F.extract_features(row, loci)
    assert f["pc_inconsistent_loci"] == f["count_ibs0"]


def test_detect_loci_finds_the_training_columns():
    loci = ["CSF1PO", "TH01"]
    row = _row([(12, 14), (6, 9)], [(12, 14), (6, 9)], loci)
    assert sorted(F.detect_loci(row.index)) == ["CSF1PO", "TH01"]


def test_features_frame_matches_single_row_extraction():
    loci = ["L1", "L2"]
    row = _row([(12, 14), (12, 12)], [(12, 16), (12, 12)], loci)
    frame = F.features_frame(pd.DataFrame([row]), loci)
    assert list(frame.columns) == F.FEATURE_NAMES
    single = F.extract_features(row, loci)
    for name in F.FEATURE_NAMES:
        assert frame.iloc[0][name] == pytest.approx(single[name])
