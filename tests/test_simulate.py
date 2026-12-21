"""The simulator must obey inheritance, or every downstream number is fiction."""
import pandas as pd
import pytest

from kinship import features as F
from kinship import simulate as S


def test_panel_is_24_loci():
    assert len(S.DEFAULT_LOCI) == 24
    assert len(set(S.DEFAULT_LOCI)) == 24, "no duplicated locus"


def test_a_child_carries_one_allele_from_each_parent():
    loci = S.DEFAULT_LOCI
    parent, child = S.simulate_pair("parent_child", loci, seed=1)
    for locus in loci:
        shared = set(parent[locus]) & set(child[locus])
        assert shared, "parent and child must share an allele at %s" % locus


def test_parent_child_has_no_ibs0_locus():
    """A true parent-child pair cannot show an exclusion when there is no
    mutation and no drop-out - which the simulator does not model."""
    loci = S.DEFAULT_LOCI
    for seed in range(5):
        parent, child = S.simulate_pair("parent_child", loci, seed=seed)
        row = F.profiles_to_row(parent, child, loci)
        f = F.extract_features(row, loci)
        assert f["count_ibs0"] == 0
        assert f["count_pc_compatible"] == f["total_loci"]


def test_relatives_share_more_than_strangers():
    loci = S.DEFAULT_LOCI

    def mean_ibs2(relationship, n=20):
        total = 0.0
        for seed in range(n):
            p1, p2 = S.simulate_pair(relationship, loci, seed=seed)
            row = F.profiles_to_row(p1, p2, loci)
            total += F.extract_features(row, loci)["prop_ibs2"]
        return total / n

    assert mean_ibs2("full_sibs") > mean_ibs2("half_sibs") > mean_ibs2("unrelated")


def test_simulation_is_reproducible():
    a = S.simulate_pair("full_sibs", S.DEFAULT_LOCI, seed=7)
    b = S.simulate_pair("full_sibs", S.DEFAULT_LOCI, seed=7)
    assert a == b


def test_different_seeds_give_different_pairs():
    a = S.simulate_pair("full_sibs", S.DEFAULT_LOCI, seed=7)
    b = S.simulate_pair("full_sibs", S.DEFAULT_LOCI, seed=8)
    assert a != b


def test_dataset_has_the_training_column_layout():
    df = S.simulate_dataset(n_families=2, seed=0)
    for column in ["pair_id", "p1_id", "p2_id", "relationship_type"]:
        assert column in df.columns
    assert sorted(F.detect_loci(df.columns)) == sorted(S.DEFAULT_LOCI)
    assert set(df["relationship_type"]) == set(F.RELATIONSHIPS)


def test_related_pairs_stay_inside_one_family():
    """Family ids are what the grouped split relies on. If a related pair
    carried two family ids, relatives could land on both sides of a split."""
    df = S.simulate_dataset(n_families=5, seed=0)
    # The grouping key is the family prefix of the individual id - exactly
    # what the notebook and the demo trainer pass to the grouped splitters.
    fam1 = df["p1_id"].str.split("_").str[0]
    fam2 = df["p2_id"].str.split("_").str[0]

    related = df["relationship_type"] != "unrelated"
    assert (fam1[related] == fam2[related]).all()
    assert (fam1[~related] != fam2[~related]).all()


def test_features_frame_runs_over_a_whole_dataset():
    df = S.simulate_dataset(n_families=3, seed=0)
    frame = F.features_frame(df)
    assert len(frame) == len(df)
    assert list(frame.columns) == F.FEATURE_NAMES
    assert not frame.isna().any().any()
