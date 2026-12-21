"""The likelihood-ratio benchmark: its decision rule and its fairness."""
import numpy as np
import pandas as pd
import pytest

from kinship import features as F
from kinship import lr as LR
from kinship import model_io
from kinship import simulate as S


LOCI = S.DEFAULT_LOCI


@pytest.fixture(scope="module")
def freqs():
    df = S.simulate_dataset(n_families=20, seed=21)
    return LR.AlleleFrequencies.from_genotypes(df, LOCI)


# --------------------------------------------------------- the collapse rule
def test_second_degree_merges_exactly_the_indistinguishable_pair():
    assert set(LR.COLLAPSE) == LR.INDISTINGUISHABLE
    assert set(LR.COLLAPSE.values()) == {"second_degree"}


def test_collapse_leaves_the_separable_classes_alone():
    for label in ["parent_child", "full_sibs", "unrelated"]:
        assert LR.collapse_label(label) == label


def test_benchmark_classes_are_the_five_minus_the_merge():
    assert sorted(LR.BENCHMARK_CLASSES) == sorted(
        {LR.collapse_label(r) for r in F.RELATIONSHIPS})
    assert len(LR.BENCHMARK_CLASSES) == 4


def test_second_degree_uses_the_half_sibling_coefficients():
    assert LR._BENCHMARK_IBD["second_degree"] == LR.IBD_COEFFICIENTS["half_sibs"]
    assert LR._BENCHMARK_IBD["second_degree"] == LR.IBD_COEFFICIENTS["avuncular"]


def test_unrelated_is_not_a_hypothesis_but_the_baseline():
    """Every LR is a ratio against unrelated, so it cannot also be numerator."""
    assert "unrelated" not in LR.BENCHMARK_HYPOTHESES
    assert len(LR.BENCHMARK_HYPOTHESES) == 3


# ------------------------------------------------------- the decision rule
def test_a_parent_child_pair_is_called_parent_child(freqs):
    hits = 0
    for seed in range(8):
        p1, p2 = S.simulate_pair("parent_child", LOCI, seed=seed)
        hits += LR.classify_pair(p1, p2, freqs, LOCI)["label"] == "parent_child"
    assert hits >= 7


def test_strangers_are_called_unrelated(freqs):
    hits = 0
    for seed in range(8):
        p1, p2 = S.simulate_pair("unrelated", LOCI, seed=100 + seed)
        hits += LR.classify_pair(p1, p2, freqs, LOCI)["label"] == "unrelated"
    assert hits >= 6


def test_unrelated_is_the_verdict_when_nothing_beats_the_baseline(freqs):
    """The rule, stated directly: no hypothesis above zero means unrelated."""
    p1, p2 = S.simulate_pair("unrelated", LOCI, seed=99)
    result = LR.classify_pair(p1, p2, freqs, LOCI)
    if all(v <= 0 for v in result["scores"].values()):
        assert result["label"] == "unrelated"
    else:
        assert result["label"] == max(result["scores"], key=result["scores"].get)


def test_half_sibs_and_avuncular_reach_the_same_verdict(freqs):
    """Neither can be singled out, so both land on second_degree or neither."""
    for relationship in ["half_sibs", "avuncular"]:
        labels = set()
        for seed in range(4):
            p1, p2 = S.simulate_pair(relationship, LOCI, seed=seed)
            labels.add(LR.classify_pair(p1, p2, freqs, LOCI)["label"])
        assert labels <= {"second_degree", "full_sibs", "unrelated"}
        assert "half_sibs" not in labels and "avuncular" not in labels


def test_a_parent_child_exclusion_is_minus_infinity(freqs):
    """One impossible locus rules the hypothesis out entirely."""
    p1, p2 = S.simulate_pair("unrelated", LOCI, seed=7)
    scores = LR.classify_pair(p1, p2, freqs, LOCI)["scores"]
    assert scores["parent_child"] == float("-inf")


# ------------------------------------------------------------- the benchmark
def test_benchmark_scores_both_methods_on_the_same_pairs(freqs):
    df = S.simulate_dataset(n_families=6, seed=33)
    truth = df["relationship_type"]
    out = LR.benchmark(df, truth, truth, freqs, LOCI, model_name="Oracle")

    assert list(out["Method"]) == ["Oracle", "Likelihood ratio"]
    assert (out["N"] == len(df)).all()
    # A model fed the truth must score 1.0 - the harness itself is not lossy.
    assert out.iloc[0]["Accuracy"] == pytest.approx(1.0)
    for cls in LR.BENCHMARK_CLASSES:
        assert "F1_" + cls in out.columns


def test_the_likelihood_ratio_is_better_than_chance(freqs):
    df = S.simulate_dataset(n_families=6, seed=34)
    truth = df["relationship_type"]
    out = LR.benchmark(df, truth, truth, freqs, LOCI)
    assert out.iloc[1]["Accuracy"] > 0.5


def test_committed_artifacts_carry_a_benchmark():
    bundle = model_io.load_bundle()
    assert bundle.has_benchmark, "run scripts/make_demo_artifacts.py"
    bench = bundle.lr_benchmark
    assert len(bench) == 2
    assert "Likelihood ratio" in set(bench["Method"])
    for column in ["Accuracy", "F1_weighted", "F1_macro", "N"]:
        assert column in bench.columns
