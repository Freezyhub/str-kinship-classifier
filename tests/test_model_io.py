"""The contract between the notebook's artifacts and the app."""
import numpy as np
import pandas as pd
import pytest

from kinship import features as F
from kinship import model_io
from kinship import simulate as S


@pytest.fixture(scope="module")
def bundle():
    return model_io.load_bundle()


def test_committed_artifacts_load(bundle):
    assert bundle.ready, "the demo artifacts should load: %s" % bundle.errors
    assert bundle.model_name


def test_demo_artifacts_are_labelled_as_demo(bundle):
    """The app must never present the demo model as the research result."""
    assert bundle.is_demo is True
    assert bundle.card.get("demo_artifacts") is True


def test_classes_are_the_five_relationships(bundle):
    assert sorted(bundle.class_names) == sorted(F.RELATIONSHIPS)


def test_feature_order_matches_the_library(bundle):
    """If these ever disagree the model is fed the wrong columns and nothing
    visibly breaks - which is why it is asserted here."""
    assert list(bundle.feature_names) == F.FEATURE_NAMES


def test_probabilities_are_a_distribution(bundle):
    df = S.simulate_dataset(n_families=2, seed=4)
    proba = bundle.predict_proba(F.features_frame(df))
    assert proba.shape == (len(df), len(bundle.class_names))
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_a_parent_child_pair_is_recognised(bundle):
    """Not an accuracy claim - a smoke test that the wiring is right.

    Parent-child is the easiest class: zero exclusions across 24 loci.
    """
    loci = S.DEFAULT_LOCI
    hits = 0
    for seed in range(10):
        p1, p2 = S.simulate_pair("parent_child", loci, seed=seed)
        row = F.profiles_to_row(p1, p2, loci)
        feats = pd.Series(F.extract_features(row, loci))[F.FEATURE_NAMES]
        result = bundle.predict_one(feats)
        hits += (result["label"] == "parent_child")
    assert hits >= 8, "expected most parent-child pairs to be called correctly"


def test_missing_artifacts_degrade_instead_of_crashing(tmp_path):
    empty = model_io.load_bundle(str(tmp_path))
    assert empty.ready is False
    assert empty.errors, "an unusable bundle should say why"
