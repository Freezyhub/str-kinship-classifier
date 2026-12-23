"""The research's conclusion wording, and the rules for choosing it."""

import pandas as pd
import pytest

from kinship import conclusions as C
from kinship import paternity as P
from kinship import report as R
from kinship import research as RS


def _result(relationship, probability, exclusions=(), used=24):
    return P.CombinedIndex(
        table=pd.DataFrame(), combined=None if exclusions else 10.0,
        probability=0.0 if exclusions else probability,
        used_loci=used, skipped_loci=0, exclusions=list(exclusions),
        relationship=relationship, prior=0.5)


# --------------------------------------------------------------------------
# The templates themselves
# --------------------------------------------------------------------------

def test_all_eleven_templates_are_present():
    """The paper describes an eleven-class classifier; eleven templates is
    what makes that number mean something."""
    assert len(C.TEMPLATES) == 11


def test_every_relationship_the_app_offers_has_templates():
    for relationship in C.TEMPLATE_KEYS:
        assert C.template_for(relationship, C.EXCLUDED) is not None
        assert C.template_for(relationship, C.CANNOT_EXCLUDE) is not None


def test_the_research_wrote_no_inconclusive_parent_child_template():
    """Not an oversight to paper over: the research treats a parent-child
    hypothesis as a two-way decision, and the app must fall back rather than
    invent wording for it."""
    assert C.template_for(P.PARENT_CHILD, C.INCONCLUSIVE) is None
    assert ("parent_child", C.INCONCLUSIVE) in C.MISSING_COMBINATIONS


# --------------------------------------------------------------------------
# Choosing one
# --------------------------------------------------------------------------

def test_an_exclusion_decides_itself():
    """No model confidence may soften a locus with an index of zero."""
    assert C.decide(_result(P.PARENT_CHILD, 0.0, ["D3S1358"])) == C.EXCLUDED


def test_a_strong_result_cannot_be_excluded():
    assert C.decide(_result(P.PARENT_CHILD, 0.9999)) == C.CANNOT_EXCLUDE


def test_a_middling_result_is_inconclusive():
    """The DDC worked example sits here: a relatedness probability of 40.1%
    is neither an inclusion nor an exclusion."""
    assert C.decide(_result(P.AVUNCULAR, 0.401)) == C.INCONCLUSIVE


def test_the_threshold_is_where_the_laboratories_put_it():
    assert C.decide(_result(P.AVUNCULAR, 0.989)) == C.INCONCLUSIVE
    assert C.decide(_result(P.AVUNCULAR, 0.991)) == C.CANNOT_EXCLUDE


def test_no_probability_is_not_an_inclusion():
    assert C.decide(_result(P.FULL_SIBLINGS, None)) == C.INCONCLUSIVE


# --------------------------------------------------------------------------
# Filling one
# --------------------------------------------------------------------------

def test_a_rendered_conclusion_leaves_no_placeholder_behind():
    text = C.render(_result(P.PARENT_CHILD, 0.9999), accuracy=0.98,
                    predicted="parent_child")
    assert "{" not in text and "}" not in text


def test_the_excluded_conclusion_names_the_loci_that_failed():
    text = C.render(_result(P.PARENT_CHILD, 0.0, ["D3S1358", "vWA"]),
                    accuracy=0.91, predicted="unrelated")
    assert "D3S1358" in text and "vWA" in text
    assert "is excluded as the biological parent" in text


def test_render_returns_none_where_the_research_wrote_nothing():
    assert C.render(_result(P.PARENT_CHILD, 0.5), accuracy=0.9,
                    decision=C.INCONCLUSIVE) is None


def test_the_ibs_phrase_falls_back_without_features():
    assert "allele sharing" in C.ibs_phrase(None)
    phrase = C.ibs_phrase({"count_ibs0": 0, "count_ibs1": 20, "count_ibs2": 4})
    assert "4 loci" in phrase and "20 with one" in phrase


# --------------------------------------------------------------------------
# What reaches the report
# --------------------------------------------------------------------------

def test_the_report_uses_the_research_wording_when_a_model_ran():
    result = _result(P.PARENT_CHILD, 0.9999)
    prediction = {"label": "parent_child", "label_display": "Parent-child",
                  "confidence": 0.97, "metrics": {"precision": 1.0},
                  "features": {"count_ibs0": 0, "count_ibs1": 20,
                               "count_ibs2": 4}}
    html = R.render_html(result, {}, prediction)
    assert "DNA testing was performed" in html


def test_an_exclusion_never_reads_as_an_inclusion():
    """The failure that matters: a conclusion contradicting the table above
    it. Deriving the decision from the index is what prevents it."""
    result = _result(P.PARENT_CHILD, 0.0, ["D3S1358"])
    prediction = {"label": "parent_child", "label_display": "Parent-child",
                  "confidence": 0.99, "metrics": {"precision": 1.0}}
    html = R.render_html(result, {}, prediction)
    assert "is excluded as the biological parent" in html
    assert "cannot be excluded as the biological parent" not in html


def test_the_report_says_the_text_is_a_template():
    html = R.render_html(_result(P.PARENT_CHILD, 0.9999), {}, None)
    assert "fixed templates" in html and "SciBERT" in html


# --------------------------------------------------------------------------
# The figures lifted from the paper
# --------------------------------------------------------------------------

def test_the_paper_table_carries_all_eight_architectures():
    assert len(RS.MODEL_TABLE) == 8


def test_the_three_best_models_tie_as_the_paper_says_they_do():
    best = RS.MODEL_TABLE[RS.MODEL_TABLE["Accuracy"] == 98.75]["Model"]
    assert set(best) == {"XGBoost", "LightGBM", "TabNet"}


def test_the_weakest_model_is_the_standalone_lstm():
    worst = RS.MODEL_TABLE.sort_values("Accuracy").iloc[0]
    assert worst["Model"] == "LSTM (standalone)"
    assert worst["Accuracy"] == 95.00


def test_the_paper_figures_are_not_mixed_with_this_app_s():
    """A guard against the one mistake that would misrepresent the work:
    quoting 98.75% for a model trained in this repository."""
    from kinship import model_io

    bundle = model_io.load_bundle(model_io.ARTIFACT_DIR)
    if not bundle.ready:
        pytest.skip("no model loaded")
    accuracy = bundle.card.get("test_metrics", {}).get("Accuracy")
    if accuracy is None:
        pytest.skip("no accuracy recorded")
    assert abs(100 * accuracy - 98.75) > 0.001, (
        "the demo model reports the paper's headline accuracy; one of the "
        "two is mislabelled")


# --------------------------------------------------------------------------
# The inclusion template assumes model and allegation agree
# --------------------------------------------------------------------------

def test_the_inclusion_template_is_skipped_when_the_model_disagrees():
    """It asserts "the classifier predicted a half-sibling relationship". If
    the classifier actually said avuncular, that sentence is false, and it
    would sit directly above a table recording the real prediction."""
    result = _result(P.HALF_SIBLINGS, 0.9997)
    assert C.render(result, accuracy=0.4, predicted="avuncular") is None
    assert C.render(result, accuracy=0.55, predicted="half_sibs") is not None


def test_an_exclusion_still_reads_the_research_wording_when_they_disagree():
    """The exclusion template has a slot for the model's own class, so a
    disagreement is exactly what it was written for."""
    text = C.render(_result(P.PARENT_CHILD, 0.0, ["vWA"]), accuracy=0.91,
                    predicted="unrelated")
    assert "predicted unrelated" in text


def test_model_labels_map_to_the_template_vocabulary():
    assert C._as_key("Half siblings") == "half_sibling"
    assert C._as_key("half_sibs") == "half_sibling"
    assert C._as_key("Parent-Child") == "parent_child"


def test_the_report_falls_back_rather_than_contradict_itself():
    result = _result(P.HALF_SIBLINGS, 0.9997)
    prediction = {"label": "avuncular", "label_display": "Avuncular",
                  "confidence": 0.508, "metrics": {"precision": 0.4}}
    html = R.render_html(result, {}, prediction)
    assert "classifier predicted a half-sibling relationship" not in html


# --------------------------------------------------------------------------
# The paper's own figures
# --------------------------------------------------------------------------

def test_every_declared_figure_is_actually_in_the_repository():
    """A figure that silently fails to load leaves a caption promising
    evidence that is not there."""
    import os

    root = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "docs")
    for key, (path, caption) in RS.FIGURES.items():
        full = os.path.join(root, path)
        assert os.path.exists(full), "%s missing: %s" % (key, path)
        assert os.path.getsize(full) > 1024, key
        assert caption.strip(), key


def test_the_transcribed_table_matches_the_printed_one():
    """Table I is retyped from the paper, so the two can drift. These are the
    figures the paper prints; if the transcription is edited, this fails."""
    printed = {
        "XGBoost": (98.27, 98.75, 98.75, 98.75, 98.87, 99.81, 99.75),
        "LightGBM": (97.94, 98.75, 98.75, 98.75, 98.87, 99.85, 99.70),
        "TabNet": (98.12, 98.75, 98.75, 98.75, 98.87, 99.58, 99.65),
        "SVM": (97.17, 98.125, 98.12, 98.125, 98.38, 99.66, 99.66),
        "MLP": (97.48, 98.125, 98.12, 98.125, 98.38, 99.94, 99.84),
        "GAT": (97.33, 98.125, 98.12, 98.125, 98.38, 99.47, 99.54),
        "LSTM-XGBoost (hybrid)": (96.69, 96.875, 96.85, 96.875, 96.91,
                                  99.47, 99.31),
        "LSTM (standalone)": (97.18, 95.00, 94.99, 95.00, 95.44, 99.00,
                              99.83),
    }
    table = RS.MODEL_TABLE.set_index("Model")
    assert set(table.index) == set(printed)
    for model, values in printed.items():
        assert tuple(table.loc[model]) == values, model


def test_the_shap_ranking_quotes_no_magnitudes():
    """The paper prints no SHAP values, only a figure. Numbers read off a
    chart by eye would look like data and would not be."""
    for feature, description, dominant in RS.SHAP_FEATURES:
        assert isinstance(feature, str) and isinstance(description, str)
        assert isinstance(dominant, str)
    assert "no table of SHAP values" in RS.SHAP_NOTE


def test_the_strongest_features_are_the_ones_the_paper_names():
    top = [feature for feature, _, _ in RS.SHAP_FEATURES[:4]]
    assert top == ["count_ibs0", "count_ibs1", "count_pc_compatible",
                   "count_ibs2"]


def test_the_constant_features_are_last():
    """missing_loci and total_loci never vary on a complete panel, so they
    must sit at the bottom of the ranking."""
    tail = [feature for feature, _, _ in RS.SHAP_FEATURES[-2:]]
    assert set(tail) == {"missing_loci", "total_loci"}
