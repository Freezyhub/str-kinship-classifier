"""Tests for the one-page relationship report.

The interpretation is the part of the project most likely to be read by
somebody who will not read the code, so the sentences have to say exactly
what the arithmetic found - no stronger, no vaguer.
"""

import datetime

import pandas as pd
import pytest

from kinship import paternity as P
from kinship import report as R


@pytest.fixture
def freqs():
    return P.AlleleFrequencies(pd.DataFrame({
        "Loci": ["TEST", "TEST", "TEST", "OTHER", "OTHER"],
        "Allele": ["10", "11", "12", "10", "11"],
        "Frequency": [0.5, 0.25, 0.25, 0.4, 0.6],
    }))


def _result(pairs, relationship=P.PARENT_CHILD, freqs=None, prior=0.5):
    genos = {locus: (P.normalize_genotype(*a), P.normalize_genotype(*b))
             for locus, a, b in pairs}
    return P.combined_index(genos, relationship, freqs,
                            loci=[p[0] for p in pairs], prior=prior)


# --------------------------------------------------------------------------
# The arithmetic behind the stated sentences
# --------------------------------------------------------------------------

def test_it_reproduces_a_real_laboratory_report():
    """A published DNA Diagnostics Center report states a combined
    relatedness index of 0.6705, a probability of relatedness of 40.1%, and
    odds against of 1.49 to 1. If our formulas disagree with an accredited
    laboratory's own worked example, they are wrong.
    """
    probability = P.probability_of_relationship(0.6705)
    assert P.format_probability(probability, minimum=1, cap=4).startswith("40.1")
    assert R._odds(1 / 0.6705) == "1.49"


def test_odds_are_readable_at_every_scale():
    assert R._odds(1.4914) == "1.49"
    assert R._odds(312.4) == "312"
    assert R._odds(45678.9) == "45,679"
    assert R._odds(4.1e6) == "4.10e+06"


# --------------------------------------------------------------------------
# Naming the index
# --------------------------------------------------------------------------

def test_a_parent_child_case_is_called_a_paternity_index():
    assert R.index_name(P.PARENT_CHILD) == ("Combined Paternity Index", "CPI")


def test_any_other_relationship_is_a_relatedness_index():
    """Calling a sibship index a 'paternity index' would misdescribe what
    was tested."""
    for relationship in (P.FULL_SIBLINGS, P.HALF_SIBLINGS, P.AVUNCULAR):
        assert R.index_name(relationship) == ("Combined Relatedness Index", "CRI")


# --------------------------------------------------------------------------
# The interpretation
# --------------------------------------------------------------------------

def test_support_is_stated_as_odds_in_favour(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    text = " ".join(R.interpretation(result))
    assert "is the biological relative" in text
    assert "is <strong>not</strong> the biological relative" not in text


def test_an_index_below_one_is_stated_as_odds_against(freqs):
    """The evidence points away from the relationship. Reporting it as
    weak support would invert the finding."""
    result = _result([("TEST", ("10", "11"), ("10", "12"))],
                     relationship=P.FULL_SIBLINGS, freqs=freqs)
    assert result.combined < 1
    text = " ".join(R.interpretation(result))
    assert "is <strong>not</strong> the biological relative" in text


def test_an_exclusion_says_excluded_and_nothing_softer(freqs):
    """An exclusion is categorical: the word has to appear, the probability
    has to be 0%, and no odds-in-favour sentence may survive."""
    result = _result([("TEST", ("10", "10"), ("11", "11"))], freqs=freqs)
    text = " ".join(R.interpretation(result))
    assert "excluded" in text
    assert "probability of relatedness is 0%" in text
    assert "is the biological relative" not in text


def test_the_exclusion_text_names_the_offending_loci(freqs):
    result = _result([("TEST", ("10", "10"), ("11", "11")),
                      ("OTHER", ("10", "10"), ("10", "10"))], freqs=freqs)
    text = " ".join(R.interpretation(result))
    assert "TEST" in text


def test_the_prior_is_always_disclosed(freqs):
    """A posterior probability without its prior is not interpretable."""
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs,
                     prior=0.25)
    text = " ".join(R.interpretation(result))
    assert "prior probability equals 0.25" in text


def test_skipped_loci_are_disclosed(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11")),
                      ("OTHER", ("", ""), ("", ""))], freqs=freqs)
    text = " ".join(R.interpretation(result))
    assert "could not be evaluated" in text


def test_nothing_usable_says_so_instead_of_reporting_a_number(freqs):
    result = _result([("TEST", ("", ""), ("", ""))], freqs=freqs)
    text = " ".join(R.interpretation(result))
    assert "No locus could be evaluated" in text
    assert "probability of relatedness is" not in text


def test_a_second_degree_result_carries_the_indistinguishability_note(freqs):
    """Reporting half-sibling support without saying it supports avuncular
    equally would overstate what the markers can show."""
    for relationship in (P.HALF_SIBLINGS, P.AVUNCULAR):
        result = _result([("TEST", ("11", "11"), ("11", "11"))],
                         relationship=relationship, freqs=freqs)
        text = " ".join(R.interpretation(result))
        assert "cannot be distinguished" in text


def test_a_parent_child_result_carries_no_such_note(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    text = " ".join(R.interpretation(result))
    assert "cannot be distinguished" not in text


# --------------------------------------------------------------------------
# The rendered report
# --------------------------------------------------------------------------

def test_the_locus_table_puts_the_index_on_the_right(freqs):
    """Each allele gets its own column, as a laboratory report prints them,
    and the index closes the row."""
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    frame = R.locus_rows(result)
    assert list(frame.columns) == [
        "Locus", "P1 Allele 1", "P1 Allele 2", "P2 Allele 1", "P2 Allele 2",
        "Index"]


def test_each_allele_lands_in_its_own_cell(freqs):
    result = _result([("TEST", ("11", "12"), ("10", "11"))], freqs=freqs)
    row = R.locus_rows(result).iloc[0]
    assert (row["P1 Allele 1"], row["P1 Allele 2"]) == ("11", "12")
    assert (row["P2 Allele 1"], row["P2 Allele 2"]) == ("10", "11")


def test_a_homozygous_locus_shows_the_allele_in_both_cells(freqs):
    """Printing one allele and leaving the other blank would read as a
    half-typed locus rather than a homozygote."""
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    row = R.locus_rows(result).iloc[0]
    assert (row["P1 Allele 1"], row["P1 Allele 2"]) == ("11", "11")


def test_the_combined_index_closes_the_locus_table(freqs):
    """The index and the probability belong to the table they came from,
    not to a floating panel beside it."""
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    html = R.render_html(result)
    assert "<tfoot>" in html
    assert "Combined Paternity Index (CPI)" in html
    assert "Probability of relatedness" in html


def test_an_untyped_locus_shows_an_empty_index_not_a_zero(freqs):
    """A blank locus is unknown. Printing 0 would read as an exclusion."""
    result = _result([("TEST", ("", ""), ("", ""))], freqs=freqs)
    assert R.locus_rows(result)["Index"].iloc[0] == ""


def test_a_locus_without_a_frequency_shows_na(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11")),
                      ("OTHER", ("99", "99"), ("99", "99"))], freqs=freqs)
    frame = R.locus_rows(result).set_index("Locus")
    assert frame.loc["OTHER", "Index"] == "NA"


def test_the_report_always_carries_the_not_casework_notice(freqs):
    """This is the single most important line on the page: the report looks
    like a laboratory document and must never be mistaken for one."""
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    html = R.render_html(result)
    assert "Not a casework report" in html
    assert "not been validated for forensic or legal use" in html
    assert "simulated" in html


def test_the_report_never_claims_accreditation(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    html = R.render_html(result).lower()
    for claim in ("aabb", "cap ", "iso/iec", "clia", "accredited by",
                  "certified by"):
        assert claim not in html


def test_case_details_are_escaped(freqs):
    """Names come from a text box. They are data, not markup."""
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    html = R.render_html(result, case={"person1": "<script>x</script>"})
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_missing_case_details_render_as_a_dash(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    html = R.render_html(result, case={})
    assert "&mdash;" in html


def test_the_model_prediction_appears_when_one_is_given(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    prediction = {"label": "parent_child", "label_display": "Parent-child",
                  "confidence": 0.973}
    html = R.render_html(result, prediction=prediction)
    assert "Parent-child" in html
    assert "97.3%" in html


def test_the_report_stands_alone_without_a_model(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    html = R.render_html(result, prediction=None)
    assert "Model prediction" not in html
    assert "Interpretation" in html


def test_the_downloadable_document_is_a_whole_html_file(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    doc = R.standalone_document(result)
    assert doc.startswith("<!DOCTYPE html>")
    assert "<style>" in doc
    assert "DNA Relationship Analysis" in doc


def test_the_model_table_does_not_repeat_the_locus_table(freqs):
    """Printing the index, the probability, the alleged relationship or the
    loci count twice lets the two copies drift apart after an edit."""
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    prediction = {"label": "parent_child", "label_display": "Parent-child",
                  "confidence": 0.9, "metrics": None}
    rows = dict(R.summary_rows(result, prediction))
    for repeated in ("Combined Paternity Index (CPI)", "Alleged relationship",
                     "Probability of relatedness", "Loci evaluated",
                     "Prior probability"):
        assert repeated not in rows


def test_the_model_table_states_accuracy_for_the_predicted_class(freqs):
    """An overall accuracy says nothing about the relationship actually
    predicted, so the report carries the per-class figure."""
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    prediction = {"label": "parent_child", "label_display": "Parent-child",
                  "confidence": 0.9,
                  "metrics": {"precision": 0.875, "recall": 0.8, "support": 24}}
    rows = dict(R.summary_rows(result, prediction))
    assert rows["Accuracy when predicting this relationship"].startswith("87.5%")


def test_confidence_and_accuracy_are_kept_apart(freqs):
    """Confidence is this pair; accuracy is the model's record. Conflating
    them would let a confident wrong answer look reliable."""
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    prediction = {"label": "parent_child", "label_display": "Parent-child",
                  "confidence": 0.99,
                  "metrics": {"precision": 0.4, "recall": 0.42, "support": 24}}
    rows = dict(R.summary_rows(result, prediction))
    assert rows["Model confidence for this pair"] == "99.0%"
    assert rows["Accuracy when predicting this relationship"].startswith("40.0%")


def test_no_model_table_when_there_is_no_model(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    assert R.summary_rows(result, None) == []
    assert "Machine learning model" not in R.render_html(result)


def test_the_header_carries_no_date_or_case_number(freqs):
    result = _result([("TEST", ("11", "11"), ("11", "11"))], freqs=freqs)
    html = R.render_html(result, case={"person1": "A", "person2": "B"})
    assert "Report date" not in html
    assert "Case" not in html
    assert "Research prototype" not in html
