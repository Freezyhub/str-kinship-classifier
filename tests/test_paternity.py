"""Tests for the per-locus indices, the combined index and the probability.

These pin the formulas to what the original Colab notebook computed. Where
the research departs from the textbook derivation, the test records the
departure rather than asserting the textbook value - the point is that the
app and the notebook agree, and that nobody changes either by accident.
"""

import math

import pandas as pd
import pytest

from kinship import paternity as P


@pytest.fixture
def freqs():
    """A small table with round numbers, so expected values stay readable."""
    return P.AlleleFrequencies(pd.DataFrame({
        "Loci": ["TEST"] * 5 + ["TEST", "OTHER"],
        "Allele": ["10", "11", "12", "13", "15.3", "Hobs", "10"],
        "Frequency": [0.5, 0.25, 0.125, 0.125, 0.1, 0.78, 0.4],
    }))


# --------------------------------------------------------------------------
# Frequency lookup
# --------------------------------------------------------------------------

def test_an_allele_in_the_table_is_found(freqs):
    assert freqs.get("TEST", "10") == 0.5


def test_a_microvariant_is_not_confused_with_its_whole_number(freqs):
    """15.3 and 15 are different alleles. Rounding them together would
    silently score a profile against the wrong frequency."""
    assert freqs.get("TEST", "15.3") == 0.1
    assert freqs.get("TEST", "15") is None


def test_a_whole_number_written_as_a_float_still_matches(freqs):
    assert freqs.get("TEST", "10.0") == 0.5


def test_an_allele_absent_from_the_table_returns_none(freqs):
    assert freqs.get("TEST", "99") is None


def test_summary_statistic_rows_are_not_treated_as_alleles(freqs):
    """Hobs, PI, PPE and HWE sit in the same column as the alleles in the
    source document. Reading one as an allele would invent a frequency."""
    assert freqs.get("TEST", "Hobs") is None


# --------------------------------------------------------------------------
# Genotype handling
# --------------------------------------------------------------------------

def test_a_genotype_needs_both_alleles():
    assert P.normalize_genotype("12", "") is None
    assert P.normalize_genotype(None, "12") is None
    assert P.normalize_genotype(float("nan"), "12") is None


def test_genotype_order_does_not_matter():
    assert P.normalize_genotype("13", "11") == P.normalize_genotype("11", "13")


def test_a_float_allele_is_written_as_an_integer():
    """st.data_editor hands back 13.0 for a typed 13; the frequency table
    stores '13'."""
    assert P.normalize_genotype(13.0, 15.0) == ("13", "15")


# --------------------------------------------------------------------------
# Parent-child index
# --------------------------------------------------------------------------

def test_parent_child_with_no_shared_allele_is_an_exclusion(freqs):
    gen1 = P.normalize_genotype("10", "11")
    gen2 = P.normalize_genotype("12", "13")
    assert P.index_parent_child("TEST", gen1, gen2, freqs) == 0.0


def test_parent_child_shared_homozygote(freqs):
    gen = P.normalize_genotype("11", "11")
    assert P.index_parent_child("TEST", gen, gen, freqs) == pytest.approx(1 / 0.25)


def test_parent_child_homozygote_against_heterozygote(freqs):
    gen1 = P.normalize_genotype("11", "11")
    gen2 = P.normalize_genotype("11", "12")
    assert P.index_parent_child("TEST", gen1, gen2, freqs) == pytest.approx(
        1 / (2 * 0.25))


def test_parent_child_identical_heterozygotes(freqs):
    """(p + q) / (4pq).

    The parent transmits P or Q with equal chance and the other parent
    supplies the remaining allele, so P(child PQ | one allele IBD) is
    (p + q) / 2, over a genotype frequency of 2pq. The notebook carried
    (p + q + 2pq) / (4pq) here, which is this value plus exactly 1/2.
    """
    gen = P.normalize_genotype("11", "12")
    p, q = 0.25, 0.125
    assert P.index_parent_child("TEST", gen, gen, freqs) == pytest.approx(
        (p + q) / (4 * p * q))


def test_parent_child_one_shared_allele(freqs):
    gen1 = P.normalize_genotype("11", "12")
    gen2 = P.normalize_genotype("11", "13")
    assert P.index_parent_child("TEST", gen1, gen2, freqs) == pytest.approx(
        1 / (4 * 0.25))


def test_a_rare_shared_allele_gives_a_larger_index(freqs):
    """The whole point of weighting by frequency: sharing something rare is
    stronger evidence than sharing something common."""
    common = P.index_parent_child(
        "TEST", P.normalize_genotype("10", "10"),
        P.normalize_genotype("10", "10"), freqs)
    rare = P.index_parent_child(
        "TEST", P.normalize_genotype("12", "12"),
        P.normalize_genotype("12", "12"), freqs)
    assert rare > common


def test_an_allele_with_no_frequency_makes_the_locus_unusable(freqs):
    gen1 = P.normalize_genotype("99", "99")
    gen2 = P.normalize_genotype("99", "99")
    assert P.index_parent_child("TEST", gen1, gen2, freqs) is None


# --------------------------------------------------------------------------
# Sibling indices
# --------------------------------------------------------------------------

def test_full_siblings_are_never_excluded_by_one_locus(freqs):
    """Unlike a parent and child, full siblings can share nothing at a
    locus, so the index floors at 1/4 instead of dropping to 0."""
    gen1 = P.normalize_genotype("10", "11")
    gen2 = P.normalize_genotype("12", "13")
    assert P.index_full_sib("TEST", gen1, gen2, freqs) == 0.25


def test_half_siblings_floor_at_one_half(freqs):
    gen1 = P.normalize_genotype("10", "11")
    gen2 = P.normalize_genotype("12", "13")
    assert P.index_half_sib("TEST", gen1, gen2, freqs) == 0.5


def test_full_sibling_shared_homozygote(freqs):
    gen = P.normalize_genotype("11", "11")
    p = 0.25
    assert P.index_full_sib("TEST", gen, gen, freqs) == pytest.approx(
        (1 + p) ** 2 / ((2 * p) ** 2))


def test_avuncular_is_one_plus_the_parent_child_index_halved(freqs):
    gen1 = P.normalize_genotype("11", "12")
    gen2 = P.normalize_genotype("11", "13")
    pc = P.index_parent_child("TEST", gen1, gen2, freqs)
    assert P.index_avuncular("TEST", gen1, gen2, freqs) == pytest.approx(
        (pc + 1) / 2)


def test_avuncular_on_an_excluded_locus_is_one_half(freqs):
    """An exclusion for a parent and child is merely uninformative for an
    aunt and nephew: they need share nothing."""
    gen1 = P.normalize_genotype("10", "11")
    gen2 = P.normalize_genotype("12", "13")
    assert P.index_avuncular("TEST", gen1, gen2, freqs) == 0.5


def test_half_sib_and_avuncular_agree_at_every_pattern(freqs):
    """Half siblings and avuncular pairs share identical IBD coefficients
    (k0 = k1 = 1/2, k2 = 0), so the per-locus index must be the same for
    both. The notebook's piecewise half-sibling formula broke this at two
    of the five genotype patterns; it was corrected against equation (2) of
    the paper. See paternity.FORMULA_NOTES.
    """
    patterns = [
        (("11", "11"), ("11", "11")),   # P-P, same homozygote
        (("11", "11"), ("11", "12")),   # P-PQ
        (("11", "12"), ("11", "12")),   # PQ-PQ, same alleles
        (("11", "12"), ("11", "13")),   # PQ-PR, one shared
        (("11", "12"), ("13", "14")),   # PQ-RS, none shared
    ]
    for first, second in patterns:
        gen1 = P.normalize_genotype(*first)
        gen2 = P.normalize_genotype(*second)
        half = P.index_half_sib("TEST", gen1, gen2, freqs)
        avuncular = P.index_avuncular("TEST", gen1, gen2, freqs)
        assert half == pytest.approx(avuncular), (first, second)


def test_the_corrected_half_sib_index_follows_equation_two(freqs):
    """AI = (PI + 1) / 2, the paper's eq. (2)."""
    for first, second in [(("11", "11"), ("11", "11")),
                          (("11", "12"), ("11", "12")),
                          (("11", "12"), ("13", "14"))]:
        gen1 = P.normalize_genotype(*first)
        gen2 = P.normalize_genotype(*second)
        parentage = P.index_parent_child("TEST", gen1, gen2, freqs)
        assert P.index_half_sib("TEST", gen1, gen2, freqs) == \
            pytest.approx((parentage + 1) / 2)


def test_sharing_a_rare_homozygote_supports_half_sibship(freqs):
    """The case the old formula inverted. Both people homozygous for the
    same allele is evidence of a shared parent, so the index must exceed 1
    for any allele rarer than about one in three."""
    gen = P.normalize_genotype("11", "11")          # frequency 0.25
    assert P.index_half_sib("TEST", gen, gen, freqs) == pytest.approx(2.5)


def _genotypes(pairs):
    return {locus: (P.normalize_genotype(*a), P.normalize_genotype(*b))
            for locus, a, b in pairs}


def test_the_combined_index_is_the_product_of_the_loci(freqs):
    genos = _genotypes([
        ("TEST", ("11", "11"), ("11", "11")),
        ("OTHER", ("10", "10"), ("10", "10")),
    ])
    result = P.combined_index(genos, P.PARENT_CHILD, freqs)
    assert result.used_loci == 2
    assert result.combined == pytest.approx((1 / 0.25) * (1 / 0.4))


def test_one_excluded_locus_zeroes_the_whole_index(freqs):
    """An exclusion is categorical. Twenty-three loci in favour cannot
    outvote one locus saying the relationship is impossible."""
    genos = _genotypes([
        ("TEST", ("11", "11"), ("11", "11")),
        ("OTHER", ("10", "10"), ("11", "11")),
    ])
    result = P.combined_index(genos, P.PARENT_CHILD, freqs)
    assert result.is_exclusion
    assert result.exclusions == ["OTHER"]
    assert result.combined == 0.0
    assert result.probability == 0.0


def test_untyped_loci_are_skipped_not_counted_as_neutral(freqs):
    genos = _genotypes([
        ("TEST", ("11", "11"), ("11", "11")),
        ("OTHER", ("", ""), ("10", "10")),
    ])
    result = P.combined_index(genos, P.PARENT_CHILD, freqs)
    assert result.used_loci == 1
    assert result.skipped_loci == 1
    assert result.combined == pytest.approx(1 / 0.25)


def test_a_locus_with_no_frequency_is_skipped(freqs):
    genos = _genotypes([
        ("TEST", ("11", "11"), ("11", "11")),
        ("OTHER", ("99", "99"), ("99", "99")),
    ])
    result = P.combined_index(genos, P.PARENT_CHILD, freqs)
    assert result.used_loci == 1
    assert result.skipped_loci == 1
    assert "no frequency" in set(result.table["Status"])


def test_nothing_typed_gives_no_index_rather_than_one(freqs):
    """An empty product is 1.0, which would read as a neutral result from a
    blank form. It has to come back as 'no answer' instead."""
    genos = _genotypes([("TEST", ("", ""), ("", ""))])
    result = P.combined_index(genos, P.PARENT_CHILD, freqs)
    assert result.combined is None
    assert result.probability is None
    assert result.used_loci == 0


def test_the_table_has_one_row_per_locus_in_the_order_given(freqs):
    genos = _genotypes([
        ("TEST", ("11", "11"), ("11", "11")),
        ("OTHER", ("10", "10"), ("10", "10")),
    ])
    result = P.combined_index(genos, P.PARENT_CHILD, freqs,
                              loci=["OTHER", "TEST"])
    assert list(result.table["Locus"]) == ["OTHER", "TEST"]


def test_an_unknown_relationship_is_refused(freqs):
    with pytest.raises(ValueError):
        P.combined_index({}, "Cousins", freqs)


# --------------------------------------------------------------------------
# Probability
# --------------------------------------------------------------------------

def test_probability_at_a_prior_of_one_half(freqs):
    assert P.probability_of_relationship(9.0) == pytest.approx(0.9)
    assert P.probability_of_relationship(1.0) == pytest.approx(0.5)


def test_an_excluded_pair_has_probability_zero():
    assert P.probability_of_relationship(0.0) == 0.0


def test_the_prior_changes_the_answer():
    """A combined index of 1 is no evidence either way, so the posterior is
    just the prior - which is the clearest demonstration that the prior is
    an assumption the reader is entitled to see."""
    assert P.probability_of_relationship(1.0, prior=0.1) == pytest.approx(0.1)
    assert P.probability_of_relationship(1.0, prior=0.9) == pytest.approx(0.9)


def test_a_large_index_approaches_but_never_reaches_certainty():
    assert P.probability_of_relationship(1e9) < 1.0
    assert P.probability_of_relationship(1e9) > 0.999999


def test_an_impossible_prior_is_refused():
    with pytest.raises(ValueError):
        P.probability_of_relationship(10.0, prior=0.0)


def test_log10_of_the_combined_index(freqs):
    genos = _genotypes([("TEST", ("11", "11"), ("11", "11"))])
    result = P.combined_index(genos, P.PARENT_CHILD, freqs)
    assert result.log10_combined == pytest.approx(math.log10(4.0))


def test_an_exclusion_has_no_log(freqs):
    genos = _genotypes([("TEST", ("10", "11"), ("12", "13"))])
    result = P.combined_index(genos, P.PARENT_CHILD, freqs)
    assert result.log10_combined is None


# --------------------------------------------------------------------------
# The shipped frequency table
# --------------------------------------------------------------------------

def test_the_shipped_table_loads_and_covers_the_kit():
    from kinship import simulate

    freqs = P.AlleleFrequencies.from_csv()
    missing = [l for l in simulate.DEFAULT_LOCI if not freqs.covers(l)]
    assert missing == [], "frequency table is missing kit loci: %s" % missing


def test_every_locus_in_the_shipped_table_sums_to_one():
    """Frequencies that do not sum to 1 would bias every index computed
    from that locus."""
    freqs = P.AlleleFrequencies.from_csv()
    sums = freqs.frame.groupby("Locus")["Frequency"].sum()
    assert sums.min() == pytest.approx(1.0, abs=1e-6)
    assert sums.max() == pytest.approx(1.0, abs=1e-6)


def test_the_relationship_labels_map_onto_model_classes():
    from kinship.features import RELATIONSHIPS

    for label, cls in P.RELATIONSHIP_TO_CLASS.items():
        assert label in P.ALLEGED_RELATIONSHIPS
        assert cls in RELATIONSHIPS


# --------------------------------------------------------------------------
# Reporting the probability
# --------------------------------------------------------------------------

def test_a_strong_probability_is_never_printed_as_one_hundred_percent():
    """A combined index of 10^14 is overwhelming but it is not certainty.
    Printing '100%' would claim something the arithmetic cannot support, so
    the decimals grow with the evidence instead."""
    text = P.format_probability(1.47428e14 / (1.47428e14 + 1))
    assert not text.startswith("100")
    assert text.startswith("99.9999")


def test_an_ordinary_probability_keeps_four_decimals():
    assert P.format_probability(0.9) == "90.0000%"
    assert P.format_probability(0.5) == "50.0000%"


def test_an_exclusion_prints_as_zero():
    assert P.format_probability(0.0) == "0%"


def test_no_probability_prints_as_a_dash():
    assert P.format_probability(None) == "-"


def test_a_probability_beyond_double_precision_is_reported_as_a_bound():
    """1 - p underflows to 0 here. Saying '> 99.99...' is honest; saying
    '100%' is not."""
    assert P.format_probability(1.0).startswith(">")


def test_alleles_are_ordered_by_repeat_number_not_alphabetically():
    """Sorting as text puts 6 after 11, which misprints the genotype on the
    report and makes the same pair look different depending on typing
    order."""
    assert P.normalize_genotype("11", "6") == ("6", "11")
    assert P.normalize_genotype("6", "11") == ("6", "11")
    assert P.normalize_genotype("9.3", "10") == ("9.3", "10")


def test_a_non_numeric_allele_still_sorts_without_crashing():
    assert P.normalize_genotype("X", "12") == ("12", "X")


# --------------------------------------------------------------------------
# Provenance of the shipped frequency table
# --------------------------------------------------------------------------

def test_blank_separator_rows_are_not_read_as_alleles():
    """The supplied Population_frequency.csv puts an empty row between
    loci. Read naively those become an allele with no frequency."""
    freqs = P.AlleleFrequencies(pd.DataFrame({
        "Loci": ["TEST", None, "TEST"],
        "Allele": ["10", None, "11"],
        "Frequency": [0.6, None, 0.4],
    }))
    assert freqs.get("TEST", "10") == 0.6
    assert len(freqs.frame) == 2


def test_the_shipped_table_matches_the_supplied_source_file():
    """data/population_frequencies.csv was parsed from the frequency
    document, while data/source/Population_frequency.csv is the file the
    research itself used. If the two ever disagree, every index computed
    by this app is drawn from a different population than the study's.
    """
    import os

    source_path = os.path.join("data", "source", "Population_frequency.csv")
    if not os.path.exists(source_path):
        pytest.skip("source frequency file not present")

    source = pd.read_csv(source_path).dropna(subset=["Loci", "Allele", "Frequency"])
    source["Loci"] = source["Loci"].astype(str).str.strip()
    source["Allele"] = source["Allele"].astype(str).str.strip()
    shipped = pd.read_csv(os.path.join("data", "population_frequencies.csv"))
    shipped["Loci"] = shipped["Loci"].astype(str).str.strip()
    shipped["Allele"] = shipped["Allele"].astype(str).str.strip()

    a = source.set_index(["Loci", "Allele"])["Frequency"]
    b = shipped.set_index(["Loci", "Allele"])["Frequency"]

    missing = a.index.difference(b.index)
    assert list(missing) == [], "alleles in the source but not shipped: %s" % list(missing)

    # The source is rounded to four decimals; the shipped table keeps full
    # precision, so they may differ by half a unit in the last place.
    worst = (a[a.index] - b[a.index]).abs().max()
    assert worst <= 5e-5, "frequencies disagree beyond rounding: %g" % worst


# --------------------------------------------------------------------------
# Checking a frequency table before it is trusted
# --------------------------------------------------------------------------

def _table(rows):
    return pd.DataFrame(rows, columns=["Loci", "Allele", "Frequency"])


def test_a_table_missing_a_column_is_refused():
    frame = pd.DataFrame({"Loci": ["A"], "Allele": ["1"]})
    errors, _ = P.inspect_frequency_table(frame)
    assert errors and "Frequency" in errors[0]


def test_a_table_with_no_usable_rows_is_refused():
    errors, _ = P.inspect_frequency_table(_table([[None, None, None]]))
    assert errors


def test_a_non_numeric_frequency_is_refused():
    """Scoring would turn it into NaN and silently drop the locus."""
    errors, _ = P.inspect_frequency_table(_table([["A", "1", "many"]]))
    assert errors and "not a number" in errors[0]


def test_a_zero_frequency_is_refused():
    """1/p is the index. A zero frequency is a division by zero dressed up
    as data."""
    errors, _ = P.inspect_frequency_table(_table([["A", "1", 0.0]]))
    assert errors


def test_a_frequency_above_one_is_refused():
    errors, _ = P.inspect_frequency_table(_table([["A", "1", 1.4]]))
    assert errors


def test_a_good_table_passes_without_complaint():
    errors, warnings = P.inspect_frequency_table(
        _table([["A", "1", 0.5], ["A", "2", 0.5]]), loci=["A"])
    assert errors == [] and warnings == []


def test_frequencies_that_do_not_sum_to_one_are_flagged():
    """Not fatal, but it biases every index drawn from that locus."""
    _, warnings = P.inspect_frequency_table(
        _table([["A", "1", 0.3], ["A", "2", 0.3]]))
    assert any("sum to 1" in w for w in warnings)


def test_a_repeated_allele_is_flagged():
    _, warnings = P.inspect_frequency_table(
        _table([["A", "1", 0.5], ["A", "1", 0.5]]))
    assert any("more than once" in w for w in warnings)


def test_missing_panel_loci_are_flagged():
    _, warnings = P.inspect_frequency_table(
        _table([["A", "1", 0.5], ["A", "2", 0.5]]), loci=["A", "B"])
    assert any("absent" in w for w in warnings)


def test_summary_statistic_rows_do_not_trip_the_checks():
    """Hobs and friends sit in the allele column of the source document;
    they are not alleles and must not be counted as frequencies."""
    errors, warnings = P.inspect_frequency_table(
        _table([["A", "1", 0.5], ["A", "2", 0.5], ["A", "Hobs", 0.78]]),
        loci=["A"])
    assert errors == [] and warnings == []


def test_the_supplied_source_file_passes_its_own_checks():
    """The file the research used must survive the gate the app puts in
    front of an uploaded one."""
    import os

    path = os.path.join("data", "source", "Population_frequency.csv")
    if not os.path.exists(path):
        pytest.skip("source frequency file not present")
    from kinship import simulate

    errors, warnings = P.inspect_frequency_table(
        pd.read_csv(path), loci=simulate.DEFAULT_LOCI)
    assert errors == []
    assert warnings == []
