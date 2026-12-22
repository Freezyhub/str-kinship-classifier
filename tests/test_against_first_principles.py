"""Every index checked against the LR computed from the IBD coefficients.

The formulas in kinship.paternity are piecewise: one expression per
genotype pattern, each a simplification of the same underlying quantity.
A simplification can be wrong in one cell while the other four stay right,
which is exactly how the errors this file now guards against survived.

So this module recomputes the quantity without any piecewise algebra:

    LR = [k0*P(G2) + k1*P(G2 | G1, one allele IBD) + k2*P(G2 | G1, both)]
         / P(G2)

and asserts the shipped formulas match, for every pattern and for random
genotypes. It shares no code with the implementation, so a slip there
cannot hide here.
"""

import itertools
import random

import pytest

from kinship import paternity as P

# k0, k1, k2 - the probability that the pair shares 0, 1 or 2 alleles
# identical by descent at an autosomal locus.
COEFFICIENTS = {
    "parent_child": (0.0, 1.0, 0.0),
    "full_sib": (0.25, 0.5, 0.25),
    "half_sib": (0.5, 0.5, 0.0),
    "avuncular": (0.5, 0.5, 0.0),
}

FUNCTIONS = {
    "parent_child": P.index_parent_child,
    "full_sib": P.index_full_sib,
    "half_sib": P.index_half_sib,
    "avuncular": P.index_avuncular,
}

FREQUENCIES = {"A": 0.2, "B": 0.3, "C": 0.25, "D": 0.15, "E": 0.1}


class _Table:
    def get(self, locus, allele):
        return FREQUENCIES.get(allele)

    def covers(self, locus):
        return True


TABLE = _Table()


def _genotype_frequency(genotype):
    first, second = genotype
    p, q = FREQUENCIES[first], FREQUENCIES[second]
    return p * p if first == second else 2 * p * q


def _probability_one_allele_shared(gen1, gen2):
    """One allele of G1, chosen with probability 1/2, is also in G2; the
    rest of G2 is drawn from the population."""
    total = 0.0
    for allele in gen1:
        first, second = gen2
        if first == second:
            total += 0.5 * (FREQUENCIES[first] if allele == first else 0.0)
        else:
            share = 0.0
            if allele == first:
                share += FREQUENCIES[second]
            if allele == second:
                share += FREQUENCIES[first]
            total += 0.5 * share
    return total


def reference_index(gen1, gen2, k0, k1, k2):
    gen1, gen2 = tuple(sorted(gen1)), tuple(sorted(gen2))
    denominator = _genotype_frequency(gen2)
    numerator = (k0 * denominator
                 + k1 * _probability_one_allele_shared(gen1, gen2)
                 + k2 * (1.0 if gen1 == gen2 else 0.0))
    return numerator / denominator


PATTERNS = [
    ("P-P", ("A", "A"), ("A", "A")),
    ("P-Q", ("A", "A"), ("B", "B")),
    ("P-PQ", ("A", "A"), ("A", "B")),
    ("PQ-PQ", ("A", "B"), ("A", "B")),
    ("PQ-PR", ("A", "B"), ("A", "C")),
    ("PQ-RS", ("A", "B"), ("C", "D")),
]


@pytest.mark.parametrize("relationship", sorted(FUNCTIONS))
@pytest.mark.parametrize("label,first,second",
                         [(p[0], p[1], p[2]) for p in PATTERNS])
def test_each_pattern_matches_first_principles(relationship, label, first,
                                               second):
    gen1 = P.normalize_genotype(*first)
    gen2 = P.normalize_genotype(*second)
    shipped = FUNCTIONS[relationship](" L", gen1, gen2, TABLE)
    expected = reference_index(first, second, *COEFFICIENTS[relationship])
    assert shipped == pytest.approx(expected), (relationship, label)


@pytest.mark.parametrize("relationship", sorted(FUNCTIONS))
def test_every_genotype_combination_matches_first_principles(relationship):
    """Not just the five named patterns - every pair of genotypes that can be
    built from the test alleles, in both orders."""
    alleles = sorted(FREQUENCIES)
    genotypes = [tuple(sorted(pair)) for pair in
                 itertools.combinations_with_replacement(alleles, 2)]
    for gen1 in genotypes:
        for gen2 in genotypes:
            shipped = FUNCTIONS[relationship](
                "L", P.normalize_genotype(*gen1),
                P.normalize_genotype(*gen2), TABLE)
            expected = reference_index(gen1, gen2,
                                       *COEFFICIENTS[relationship])
            assert shipped == pytest.approx(expected), (relationship, gen1,
                                                        gen2)


@pytest.mark.parametrize("relationship", sorted(FUNCTIONS))
def test_the_index_is_symmetric(relationship):
    """Which profile is listed first is a clerical detail, not evidence."""
    random.seed(7)
    alleles = sorted(FREQUENCIES)
    for _ in range(80):
        gen1 = P.normalize_genotype(random.choice(alleles),
                                    random.choice(alleles))
        gen2 = P.normalize_genotype(random.choice(alleles),
                                    random.choice(alleles))
        forward = FUNCTIONS[relationship]("L", gen1, gen2, TABLE)
        backward = FUNCTIONS[relationship]("L", gen2, gen1, TABLE)
        assert forward == pytest.approx(backward)


def test_half_siblings_and_avuncular_pairs_are_indistinguishable():
    """They carry the same IBD coefficients, so no autosomal STR evidence
    can separate them. This is the project's central finding, and it holds
    at the level of the arithmetic."""
    alleles = sorted(FREQUENCIES)
    genotypes = [tuple(sorted(pair)) for pair in
                 itertools.combinations_with_replacement(alleles, 2)]
    for gen1 in genotypes:
        for gen2 in genotypes:
            a = P.normalize_genotype(*gen1)
            b = P.normalize_genotype(*gen2)
            assert P.index_half_sib("L", a, b, TABLE) == pytest.approx(
                P.index_avuncular("L", a, b, TABLE))


def test_only_a_parent_child_pair_can_be_excluded_by_one_locus():
    """Siblings and second-degree relatives may share nothing at a locus;
    a parent and child may not."""
    gen1 = P.normalize_genotype("A", "A")
    gen2 = P.normalize_genotype("B", "B")
    assert P.index_parent_child("L", gen1, gen2, TABLE) == 0.0
    assert P.index_full_sib("L", gen1, gen2, TABLE) == 0.25
    assert P.index_half_sib("L", gen1, gen2, TABLE) == 0.5


# --------------------------------------------------------------------------
# The superseded formulas, kept only for measurement
# --------------------------------------------------------------------------

def _superseded():
    import os
    import sys

    scripts = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import superseded_formulas

    return superseded_formulas


def test_the_superseded_formulas_are_the_ones_we_think_they_are():
    """scripts/measure_correction.py quotes figures on the strength of this
    file being the notebook's arithmetic. If it silently became a copy of the
    corrected version, the measurement would report no change and nobody
    would notice."""
    old = _superseded()
    gen = P.normalize_genotype("A", "B")

    # Parent-child, PQ vs PQ: the notebook's value is 1/2 above the index.
    assert old.parent_child("L", gen, gen, TABLE) == pytest.approx(
        P.index_parent_child("L", gen, gen, TABLE) + 0.5)

    # Half siblings, P vs P: the notebook's value is the reciprocal.
    homozygote = P.normalize_genotype("A", "A")
    p = FREQUENCIES["A"]
    assert old.half_sib("L", homozygote, homozygote, TABLE) == pytest.approx(
        2 * p / (1 + p))
    assert P.index_half_sib("L", homozygote, homozygote, TABLE) == \
        pytest.approx((1 + p) / (2 * p))


def test_the_superseded_formulas_are_not_imported_by_the_app():
    """They must never reach a report. Nothing under kinship/ may import
    them."""
    import os

    package = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "kinship")
    for name in os.listdir(package):
        if name.endswith(".py"):
            with open(os.path.join(package, name), encoding="utf-8") as handle:
                assert "superseded_formulas" not in handle.read(), name


def test_the_full_sibling_formulas_were_never_changed():
    """The one function the corrections did not touch. If a future edit
    'fixes' it, this fails and sends the reader back to first principles."""
    old = _superseded()
    import itertools

    alleles = sorted(FREQUENCIES)
    for pair in itertools.combinations_with_replacement(alleles, 2):
        for other in itertools.combinations_with_replacement(alleles, 2):
            gen1 = P.normalize_genotype(*pair)
            gen2 = P.normalize_genotype(*other)
            assert old.full_sib("L", gen1, gen2, TABLE) == pytest.approx(
                P.index_full_sib("L", gen1, gen2, TABLE))
