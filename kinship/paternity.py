"""Per-locus kinship indices, the combined index and the probability.

This is a faithful port of the interactive comparison cell in the original
Colab notebook (`notebooks/original_colab/colab_cells.py`, cell 23). The
formulas are the ones used in the research and are reproduced here exactly,
including the places where they depart from the textbook derivation - see
`FORMULA_NOTES` at the bottom of this module. Nothing here silently
"corrects" the research.

Vocabulary, because the field uses several words for one idea:

    index       the per-locus likelihood ratio for the alleged relationship
    CPI         the combined index: the product across the usable loci
                (for an alleged parent-child pair this is the combined
                paternity index)
    probability the posterior probability of the alleged relationship,
                CPI / (CPI + 1) at a prior of 0.5

An index of 0 at any locus is an *exclusion*: the alleged relationship is
impossible at that locus, so the combined index is 0 and the probability is 0,
however strongly the other loci support it.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

Genotype = Optional[Tuple[str, str]]

# The alleged relationships the index formulas cover, in the order the
# original notebook's dropdown offered them. The en dash in "Parent-Child"
# is deliberate: it is what the Colab used and what the saved reports expect.
PARENT_CHILD = "Parent\u2013Child"
FULL_SIBLINGS = "Full siblings"
HALF_SIBLINGS = "Half siblings"
AVUNCULAR = "Avuncular"

ALLEGED_RELATIONSHIPS = [PARENT_CHILD, FULL_SIBLINGS, HALF_SIBLINGS, AVUNCULAR]

# Maps the dropdown label to the model's class label, so a prediction and an
# alleged relationship can be compared.
RELATIONSHIP_TO_CLASS = {
    PARENT_CHILD: "parent_child",
    FULL_SIBLINGS: "full_sibs",
    HALF_SIBLINGS: "half_sibs",
    AVUNCULAR: "avuncular",
}

# Rows in the frequency table that are per-locus summary statistics rather
# than alleles, and must never be treated as one.
NON_ALLELE_ROWS = {"Hobs", "PI", "PPE", "HWE"}

# The three columns a frequency table must provide.
REQUIRED_COLUMNS = ("Loci", "Allele", "Frequency")

# How far a locus's frequencies may sum from 1 before it is worth saying so.
SUM_TOLERANCE = 0.02

# The name shown on a report when the table shipped with the app is used.
SHIPPED_TABLE_NAME = "Supplied population frequency table"

DEFAULT_FREQUENCY_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "population_frequencies.csv",
)


class AlleleFrequencies:
    """Population allele frequencies, looked up by (locus, allele).

    Lookup follows the original notebook: an exact string match first, so
    that '15' and '15.3' stay distinct, then an exact numeric match so that
    '15' still finds a stored '15.0'. An allele the table does not hold
    returns None, which makes its locus unusable rather than guessed at.
    """

    def __init__(self, frame: pd.DataFrame):
        frame = frame.copy()
        # Published frequency tables often put a blank line between loci.
        # Those rows carry no allele, and a NaN allele with a NaN frequency
        # would otherwise enter the lookup as a real entry.
        frame = frame.dropna(subset=["Loci", "Allele", "Frequency"], how="any")
        frame = frame[frame["Loci"].astype(str).str.strip() != ""]
        frame["Locus"] = frame["Loci"].astype(str).str.strip()
        frame["Allele_str"] = frame["Allele"].astype(str).str.strip()
        frame["Allele_num"] = pd.to_numeric(frame["Allele"], errors="coerce")
        frame["Frequency"] = frame["Frequency"].astype(float)
        frame = frame[~frame["Allele_str"].isin(NON_ALLELE_ROWS)]
        self.frame = frame
        self._exact: Dict[Tuple[str, str], float] = {
            (row.Locus, row.Allele_str): float(row.Frequency)
            for row in frame.itertuples()
        }
        self._numeric: Dict[Tuple[str, float], List[float]] = {}
        for row in frame.itertuples():
            if pd.notna(row.Allele_num):
                key = (row.Locus, float(row.Allele_num))
                self._numeric.setdefault(key, []).append(float(row.Frequency))

    @classmethod
    def from_csv(cls, path: str = DEFAULT_FREQUENCY_FILE) -> "AlleleFrequencies":
        return cls(pd.read_csv(path))

    @property
    def loci(self) -> List[str]:
        return sorted(self._exact_loci())

    def _exact_loci(self) -> Iterable[str]:
        return {locus for locus, _ in self._exact}

    def get(self, locus: str, allele: Optional[str]) -> Optional[float]:
        if allele is None:
            return None
        locus = str(locus).strip()
        allele = str(allele).strip()
        if allele == "":
            return None

        value = self._exact.get((locus, allele))
        if value is not None:
            return value

        try:
            target = float(allele)
        except ValueError:
            return None

        matches = self._numeric.get((locus, target))
        # An ambiguous numeric match is treated as missing, exactly as the
        # original did: two rows for one number means the table is unclear
        # and a guess would be invented evidence.
        if matches is not None and len(matches) == 1:
            return matches[0]
        return None

    def covers(self, locus: str) -> bool:
        return any(key[0] == str(locus).strip() for key in self._exact)


# --------------------------------------------------------------------------
# Genotype helpers
# --------------------------------------------------------------------------

def normalize_genotype(allele_a, allele_b) -> Genotype:
    """Sorted pair of allele strings, or None when either allele is missing.

    A locus needs both alleles of both people to be comparable, so a half
    typed locus is dropped rather than half used.
    """
    a = _clean(allele_a)
    b = _clean(allele_b)
    if a is None or b is None:
        return None
    return tuple(sorted([a, b], key=_allele_sort_key))  # type: ignore[return-value]


def _allele_sort_key(allele: str):
    """Order alleles by repeat number, not alphabetically.

    Sorting '6' and '11' as text puts 6 after 11, which is wrong on a
    report and makes two identical genotypes look different depending on
    which allele was typed first. Anything non-numeric sorts after the
    numbers, by its own text.
    """
    try:
        return (0, float(allele), "")
    except ValueError:
        return (1, 0.0, allele)


def _clean(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return None
    # A float that is really an integer ('13.0') is written as the integer,
    # so it matches a frequency table that stores '13'.
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return str(int(number))
    return text


def shared_alleles(gen1: Genotype, gen2: Genotype) -> set:
    if gen1 is None or gen2 is None:
        return set()
    return set(gen1) & set(gen2)


def is_homozygous(gen: Genotype) -> bool:
    return gen is not None and gen[0] == gen[1]


# --------------------------------------------------------------------------
# Per-locus indices
# --------------------------------------------------------------------------
# Each returns the index for one locus, or None when it cannot be computed
# because an allele is absent from the frequency table. 0.0 means exclusion.

def index_parent_child(locus: str, gen1: Genotype, gen2: Genotype,
                       freqs: AlleleFrequencies) -> Optional[float]:
    """Duo parent-child index, no mutation model.

        no shared allele         -> 0        (exclusion)
        P vs P   (same homozygote)  -> 1 / p
        P vs PQ  (shared P)         -> 1 / (2p)
        PQ vs PQ (same alleles)     -> (p + q + 2pq) / (4pq)
        PQ vs PR (one shared)       -> 1 / (4p)
    """
    if gen1 is None or gen2 is None:
        return None

    shared = shared_alleles(gen1, gen2)
    if not shared:
        return 0.0

    homo1, homo2 = is_homozygous(gen1), is_homozygous(gen2)
    set1, set2 = set(gen1), set(gen2)

    if homo1 and homo2:
        if gen1[0] != gen2[0]:
            return 0.0
        p = freqs.get(locus, gen1[0])
        return None if not p else 1.0 / p

    if not homo1 and not homo2:
        if set1 == set2:
            a, b = sorted(set1)
            p, q = freqs.get(locus, a), freqs.get(locus, b)
            if not p or not q:
                return None
            return (p + q + 2 * p * q) / (4 * p * q)
        if len(shared) == 1:
            p = freqs.get(locus, next(iter(shared)))
            return None if not p else 1.0 / (4.0 * p)
        return 0.0

    if homo1 ^ homo2 and len(shared) == 1:
        p = freqs.get(locus, next(iter(shared)))
        return None if not p else 1.0 / (2.0 * p)

    return 0.0


def index_full_sib(locus: str, gen1: Genotype, gen2: Genotype,
                   freqs: AlleleFrequencies) -> Optional[float]:
    """Full sibship index.

        PQ-PQ (same alleles) -> (1 + p + q + 2pq) / (8pq)
        P-P   (same homozygote) -> (1 + p)^2 / (2p)^2
        P-PQ  (shared P)        -> (1 + p) / (4p)
        PQ-PR (one shared)      -> (1 + 2p) / (8p)
        PQ-RS (no shared)       -> 1/4

    Full siblings are never excluded by a single locus: unlike a parent and
    child they can share nothing at a locus, so the floor is 1/4, not 0.
    """
    if gen1 is None or gen2 is None:
        return None

    shared = shared_alleles(gen1, gen2)
    if not shared:
        return 0.25

    homo1, homo2 = is_homozygous(gen1), is_homozygous(gen2)
    set1, set2 = set(gen1), set(gen2)

    if homo1 and homo2 and gen1[0] == gen2[0]:
        p = freqs.get(locus, gen1[0])
        return None if not p else (1 + p) ** 2 / ((2 * p) ** 2)

    if homo1 ^ homo2 and len(shared) == 1:
        p = freqs.get(locus, next(iter(shared)))
        return None if not p else (1 + p) / (4 * p)

    if not homo1 and not homo2:
        if set1 == set2:
            a, b = sorted(set1)
            p, q = freqs.get(locus, a), freqs.get(locus, b)
            if not p or not q:
                return None
            return (1 + p + q + 2 * p * q) / (8 * p * q)
        if len(shared) == 1:
            p = freqs.get(locus, next(iter(shared)))
            return None if not p else (1 + 2 * p) / (8 * p)
        return 0.25

    return 0.25


def index_half_sib(locus: str, gen1: Genotype, gen2: Genotype,
                   freqs: AlleleFrequencies) -> Optional[float]:
    """Half sibship index: (parent-child index + 1) / 2.

    This is equation (2) of the paper, which gives the avuncular index that
    form. The same expression is the half-sibling index, because the two
    relationships have identical IBD coefficients (k0 = k1 = 1/2, k2 = 0) and
    the per-locus likelihood ratio depends on the genotypes only through those
    coefficients. Two relationships that are indistinguishable in principle
    cannot have different indices.

    The notebook wrote this branch out piecewise instead, and two of its five
    cases disagreed with that identity:

        P-P   (same homozygote)  2p / (1 + p)      should be (1/p + 1) / 2
        PQ-PQ (same heterozygote) (p + q + 4pq) / (8pq)
                                  should be (p + q + 6pq) / (8pq)

    The first is the reciprocal of the right answer and the error is not
    small. At p = 0.2 it returns 0.33 where the correct index is 3.0: a locus
    where both people are homozygous for the same allele is positive evidence
    of a shared parent, and the old formula recorded it as evidence against,
    nine-fold in the wrong direction. Multiplied across 24 loci that is enough
    to turn a true half-sibling pair into an apparent non-relationship.

    Corrected against the paper's own equation. The original expressions are
    kept in FORMULA_NOTES so the change is auditable.
    """
    return index_avuncular(locus, gen1, gen2, freqs)


def index_avuncular(locus: str, gen1: Genotype, gen2: Genotype,
                    freqs: AlleleFrequencies) -> Optional[float]:
    """Avuncular index: (parent-child index + 1) / 2 - the paper's eq. (2).

    The textbook form for a pair sharing one allele IBD half the time
    (k0 = k1 = 1/2), which is also what a half-sibling pair is. `index_half_sib`
    therefore delegates here, and the two are equal at every locus by
    construction rather than by coincidence.
    """
    pc = index_parent_child(locus, gen1, gen2, freqs)
    if pc is None:
        return None
    return (pc + 1.0) / 2.0


INDEX_FUNCTIONS = {
    PARENT_CHILD: index_parent_child,
    FULL_SIBLINGS: index_full_sib,
    HALF_SIBLINGS: index_half_sib,
    AVUNCULAR: index_avuncular,
}


# --------------------------------------------------------------------------
# Combined index across loci
# --------------------------------------------------------------------------

class CombinedIndex:
    """The result of scoring one pair under one alleged relationship."""

    def __init__(self, table: pd.DataFrame, combined: Optional[float],
                 probability: Optional[float], used_loci: int,
                 skipped_loci: int, exclusions: List[str],
                 relationship: str, prior: float):
        self.table = table
        self.combined = combined
        self.probability = probability
        self.used_loci = used_loci
        self.skipped_loci = skipped_loci
        self.exclusions = exclusions
        self.relationship = relationship
        self.prior = prior

    @property
    def is_exclusion(self) -> bool:
        return bool(self.exclusions)

    @property
    def log10_combined(self) -> Optional[float]:
        if self.combined is None or self.combined <= 0:
            return None
        return math.log10(self.combined)

    def __repr__(self) -> str:
        return ("CombinedIndex(%s, combined=%r, probability=%r, loci=%d)"
                % (self.relationship, self.combined, self.probability,
                   self.used_loci))


def combined_index(genotypes: Dict[str, Tuple[Genotype, Genotype]],
                   relationship: str,
                   freqs: AlleleFrequencies,
                   loci: Optional[Sequence[str]] = None,
                   prior: float = 0.5) -> CombinedIndex:
    """Score every locus, then combine.

    `genotypes` maps a locus to (person 1 genotype, person 2 genotype).
    A locus is skipped when either genotype is incomplete, or when an allele
    is absent from the frequency table - its index is unknown, and treating
    unknown as neutral would quietly invent evidence.
    """
    if relationship not in INDEX_FUNCTIONS:
        raise ValueError("Unknown alleged relationship: %r" % (relationship,))
    index_fn = INDEX_FUNCTIONS[relationship]
    order = list(loci) if loci is not None else list(genotypes)

    rows = []
    product = 1.0
    used = 0
    skipped = 0
    exclusions: List[str] = []

    for locus in order:
        gen1, gen2 = genotypes.get(locus, (None, None))
        value = index_fn(locus, gen1, gen2, freqs) if (
            gen1 is not None and gen2 is not None) else None

        if value is None:
            skipped += 1
            status = "not typed" if (gen1 is None or gen2 is None) else "no frequency"
        else:
            used += 1
            product *= value
            status = "exclusion" if value == 0.0 else "used"
            if value == 0.0:
                exclusions.append(locus)

        rows.append({
            "Locus": locus,
            "P1": _format_genotype(gen1),
            "P2": _format_genotype(gen2),
            "Index": value,
            "Status": status,
        })

    table = pd.DataFrame(rows, columns=["Locus", "P1", "P2", "Index", "Status"])

    if used == 0:
        return CombinedIndex(table, None, None, 0, skipped, exclusions,
                             relationship, prior)

    combined = 0.0 if exclusions else product
    return CombinedIndex(table, combined,
                         probability_of_relationship(combined, prior),
                         used, skipped, exclusions, relationship, prior)


def probability_of_relationship(combined: Optional[float],
                                prior: float = 0.5) -> Optional[float]:
    """Posterior probability from a combined index.

    At the conventional prior of 0.5 this is CPI / (CPI + 1). The prior is
    a choice, not a result: it is reported alongside the number so the
    reader can see what was assumed.
    """
    if combined is None:
        return None
    if combined == 0:
        return 0.0
    if not 0 < prior < 1:
        raise ValueError("Prior must be between 0 and 1, got %r" % (prior,))
    odds = prior / (1 - prior)
    posterior_odds = combined * odds
    if math.isinf(posterior_odds):
        return 1.0
    return posterior_odds / (posterior_odds + 1.0)


def format_probability(probability: Optional[float], minimum: int = 4,
                       cap: int = 12) -> str:
    """Render a posterior probability without ever rounding it to 100%.

    A combined index of 10^14 gives a probability that is not 1 but is
    indistinguishable from it at four decimal places. Printing "100%" would
    state certainty the arithmetic does not support, so the number of
    decimals grows with the evidence instead.
    """
    if probability is None:
        return "-"
    if probability <= 0:
        return "0%"
    bound = "> " + ("%." + str(cap) + "f%%") % (100 * (1 - 10.0 ** -(cap + 2)))
    remainder = 1.0 - probability
    if remainder <= 0:
        # Beyond double precision: state a bound rather than printing 100%.
        return bound
    decimals = max(minimum, int(math.ceil(-math.log10(remainder))) + 1)
    decimals = min(decimals, cap)
    text = ("%." + str(decimals) + "f") % (100 * probability)
    # Rounding at the cap can still reach 100. Fall back to a bound rather
    # than print a certainty the evidence does not support.
    if float(text) >= 100.0:
        return bound
    return text + "%"


def _format_genotype(gen: Genotype) -> str:
    return "" if gen is None else "%s, %s" % gen


def genotypes_from_frame(frame: pd.DataFrame, loci: Sequence[str],
                         p1_a: str = "P1 A", p1_b: str = "P1 B",
                         p2_a: str = "P2 A", p2_b: str = "P2 B",
                         locus_column: str = "Locus",
                         ) -> Dict[str, Tuple[Genotype, Genotype]]:
    """Turn an edited allele grid into the mapping `combined_index` wants."""
    lookup = {str(row[locus_column]).strip(): row for _, row in frame.iterrows()}
    out: Dict[str, Tuple[Genotype, Genotype]] = {}
    for locus in loci:
        row = lookup.get(locus)
        if row is None:
            out[locus] = (None, None)
            continue
        out[locus] = (normalize_genotype(row.get(p1_a), row.get(p1_b)),
                      normalize_genotype(row.get(p2_a), row.get(p2_b)))
    return out


# --------------------------------------------------------------------------
# Notes on the formulas
# --------------------------------------------------------------------------

FORMULA_NOTES = """\
One formula above has been corrected against the paper; one is still as the
notebook wrote it. Both are recorded here so neither is a silent change.

CORRECTED - half siblings

  The notebook wrote this index out piecewise, and two of its five cases
  disagreed with equation (2) of the paper, AI = (PI + 1) / 2:

      P-P (same homozygote)
          notebook   2p / (1 + p)
          eq. (2)    (1 + p) / (2p)       - the reciprocal

      PQ-PQ (same alleles)
          notebook   (p + q + 4pq) / (8pq)
          eq. (2)    (p + q + 6pq) / (8pq)

  Equation (2) gives the avuncular index, and the same expression is the
  half-sibling index: the two relationships have identical IBD coefficients
  (k0 = k1 = 1/2, k2 = 0), and a per-locus likelihood ratio depends on the
  genotypes only through those coefficients. Two relationships that cannot
  be told apart in principle cannot carry different indices.

  The P-P case was not a rounding difference. At p = 0.2 the notebook's
  formula returns 0.33 where the correct index is 3.0 - a locus where both
  people are homozygous for the same allele is positive evidence of a shared
  parent, and it was being scored as evidence against, nine-fold in the wrong
  direction. Across 24 loci that is enough to turn a true half-sibling pair
  into an apparent non-relationship.

  index_half_sib now delegates to index_avuncular, so the two agree by
  construction rather than by coincidence.

STILL AS THE NOTEBOOK WROTE IT - full siblings, PQ-PQ (same alleles)

      notebook   (1 + p + q + 2pq) / (8pq)
      derivation (1 + p + q + 4pq) / (8pq)

  The paper states only that the full-sibship index "follows the same
  piecewise structure ... with sibship-specific coefficients" and prints no
  expression, so unlike the half-sibling case there is no published equation
  to check this against. It is left as the research wrote it and pinned by a
  test, pending a decision.
"""


def inspect_frequency_table(frame: pd.DataFrame,
                            loci: Optional[Sequence[str]] = None
                            ) -> Tuple[List[str], List[str]]:
    """Check a frequency table before it is used to score anything.

    Returns (errors, warnings). An error means the table cannot be used at
    all; a warning means it can, but the reader should know something about
    it. Nothing here silently repairs the data - a frequency table that is
    quietly patched produces indices nobody can reproduce.
    """
    errors: List[str] = []
    warnings: List[str] = []

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        errors.append(
            "The file needs the columns %s. Missing: %s."
            % (", ".join(REQUIRED_COLUMNS), ", ".join(missing)))
        return errors, warnings

    clean = frame.dropna(subset=list(REQUIRED_COLUMNS), how="any").copy()
    clean["Loci"] = clean["Loci"].astype(str).str.strip()
    clean["Allele"] = clean["Allele"].astype(str).str.strip()
    clean = clean[(clean["Loci"] != "") & (clean["Allele"] != "")]
    clean = clean[~clean["Allele"].isin(NON_ALLELE_ROWS)]

    if clean.empty:
        errors.append("No usable rows: every row was blank or incomplete.")
        return errors, warnings

    numeric = pd.to_numeric(clean["Frequency"], errors="coerce")
    unreadable = int(numeric.isna().sum())
    if unreadable:
        errors.append("%d row(s) have a frequency that is not a number."
                      % unreadable)
        return errors, warnings

    if (numeric <= 0).any():
        errors.append(
            "%d row(s) have a frequency of zero or less. An allele with a "
            "frequency of zero makes its locus impossible to score."
            % int((numeric <= 0).sum()))
    if (numeric > 1).any():
        errors.append("%d row(s) have a frequency above 1."
                      % int((numeric > 1).sum()))
    if errors:
        return errors, warnings

    clean["Frequency"] = numeric
    duplicated = clean.duplicated(subset=["Loci", "Allele"], keep=False)
    if duplicated.any():
        pairs = clean[duplicated][["Loci", "Allele"]].drop_duplicates()
        warnings.append(
            "%d allele(s) appear more than once and will be treated as "
            "ambiguous, so their locus is skipped: %s."
            % (len(pairs), ", ".join("%s %s" % (r.Loci, r.Allele)
                                     for r in pairs.head(5).itertuples())))

    sums = clean.groupby("Loci")["Frequency"].sum()
    off = sums[(sums - 1).abs() > SUM_TOLERANCE]
    if len(off):
        worst = off.reindex((off - 1).abs().sort_values(ascending=False).index)
        warnings.append(
            "%d locus/loci have frequencies that do not sum to 1, which "
            "biases every index computed from them: %s."
            % (len(off), ", ".join("%s %.3f" % (locus, value)
                                   for locus, value in worst.head(5).items())))

    if loci:
        uncovered = [locus for locus in loci if locus not in set(clean["Loci"])]
        if uncovered:
            warnings.append(
                "%d of the %d loci on the panel are absent and will be "
                "skipped: %s."
                % (len(uncovered), len(loci), ", ".join(uncovered)))

    return errors, warnings
