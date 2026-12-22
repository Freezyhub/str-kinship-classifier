"""Builds a one-page relationship report from a combined index result.

The layout follows the shape of a commercial DNA relationship report: a
case header, one row per locus with the allele calls and that locus's
index on the right, then an interpretation carrying the combined index,
the probability of relatedness, and the odds statement.

The wording is deliberately close to the convention used by accredited
laboratories, because those sentences are precise about what the number
means. What is *not* borrowed is any claim of accreditation, and every
report carries the simulated-data and not-for-casework notice. This is a
research prototype that produces a report-shaped summary, not a report.
"""

from __future__ import annotations

import html
from typing import Dict, List, Optional

import pandas as pd

from . import conclusions as C
from . import paternity as P

# A parent-child index is conventionally called a paternity index; the same
# arithmetic applied to any other relationship is a relatedness index.
INDEX_NAMES = {
    P.PARENT_CHILD: ("Combined Paternity Index", "CPI"),
}
DEFAULT_INDEX_NAME = ("Combined Relatedness Index", "CRI")

# How the alleged relationship is described in the interpretation text.
PARTY_WORDS = {
    P.PARENT_CHILD: ("alleged parent", "child"),
    P.FULL_SIBLINGS: ("alleged full sibling", "tested individual"),
    P.HALF_SIBLINGS: ("alleged half sibling", "tested individual"),
    P.AVUNCULAR: ("alleged aunt or uncle", "tested individual"),
}


def index_name(relationship: str) -> tuple:
    return INDEX_NAMES.get(relationship, DEFAULT_INDEX_NAME)


def interpretation(result: P.CombinedIndex) -> List[str]:
    """The paragraphs of the interpretation, in order.

    Every number stated here comes from `result`; nothing is rounded into a
    stronger claim than the arithmetic supports.
    """
    long_name, _ = index_name(result.relationship)
    alleged, tested = PARTY_WORDS.get(
        result.relationship, ("alleged relative", "tested individual"))

    if result.combined is None:
        return [
            "No locus could be evaluated. Both alleles of both individuals "
            "are required at a locus, and each allele must appear in the "
            "population frequency table in use.",
        ]

    if result.is_exclusion:
        loci = ", ".join(result.exclusions)
        return [
            "The %s is <strong>excluded</strong> as the biological relative "
            "of the %s. The DNA profiles are incompatible with the alleged "
            "relationship at %d of the %d loci evaluated: %s."
            % (alleged, tested, len(result.exclusions), result.used_loci, loci),
            "An incompatibility at even one locus is conclusive for this "
            "relationship, so the %s is 0 and the probability of relatedness "
            "is 0%%, whatever support the remaining loci show."
            % long_name.lower(),
        ]

    probability = result.probability or 0.0
    first = (
        "The DNA from the %s was compared to the %s. Based on testing results "
        "obtained from the analyses of the DNA loci listed, the probability of "
        "relatedness is <strong>%s</strong>."
        % (alleged, tested, P.format_probability(probability, minimum=1, cap=4))
    )

    if result.combined > 1:
        second = (
            "The likelihood that the %s is the biological relative of the %s "
            "is %s to 1." % (alleged, tested, _odds(result.combined))
        )
    elif result.combined < 1:
        second = (
            "The likelihood that the %s is <strong>not</strong> the biological "
            "relative of the %s is %s to 1."
            % (alleged, tested, _odds(1.0 / result.combined))
        )
    else:
        second = (
            "The DNA evidence is exactly neutral: it is equally likely under "
            "the alleged relationship and under unrelatedness."
        )

    third = (
        "This probability of relatedness was calculated by comparing to "
        "untested, unrelated, random individuals of the population (assumes "
        "prior probability equals %.2f)." % result.prior
    )

    paragraphs = [first, second, third]

    if result.skipped_loci:
        paragraphs.append(
            "%d of the %d loci on the panel could not be evaluated and were "
            "excluded from the calculation."
            % (result.skipped_loci, result.skipped_loci + result.used_loci)
        )

    if result.relationship in (P.HALF_SIBLINGS, P.AVUNCULAR):
        paragraphs.append(
            "Half-sibling and avuncular relationships share identical IBD "
            "coefficients and cannot be distinguished from one another using "
            "unlinked autosomal STR markers. A result supporting one supports "
            "the other equally."
        )

    return paragraphs


def _odds(value: float) -> str:
    """Odds rendered the way a report states them: 1.49, 312, 4.1e+06."""
    if value >= 1e6:
        return "%.2e" % value
    if value >= 100:
        return "{:,.0f}".format(value)
    return "%.2f" % value


def summary_rows(result: P.CombinedIndex,
                 prediction: Optional[Dict] = None) -> List[tuple]:
    """Label/value pairs for the model table.

    This table deliberately holds nothing that the locus table above
    already states. The combined index, the probability, the alleged
    relationship and the loci count are printed once, where they were
    computed; repeating them here would invite the two copies to disagree
    after an edit.
    """
    if prediction is None:
        return []

    rows = [
        ("Predicted relationship", prediction["label_display"]),
        ("Model confidence for this pair",
         "%.1f%%" % (100 * prediction["confidence"])),
    ]

    metrics = prediction.get("metrics")
    if metrics:
        rows.append((
            "Accuracy when predicting this relationship",
            "%.1f%% on the held-out test set" % (100 * metrics["precision"]),
        ))
    return rows


def locus_rows(result: P.CombinedIndex) -> pd.DataFrame:
    """The per-locus table: each allele in its own cell, index on the right.

    A commercial report prints the two allele calls side by side in their
    own columns rather than as "13, 15" in one cell, because an analyst
    reads down a column to compare a locus between two people.
    """
    rows = []
    for _, row in result.table.iterrows():
        value, status = row["Index"], row["Status"]
        if status == "not typed":
            index_text = ""
        elif value is None or pd.isna(value):
            index_text = "NA"
        else:
            index_text = "%.4f" % value

        a1, a2 = _alleles(row["P1"])
        b1, b2 = _alleles(row["P2"])
        rows.append({
            "Locus": row["Locus"],
            "P1 Allele 1": a1, "P1 Allele 2": a2,
            "P2 Allele 1": b1, "P2 Allele 2": b2,
            "Index": index_text,
        })
    return pd.DataFrame(rows, columns=[
        "Locus", "P1 Allele 1", "P1 Allele 2", "P2 Allele 1", "P2 Allele 2",
        "Index"])


def _alleles(text: str) -> tuple:
    """Split a stored "13, 15" genotype back into its two allele calls."""
    if not text:
        return "", ""
    parts = [part.strip() for part in str(text).split(",")]
    if len(parts) == 1:
        return parts[0], parts[0]
    return parts[0], parts[1]


def render_html(result: P.CombinedIndex,
                case: Optional[Dict] = None,
                prediction: Optional[Dict] = None) -> str:
    """The whole report as one self-contained block of HTML."""
    case = case or {}
    long_name, short = index_name(result.relationship)

    def esc(value) -> str:
        return html.escape(str(value)) if value not in (None, "") else "&mdash;"

    rows = "".join(
        "<tr><td class='locus'>%s</td><td>%s</td><td>%s</td>"
        "<td>%s</td><td>%s</td><td class='idx'>%s</td></tr>"
        % (esc(r["Locus"]),
           html.escape(r["P1 Allele 1"]), html.escape(r["P1 Allele 2"]),
           html.escape(r["P2 Allele 1"]), html.escape(r["P2 Allele 2"]),
           html.escape(r["Index"]))
        for _, r in locus_rows(result).iterrows()
    )

    # The combined index and the probability close the same table they were
    # computed from, rather than floating beside it as separate panels.
    index_value = ("&mdash;" if result.combined is None
                   else html.escape("%.6g" % result.combined))
    totals = (
        "<tr class='total'><td colspan='5'>%s</td><td class='idx'>%s</td></tr>"
        "<tr class='total'><td colspan='5'>Probability of relatedness</td>"
        "<td class='idx'>%s</td></tr>"
        % (html.escape("%s (%s)" % (long_name, short)), index_value,
           html.escape(P.format_probability(result.probability, cap=4)))
    )

    summary = "".join(
        "<tr><th>%s</th><td>%s</td></tr>" % (html.escape(label), html.escape(value))
        for label, value in summary_rows(result, prediction)
    )

    # The research wrote its own conclusion wording, one template per
    # (relationship, decision) pair. Use it where it exists so the report reads
    # as the study's own, and fall back to the computed wording where the
    # research wrote no template - which it did not for an inconclusive
    # parent-child hypothesis.
    drafted = None
    if prediction:
        metrics = prediction.get("metrics") or {}
        drafted = C.render(
            result,
            accuracy=metrics.get("precision"),
            predicted=prediction.get("label_display") or prediction.get("label"),
            features=prediction.get("features"),
        )
    if drafted:
        paragraphs = "".join("<p>%s</p>" % html.escape(line)
                             for line in drafted.split("\n") if line.strip())
    else:
        paragraphs = "".join("<p>%s</p>" % text for text in interpretation(result))

    summary_table = ("<div class='section-title'>Machine learning model</div>"
                     "<table class='summary'>%s</table>" % summary) if summary else ""

    return TEMPLATE % {
        "person1": esc(case.get("person1")),
        "person2": esc(case.get("person2")),
        "relationship": html.escape(result.relationship),
        # Which population the allele frequencies came from changes every
        # index on the page, so the report names it rather than leaving the
        # reader to assume.
        "population": esc(case.get("population") or P.SHIPPED_TABLE_NAME),
        "rows": rows,
        "totals": totals,
        "summary": summary_table,
        "paragraphs": paragraphs,
        "verdict": "excluded" if result.is_exclusion else "included",
    }


TEMPLATE = """
<div class="report %(verdict)s">
  <div class="report-head">
    <div class="report-title">DNA Relationship Analysis</div>
  </div>

  <table class="case">
    <tr>
      <th>Person 1</th><th>Person 2</th><th>Alleged relationship</th>
      <th>Population data</th>
    </tr>
    <tr>
      <td>%(person1)s</td><td>%(person2)s</td><td>%(relationship)s</td>
      <td>%(population)s</td>
    </tr>
  </table>

  <table class="loci">
    <thead>
      <tr>
        <th rowspan="2" class="locus-head">Locus</th>
        <th colspan="2">Person 1 &middot; allele sizes</th>
        <th colspan="2">Person 2 &middot; allele sizes</th>
        <th rowspan="2" class="idx">Index</th>
      </tr>
      <tr>
        <th class="sub">Allele 1</th><th class="sub">Allele 2</th>
        <th class="sub">Allele 1</th><th class="sub">Allele 2</th>
      </tr>
    </thead>
    <tbody>%(rows)s</tbody>
    <tfoot>%(totals)s</tfoot>
  </table>

  <div class="section-title">Interpretation</div>
  <div class="interpretation">%(paragraphs)s</div>

  %(summary)s

  <div class="disclaimer">
    <strong>Not a casework report.</strong> This analysis was produced by a
    research prototype using simulated profiles and a population frequency
    table supplied for study. It is not issued by an accredited laboratory,
    has not been validated for forensic or legal use, and must not be relied
    upon for any decision about a real relationship. The conclusion below is
    one of the study's fixed templates, selected from the computed index;
    in the original research that selection is made by a fine-tuned SciBERT
    classifier, which is accurate to 93.0%%.
  </div>
</div>
"""

STYLE = """
<style>
.report { background:#fff; color:#15202b; border:1px solid #9aa5b1;
  padding:26px 30px; font-family:Georgia,'Times New Roman',serif;
  max-width:880px; margin:0 auto; }
/* A report is read as a document, so it keeps a page-like measure rather
   than stretching to whatever width the browser happens to be. */
.report-head { border-bottom:2px solid #15202b; padding-bottom:12px;
  margin-bottom:16px; text-align:center; }
.report-title { font-size:1.6rem; font-weight:700; letter-spacing:.01em; }
.report-sub { font-size:.72rem; color:#6b7785; text-transform:uppercase;
  letter-spacing:.1em; margin-top:4px; }
.report-meta { font-size:.82rem; color:#15202b; text-align:right; line-height:1.7; }
.report-meta span { color:#6b7785; text-transform:uppercase; font-size:.68rem;
  letter-spacing:.08em; margin-right:6px; }

.report table { width:100%; border-collapse:collapse;
  font-family:'Segoe UI',system-ui,sans-serif; }
.report table th, .report table td { border:1px solid #9aa5b1; padding:6px 9px; }

table.case { margin-bottom:16px; font-size:.86rem; }
table.case th { background:#eef1f4; text-align:left; font-size:.68rem;
  text-transform:uppercase; letter-spacing:.08em; color:#44505e; font-weight:600; }
table.case td { font-weight:600; }

table.loci { font-size:.84rem; }
table.loci thead th { background:#eef1f4; text-align:center; font-size:.68rem;
  text-transform:uppercase; letter-spacing:.07em; color:#44505e; font-weight:600; }
table.loci thead th.locus-head, table.loci thead th.idx { vertical-align:middle; }
table.loci thead th.sub { font-size:.64rem; font-weight:500; }
table.loci td { text-align:center; font-variant-numeric:tabular-nums; }
table.loci td.locus { text-align:left; font-weight:600; }
table.loci td.idx { text-align:right; }
table.loci tbody tr:nth-child(even) td { background:#fafbfc; }
table.loci tfoot td { background:#eef1f4; font-weight:700; font-size:.88rem; }
table.loci tfoot td:first-child { text-align:right; text-transform:uppercase;
  font-size:.7rem; letter-spacing:.07em; color:#44505e; }
.report.excluded table.loci tfoot td { background:#fbeceb; }

.section-title { font-size:.68rem; text-transform:uppercase; letter-spacing:.1em;
  color:#44505e; margin:20px 0 7px; font-family:'Segoe UI',system-ui,sans-serif;
  font-weight:600; }
.interpretation { border:1px solid #9aa5b1; padding:14px 16px; }
.interpretation p { margin:0 0 10px; line-height:1.6; font-size:.92rem; }
.interpretation p:last-child { margin-bottom:0; }

table.summary { margin-top:16px; font-size:.84rem; }
table.summary th { text-align:left; font-weight:500; color:#44505e; width:42%;
  background:#fafbfc; }
table.summary td { font-weight:600; font-variant-numeric:tabular-nums; }

.disclaimer { margin-top:18px; padding:11px 14px; background:#fafbfc;
  border:1px solid #9aa5b1; font-size:.78rem; line-height:1.55;
  color:#44505e; font-family:'Segoe UI',system-ui,sans-serif; }
</style>
"""


def standalone_document(result: P.CombinedIndex, case=None,
                        prediction=None) -> str:
    """The report as a complete HTML file, for download or printing."""
    body = render_html(result, case, prediction)
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<title>DNA Relationship Analysis</title>%s"
            "<style>body{background:#eef1f4;margin:0;padding:28px;}"
            "@media print{body{background:#fff;padding:0;}"
            ".report{border:none;padding:0;max-width:none;}}</style></head>"
            "<body>%s</body></html>" % (STYLE, body))
