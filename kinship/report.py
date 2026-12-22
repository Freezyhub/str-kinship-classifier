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

import datetime as _dt
import html
from typing import Dict, List, Optional

import pandas as pd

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
    """Label/value pairs for the interpretation box."""
    long_name, short = index_name(result.relationship)
    rows = [
        ("Alleged relationship", result.relationship),
        ("%s (%s)" % (long_name, short),
         "-" if result.combined is None else "%.6g" % result.combined),
        ("Probability of relatedness", P.format_probability(result.probability)),
        ("Loci evaluated", "%d of %d"
         % (result.used_loci, result.used_loci + result.skipped_loci)),
        ("Prior probability", "%.2f" % result.prior),
    ]
    if prediction is not None:
        rows.append(("Model prediction", prediction["label_display"]))
        rows.append(("Model confidence", "%.1f%%" % (100 * prediction["confidence"])))
    return rows


def locus_rows(result: P.CombinedIndex) -> pd.DataFrame:
    """The per-locus table: allele calls, then the index on the right."""
    frame = result.table.copy()
    frame["Index"] = [
        "" if status == "not typed" else
        ("NA" if value is None or pd.isna(value) else "%.4f" % value)
        for value, status in zip(frame["Index"], frame["Status"])
    ]
    frame = frame.rename(columns={"P1": "Person 1", "P2": "Person 2"})
    return frame[["Locus", "Person 1", "Person 2", "Index"]]


def render_html(result: P.CombinedIndex,
                case: Optional[Dict] = None,
                prediction: Optional[Dict] = None,
                report_date: Optional[_dt.date] = None) -> str:
    """The whole report as one self-contained block of HTML."""
    case = case or {}
    report_date = report_date or _dt.date.today()
    long_name, short = index_name(result.relationship)

    def esc(value) -> str:
        return html.escape(str(value)) if value not in (None, "") else "&mdash;"

    header_cells = "".join(
        "<div class='party'><div class='party-role'>%s</div>"
        "<div class='party-name'>%s</div></div>" % (role, esc(name))
        for role, name in (
            ("Person 1", case.get("person1")),
            ("Person 2", case.get("person2")),
        )
    )

    rows = "".join(
        "<tr><td class='locus'>%s</td><td>%s</td><td>%s</td>"
        "<td class='idx'>%s</td></tr>"
        % (esc(r["Locus"]), esc(r["Person 1"]), esc(r["Person 2"]),
           html.escape(r["Index"]) if r["Index"] else "")
        for _, r in locus_rows(result).iterrows()
    )

    summary = "".join(
        "<tr><th>%s</th><td>%s</td></tr>" % (html.escape(label), html.escape(value))
        for label, value in summary_rows(result, prediction)
    )

    paragraphs = "".join("<p>%s</p>" % text for text in interpretation(result))

    verdict_class = "excluded" if result.is_exclusion else (
        "supported" if (result.combined or 0) > 1 else "neutral")

    return TEMPLATE % {
        "date": report_date.strftime("%d %B %Y"),
        "case_number": esc(case.get("number")),
        "parties": header_cells,
        "rows": rows,
        "summary": summary,
        "paragraphs": paragraphs,
        "index_label": html.escape("%s (%s)" % (long_name, short)),
        "index_value": "&mdash;" if result.combined is None else "%.6g" % result.combined,
        "probability": html.escape(P.format_probability(result.probability, cap=4)),
        "verdict": verdict_class,
    }


TEMPLATE = """
<div class="report">
  <div class="report-head">
    <div>
      <div class="report-title">DNA Relationship Analysis</div>
      <div class="report-sub">Research prototype &middot; simulated data</div>
    </div>
    <div class="report-meta">
      <div>Report date: %(date)s</div>
      <div>Case: %(case_number)s</div>
    </div>
  </div>

  <div class="parties">%(parties)s</div>

  <table class="loci">
    <thead>
      <tr><th>Locus</th><th>Person 1</th><th>Person 2</th><th class="idx">Index</th></tr>
    </thead>
    <tbody>%(rows)s</tbody>
  </table>

  <div class="headline %(verdict)s">
    <div><span class="headline-label">%(index_label)s</span>
         <span class="headline-value">%(index_value)s</span></div>
    <div><span class="headline-label">Probability of relatedness</span>
         <span class="headline-value">%(probability)s</span></div>
  </div>

  <div class="interpretation">
    <div class="section-title">Interpretation</div>
    %(paragraphs)s
  </div>

  <table class="summary">%(summary)s</table>

  <div class="disclaimer">
    <strong>Not a casework report.</strong> This analysis was produced by a
    research prototype using simulated profiles and a population frequency
    table supplied for study. It is not issued by an accredited laboratory,
    has not been validated for forensic or legal use, and must not be relied
    upon for any decision about a real relationship.
  </div>
</div>
"""

STYLE = """
<style>
.report { background:#fff; color:#15202b; border:1px solid #d8dee6;
  border-radius:6px; padding:28px 32px; font-family:Georgia,'Times New Roman',serif;
  max-width:860px; margin:0 auto; }
/* A report is read as a document, so it keeps a page-like measure rather
   than stretching to whatever width the browser happens to be. */
.report-head { display:flex; justify-content:space-between; align-items:flex-start;
  border-bottom:2px solid #15202b; padding-bottom:12px; margin-bottom:18px; }
.report-title { font-size:1.55rem; font-weight:700; letter-spacing:.01em; }
.report-sub { font-size:.78rem; color:#6b7785; text-transform:uppercase;
  letter-spacing:.09em; margin-top:4px; }
.report-meta { font-size:.82rem; color:#44505e; text-align:right; line-height:1.6; }
.parties { display:flex; gap:14px; margin-bottom:20px; }
.party { flex:1; border:1px solid #d8dee6; border-radius:4px; padding:10px 12px; }
.party-role { font-size:.7rem; text-transform:uppercase; letter-spacing:.09em;
  color:#6b7785; }
.party-name { font-size:1rem; font-weight:600; margin-top:3px; }
table.loci { width:100%; border-collapse:collapse; font-size:.86rem;
  font-family:'Segoe UI',system-ui,sans-serif; }
table.loci th { text-align:left; border-bottom:1.5px solid #15202b; padding:7px 10px;
  font-size:.72rem; text-transform:uppercase; letter-spacing:.07em; color:#44505e; }
table.loci td { padding:6px 10px; border-bottom:1px solid #eef1f4; }
table.loci td.locus { font-weight:600; }
table.loci th.idx, table.loci td.idx { text-align:right; font-variant-numeric:tabular-nums; }
.headline { display:flex; gap:32px; flex-wrap:wrap; margin:22px 0 4px; padding:14px 18px;
  border-radius:5px; background:#f4f7fa; border-left:4px solid #1f6fb2; }
.headline.excluded { background:#fdf3f3; border-left-color:#b23b3b; }
.headline.neutral { background:#fdf9f0; border-left-color:#f2a900; }
.headline-label { display:block; font-size:.7rem; text-transform:uppercase;
  letter-spacing:.08em; color:#6b7785; font-family:'Segoe UI',system-ui,sans-serif; }
.headline-value { font-size:1.35rem; font-weight:700; font-variant-numeric:tabular-nums; }
.section-title { font-size:.72rem; text-transform:uppercase; letter-spacing:.09em;
  color:#6b7785; margin:22px 0 8px; font-family:'Segoe UI',system-ui,sans-serif; }
.interpretation p { margin:0 0 10px; line-height:1.62; font-size:.93rem; }
table.summary { width:100%; border-collapse:collapse; margin-top:14px;
  font-size:.85rem; font-family:'Segoe UI',system-ui,sans-serif; }
table.summary th { text-align:left; font-weight:500; color:#44505e; width:40%;
  padding:5px 10px; border-bottom:1px solid #eef1f4; }
table.summary td { padding:5px 10px; border-bottom:1px solid #eef1f4;
  font-weight:600; font-variant-numeric:tabular-nums; }
.disclaimer { margin-top:22px; padding:12px 14px; background:#fbfbfc;
  border:1px solid #e4e8ed; border-radius:4px; font-size:.8rem; line-height:1.55;
  color:#44505e; font-family:'Segoe UI',system-ui,sans-serif; }
</style>
"""


def standalone_document(result: P.CombinedIndex, case=None, prediction=None,
                        report_date=None) -> str:
    """The report as a complete HTML file, for download or printing."""
    body = render_html(result, case, prediction, report_date)
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<title>DNA Relationship Analysis</title>%s"
            "<style>body{background:#eef1f4;margin:0;padding:28px;}"
            "@media print{body{background:#fff;padding:0;}"
            ".report{border:none;padding:0;}}</style></head>"
            "<body>%s</body></html>" % (STYLE, body))
