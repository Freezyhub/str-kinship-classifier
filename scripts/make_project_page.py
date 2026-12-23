"""Write the project page: the whole study as one static HTML file.

This is the page the portfolio card opens. It exists because the card is a
summary, and a summary that leads nowhere is a poster. Everything the
Streamlit research page shows, a reader can read here without installing
anything or waiting for a container to wake up.

Nothing here is retyped. Every heading, figure, table and paragraph comes
from kinship.research, which is also what the Streamlit page renders, so the
two cannot drift. The layouts differ, which is proper: one is a set of tabs
in an app, the other is a page you scroll.

    python scripts/make_project_page.py

Writes docs/project/index.html and docs/project/figures/.
"""
from __future__ import annotations

import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kinship import research as RS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
OUT_DIR = os.path.join(DOCS, "project")

REPO_URL = "https://github.com/Freezyhub/str-kinship-classifier"
PORTFOLIO_URL = "https://freezyhub.github.io/projects.html"

DISCLAIMER = (
    "The profiles behind every figure on this page were simulated, not "
    "collected from people. The work is a methods demonstration and has not "
    "been validated for forensic or legal use."
)


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------
def esc(text):
    """HTML-escape. Applied before any markup is added, never after."""
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def inline(text):
    """The small subset of Markdown the narrative actually uses.

    Escaping happens first, so a stray angle bracket in the prose cannot
    become a tag; only the patterns matched below are turned into markup.
    """
    out = esc(text)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"`(.+?)`", r"<code>\1</code>", out)
    return out


def paras(*keys):
    return "\n".join("<p>%s</p>" % inline(RS.NARRATIVE[key]) for key in keys)


def note(text, kind="note"):
    return '<p class="%s">%s</p>' % (kind, inline(text))


def heading(text, level=3):
    return "<h%d>%s</h%d>" % (level, esc(text), level)


# --------------------------------------------------------------------------
# Blocks
# --------------------------------------------------------------------------
def tiles(items):
    cells = "".join(
        '<div class="tile"><b>%s</b><span>%s</span><em>%s</em></div>'
        % (esc(value), esc(label), esc(detail))
        for value, label, detail in items)
    return '<div class="tiles">%s</div>' % cells


def stages(items):
    cells = "".join(
        '<li><h4>%s</h4><p>%s</p></li>' % (esc(name), inline(detail))
        for name, detail in items)
    return '<ol class="stages">%s</ol>' % cells


def funnel(items):
    cells = "".join('<div class="step"><b>%s</b><span>%s</span></div>'
                    % (esc(value), esc(label)) for value, label in items)
    return '<div class="funnel">%s</div>' % cells


def pairs(rows, left, right):
    body = "".join("<tr><th>%s</th><td>%s</td></tr>"
                   % (inline(a), inline(b)) for a, b in rows)
    return ('<table class="pairs"><thead><tr><th>%s</th><th>%s</th></tr>'
            '</thead><tbody>%s</tbody></table>'
            % (esc(left), esc(right), body))


def frame_table(frame, percent_columns=True):
    columns = list(frame.columns)
    head = "".join("<th>%s</th>" % esc(c) for c in columns)
    rows = []
    for _, row in frame.iterrows():
        cells = []
        for index, column in enumerate(columns):
            value = row[column]
            if index and percent_columns:
                cells.append("<td>%.2f%%</td>" % value)
            else:
                cells.append("<th>%s</th>" % esc(value))
        rows.append("<tr>%s</tr>" % "".join(cells))
    return ('<div class="scroll"><table class="grid"><thead><tr>%s</tr>'
            '</thead><tbody>%s</tbody></table></div>'
            % (head, "".join(rows)))


def dict_table(records, columns):
    head = "".join("<th>%s</th>" % esc(c) for c in columns)
    rows = "".join(
        "<tr>%s</tr>" % "".join("<td>%s</td>" % inline(r[c]) for c in columns)
        for r in records)
    return ('<div class="scroll"><table class="grid"><thead><tr>%s</tr>'
            '</thead><tbody>%s</tbody></table></div>' % (head, rows))


def bullets(items):
    return "<ul>%s</ul>" % "".join("<li>%s</li>" % inline(i) for i in items)


def figure(key):
    """One of the paper's figures. Absent file, absent figure: the page must
    still build on a checkout that has not got the images."""
    path, caption = RS.FIGURES[key]
    if not os.path.exists(os.path.join(DOCS, path)):
        return ""
    name = os.path.basename(path)
    return ('<figure><img src="figures/%s" alt="%s" loading="lazy">'
            '<figcaption>%s</figcaption></figure>'
            % (esc(name), esc(caption), inline(caption)))


def details(summary_text, body):
    return ("<details><summary>%s</summary><div class=\"inner\">%s</div>"
            "</details>" % (esc(summary_text), body))


def section(ident, title, *blocks):
    return ('<section id="%s"><h2>%s</h2>%s</section>'
            % (esc(ident), esc(title), "\n".join(b for b in blocks if b)))


# --------------------------------------------------------------------------
CSS = """
:root {
  --ink: #191919; --soft: #6b7280; --line: #e4e7eb; --panel: #ffffff;
  --accent: #257de0; --accent2: #f47230;
  --font: 'Inter', 'Source Sans Pro', 'Segoe UI', system-ui, sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, monospace;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: var(--font); color: var(--ink);
       background: #fff; line-height: 1.6; }
.wrap { width: min(820px, 100% - 40px); margin: 0 auto; }

/* The card keeps its white panel on every surface it is shown; the page
   does the same, so arriving here from the card changes nothing but the
   amount of text. The only colour either carries is the accent. */
header.top { background: var(--panel);
             border-bottom: 1px solid var(--line); padding: 44px 0 36px; }
.eyebrow { font: 600 12px/1 var(--mono); letter-spacing: .14em;
           text-transform: uppercase; color: var(--accent); margin: 0 0 14px; }
h1 { font-size: clamp(27px, 4vw, 40px); line-height: 1.12; margin: 0 0 14px;
     letter-spacing: -.02em; }
.back { display: inline-block; margin-top: 22px; font-size: 14px;
        color: var(--accent); text-decoration: none; font-weight: 600; }
.back:hover { text-decoration: underline; }

.banner { margin: 24px 0 0; padding-top: 16px;
          border-top: 1px solid var(--line);
          color: var(--soft); font-size: 13.5px; max-width: 62ch; }

nav.toc { margin: 30px 0 0; padding: 0; display: flex; flex-wrap: wrap;
          gap: 8px; list-style: none; }
nav.toc a { font-size: 13.5px; text-decoration: none; color: var(--soft);
            border: 1px solid var(--line); border-radius: 999px;
            padding: 5px 13px; background: #fff; }
nav.toc a:hover { color: var(--accent); border-color: var(--accent); }

section { padding: 40px 0 4px; border-top: 1px solid var(--line);
          margin-top: 40px; }
section:first-of-type { border-top: 0; margin-top: 0; }
h2 { font-size: 25px; margin: 0 0 20px; letter-spacing: -.01em; }
h3 { font-size: 17px; margin: 30px 0 10px; }
h4 { font-size: 15px; margin: 0 0 4px; }
p { margin: 0 0 14px; }
code { font-family: var(--mono); font-size: .9em; background: #f4f6f8;
       padding: 1.5px 5px; border-radius: 4px; }
.note { color: var(--soft); font-size: 14px; }
.warn { border-left: 2px solid var(--line); color: var(--soft);
        padding: 2px 0 2px 14px; font-size: 14.5px; }
ul { margin: 0 0 14px; padding-left: 20px; }
li { margin-bottom: 7px; }

.tiles { display: grid; gap: 12px; margin: 0 0 18px;
         grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); }
.tile { border: 1px solid var(--line); border-radius: 12px; padding: 15px 16px;
        background: var(--panel); }
.tile b { display: block; font-size: 25px; letter-spacing: -.02em;
          color: var(--accent); line-height: 1.1; }
.tile span { display: block; font-size: 13.5px; font-weight: 600;
             margin-top: 3px; }
.tile em { display: block; font-size: 12.5px; color: var(--soft);
           font-style: normal; margin-top: 2px; }

.stages { list-style: none; counter-reset: s; margin: 0 0 18px; padding: 0; }
.stages li { counter-increment: s; position: relative; padding: 0 0 16px 40px;
             border-left: 2px solid var(--line); margin-left: 13px; }
.stages li:last-child { border-left-color: transparent; padding-bottom: 0; }
.stages li::before { content: counter(s); position: absolute; left: -14px;
    top: 0; width: 26px; height: 26px; border-radius: 50%;
    background: var(--accent); color: #fff; font-size: 13px; font-weight: 600;
    display: grid; place-items: center; }
.stages p { color: var(--soft); font-size: 14.5px; margin: 0; }

.funnel { display: flex; flex-wrap: wrap; gap: 10px; margin: 0 0 18px; }
.step { flex: 1 1 110px; border: 1px solid var(--line); border-radius: 10px;
        padding: 12px 14px; background: var(--panel); }
.step b { display: block; font-size: 20px; color: var(--accent);
          letter-spacing: -.02em; }
.step span { font-size: 12.5px; color: var(--soft); }

.scroll { overflow-x: auto; margin: 0 0 16px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
.grid th, .grid td { border: 1px solid var(--line); padding: 8px 11px;
                     text-align: left; white-space: nowrap; }
.grid thead th { background: #f7f9fb; font-size: 12.5px; color: var(--soft);
                 text-transform: uppercase; letter-spacing: .05em; }
.grid tbody th { font-weight: 600; }
.pairs { margin: 0 0 16px; }
.pairs th, .pairs td { border-bottom: 1px solid var(--line); padding: 9px 0;
                       text-align: left; vertical-align: top; }
.pairs thead th { font-size: 12.5px; color: var(--soft);
                  text-transform: uppercase; letter-spacing: .05em; }
.pairs tbody th { width: 34%; padding-right: 16px; font-weight: 600; }
.pairs tbody td { color: var(--soft); }

figure { margin: 0 0 18px; }
figure img { width: 100%; height: auto; border: 1px solid var(--line);
             border-radius: 10px; background: #fff; }
figcaption { font-size: 13.5px; color: var(--soft); margin-top: 8px; }

details { border: 1px solid var(--line); border-radius: 10px; margin: 0 0 16px;
          background: var(--panel); }
summary { cursor: pointer; padding: 12px 16px; font-weight: 600;
          font-size: 14.5px; }
details .inner { padding: 0 16px 8px; }

.formula { font-family: var(--mono); font-size: 14px; background: #f7f9fb;
           border: 1px solid var(--line); border-radius: 10px;
           padding: 13px 16px; margin: 0 0 12px; overflow-x: auto; }
.loci { font-family: var(--mono); font-size: 13px; color: var(--soft);
        background: #f7f9fb; border: 1px solid var(--line);
        border-radius: 10px; padding: 13px 16px; margin: 0 0 16px;
        word-spacing: .2em; }

footer.end { margin-top: 52px; border-top: 1px solid var(--line);
             background: #fafbfc; padding: 30px 0; }
.links { display: flex; flex-wrap: wrap; gap: 10px; margin: 0 0 16px; }
.links a { font-size: 14px; font-weight: 600; text-decoration: none;
           color: #fff; background: var(--ink); border-radius: 9px;
           padding: 9px 16px; }
.links a.ghost { background: #fff; color: var(--ink);
                 border: 1px solid var(--line); }
footer.end p { font-size: 13px; color: var(--soft); margin: 0; }

@media (max-width: 620px) {
  .pairs tbody th { width: auto; display: block; padding-bottom: 2px; }
  .pairs tbody td { display: block; padding-top: 0; }
  .grid th, .grid td { white-space: normal; }
}
"""

TOC = [
    ("summary", "Summary"),
    ("methodology", "Methodology"),
    ("architecture", "Architecture"),
    ("results", "Results"),
    ("limitations", "Limitations"),
]


def build():
    nav = "".join('<a href="#%s">%s</a>' % (i, esc(t)) for i, t in TOC)

    body = "\n".join([
        section(
            "summary", "Summary",
            heading("The problem"),
            paras("problem_1", "problem_2"),
            heading("What was built"),
            tiles(RS.HEADLINES),
            paras("built"),
            stages(RS.STAGES),
            details("The workflow as the paper draws it", figure("pipeline")),
            heading("Where it sits among prior work"),
            dict_table(RS.related_work(),
                       ["Study", "Task", "Reported", "Scope"]),
            note(RS.NARRATIVE["prior_work"]),
            heading("Conclusion"),
            "<p class=\"warn\">%s</p>" % inline(RS.CONCLUSION),
        ),
        section(
            "methodology", "Methodology",
            heading("Design"),
            paras("design"),
            heading("The dataset"),
            funnel(RS.FUNNEL),
            pairs(RS.DATASET_FACTS, "", "  "),
            heading("The panel"),
            paras("panel"),
            '<p class="loci">%s</p>' % esc(RS.LOCI),
            heading("Feature engineering"),
            paras("features_intro"),
            bullets(["**%s** - %s" % group for group in RS.FEATURE_GROUPS]),
            note(RS.NARRATIVE["features_note"]),
            heading("The likelihood ratio benchmark"),
            paras("lr_benchmark"),
            '<p class="formula">log&#8321;&#8320; C = '
            '&#8721;&#7522;&#8331;&#8321;&#772;&#178;&#8308; '
            'log&#8321;&#8320;(index&#7522;)</p>',
            '<p class="formula">P(posterior) = (C &#215; prior) / '
            '((C &#215; prior) + (1 &#8722; prior))</p>',
            note(RS.NARRATIVE["lr_formula_note"]),
        ),
        section(
            "architecture", "Architecture",
            heading("Eight architectures, one protocol"),
            paras("architectures_intro"),
            pairs(RS.ARCHITECTURES, "Model", "  "),
            heading("What each model actually received"),
            paras("inputs_intro"),
            pairs(RS.MODEL_INPUTS, "Models", "  "),
            heading("Explainability and report drafting"),
            paras("explainability_intro"),
            pairs(RS.SCIBERT_FACTS, "", "  "),
            '<p class="warn">%s</p>' % inline(RS.NARRATIVE["scibert_warning"]),
        ),
        section(
            "results", "Results",
            note("Every figure in this section is reported in the paper. "
                 "Numbers produced by the model running in this repository "
                 "are kept on the project's own pages, so the two can never "
                 "be read as one set of results."),
            heading("Comparative performance"),
            frame_table(RS.MODEL_TABLE),
            # Not NARRATIVE["axis_note"]: that one explains why the Streamlit
            # chart's axis starts at 94%, and there is no chart here. The
            # table prints the figures outright, so it needs no such caveat.
            note("Table I of the paper, transcribed. Scroll it sideways for "
                 "the remaining metrics."),
            details("Table I as the paper prints it", figure("table1")),
            paras("results_1", "results_2", "results_3"),
            heading("What drove the predictions"),
            figure("shap_importance"),
            "<p>%s</p>" % inline(RS.SHAP_FINDING),
            "<p>%s</p>" % inline(RS.SHAP_PER_CLASS),
            details("Every feature, in the order SHAP put them",
                    dict_table(
                        [{"Feature": f, "What it counts": w,
                          "Class it mostly supports": c}
                         for f, w, c in RS.SHAP_FEATURES],
                        ["Feature", "What it counts",
                         "Class it mostly supports"])
                    + note(RS.SHAP_NOTE)),
            details("How the top features interact",
                    figure("shap_interactions")
                    + "<p>%s</p>" % inline(RS.NARRATIVE["interactions_note"])),
            heading("Against the likelihood ratio"),
            "<p>%s</p>" % inline(RS.LR_FINDING),
            note(RS.NARRATIVE["lr_caption"]),
            heading("Report drafting"),
            paras("report_drafting"),
        ),
        section(
            "limitations", "Limitations",
            heading("What these findings do not support"),
            bullets(RS.LIMITATIONS),
            heading("Where the work goes next"),
            bullets(RS.FUTURE_WORK),
            heading("Ethics"),
            paras("ethics"),
        ),
    ])

    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(title)s</title>
<meta name="description" content="%(description)s">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap">
<style>%(css)s</style>
</head>
<body>
<header class="top"><div class="wrap">
  <p class="eyebrow">Forensic genomics &middot; Explainable ML</p>
  <h1>%(title)s</h1>
  <p class="banner">%(disclaimer)s</p>
  <nav class="toc">%(nav)s</nav>
</div></header>

<main class="wrap">
%(body)s
</main>

<footer class="end"><div class="wrap">
  <div class="links">
    <a href="%(repo)s">The code on GitHub</a>
    <a class="ghost" href="%(portfolio)s">Back to the projects</a>
  </div>
  <p>%(disclaimer)s</p>
</div></footer>
</body>
</html>
""" % {
        "title": esc(RS.TITLE),
        "description": esc(
            "Explainable machine learning for STR-based kinship "
            "classification, benchmarked against the forensic likelihood "
            "ratio. Simulated data; not validated for forensic use."),
        "disclaimer": esc(DISCLAIMER),
        "css": CSS,
        "nav": nav,
        "body": body,
        "repo": REPO_URL,
        "portfolio": PORTFOLIO_URL,
    }


# GitHub Pages serves this repository from docs/, so docs/index.html is what
# the repository's own project URL lands on. The page itself lives one level
# down, in docs/project/, because its figures are addressed relative to it and
# moving it would break the copy on the portfolio too. So docs/index.html is a
# doorway: a redirect that also renders as a readable link, for the reader whose
# browser blocks the refresh and for anyone reading the file in the repository.
LANDING = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%s</title>
<link rel="canonical" href="project/">
<meta http-equiv="refresh" content="0; url=project/">
</head>
<body style="font-family: system-ui, sans-serif; margin: 60px auto;
             max-width: 40em; padding: 0 20px; line-height: 1.6;">
<p><a href="project/">%s</a></p>
</body>
</html>
"""


def main():
    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8",
              newline="\n") as handle:
        handle.write(LANDING % (esc(RS.TITLE), esc(RS.TITLE)))
    out = os.path.join(OUT_DIR, "index.html")
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(build())

    copied = 0
    for path, _ in RS.FIGURES.values():
        source = os.path.join(DOCS, path)
        if os.path.exists(source):
            shutil.copy2(source, os.path.join(OUT_DIR, "figures",
                                              os.path.basename(path)))
            copied += 1

    print("wrote %s (%d bytes), %d figures"
          % (os.path.relpath(out, ROOT), os.path.getsize(out), copied))


if __name__ == "__main__":
    main()
