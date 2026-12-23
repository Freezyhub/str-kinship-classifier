"""Write the project site: the Streamlit app, as static pages.

The app has four pages behind a sidebar - Project, Relationship testing, The
research, Code - and The research is five tabs. This writes the same thing as
HTML: the same four entries in the same order, the same five tabs as five
pages, the same sidebar note on every one of them. A reader gets the app's
shape without installing anything or waiting for a container to wake up.

Nothing here is retyped. Every heading, figure, table and paragraph comes from
kinship.research, kinship.sourcecode and kinship.report, which are what the
Streamlit pages render too, so the two cannot drift.

The one page that cannot be transferred as it stands is Relationship testing:
it is a form backed by a trained model, and nothing on a static host can run
it. That page carries what the tool does and a worked case computed by this
repository's own code at build time, and sends the reader to the app to run
their own.

    python scripts/make_project_site.py

Writes docs/project/ and docs/index.html.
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


# How far the page being built sits below docs/project/, as a path prefix.
# The figures are kept once, at the top of the site, so a page three folders
# down has to climb back to them.
PREFIX = ""


def figure(key):
    """One of the paper's figures. Absent file, absent figure: the page must
    still build on a checkout that has not got the images."""
    path, caption = RS.FIGURES[key]
    if not os.path.exists(os.path.join(DOCS, path)):
        return ""
    name = PREFIX + "figures/" + os.path.basename(path)
    return ('<figure><img src="%s" alt="%s" loading="lazy">'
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


# --------------------------------------------------------------------------
# The sidebar
#
# Four entries, the app's own, in app.py's order. The icons are drawn here
# rather than fetched: the app uses Material symbols from a font, and a font
# request per page for four glyphs is a dependency this site does not need.
# --------------------------------------------------------------------------
ICONS = {
    "home": "M3 10.5 12 3l9 7.5M5 9.5V21h14V9.5",
    "biotech": "M9 3v6l-3 4.5h12L15 9V3M8 3h8M6 17.5h12M6 21h12",
    "science": "M10 3v6.5L4.5 19a1.5 1.5 0 0 0 1.3 2h12.4a1.5 1.5 0 0 0 "
               "1.3-2L14 9.5V3M8.5 3h7M7.5 14h9",
    "code": "m8 7-5 5 5 5M16 7l5 5-5 5",
}


def icon(name):
    return ('<svg viewBox="0 0 24 24" aria-hidden="true"><path d="%s"/></svg>'
            % ICONS[name])


SIDEBAR_CSS = """
.skip { position: absolute; left: -9999px; }
.skip:focus { left: 12px; top: 12px; z-index: 9; background: #fff;
              padding: 9px 14px; border: 1px solid var(--line);
              border-radius: 8px; }

.shell { display: flex; align-items: flex-start; }

aside.side { width: 268px; flex: none; position: sticky; top: 0;
             height: 100vh; overflow-y: auto; padding: 26px 16px 22px;
             background: #f6f8fa; border-right: 1px solid var(--line); }
.brand { display: block; font-size: 14px; font-weight: 700;
         line-height: 1.35; color: var(--ink); text-decoration: none;
         padding: 0 10px; margin-bottom: 22px; }
.brand span { display: block; font-weight: 500; color: var(--soft);
              font-size: 12.5px; margin-top: 3px; }

aside.side nav { display: flex; flex-direction: column; gap: 2px; }
.nav { display: flex; align-items: center; gap: 12px; padding: 9px 12px;
       border-radius: 9px; text-decoration: none; color: #31333f;
       font-size: 15px; }
.nav:hover { background: #eceff3; }
.nav.here { background: #dfe6ee; font-weight: 700; color: var(--ink); }
.nav svg { width: 18px; height: 18px; flex: none; fill: none;
           stroke: currentColor; stroke-width: 1.7; stroke-linecap: round;
           stroke-linejoin: round; }

/* The research page's tabs, shown only while the reader is on it - in the
   app they exist only on that page too. */
.subnav { display: flex; flex-direction: column; gap: 1px;
          margin: 2px 0 2px 29px; padding-left: 12px;
          border-left: 1px solid var(--line); }
.subnav a { font-size: 14px; color: var(--soft); text-decoration: none;
            padding: 6px 10px; border-radius: 7px; }
.subnav a:hover { background: #eceff3; color: var(--ink); }
.subnav a.here { color: var(--ink); font-weight: 650; background: #e7ecf2; }

.sidenote { margin: 24px 10px 0; font-size: 12.5px; color: var(--soft);
            line-height: 1.5; }
.sidelinks { margin: 18px 10px 0; display: flex; flex-direction: column;
             gap: 8px; }
.sidelinks a { font-size: 13px; color: var(--soft); text-decoration: none; }
.sidelinks a:hover { color: var(--accent); text-decoration: underline; }

.pane { flex: 1 1 auto; min-width: 0; }
.pane .wrap { width: min(820px, 100% - 44px); margin: 0 auto; }

/* The sidebar toggle is a checkbox, so the site needs no JavaScript to open
   and close it. Off a phone the control is hidden and the sidebar is simply
   there. */
#navtoggle { position: absolute; opacity: 0; pointer-events: none; }
.bar { display: none; }

@media (max-width: 880px) {
  .shell { display: block; }
  .bar { display: flex; align-items: center; gap: 12px; position: sticky;
         top: 0; z-index: 5; background: #f6f8fa;
         border-bottom: 1px solid var(--line); padding: 10px 16px; }
  .bar label { cursor: pointer; border: 1px solid var(--line);
               background: #fff; border-radius: 8px; padding: 6px 11px;
               font-size: 14px; }
  .bar b { font-size: 14px; font-weight: 650; }
  aside.side { display: none; width: auto; height: auto; position: static;
               border-right: 0; border-bottom: 1px solid var(--line); }
  #navtoggle:checked ~ .shell aside.side { display: block; }
}
"""

CARD_FIT = """
(function () {
  var frame = document.querySelector('.card-frame');
  if (!frame) return;
  var applied = 0;

  function fit() {
    var doc = frame.contentDocument;
    if (!doc || !doc.body) return;
    // The card's page sets body { min-height: 100vh }, and inside a frame
    // 100vh IS the frame's own height - so scrollHeight can never report
    // less than the height already set, and the frame only ever grows.
    // Clearing it once, here, makes every later measurement honest.
    doc.body.style.minHeight = '0';
    var height = doc.documentElement.scrollHeight;
    if (height && height !== applied) {
      applied = height;
      frame.style.height = height + 'px';
    }
  }

  function watch() {
    var doc = frame.contentDocument;
    if (!doc || !doc.body) return;
    fit();
    // The web fonts land after load and make the card taller, so a single
    // measurement at load is always a little short.
    if (doc.fonts && doc.fonts.ready) doc.fonts.ready.then(fit);
    if (window.ResizeObserver) new ResizeObserver(fit).observe(doc.body);
  }

  frame.addEventListener('load', watch);
  addEventListener('resize', fit);
  if (frame.contentDocument &&
      frame.contentDocument.readyState === 'complete') watch();
})();
"""

PAGE_CSS = """
.card-frame { display: block; width: 100%; height: 820px; border: 0;
              margin: 0 0 10px; }
.codehead { display: flex; flex-wrap: wrap; gap: 10px 22px; align-items: baseline;
            margin: 0 0 6px; }
.codehead h3 { margin: 0; }
.codehead .n { font: 600 12px/1 var(--mono); color: var(--soft);
               letter-spacing: .06em; text-transform: uppercase; }
.cell { margin: 0 0 18px; }
.cell .said { font-size: 13.5px; color: var(--soft); margin: 0 0 6px; }
pre { margin: 0; padding: 14px 16px; overflow-x: auto; background: #f7f9fb;
      border: 1px solid var(--line); border-radius: 10px;
      font-family: var(--mono); font-size: 12.5px; line-height: 1.55; }
pre code { background: none; padding: 0; font-size: inherit; }
.worked { border: 1px solid var(--line); border-radius: 12px; padding: 4px 16px;
          background: var(--panel); margin: 0 0 18px; }
"""


# --------------------------------------------------------------------------
# The shell every page wears
# --------------------------------------------------------------------------
def sidebar(slug, sub):
    """slug is one of RS.PAGES; sub is the research tab, "" for Summary."""
    up = PREFIX
    rows = []
    for name, title, glyph in RS.PAGES:
        here = " here" if name == slug else ""
        href = up + ("" if name == "project" else name + "/")
        rows.append('<a class="nav%s" href="%s"%s>%s<span>%s</span></a>'
                    % (here, esc(href),
                       ' aria-current="page"' if here else "",
                       icon(glyph), esc(title)))
        if name == "research" and slug == "research":
            tabs = "".join(
                '<a href="%s"%s>%s</a>'
                % (esc(up + "research/" + (t + "/" if t else "")),
                   ' class="here" aria-current="page"' if t == sub else "",
                   esc(label))
                for t, label in RS.RESEARCH_TABS)
            rows.append('<div class="subnav">%s</div>' % tabs)

    return """<aside class="side">
  <a class="brand" href="%(up)s">STR kinship classification
     <span>Explainable ML for forensic kinship</span></a>
  <nav>%(rows)s</nav>
  <p class="sidenote">%(note)s</p>
  <div class="sidelinks">
    <a href="%(repo)s">The code on GitHub</a>
    <a href="%(portfolio)s">Back to the projects</a>
  </div>
</aside>""" % {"up": esc(up or "./"), "rows": "".join(rows),
               "note": esc(RS.SIDEBAR_NOTE), "repo": REPO_URL,
               "portfolio": PORTFOLIO_URL}


SHELL = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(tab)s</title>
<meta name="description" content="%(description)s">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap">
<style>%(css)s</style>
</head>
<body>
<a class="skip" href="#main">Skip to the content</a>
<input type="checkbox" id="navtoggle">
<div class="bar"><label for="navtoggle">&#9776; Menu</label><b>%(title)s</b></div>
<div class="shell">
%(sidebar)s
<div class="pane"><main id="main" class="wrap">
  <header class="top">
    <p class="eyebrow">%(eyebrow)s</p>
    <h1>%(title)s</h1>
    %(lede)s
  </header>
%(body)s
  <footer class="end">
    <p>%(disclaimer)s</p>
  </footer>
</main></div>
</div>
%(script)s
</body>
</html>
"""


def page(slug, title, body, lede="", sub="", eyebrow=None, script=""):
    return SHELL % {
        "tab": esc("%s - %s" % (title, "STR kinship classification")),
        "title": esc(title),
        "eyebrow": esc(eyebrow or "Forensic genomics \u00b7 Explainable ML"),
        "lede": ('<p class="banner">%s</p>' % inline(lede)) if lede else "",
        "description": esc(
            "Explainable machine learning for STR-based kinship "
            "classification, benchmarked against the forensic likelihood "
            "ratio. Simulated data; not validated for forensic use."),
        "disclaimer": esc(DISCLAIMER),
        "css": CSS + SIDEBAR_CSS + PAGE_CSS,
        "sidebar": sidebar(slug, sub),
        "body": body,
        "script": ("<script>%s</script>" % script) if script else "",
    }


# --------------------------------------------------------------------------
# Project - what home.py renders
# --------------------------------------------------------------------------
def project_page():
    from kinship import card as C

    body = "\n".join([
        '<iframe class="card-frame" src="card.html" scrolling="no"'
        ' title="STR kinship classification: project card"></iframe>',
        "<p>%s</p>" % inline(RS.PROJECT_LEDE),
        heading("The study at a glance", 2),
        pairs(RS.GLANCE, "", "  "),
        heading("What this is not", 2),
        "<p>%s</p>" % inline(RS.CAVEATS_LEDE),
        pairs(RS.CAVEATS, "", "  "),
        heading("How the pipeline fits together", 2),
        stages(RS.STAGES),
        note(RS.FIGURE_PROVENANCE),
    ])
    return page("project", "Project", body, script=CARD_FIT), C


# --------------------------------------------------------------------------
# Relationship testing
#
# The only page that cannot simply be transferred: it is a form backed by a
# trained model. What travels is what the tool does, and one case actually
# scored by kinship.paternity while this file was being written - this
# repository's own arithmetic, not a screenshot and not a retyped number.
# --------------------------------------------------------------------------
def worked_example():
    """Score one simulated parent-child pair and render the app's report."""
    import pandas as pd

    from kinship import paternity as P
    from kinship import report as R
    from kinship import simulate

    freqs = P.AlleleFrequencies(pd.read_csv(P.DEFAULT_FREQUENCY_FILE))
    # Two vocabularies meet here. The simulator is keyed by the dataset's own
    # labels ("parent_child"); the index functions are keyed by the name a
    # report prints ("Parent-Child"). Passing one where the other belongs
    # does not raise - simulate_pair falls through to two unrelated profiles,
    # which then score as an exclusion. Hence both spellings, side by side.
    first, second = simulate.simulate_pair("parent_child", seed=7)
    genotypes = {locus: (first[locus], second[locus])
                 for locus in first if locus in second}
    result = P.combined_index(genotypes, P.PARENT_CHILD, freqs, prior=0.5)
    case = {"person1": "Person 1", "person2": "Person 2",
            "reference": "Worked example", "population": P.SHIPPED_TABLE_NAME}
    return result, R.STYLE + R.render_html(result, case, None)


def testing_page():
    result, report = worked_example()

    body = "\n".join([
        heading("What the tool does", 2),
        "<p>%s</p>" % inline(
            "Enter the allele calls for two people, choose the alleged "
            "relationship, and submit. Each locus is scored into an index, "
            "the indices are combined, and the report is drafted from the "
            "combined figure."),
        bullets([
            "**Two alleles per person per locus.** A homozygous locus takes "
            "the same value twice. A locus left blank is skipped rather than "
            "guessed.",
            "**The population table decides every number.** Each index is "
            "weighted by how common the alleles are in a reference "
            "population; the app ships one table and accepts your own, with "
            "the columns `Loci`, `Allele` and `Frequency`.",
            "**The conclusion is one of eleven fixed templates.** It is "
            "selected from the computed index, so it can never contradict "
            "the table above it.",
        ]),
        note("This page is static, so there is no form on it. The report "
             "below was produced by running this repository's own code: a "
             "simulated parent-child pair, scored by `kinship.paternity` "
             "when the page was built. To put your own pair through it, run "
             "the app - the repository's README has the two commands."),
        heading("A worked case", 2),
        "<p>%s</p>" % inline(
            "A parent-child pair simulated at a fixed seed, scored against "
            "the supplied frequency table at a prior of 1:1. %d of %d loci "
            "carried a usable call; %d were skipped."
            % (result.used_loci, result.used_loci + result.skipped_loci,
               result.skipped_loci)),
        '<div class="worked">%s</div>' % report,
        note("Simulated profiles carry no drop-out, stutter, degradation or "
             "genotyping error, which is why an index this clean is a "
             "property of the simulation rather than a claim about "
             "casework."),
    ])
    return page("relationship-testing", "Relationship testing", body)


# --------------------------------------------------------------------------
# The research - the app's five tabs, as five pages
# --------------------------------------------------------------------------
def research_body(tab):
    if tab == "":
        return "\n".join([
            heading("The problem", 2),
            paras("problem_1", "problem_2"),
            heading("What was built", 2),
            tiles(RS.HEADLINES),
            paras("built"),
            stages(RS.STAGES),
            details("The workflow as the paper draws it", figure("pipeline")),
            heading("Where it sits among prior work", 2),
            dict_table(RS.related_work(),
                       ["Study", "Task", "Reported", "Scope"]),
            note(RS.NARRATIVE["prior_work"]),
            heading("Conclusion", 2),
            '<p class="warn">%s</p>' % inline(RS.CONCLUSION),
        ])

    if tab == "methodology":
        return "\n".join([
            heading("Design", 2),
            paras("design"),
            heading("The dataset", 2),
            funnel(RS.FUNNEL),
            pairs(RS.DATASET_FACTS, "", "  "),
            heading("The panel", 2),
            paras("panel"),
            '<p class="loci">%s</p>' % esc(RS.LOCI),
            heading("Feature engineering", 2),
            paras("features_intro"),
            bullets(["**%s** - %s" % group for group in RS.FEATURE_GROUPS]),
            note(RS.NARRATIVE["features_note"]),
            heading("The likelihood ratio benchmark", 2),
            paras("lr_benchmark"),
            '<p class="formula">log&#8321;&#8320; C = '
            '&#8721;&#7522;&#8331;&#8321;&#772;&#178;&#8308; '
            'log&#8321;&#8320;(index&#7522;)</p>',
            '<p class="formula">P(posterior) = (C &#215; prior) / '
            '((C &#215; prior) + (1 &#8722; prior))</p>',
            note(RS.NARRATIVE["lr_formula_note"]),
        ])

    if tab == "architecture":
        return "\n".join([
            heading("Eight architectures, one protocol", 2),
            paras("architectures_intro"),
            pairs(RS.ARCHITECTURES, "Model", "  "),
            heading("What each model actually received", 2),
            paras("inputs_intro"),
            pairs(RS.MODEL_INPUTS, "Models", "  "),
            heading("Explainability and report drafting", 2),
            paras("explainability_intro"),
            pairs(RS.SCIBERT_FACTS, "", "  "),
            '<p class="warn">%s</p>' % inline(RS.NARRATIVE["scibert_warning"]),
        ])

    if tab == "results":
        return "\n".join([
            note("Every figure on this page is reported in the paper. "
                 "Numbers produced by the model running in this repository "
                 "are kept on the project's own pages, so the two can never "
                 "be read as one set of results."),
            heading("Comparative performance", 2),
            frame_table(RS.MODEL_TABLE),
            # Not NARRATIVE["axis_note"]: that one explains why the Streamlit
            # chart's axis starts at 94%, and there is no chart here. The
            # table prints the figures outright, so it needs no such caveat.
            note("Table I of the paper, transcribed. Scroll it sideways for "
                 "the remaining metrics."),
            details("Table I as the paper prints it", figure("table1")),
            paras("results_1", "results_2", "results_3"),
            heading("What drove the predictions", 2),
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
            heading("Against the likelihood ratio", 2),
            "<p>%s</p>" % inline(RS.LR_FINDING),
            note(RS.NARRATIVE["lr_caption"]),
            heading("Report drafting", 2),
            paras("report_drafting"),
        ])

    return "\n".join([
        heading("What these findings do not support", 2),
        bullets(RS.LIMITATIONS),
        heading("Where the work goes next", 2),
        bullets(RS.FUTURE_WORK),
        heading("Ethics", 2),
        paras("ethics"),
    ])


# --------------------------------------------------------------------------
# Code - the notebook, arranged as views/source_code.py arranges it
# --------------------------------------------------------------------------
def code_page():
    from kinship import sourcecode as SC

    if SC.read_source() is None:
        body = note("The notebook copy is missing from "
                    "`notebooks/original_colab/`, so there is nothing to "
                    "show here.", "warn")
        return page("code", "Code", body)

    numbers = SC.stats()
    blocks = [
        "<p>%s</p>" % inline(
            "This is the research as it was actually written: one Colab "
            "notebook, **%d cells**, **%s lines** of code. Everything in "
            "this repository traces back to it."
            % (numbers["cells"], "{:,}".format(numbers["lines"]))),
        note("Nothing below is edited. The code is printed as it sits in "
             "`notebooks/original_colab/colab_cells.py`. What is added is "
             "arrangement - %d sections instead of %d undifferentiated "
             "cells - and one line of commentary per cell, which is the "
             "grey line above each block and is not the researchers' own."
             % (numbers["sections"], numbers["cells"])),
    ]

    for sec, members in SC.by_section():
        blocks.append('<div class="codehead"><h2>%s</h2>'
                      '<span class="n">%d cells</span></div>'
                      % (esc(sec.title), len(members)))
        blocks.append("<p>%s</p>" % inline(sec.blurb))
        for cell in members:
            blocks.append(
                '<div class="cell"><p class="said">Cell %d &middot; %s</p>'
                '<pre><code>%s</code></pre></div>'
                % (cell.number, inline(cell.note), esc(cell.code.strip())))

    return page("code", "Code", "\n".join(blocks),
                lede="7006.3.ipynb - the Colab notebook the research was "
                     "written in")
# GitHub Pages serves this repository from docs/, so docs/index.html is what
# the repository's own project URL lands on. The site itself lives one level
# down, in docs/project/, because the portfolio copies that one folder whole.
# So docs/index.html is a doorway: a redirect that also renders as a readable
# link, for the reader whose browser blocks the refresh.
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


def build(slug="research", sub=""):
    """One page's HTML. PREFIX is set for the page's own depth first, so a
    figure or a sidebar link written here climbs back the right distance."""
    global PREFIX

    depth = {"project": 0}.get(slug, 2 if (slug == "research" and sub) else 1)
    PREFIX = "../" * depth
    try:
        if slug == "project":
            return project_page()[0]
        if slug == "relationship-testing":
            return testing_page()
        if slug == "code":
            return code_page()
        title = dict(RS.RESEARCH_TABS)[sub]
        return page("research", title, research_body(sub), sub=sub,
                    eyebrow="The research")
    finally:
        PREFIX = ""


def _write(parts, html):
    folder = os.path.join(OUT_DIR, *parts)
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, "index.html")
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(html)
    return out


def main():
    from kinship import card as C

    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)

    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8",
              newline="\n") as handle:
        handle.write(LANDING % (esc(RS.TITLE), esc(RS.TITLE)))

    # The card the project page frames. Same document the portfolio shows,
    # written here so docs/project/ stays the one folder that has to travel.
    with open(os.path.join(OUT_DIR, "card.html"), "w", encoding="utf-8",
              newline="\n") as handle:
        handle.write(C.document(standalone=True))

    written = [_write([], build("project")),
               _write(["relationship-testing"], build("relationship-testing")),
               _write(["code"], build("code"))]
    for sub, _label in RS.RESEARCH_TABS:
        parts = ["research"] + ([sub] if sub else [])
        written.append(_write(parts, build("research", sub)))

    copied = 0
    for path, _ in RS.FIGURES.values():
        source = os.path.join(DOCS, path)
        if os.path.exists(source):
            shutil.copy2(source, os.path.join(OUT_DIR, "figures",
                                              os.path.basename(path)))
            copied += 1

    total = sum(os.path.getsize(f) for f in written)
    print("wrote %d pages (%s bytes) and %d figures under %s"
          % (len(written), "{:,}".format(total), copied,
             os.path.relpath(OUT_DIR, ROOT)))


if __name__ == "__main__":
    main()
