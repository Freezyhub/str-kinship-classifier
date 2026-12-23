"""The project card.

The card is in two places - the top of the project page and the standalone
file - and the whole point of kinship/card.py is that those cannot drift.
"""

import io
import os
import re
import sys

import pytest

from kinship import card as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import make_card


def test_the_standalone_file_is_what_the_module_builds():
    """Edit kinship/card.py and forget to regenerate, and the portfolio file
    silently keeps the old card. This is the reminder."""
    with io.open(make_card.TARGET, encoding="utf-8", newline="") as handle:
        on_disk = handle.read()
    assert on_disk == make_card.build(), (
        "docs/card/index.html is out of date. Run "
        "`python scripts/make_card.py`.")


def test_every_style_rule_is_scoped_to_the_card():
    """The card's selectors are ordinary words - .card, .name, .flow, h1.
    Unscoped, st.html would apply them to Streamlit's own furniture."""
    loose = []
    for line in C.CSS.split("\n"):
        text = line.strip()
        if not text.endswith("{") or text.startswith(("@", "/*", "*")):
            continue
        if ".pcard" in text:
            continue
        if re.match(r"^[0-9%,\s.]+\{", text):      # keyframe steps
            continue
        loose.append(text)
    assert not loose, loose


def test_the_card_carries_no_script():
    """st.html strips <script>, so anything the card needs it to do would
    work standalone and fail silently on the page."""
    assert "<script" not in C.markup().lower()


def test_the_card_has_no_em_dashes():
    assert "\u2014" not in C.markup()
    assert "&mdash;" not in C.markup()


@pytest.mark.parametrize("mark", [
    "python", "pandas", "xgboost", "shap", "huggingface", "streamlit"])
def test_each_logo_is_defined_and_reaches_the_card(mark):
    assert mark in C.MARKS
    assert "mk-%s { background-image: url(" % mark in C.CSS
    assert 'class="mk mk-%s"' % mark in C.CARD


def test_no_svg_element_reaches_the_markup():
    """st.html strips them, so one that slipped back in would show as an
    empty chip on the project page while looking right in the standalone
    file - the kind of difference nobody checks for twice."""
    body = C.markup()
    body = body[body.index("</style>"):]      # past the CSS and its comments
    assert "<svg" not in body
    assert "<use" not in body
    assert "<symbol" not in body


def test_the_marks_are_real_svg():
    import xml.dom.minidom

    for name, inner in C.MARKS.items():
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" '
               'viewBox="0 0 48 48">%s</svg>' % inner)
        xml.dom.minidom.parseString(svg)      # raises if malformed


def test_the_six_stages_are_numbered_for_the_stagger():
    """The rail is itself a child of .flow, so nth-child counts it and every
    delay lands one place out. The index is explicit for that reason."""
    indices = re.findall(r'class="stage" style="--i:(\d+)"', C.CARD)
    assert [int(i) for i in indices] == [0, 1, 2, 3, 4, 5]


def test_reduced_motion_stops_the_loops_not_just_the_entrance():
    block = C.CSS[C.CSS.index("prefers-reduced-motion"):]
    block = block[:block.index("\n  }", block.index("{")) + 4]
    assert "animation: none" in block
    assert ".rail::before" in block, "the running light must stop too"


def test_the_card_claims_only_tools_the_project_uses():
    """A portfolio card is a claim about its author. The reference layout
    this follows carried Docker, Airflow and AWS; none are in this project."""
    markup = C.markup().lower()
    for absent in ("docker", "airflow", "aws", "kubernetes", "spark",
                   "tableau", "snowflake"):
        # Whole words only: "aws" is inside "draws", in a comment about the
        # rail drawing itself.
        assert not re.search(r"\b%s\b" % absent, markup), absent

    requirements = io.open(os.path.join(ROOT, "requirements.txt"),
                           encoding="utf-8").read().lower()
    research = io.open(os.path.join(ROOT, "notebooks",
                                    "requirements-research.txt"),
                       encoding="utf-8").read().lower()
    for named in ("pandas", "xgboost", "streamlit"):
        assert named in requirements, named
    assert "shap" in research


def test_the_card_carries_the_standing_disclaimer():
    """It is the first thing on the project page and the one asset likely to
    travel on its own, so the simulated-data caveat has to be on the card
    itself, not only on the page around it."""
    # The card's prose is wrapped in the source, so compare on one line.
    flat = re.sub(r"\s+", " ", C.markup())
    assert "Simulated training data" in flat
    assert "not validated for forensic casework" in flat


def test_the_disclaimer_is_the_last_thing_on_the_card():
    """EMBED_HEIGHT lets the frame scroll rather than clip precisely because
    this line is last. If something moves below it, that reasoning no longer
    holds."""
    flat = re.sub(r"\s+", " ", C.CARD)
    tail = flat[flat.index("not validated for forensic casework"):]
    assert "<p" not in tail and "<div" not in tail and "<section" not in tail


def test_the_embedded_card_does_not_pretend_to_resize_itself():
    """Streamlit ignores setFrameHeight from a static component; it was
    tried. Code that looks like it sizes the frame, and does not, is worse
    than a constant with a reason attached."""
    assert "setFrameHeight" not in C.document(standalone=False)


def test_both_documents_declare_the_viewport():
    """Without this meta tag a phone lays the page out at 980px and scales it
    down, so the card's own `@media (max-width: 760px)` rules never fire and
    its text arrives unreadably small.

    That stayed hidden for as long as the card was only ever embedded: inside
    a frame it inherits nothing, but the Streamlit page around it carried its
    own viewport tag, so the layout width came out right by accident. Opening
    the standalone file on a phone, or framing it in a page that is not
    Streamlit, is what exposes it."""
    for standalone in (True, False):
        assert 'name="viewport"' in C.document(standalone=standalone)
