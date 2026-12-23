"""The static project page.

This is what the portfolio card opens, so it is the first and often the only
page a reader sees. These tests pin the two things that would quietly break
it: prose drifting away from the Streamlit page, and the disclaimer going
missing from something published on a public site.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import make_project_page as P  # noqa: E402

from kinship import research as RS  # noqa: E402

PAGE = P.build()
FLAT = re.sub(r"\s+", " ", PAGE)
# The page with its tags taken out, for comparing against the source prose:
# inline() turns **bold** into <b>bold</b>, so a run of words from the source
# can straddle a tag and match nothing otherwise.
TEXT = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", PAGE))


def test_the_page_says_the_data_were_simulated():
    assert "simulated, not collected from people" in FLAT
    assert "not been validated for forensic or legal use" in FLAT


def test_every_section_of_the_research_is_present():
    for ident, _ in P.TOC:
        assert 'id="%s"' % ident in PAGE


def test_the_narrative_comes_from_research_not_from_here():
    """Every paragraph on the page must trace back to kinship.research. If
    someone retypes prose into the generator, the Streamlit page and this one
    start disagreeing, which is the whole reason NARRATIVE exists."""
    for key in ("problem_1", "design", "scibert_warning", "ethics"):
        fragment = re.sub(r"\s+", " ", RS.NARRATIVE[key])
        fragment = fragment.replace("**", "").replace("`", "")
        assert fragment in TEXT, key


def test_the_eight_models_and_their_scores_all_appear():
    for name in RS.MODEL_TABLE["Model"]:
        assert P.esc(name) in PAGE
    assert "98.75%" in PAGE


def test_prose_is_escaped_before_it_is_marked_up():
    """inline() escapes first and then adds markup, so a bracket in the
    source can never open a tag."""
    assert P.inline("a < b & **c**") == "a &lt; b &amp; <b>c</b>"


def test_the_page_declares_the_viewport():
    """Same defect the card had: without this a phone lays it out at 980px."""
    assert 'name="viewport"' in PAGE


def test_the_page_does_not_carry_the_chart_only_caption():
    """The axis note explains why the Streamlit bar chart starts at 94%.
    There is no chart here, only the table, so repeating it would be
    explaining something the reader cannot see."""
    assert "axis starts at 94" not in FLAT


def test_the_page_carries_no_author_names():
    """The page is a portfolio piece, not a reprint of the paper's title
    block. The author list and the institution live in kinship.research for
    the citation; putting them in the masthead made the page read as the
    paper itself."""
    for name in RS.AUTHORS.split(", ") + [RS.INSTITUTION]:
        assert name not in FLAT, name


def test_the_page_uses_only_the_card_s_colours():
    """Every colour on the page is one the card already uses, give or take
    the near-white greys that separate a table head from its body. A tint
    the card does not have reads as a second design."""
    from_card = {"#191919", "#257de0", "#6b7280", "#e4e7eb",
                 "#f47230", "#ffffff"}
    greys = {"#f4f6f8", "#f7f9fb", "#fafbfc"}
    found = set(re.findall(r"#[0-9a-f]{6}", PAGE))
    assert found <= from_card | greys, found - from_card - greys
