"""The static project site.

This is what the portfolio card opens: the Streamlit app's four pages, with
The research as its five tabs. These tests pin what would quietly break it -
prose drifting away from the app, a page losing the sidebar, a link between
pages pointing at nothing, and the disclaimer going missing from something
published on a public site.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import make_project_site as P  # noqa: E402

from kinship import research as RS  # noqa: E402

PAGE = P.build("research", "")
ALL = {(slug, sub): P.build(slug, sub)
       for slug in ("project", "relationship-testing", "code")
       for sub in ("",)}
ALL.update({("research", sub): P.build("research", sub)
            for sub, _ in RS.RESEARCH_TABS})
FLAT = re.sub(r"\s+", " ", PAGE)
# The page with its tags taken out, for comparing against the source prose:
# inline() turns **bold** into <b>bold</b>, so a run of words from the source
# can straddle a tag and match nothing otherwise.
TEXT = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", PAGE))


def test_every_page_says_the_data_were_simulated():
    """The disclaimer is in the shell, so losing it loses it everywhere at
    once. That is worth one assertion per page rather than one in total."""
    for key, html in ALL.items():
        flat = re.sub(r"\s+", " ", html)
        assert "simulated, not collected from people" in flat, key
        assert "not been validated for forensic or legal use" in flat, key


def test_every_page_carries_the_app_s_own_sidebar():
    """Four entries, app.py's order, on every page - and the sidebar note the
    app shows beside them."""
    for key, html in ALL.items():
        for _slug, title, _glyph in RS.PAGES:
            assert ">%s<" % P.esc(title) in html, (key, title)
        assert P.esc(RS.SIDEBAR_NOTE) in html, key
        assert html.count('aria-current="page"') >= 1, key


def test_the_research_tabs_are_five_pages_under_the_research():
    """In the app they are st.tabs; here they are pages. The sub-navigation
    shows only while the reader is on one of them, as the tabs do."""
    for sub, label in RS.RESEARCH_TABS:
        assert ("research", sub) in ALL
        assert P.esc(label) in ALL[("research", sub)]
    # The stylesheet names .subnav on every page; the markup appears only
    # where the tabs do, so that is what to look for.
    assert '<div class="subnav">' not in ALL[("project", "")]
    assert '<div class="subnav">' in ALL[("research", "methodology")]


def test_links_between_pages_resolve_to_a_file_that_exists():
    """A relative href is written against the page's own depth. Getting that
    wrong gives a sidebar that 404s from exactly one folder down, which is
    the kind of thing nobody clicks until it is live."""
    import os

    root = os.path.join(P.OUT_DIR)
    depths = {("project", ""): "", ("relationship-testing", ""): "a",
              ("code", ""): "a"}
    for (slug, sub), html in ALL.items():
        here = [slug] if slug != "project" else []
        if slug == "research" and sub:
            here.append(sub)
        for href in re.findall(r'<a class="nav[^"]*" href="([^"]+)"', html):
            target = os.path.normpath(os.path.join(
                root, *(here + href.split("/"))))
            assert os.path.isdir(target) or os.path.exists(target), \
                (slug, sub, href)


def test_the_narrative_comes_from_research_not_from_here():
    """Every paragraph on the page must trace back to kinship.research. If
    someone retypes prose into the generator, the Streamlit page and this one
    start disagreeing, which is the whole reason NARRATIVE exists."""
    pages = {"problem_1": ("research", ""), "design": ("research", "methodology"),
             "scibert_warning": ("research", "architecture"),
             "ethics": ("research", "limitations")}
    for key, where in pages.items():
        fragment = re.sub(r"\s+", " ", RS.NARRATIVE[key])
        fragment = fragment.replace("**", "").replace("`", "")
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", ALL[where]))
        assert fragment in text, key

    # The project page's own prose moved out of home.py for the same reason.
    project = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", ALL[("project", "")]))
    assert RS.GLANCE[0][1] in project
    assert RS.CAVEATS[0][1].replace("**", "") in project


def test_the_eight_models_and_their_scores_all_appear():
    results = ALL[("research", "results")]
    for name in RS.MODEL_TABLE["Model"]:
        assert P.esc(name) in results
    assert "98.75%" in results


def test_prose_is_escaped_before_it_is_marked_up():
    """inline() escapes first and then adds markup, so a bracket in the
    source can never open a tag."""
    assert P.inline("a < b & **c**") == "a &lt; b &amp; <b>c</b>"


def test_every_page_declares_the_viewport():
    """Same defect the card had: without this a phone lays it out at 980px."""
    for key, html in ALL.items():
        assert 'name="viewport"' in html, key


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
    for key, html in ALL.items():
        flat = re.sub(r"\s+", " ", html)
        for name in RS.AUTHORS.split(", "):
            assert name not in flat, (key, name)


def test_no_page_introduces_a_colour_the_card_does_not_have():
    """The card carries exactly one hue, its accent blue, plus a warm orange
    it uses on one gradient. Everything else it draws is grey. The site may
    add greys - the sidebar needs a few to sit back from the page - but a
    second hue would read as a second design, which is what the warm masthead
    did before it was taken out.

    So the rule is about hue, not about a list of values: anything outside the
    card's own set has to be grey, meaning its three channels sit within a
    narrow band of each other.
    """
    from kinship import report as R

    from_card = {"#191919", "#257de0", "#6b7280", "#e4e7eb",
                 "#f47230", "#ffffff"}
    # The worked example carries the app's own report stylesheet, verbatim.
    # Those colours are the report's, not this site's: the alternative is to
    # restyle a report the app prints, which would make the two disagree.
    from_card |= set(re.findall(r"#[0-9a-f]{6}", R.STYLE.lower()))
    for key, html in ALL.items():
        # Only what styles the page. A hex inside a code block on the Code
        # page is the notebook's own matplotlib palette, printed as text:
        # it colours nothing here, and editing it would edit the notebook.
        css = " ".join(re.findall(r"<style>(.*?)</style>", html, re.S))
        for value in set(re.findall(r"#[0-9a-f]{6}", css)) - from_card:
            channels = [int(value[i:i + 2], 16) for i in (1, 3, 5)]
            assert max(channels) - min(channels) <= 20, (key, value)
