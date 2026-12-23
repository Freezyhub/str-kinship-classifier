"""The provenance record.

Everything in this repository is justified by the notebook the research was
written in. These tests are what make that claim checkable rather than
merely stated.
"""

import os

import pytest

from kinship import sourcecode as SC


def test_the_notebook_copy_is_byte_for_byte_what_was_captured():
    """The whole point of keeping it. If this fails, someone has edited the
    record - most likely with good intentions, to fix the index arithmetic
    this repository corrected - and it has stopped being evidence of what
    the researchers ran."""
    assert SC.digest() is not None, "the cell file is missing"
    assert SC.is_unmodified(), (
        "notebooks/original_colab/%s has changed. Restore it, or if the "
        "change is deliberate, update SOURCE_SHA256 and say why in the "
        "commit message." % SC.CELL_FILE)


def test_the_notebook_itself_is_kept_too():
    assert os.path.exists(SC.source_path(SC.NOTEBOOK_FILE))


def test_nothing_in_the_package_imports_the_notebook_code():
    """It is a record, not a dependency. sourcecode.py reads it as text;
    no module may import it and run it."""
    package = os.path.dirname(os.path.abspath(SC.__file__))
    for name in os.listdir(package):
        if not name.endswith(".py"):
            continue
        with open(os.path.join(package, name), encoding="utf-8") as handle:
            body = handle.read()
        assert "import colab_cells" not in body, name
        assert "from colab_cells" not in body, name


# --------------------------------------------------------------------------
# The arrangement
# --------------------------------------------------------------------------

def test_the_code_is_passed_through_untouched():
    """The page shows what the file says. Any transformation beyond
    splitting on the cell markers would be an edit the reader cannot see."""
    source = SC.read_source()
    for cell in SC.cells():
        if cell.is_empty:
            continue
        assert cell.code in source, cell.number


def test_every_cell_is_accounted_for():
    found = {cell.number for cell in SC.cells()}
    assert found == set(range(42))

    covered = set()
    for section in SC.SECTIONS:
        assert not covered & set(section.cells), (
            "%s overlaps an earlier section" % section.title)
        covered |= set(section.cells)
    assert covered == set(range(42)), "a cell belongs to no section"


def test_the_sections_run_in_notebook_order():
    """Reordering would misrepresent the notebook as a tidier thing than it
    is."""
    starts = [section.cells.start for section in SC.SECTIONS]
    assert starts == sorted(starts)


def test_every_cell_with_code_has_a_note():
    for cell in SC.cells():
        if cell.is_empty:
            continue
        assert cell.note.strip(), "cell %d has no note" % cell.number
        assert cell.note.strip().endswith("."), cell.number


def test_empty_cells_are_dropped_but_the_numbering_is_not():
    """A reader comparing this page with their own copy of the notebook
    must find cell 23 at 23."""
    grouped = SC.by_section()
    shown = [cell.number for _, members in grouped for cell in members]
    assert shown == sorted(shown)
    assert 8 not in shown and 18 not in shown
    assert 23 in shown

    for _, members in grouped:
        for cell in members:
            assert cell.code.strip()


@pytest.mark.parametrize("number,fragment", [
    (10, "feature engineering"),
    (23, "ML PREDICTION vs LR METHOD"),
    (35, "TEMPLATES = {"),
])
def test_the_notes_point_at_the_right_cells(number, fragment):
    """The notes name specific cells in the write-up. If the notebook were
    ever re-exported with different numbering, these catch it."""
    cell = {c.number: c for c in SC.cells()}[number]
    assert fragment in cell.code
