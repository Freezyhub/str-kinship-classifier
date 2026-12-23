"""The original Colab notebook, arranged for reading.

Nothing on this page is edited: the code is printed exactly as it sits in
notebooks/original_colab/colab_cells.py. What is added is arrangement -
nine sections instead of 42 undifferentiated cells - and one line of
commentary per cell, kept visually distinct from the researchers' own
comments.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kinship import sourcecode as SC
from kinship import ui

ui.sidebar_disclaimer()

st.title("The original code")
st.caption("7006.3.ipynb - the Colab notebook the research was written in")

source = SC.read_source()

if source is None:
    st.error(
        "The notebook copy is missing from `notebooks/original_colab/`. "
        "Nothing on this page can be shown without it."
    )
    st.stop()

numbers = SC.stats()

st.markdown(
    "This is the research as it was actually written: one Colab notebook, "
    "**%(cells)d cells**, **%(lines)s lines** of code. Everything in this "
    "repository traces back to it." % {
        "cells": numbers["cells"], "lines": "{:,}".format(numbers["lines"])}
)

st.markdown(
    "It is shown **unaltered**. Not reformatted, not tidied, not corrected - "
    "including in the two places where this repository found the per-locus "
    "index arithmetic wrong. A provenance record that has been improved is "
    "no longer a record, so the fixes live in `kinship/paternity.py` and the "
    "notebook keeps what it always said."
)

if SC.is_unmodified():
    st.success(
        "The file matches its recorded checksum: byte for byte what was run.",
        icon="\N{WHITE HEAVY CHECK MARK}")
else:
    st.error(
        "This file no longer matches its recorded checksum - it has been "
        "edited since it was captured, and should not be treated as the "
        "original.",
        icon="\N{WARNING SIGN}")

st.info(
    "The notes above each cell are written for this page and are **not** in "
    "the notebook. Any comment inside a code block is the researchers' own.",
    icon="\N{INFORMATION SOURCE}")

# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------
left, right = st.columns([3, 2])

with left:
    titles = [section.title for section, _ in SC.by_section()]
    chosen = st.multiselect(
        "Sections", titles, default=titles,
        help="Narrow the page to the stages you want to read.")

with right:
    st.markdown("")
    expanded = st.toggle(
        "Open every cell", value=False,
        help="Off, each cell opens on click - easier to scan.")

st.markdown("")

# ---------------------------------------------------------------------------
# The code
# ---------------------------------------------------------------------------
for section, members in SC.by_section():
    if section.title not in chosen:
        continue

    st.markdown("### %s" % section.title)
    st.caption(section.blurb)

    for cell in members:
        label = "Cell %d  ·  %d lines" % (cell.number, cell.lines)
        with st.expander(label, expanded=expanded):
            if cell.note:
                st.caption(cell.note)
            st.code(cell.code, language="python", line_numbers=True)

    st.markdown("")

st.divider()

with open(SC.source_path(), encoding="utf-8") as handle:
    st.download_button(
        "Download the cells as one .py file",
        handle.read(), file_name=SC.CELL_FILE, mime="text/x-python")

notebook = SC.source_path(SC.NOTEBOOK_FILE)
if os.path.exists(notebook):
    with open(notebook, "rb") as handle:
        st.download_button(
            "Download the notebook itself (.ipynb)",
            handle.read(), file_name=SC.NOTEBOOK_FILE,
            mime="application/x-ipynb+json")
    st.caption(
        "The notebook carries its stored outputs as well, which the cell "
        "file does not."
    )
