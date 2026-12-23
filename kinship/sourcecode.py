"""The original Colab notebook, read for display.

The research was written in a single Colab notebook, 7006.3.ipynb. A copy
of it, and of its code cells pulled out into one file, sit untouched in
notebooks/original_colab/ as the provenance record for everything in this
repository. That record only works if it stays byte-for-byte what the
researchers ran, so nothing here writes to it, and nothing here edits a
line of it on the way to the screen: SOURCE_SHA256 below is checked by the
test suite against the file on disk.

Raw cells in notebook order are hard to read - 42 of them, some 500 lines
long, with no headings and the odd stray blank. So this module arranges
them without altering them. SECTIONS groups the cells into the nine stages
the notebook actually moves through, and NOTES carries one plain-English
line per cell saying what it does.

Those notes are mine, not the researchers'. Any comment inside a cell is
theirs. The page keeps the two visibly apart, because a reader deserves to
know which words came with the code.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Dict, List, NamedTuple, Optional

SOURCE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "notebooks", "original_colab")

CELL_FILE = "colab_cells.py"
NOTEBOOK_FILE = "7006.3.ipynb"

#: The file as the researchers ran it. Checked by the test suite; if this
#: stops matching, the provenance record has been edited and the figures in
#: this repository no longer trace back to anything.
SOURCE_SHA256 = \
    "16d0f845d72af90a1fbadaa0e4744d6cfe1d9f987c7e8d5f9d5dd8e5cd785aa1"

CELL_MARKER = re.compile(r"^# %% ===== CELL (\d+) =====$", re.M)


# --------------------------------------------------------------------------
# What each cell does. One line each, in plain English, written here rather
# than inserted into the notebook.
# --------------------------------------------------------------------------

NOTES: Dict[int, str] = {
    0: "Installs the model libraries and reports whether Colab gave the "
       "session a GPU.",
    1: "Mounts Google Drive, where the dataset lives.",
    2: "Imports everything the notebook uses, from pandas through to "
       "torch-geometric.",
    3: "Points at the dataset on Drive.",
    4: "Reads it.",
    5: "Loads it again and shows the first rows - a sanity check that the "
       "columns arrived as expected.",
    6: "Prints the shape and dtypes.",
    7: "Recovers the 24 locus names from the column headers, which are "
       "written `<Locus>_a_p1` and so on.",
    8: "Empty.",
    9: "Looks for duplicate STR profiles. Two identical profiles across 24 "
       "loci would mean a data fault, not a coincidence.",
    10: "The feature engineering, and the heart of the input side: IBS "
        "counts, parent-child compatibility, opposing homozygotes and the "
        "allele-distance statistics, computed per pair.",
    11: "Runs that extraction over every pair to build the model matrix.",
    12: "Sets up GroupKFold so that whole pedigrees, never individuals, are "
        "split - the guard against a relative of the test pair sitting in "
        "the training set.",
    13: "The group-aware train/test split, and the grid searches for the "
        "tree models.",
    14: "XGBoost end to end: GroupKFold, GridSearchCV, then the full "
        "evaluation that produces its row of Table I.",
    15: "Class weights for the imbalanced label counts.",
    16: "Assembles the summary table comparing all eight models on "
        "cross-validation and test.",
    17: "SHAP on the best model, with the force plot reserved for XGBoost.",
    18: "Empty.",
    19: "The SHAP run that produced the importance figure on the research "
        "page.",
    20: "Empty.",
    21: "Empty.",
    22: "The 24-locus input form, with an XGBoost prediction and a SHAP "
        "explanation for whatever is typed in. This is the cell the "
        "Relationship testing page here replaces.",
    23: "The interactive comparison of the model's prediction against the "
        "likelihood-ratio method - the benchmark the research page "
        "reports, and the cell whose per-locus index formulas this "
        "repository rebuilt.",
    24: "Installs transformers for the SciBERT stage.",
    25: "Points at the CSV of report text used to train the classifier.",
    26: "Splits it into train, validation and test.",
    27: "Loads the `allenai/scibert_scivocab_uncased` checkpoint.",
    28: "Counts the labels - eleven of them, one per relationship and "
        "decision pair.",
    29: "Tokenises, and moves the model to the GPU.",
    30: "The training function, taking learning rate and epochs so the "
        "next cell can sweep them.",
    31: "Plots the training metrics once the best run is chosen.",
    32: "Empty.",
    33: "Scores the chosen model on the held-out test set. This is where "
        "the 93.0% comes from.",
    34: "Reloads the fine-tuned model for inference.",
    35: "The eleven report templates, written by the researchers. SciBERT "
        "does not compose these - it picks which one applies. They are "
        "reproduced verbatim in kinship/conclusions.py.",
    36: "Builds the input text SciBERT classifies: alleged relationship, "
        "prediction, accuracy, locus count, top features and IBS summary.",
    37: "The output box for the drafted conclusion.",
    38: "Maps the form's relationship labels onto the index functions.",
    39: "The handler behind the compare button: scores the pair both ways, "
        "runs SciBERT, prints the conclusion.",
    40: "Wires the handler to the button.",
    41: "Prints the prompt that starts the form.",
}


class Section(NamedTuple):
    title: str
    cells: range
    blurb: str


SECTIONS: List[Section] = [
    Section("Setup and data", range(0, 6),
            "Install, mount Drive, import, read the dataset."),
    Section("Exploration and quality checks", range(6, 10),
            "Shape, dtypes, the locus names recovered from the column "
            "headers, and a duplicate-profile check."),
    Section("Feature engineering", range(10, 12),
            "The 17 features. Everything the models see is built here, so "
            "this is the cell to read if you read only one."),
    Section("Splitting and tuning", range(12, 14),
            "GroupKFold at pedigree level, then the hyperparameter "
            "searches."),
    Section("Training and comparison", range(14, 17),
            "The eight architectures, and the summary table that becomes "
            "Table I."),
    Section("Explainability", range(17, 22),
            "SHAP on the best model."),
    Section("The interactive tools", range(22, 24),
            "The input form and the comparison against the likelihood "
            "ratio. These two cells are what this site rebuilds."),
    Section("SciBERT", range(24, 35),
            "Fine-tuning the eleven-class classifier that selects a "
            "conclusion template."),
    Section("Report drafting", range(35, 42),
            "The templates themselves, the text fed to the classifier, and "
            "the button that runs the whole thing."),
]


class Cell(NamedTuple):
    number: int
    code: str
    note: str

    @property
    def is_empty(self) -> bool:
        return not self.code.strip()

    @property
    def lines(self) -> int:
        return len(self.code.strip().split("\n")) if self.code.strip() else 0


def source_path(name: str = CELL_FILE) -> str:
    return os.path.join(SOURCE_DIR, name)


def read_source() -> Optional[str]:
    """The raw file, exactly as it sits on disk, or None if it is absent."""
    path = source_path()
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def digest() -> Optional[str]:
    """sha256 of the raw bytes, for comparison with SOURCE_SHA256."""
    path = source_path()
    if not os.path.exists(path):
        return None
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def is_unmodified() -> bool:
    return digest() == SOURCE_SHA256


def cells() -> List[Cell]:
    """Every cell in notebook order, code untouched."""
    text = read_source()
    if text is None:
        return []

    pieces = CELL_MARKER.split(text)
    found = []
    for index in range(1, len(pieces), 2):
        number = int(pieces[index])
        found.append(Cell(number, pieces[index + 1].strip("\n"),
                          NOTES.get(number, "")))
    return found


def by_section() -> List[tuple]:
    """(Section, [Cell]) pairs, empty cells dropped.

    A cell the notebook left blank is still numbered, so the numbering here
    stays the notebook's and simply skips the gaps.
    """
    found = {cell.number: cell for cell in cells()}
    grouped = []
    for section in SECTIONS:
        members = [found[n] for n in section.cells
                   if n in found and not found[n].is_empty]
        if members:
            grouped.append((section, members))
    return grouped


def stats() -> Dict[str, int]:
    found = cells()
    live = [cell for cell in found if not cell.is_empty]
    return {
        "cells": len(found),
        "with code": len(live),
        "lines": sum(cell.lines for cell in live),
        "sections": len(SECTIONS),
    }
