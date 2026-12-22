"""Entry point: sets up the page and names the three sections.

Streamlit labels an automatically discovered page after its filename, which
would put "app" at the top of the sidebar. Declaring the pages here names them
instead, and keeps the order deliberate: the project page first, because it
carries the caveats the other two assume have been read.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from kinship import ui

ui.setup("Project")

st.navigation([
    st.Page("home.py", title="Project", icon=":material/home:", default=True),
    st.Page("pages/1_Relationship_testing.py", title="Relationship testing",
            icon=":material/biotech:"),
    st.Page("pages/2_The_research.py", title="The research",
            icon=":material/science:"),
]).run()
