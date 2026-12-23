"""Entry point: sets up the page and names the three sections.

The page files live in views/ rather than pages/ deliberately. A pages/
directory is magic to Streamlit: it routes those URLs itself, straight to the
file, without running this script - so st.navigation never executed and a
visitor landing directly on /The_research got the filesystem's own page names,
with "app" at the top of the sidebar. Outside pages/ there is no second
routing mechanism to disagree with this one.

The order is deliberate too: the project page first, because it carries the
caveats the other two assume have been read.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from kinship import ui

ui.setup("Project")

st.navigation([
    st.Page("home.py", title="Project", icon=":material/home:", default=True),
    st.Page("views/relationship_testing.py", title="Relationship testing",
            icon=":material/biotech:", url_path="Relationship_testing"),
    st.Page("views/research.py", title="The research",
            icon=":material/science:", url_path="The_research"),
    st.Page("views/source_code.py", title="The original code",
            icon=":material/code:", url_path="The_original_code"),
]).run()
