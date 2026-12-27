"""TexLens AI — Multipage Streamlit Application Entrypoint.

Uses st.navigation(..., position="hidden") paired with custom sidebar links
via st.page_link so that the SVG logo, brand name, and tagline always render
at the very top of the sidebar ABOVE the navigation menu.

Run with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from config import BASE_DIR
from src.ui_utils import inject_theme_css, render_sidebar

LOGO_PATH = BASE_DIR / "assets" / "texlens_logo.svg"

st.set_page_config(
    page_title="TexLens AI — Intelligent Textile Visual Search",
    page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else ":material/texture:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme_css()

overview_page = st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True)
visual_search_page = st.Page("pages/visual_search.py", title="Visual Search", icon=":material/image_search:")
gallery_page = st.Page("pages/fabric_gallery.py", title="Fabric Gallery", icon=":material/grid_view:")
evaluation_page = st.Page("pages/evaluation.py", title="Evaluation", icon=":material/analytics:")
about_page = st.Page("pages/about_project.py", title="About Project", icon=":material/info:")

all_pages = [
    overview_page,
    visual_search_page,
    gallery_page,
    evaluation_page,
    about_page,
]

# Hide Streamlit's default multipage navigation so branding sits cleanly above our links
current_page = st.navigation(all_pages, position="hidden")

nav_items = [
    (overview_page, "Overview", ":material/dashboard:"),
    (visual_search_page, "Visual Search", ":material/image_search:"),
    (gallery_page, "Fabric Gallery", ":material/grid_view:"),
    (evaluation_page, "Evaluation", ":material/analytics:"),
    (about_page, "About Project", ":material/info:"),
]
render_sidebar(nav_items)

current_page.run()
