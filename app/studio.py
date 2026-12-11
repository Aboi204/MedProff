from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ENV_PATH = REPO_ROOT / ".env"
load_dotenv(ENV_PATH)

st.set_page_config(
    page_title="MedProff Studio",
    page_icon=":material/graphic_eq:",
    layout="wide",
)

from app.ui.i18n import t
from app.ui.state import init_state
from app.ui.theme import inject_css
from app.views import library, new_lecture, settings

init_state()
inject_css()

p_library = st.Page(
    library.render,
    title=t("nav_library"),
    icon=":material/library_books:",
    url_path="library",
    default=True,
)
p_new = st.Page(
    new_lecture.render,
    title=t("nav_new"),
    icon=":material/add_circle:",
    url_path="new",
)
p_settings = st.Page(
    settings.render,
    title=t("nav_settings"),
    icon=":material/settings:",
    url_path="settings",
)

st.session_state["_pages"] = {
    "library": p_library,
    "new": p_new,
    "settings": p_settings,
}

pg = st.navigation([p_library, p_new, p_settings], position="top")
pg.run()
