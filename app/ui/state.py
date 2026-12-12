from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from app.ui.i18n import t
from src.studio.lecture_engine import LECTURES_DIR
from src.studio.tts_engine import synthesize_gemini_tts

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"

MODEL_OPTIONS = [
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-flash-latest",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
]

VOICE_OPTIONS = ["Charon", "Orus", "Fenrir", "Puck"]


def init_state() -> None:
    if "api_key" not in st.session_state:
        st.session_state["api_key"] = os.getenv("GEMINI_API_KEY", "")
    if "voice" not in st.session_state:
        st.session_state["voice"] = "Charon"
    if "model" not in st.session_state:
        st.session_state["model"] = MODEL_OPTIONS[0]
    if "auto_audio" not in st.session_state:
        st.session_state["auto_audio"] = True
    if "lang" not in st.session_state:
        st.session_state["lang"] = "ar"


def require_api_key() -> bool:
    api_key = st.session_state.get("api_key", "")
    if not api_key or not api_key.strip():
        st.error(t("api_key_required_error"))
        return False
    return True


def render_audio_for_segment(
    lecture_id: str,
    seg: dict,
    voice_name: str,
    api_key: str,
) -> tuple[Path, str]:
    out_mp3 = LECTURES_DIR / lecture_id / "audio" / f"{seg['segment_id']}.mp3"
    return synthesize_gemini_tts(
        seg["lecture"],
        out_mp3,
        api_key=api_key.strip(),
        voice_name=voice_name,
    )
