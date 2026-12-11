from __future__ import annotations

import os

import streamlit as st
from dotenv import set_key

from app.ui.i18n import t
from app.ui.state import ENV_PATH, MODEL_OPTIONS, VOICE_OPTIONS


def render() -> None:
    st.title(t("settings_title"))

    # --------------------------------------------------------------------------
    # API KEY
    # --------------------------------------------------------------------------
    with st.container(border=True, key="panel_api"):
        st.subheader(t("api_section_title"))
        entered_key = st.text_input(
            t("api_key_label"),
            value=st.session_state.get("api_key", ""),
            type="password",
            key="_w_api_key",
            help=t("api_key_help"),
        )
        st.session_state["api_key"] = entered_key

        c_save, c_link = st.columns(2)
        with c_save:
            if st.button(
                t("save_env_btn"),
                type="primary",
                icon=":material/save:",
                use_container_width=True,
            ):
                if entered_key.strip():
                    ENV_PATH.touch(exist_ok=True)
                    set_key(str(ENV_PATH), "GEMINI_API_KEY", entered_key.strip())
                    os.environ["GEMINI_API_KEY"] = entered_key.strip()
                    st.success(t("save_env_ok"))
                else:
                    st.warning(t("save_env_empty"))
        with c_link:
            st.link_button(
                t("get_free_key_link"),
                "https://aistudio.google.com/apikey",
                icon=":material/open_in_new:",
                use_container_width=True,
            )

    # --------------------------------------------------------------------------
    # VOICE PERSONA
    # --------------------------------------------------------------------------
    with st.container(border=True, key="panel_voice"):
        st.subheader(t("voice_section_title"))
        cur_voice = st.session_state.get("voice", "Charon")
        voice_idx = VOICE_OPTIONS.index(cur_voice) if cur_voice in VOICE_OPTIONS else 0
        voice_captions = [
            t("voice_charon_desc"),
            t("voice_orus_desc"),
            t("voice_fenrir_desc"),
            t("voice_puck_desc"),
        ]
        chosen_voice = st.radio(
            t("voice_section_title"),
            options=VOICE_OPTIONS,
            index=voice_idx,
            captions=voice_captions,
            key="_w_voice",
            label_visibility="collapsed",
        )
        st.session_state["voice"] = chosen_voice

    # --------------------------------------------------------------------------
    # INTERFACE LANGUAGE
    # --------------------------------------------------------------------------
    with st.container(border=True, key="panel_lang"):
        st.subheader(t("language_section_title"))
        cur_lang = st.session_state.get("lang", "ar")
        chosen_lang = st.segmented_control(
            t("language_section_title"),
            options=["ar", "en"],
            default=cur_lang,
            format_func=lambda code: t(f"lang_{code}"),
            key="_w_lang",
            label_visibility="collapsed",
        )
        if chosen_lang and chosen_lang != cur_lang:
            st.session_state["lang"] = chosen_lang
            st.rerun()

    # --------------------------------------------------------------------------
    # ADVANCED OPTIONS (MODEL & DEFAULT AUTO AUDIO)
    # --------------------------------------------------------------------------
    with st.expander(t("advanced_expander")):
        cur_model = st.session_state.get("model", MODEL_OPTIONS[0])
        model_idx = MODEL_OPTIONS.index(cur_model) if cur_model in MODEL_OPTIONS else 0
        chosen_model = st.selectbox(
            t("model_label"),
            options=MODEL_OPTIONS,
            index=model_idx,
            key="_w_model",
            help=t("model_help"),
        )
        st.session_state["model"] = chosen_model

        auto_audio = st.toggle(
            t("default_auto_audio"),
            value=st.session_state.get("auto_audio", True),
            key="_w_auto_audio",
        )
        st.session_state["auto_audio"] = auto_audio
