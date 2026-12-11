from __future__ import annotations

import html

import streamlit as st

from app.ui.i18n import t
from app.views.lecture import render_lecture
from src.studio.lecture_engine import (
    LECTURES_DIR,
    import_demo_alpha_blockers_lecture,
    list_saved_lectures,
)

DEMO_ID = "demo_alpha_blockers_fouda_4_4"


def _is_valid_lecture_id(lecture_id: str | None) -> bool:
    if not lecture_id or "/" in lecture_id or "\\" in lecture_id or ".." in lecture_id:
        return False
    return (LECTURES_DIR / lecture_id / "plan.json").exists()


def _status_pill(item: dict) -> tuple[str, str]:
    if item.get("has_full_audio"):
        return t("status_audio_ready"), "mp-pill--ok"
    if item.get("segments_done", 0) < item.get("segments_total", 0):
        return t("status_incomplete"), "mp-pill--warn"
    return t("status_text_only"), "mp-pill--neutral"


def render() -> None:
    pending_open = st.session_state.pop("open_lecture", None)
    if pending_open and _is_valid_lecture_id(pending_open):
        st.query_params["lecture"] = pending_open

    selected_id = st.query_params.get("lecture")
    if isinstance(selected_id, list):
        selected_id = selected_id[0] if selected_id else None

    if selected_id:
        if _is_valid_lecture_id(selected_id):
            render_lecture(selected_id)
            return
        st.query_params.pop("lecture", None)

    # Library Header
    col_h, col_cta = st.columns([3, 1], vertical_alignment="center")
    with col_h:
        st.title(t("library_title"))
        st.markdown(
            f"<p class='mp-subtitle'>{html.escape(t('library_subtitle'))}</p>",
            unsafe_allow_html=True,
        )
    with col_cta:
        if st.button(
            t("new_lecture_btn"),
            type="primary",
            icon=":material/add:",
            use_container_width=True,
        ):
            st.switch_page(st.session_state["_pages"]["new"])

    saved = list_saved_lectures()

    if not saved:
        with st.container(border=True, key="panel_empty"):
            st.subheader(t("empty_title"))
            st.write(t("empty_desc"))
            c_demo, c_new = st.columns(2)
            with c_demo:
                if st.button(
                    t("empty_demo_btn"),
                    type="secondary",
                    icon=":material/headphones:",
                    use_container_width=True,
                ):
                    try:
                        demo_id = import_demo_alpha_blockers_lecture()
                        st.query_params["lecture"] = demo_id
                        st.rerun()
                    except Exception as exc:
                        st.error(t("demo_import_error", exc=exc))
            with c_new:
                if st.button(
                    t("empty_new_btn"),
                    type="primary",
                    icon=":material/upload_file:",
                    use_container_width=True,
                ):
                    st.switch_page(st.session_state["_pages"]["new"])
        return

    cards: list[dict] = []
    if DEMO_ID not in {item["lecture_id"] for item in saved}:
        cards.append({"is_demo": True, "lecture_id": DEMO_ID})
    for item in saved:
        cards.append({"is_demo": False, **item})

    for row_start in range(0, len(cards), 3):
        row_items = cards[row_start : row_start + 3]
        cols = st.columns(3, gap="medium")
        for col_idx, item in enumerate(row_items):
            card_idx = row_start + col_idx
            with cols[col_idx]:
                with st.container(border=True, key=f"lec_card_{card_idx}"):
                    if item["is_demo"]:
                        st.markdown(
                            f"<div class='mp-card-title'>{html.escape(t('demo_card_title'))}</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"<div class='mp-card-meta'>{html.escape(t('demo_card_desc'))}</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"<span class='mp-pill mp-pill--ok'>{html.escape(t('status_audio_ready'))}</span>",
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            t("demo_card_btn"),
                            key="open_demo_card",
                            type="secondary",
                            use_container_width=True,
                        ):
                            try:
                                demo_id = import_demo_alpha_blockers_lecture()
                                st.query_params["lecture"] = demo_id
                                st.rerun()
                            except Exception as exc:
                                st.error(t("demo_import_error", exc=exc))
                    else:
                        title_safe = html.escape(item["title"])
                        meta_safe = html.escape(
                            t(
                                "segments_progress",
                                done=item["segments_done"],
                                total=item["segments_total"],
                            )
                        )
                        pill_txt, pill_cls = _status_pill(item)
                        st.markdown(
                            f"<div class='mp-card-title'>{title_safe}</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"<div class='mp-card-meta'>{meta_safe}</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"<span class='mp-pill {pill_cls}'>{html.escape(pill_txt)}</span>",
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            t("open_btn"),
                            key=f"open_lec_{item['lecture_id']}",
                            type="secondary",
                            use_container_width=True,
                        ):
                            st.query_params["lecture"] = item["lecture_id"]
                            st.rerun()
