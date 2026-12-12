from __future__ import annotations

import html

import altair as alt
import streamlit as st

from app.ui.i18n import t
from app.ui.jobs import (
    estimate_range,
    get_job,
    render_job_progress,
    running_job,
    start_generate,
    start_resume,
)
from app.ui.state import require_api_key
from src.studio.lecture_engine import DEPTH_PRESETS, estimate_concept_density
from src.studio.pdf_parser import extract_pdf_pages


def _render_stepper(active_step: int) -> None:
    steps = [
        (1, t("step_source")),
        (2, t("step_anatomy")),
        (3, t("step_generate")),
    ]
    parts: list[str] = []
    for idx, (num, label) in enumerate(steps):
        if num < active_step:
            cls = "mp-step mp-step--done"
        elif num == active_step:
            cls = "mp-step mp-step--active"
        else:
            cls = "mp-step"
        parts.append(
            f"<span class='{cls}'>"
            f"<span class='mp-step-num'>{num}</span>"
            f"<span>{html.escape(label)}</span>"
            f"</span>"
        )
        if idx < len(steps) - 1:
            parts.append("<span class='mp-step-sep'></span>")
    st.markdown(f"<div class='mp-stepper'>{''.join(parts)}</div>", unsafe_allow_html=True)


def _render_density_chart(pdf_data: dict) -> None:
    pages = pdf_data.get("pages", [])
    if not pages:
        return
    visual_set = set(pdf_data.get("visual_pages", []))
    rows = [
        {
            "page": p["page_num"],
            "words": p["words"],
            "kind": "visual" if p["page_num"] in visual_set else "text",
        }
        for p in pages
    ]
    chart = (
        alt.Chart(alt.Data(values=rows))
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("page:O", title=t("chart_page"), axis=alt.Axis(labelAngle=0)),
            y=alt.Y("words:Q", title=t("chart_words"), axis=alt.Axis(format="d", tickMinStep=1)),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["text", "visual"], range=["#0B57D0", "#7CACF8"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("page:O", title=t("chart_page")),
                alt.Tooltip("words:Q", title=t("chart_words")),
            ],
        )
        .properties(height=140)
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption(t("chart_caption"))


def render() -> None:
    st.title(t("new_title"))

    api_key = st.session_state.get("api_key", "")
    if not api_key.strip():
        with st.container(border=True, key="panel_key_warn"):
            st.info(t("missing_key_banner"))
            settings_page = st.session_state.get("_pages", {}).get("settings")
            if settings_page is not None:
                st.page_link(
                    settings_page,
                    label=t("go_to_settings"),
                    icon=":material/settings:",
                )

    session_job = get_job(st.session_state.get("gen_job_id"))
    global_running = running_job()

    if session_job is not None:
        active_step = 3
    elif "parsed_pdf" in st.session_state:
        active_step = 2
    else:
        active_step = 1
    _render_stepper(active_step)

    if global_running is not None and (session_job is None or session_job.id != global_running.id):
        with st.container(border=True, key="panel_global_progress"):
            st.info(t("job_running_elsewhere"))
            render_job_progress(global_running.id)

    # --------------------------------------------------------------------------
    # STEP 1: SOURCE PDF & DEPTH
    # --------------------------------------------------------------------------
    with st.container(border=True, key="panel_source"):
        st.subheader(t("source_panel_title"))
        col1, col2 = st.columns([1.4, 1.6], gap="large")
        with col1:
            uploaded_pdf = st.file_uploader(t("upload_label"), type=["pdf"])
        with col2:
            depth_key = (
                st.segmented_control(
                    t("depth_label"),
                    options=list(DEPTH_PRESETS.keys()),
                    format_func=lambda k: t(f"depth_{k}"),
                    default="standard",
                )
                or "standard"
            )
            st.caption(t(f"depth_desc_{depth_key}"))

        if uploaded_pdf is not None:
            raw_bytes = uploaded_pdf.getvalue()
            if st.session_state.get("parsed_pdf_name") != uploaded_pdf.name:
                with st.spinner(t("parsing_spinner")):
                    pdf_data = extract_pdf_pages(raw_bytes, filename=uploaded_pdf.name)
                    st.session_state["parsed_pdf"] = pdf_data
                    st.session_state["parsed_pdf_bytes"] = raw_bytes
                    st.session_state["parsed_pdf_name"] = uploaded_pdf.name
                    st.session_state.pop("gen_job_id", None)
                    st.rerun()

    # --------------------------------------------------------------------------
    # STEP 2: FILE ANATOMY & ETA -> ONE-CLICK START
    # --------------------------------------------------------------------------
    if "parsed_pdf" in st.session_state:
        pdf_data = st.session_state["parsed_pdf"]
        visual_pages = pdf_data.get("visual_pages", [])
        with_audio = bool(st.session_state.get("auto_audio", True))

        with st.container(border=True, key="panel_anatomy"):
            st.subheader(t("anatomy_title"))
            st.markdown(f"**{pdf_data['title']}**")

            st.markdown(
                f"""
                <div class="mp-stats mp-stats--4">
                    <div class="mp-stat">
                        <div class="mp-stat-val">{pdf_data['total_pages']}</div>
                        <div class="mp-stat-lbl">{html.escape(t('stat_pages'))}</div>
                    </div>
                    <div class="mp-stat">
                        <div class="mp-stat-val">{pdf_data.get('non_empty_pages', 0)}</div>
                        <div class="mp-stat-lbl">{html.escape(t('stat_text_pages'))}</div>
                    </div>
                    <div class="mp-stat">
                        <div class="mp-stat-val">{pdf_data['total_words']:,}</div>
                        <div class="mp-stat-lbl">{html.escape(t('stat_words'))}</div>
                    </div>
                    <div class="mp-stat">
                        <div class="mp-stat-val">{len(visual_pages)}</div>
                        <div class="mp-stat-lbl">{html.escape(t('stat_visuals'))}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            _render_density_chart(pdf_data)

            est = estimate_range(
                depth_key,
                len(visual_pages),
                with_audio,
                num_pages=pdf_data["total_pages"],
                total_words=pdf_data["total_words"],
                concept_density=estimate_concept_density(pdf_data.get("full_text", ""))["concept_units"],
            )
            if with_audio:
                audio_num = f"{est['audio_min_lo']}–{est['audio_min_hi']}"
                unit_lbl = "دقيقة" if st.session_state.get("lang", "ar") == "ar" else "min"
                audio_html = f"≈ <span dir='ltr' style='unicode-bidi: isolate;'>{html.escape(audio_num)}</span> {unit_lbl}"
            else:
                audio_html = "—"

            gen_num = f"{est['gen_min_lo']}–{est['gen_min_hi']}"
            unit_lbl = "دقيقة" if st.session_state.get("lang", "ar") == "ar" else "min"
            gen_html = f"≈ <span dir='ltr' style='unicode-bidi: isolate;'>{html.escape(gen_num)}</span> {unit_lbl}"

            st.markdown(
                f"""
                <div class="mp-stats mp-stats--2">
                    <div class="mp-stat">
                        <div class="mp-stat-val">{audio_html}</div>
                        <div class="mp-stat-lbl">{html.escape(t('est_audio_len'))}</div>
                    </div>
                    <div class="mp-stat">
                        <div class="mp-stat-val">{gen_html}</div>
                        <div class="mp-stat-lbl">{html.escape(t('est_gen_time'))}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(t("est_note"))

            done_for_current = (
                session_job is not None
                and session_job.status == "done"
                and bool(session_job.lecture_id)
            )
            if done_for_current:
                col_d1, col_d2 = st.columns([2, 1], gap="small")
                with col_d1:
                    if st.button(
                        t("open_lecture_btn"),
                        key="open_done_top_btn",
                        type="primary",
                        icon=":material/open_in_new:",
                        use_container_width=True,
                    ):
                        st.session_state["open_lecture"] = session_job.lecture_id
                        st.session_state.pop("gen_job_id", None)
                        st.switch_page(st.session_state["_pages"]["library"])
                with col_d2:
                    if st.button(
                        t("new_file_btn"),
                        key="reset_new_file_btn",
                        type="secondary",
                        icon=":material/add_circle:",
                        use_container_width=True,
                    ):
                        for k in ("parsed_pdf", "parsed_pdf_bytes", "parsed_pdf_name", "gen_job_id"):
                            st.session_state.pop(k, None)
                        st.rerun()
            else:
                start_disabled = global_running is not None or not api_key.strip()
                if st.button(
                    t("start_generate_btn"),
                    type="primary",
                    icon=":material/play_arrow:",
                    disabled=start_disabled,
                ):
                    if require_api_key():
                        job = start_generate(
                            pdf_data,
                            st.session_state.get("parsed_pdf_bytes"),
                            depth_key,
                            api_key=st.session_state["api_key"],
                            model=st.session_state["model"],
                            voice=st.session_state["voice"],
                            with_audio=with_audio,
                        )
                        st.session_state["gen_job_id"] = job.id
                        st.rerun()

    # --------------------------------------------------------------------------
    # STEP 3: PROGRESS BAR ONLY (NO TEXT, NO THINKING)
    # --------------------------------------------------------------------------
    if session_job is not None:
        with st.container(border=True, key="panel_progress"):
            if session_job.status == "running":
                render_job_progress(session_job.id)
            elif session_job.status == "done":
                st.success(
                    t("gen_done_msg") if session_job.with_audio else t("gen_text_only_msg")
                )
                if st.button(
                    t("open_lecture_btn"),
                    type="primary",
                    icon=":material/open_in_new:",
                ):
                    st.session_state["open_lecture"] = session_job.lecture_id
                    st.session_state.pop("gen_job_id", None)
                    st.switch_page(st.session_state["_pages"]["library"])
            elif session_job.status == "cancelled":
                st.warning(t("gen_cancelled_msg"))
                col_c1, col_c2 = st.columns(2, gap="small")
                if session_job.lecture_id:
                    with col_c1:
                        if st.button(
                            t("resume_btn"),
                            type="primary",
                            icon=":material/play_arrow:",
                            disabled=global_running is not None,
                        ):
                            if require_api_key():
                                new_job = start_resume(
                                    session_job.lecture_id,
                                    api_key=st.session_state["api_key"],
                                    model=st.session_state["model"],
                                    voice=st.session_state["voice"],
                                    with_audio=bool(st.session_state.get("auto_audio", True)),
                                )
                                st.session_state["gen_job_id"] = new_job.id
                                st.rerun()
                    with col_c2:
                        if st.button(
                            t("open_lecture_btn"),
                            icon=":material/open_in_new:",
                        ):
                            st.session_state["open_lecture"] = session_job.lecture_id
                            st.session_state.pop("gen_job_id", None)
                            st.switch_page(st.session_state["_pages"]["library"])
            else:
                st.error(t("gen_error_generic", exc=session_job.error))
                if session_job.lecture_id:
                    if st.button(
                        t("resume_btn"),
                        type="primary",
                        icon=":material/play_arrow:",
                        disabled=global_running is not None,
                    ):
                        if require_api_key():
                            new_job = start_resume(
                                session_job.lecture_id,
                                api_key=st.session_state["api_key"],
                                model=st.session_state["model"],
                                voice=st.session_state["voice"],
                                with_audio=bool(st.session_state.get("auto_audio", True)),
                            )
                            st.session_state["gen_job_id"] = new_job.id
                            st.rerun()
                elif "parsed_pdf" in st.session_state:
                    if st.button(
                        t("retry_btn"),
                        type="primary",
                        icon=":material/refresh:",
                        disabled=global_running is not None,
                    ):
                        if require_api_key():
                            new_job = start_generate(
                                st.session_state["parsed_pdf"],
                                st.session_state.get("parsed_pdf_bytes"),
                                depth_key,
                                api_key=st.session_state["api_key"],
                                model=st.session_state["model"],
                                voice=st.session_state["voice"],
                                with_audio=bool(st.session_state.get("auto_audio", True)),
                            )
                            st.session_state["gen_job_id"] = new_job.id
                            st.rerun()
