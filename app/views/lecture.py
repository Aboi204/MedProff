from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from app.ui.i18n import is_rtl, t
from app.ui.jobs import (
    SPOKEN_WPM,
    get_job,
    render_job_progress,
    running_job,
    start_audio,
    start_resume,
)
from app.ui.state import render_audio_for_segment, require_api_key
from src.studio.lecture_engine import LECTURES_DIR, load_lecture_bundle
from src.studio.tts_engine import merge_audio_segments


def render_lecture(lecture_id: str) -> None:
    bundle = load_lecture_bundle(lecture_id)
    plan = bundle["plan"]
    segs = bundle["segments"]

    back_icon = ":material/arrow_forward:" if is_rtl() else ":material/arrow_back:"
    if st.button(t("back_to_library"), icon=back_icon, type="tertiary"):
        st.query_params.pop("lecture", None)
        st.rerun()

    st.title(plan.get("lecture_title", lecture_id))

    total_words = sum(s.get("word_count", 0) for s in segs)
    approx_minutes = max(1, round(total_words / SPOKEN_WPM)) if total_words else 0
    total_planned = len(plan.get("segments", []))
    st.caption(
        t(
            "lecture_meta",
            done=len(segs),
            total=total_planned,
            words=total_words,
            minutes=approx_minutes,
        )
    )

    any_running = running_job()
    lec_job = get_job(st.session_state.get(f"lec_job_{lecture_id}"))
    if any_running is not None and any_running.lecture_id == lecture_id:
        lec_job = any_running

    missing_text = max(0, total_planned - len(segs))
    missing_audio = [s for s in segs if not s.get("audio_path")]
    needs_completion = missing_text > 0 or bool(missing_audio) or (segs and not bundle["full_audio_path"])

    col_main, col_studio = st.columns([2.2, 1], gap="large")

    # --------------------------------------------------------------------------
    # STUDIO PANEL (Unified Full-Lecture Audio Player + Downloads + Chapters)
    # --------------------------------------------------------------------------
    with col_studio:
        with st.container(border=True, key="studio_panel"):
            st.subheader(t("studio_audio_title"))

            if bundle["full_audio_path"]:
                st.audio(bundle["full_audio_path"], format="audio/mp3")

            if lec_job is not None and lec_job.status == "running":
                render_job_progress(lec_job.id)
            else:
                if lec_job is not None and lec_job.status == "error":
                    st.error(t("gen_error_generic", exc=lec_job.error))
                elif lec_job is not None and lec_job.status == "cancelled":
                    st.warning(t("gen_cancelled_msg"))

                if missing_text > 0:
                    if st.button(
                        t("complete_lecture_btn"),
                        key=f"studio_complete_text_{lecture_id}",
                        type="primary",
                        icon=":material/play_arrow:",
                        use_container_width=True,
                        disabled=any_running is not None,
                    ):
                        if require_api_key():
                            job = start_resume(
                                lecture_id,
                                api_key=st.session_state["api_key"],
                                model=st.session_state["model"],
                                voice=st.session_state["voice"],
                                with_audio=bool(st.session_state.get("auto_audio", True)),
                            )
                            st.session_state[f"lec_job_{lecture_id}"] = job.id
                            st.rerun()
                elif segs:
                    if needs_completion:
                        btn_label = t("audio_complete_btn", n=len(missing_audio)) if missing_audio else t("audio_generate_btn")
                        btn_type = "primary"
                        btn_icon = ":material/play_arrow:"
                        regenerate = False
                    else:
                        btn_label = t("audio_regenerate_btn")
                        btn_type = "secondary"
                        btn_icon = ":material/graphic_eq:"
                        regenerate = True

                    if st.button(
                        btn_label,
                        key=f"studio_audio_action_{lecture_id}",
                        type=btn_type,
                        icon=btn_icon,
                        use_container_width=True,
                        disabled=any_running is not None,
                    ):
                        if require_api_key():
                            job = start_audio(
                                lecture_id,
                                api_key=st.session_state["api_key"],
                                voice=st.session_state["voice"],
                                regenerate=regenerate,
                            )
                            st.session_state[f"lec_job_{lecture_id}"] = job.id
                            st.rerun()

            full_script_md = "\n\n---\n\n".join(
                f"## {s['title']}\n\n{s['lecture']}" for s in segs
            )
            if bundle["full_audio_path"]:
                fp = Path(bundle["full_audio_path"])
                st.download_button(
                    t("download_mp3"),
                    data=fp.read_bytes(),
                    file_name=f"{lecture_id}.mp3",
                    mime="audio/mpeg",
                    icon=":material/download:",
                    use_container_width=True,
                )
            st.download_button(
                t("download_md"),
                data=full_script_md.encode("utf-8"),
                file_name=f"{lecture_id}.md",
                mime="text/markdown",
                icon=":material/description:",
                use_container_width=True,
            )

            st.divider()
            st.caption(t("current_voice_label", voice=st.session_state["voice"]))
            settings_page = st.session_state.get("_pages", {}).get("settings")
            if settings_page is not None:
                st.page_link(
                    settings_page,
                    label=t("change_voice_link"),
                    icon=":material/tune:",
                )

            if segs:
                st.divider()
                st.markdown(f"**{t('chapters_heading')}**")
                rows_html = []
                for idx, seg in enumerate(segs, 1):
                    dot_cls = "mp-dot--ready" if seg.get("audio_path") else "mp-dot--pending"
                    safe_title = html.escape(seg["title"])
                    rows_html.append(
                        f"<div class='mp-chapter-row'>"
                        f"<span class='mp-dot {dot_cls}'></span>"
                        f"<span>{idx}. {safe_title}</span>"
                        f"</div>"
                    )
                st.markdown(
                    f"<div class='mp-chapters'>{''.join(rows_html)}</div>",
                    unsafe_allow_html=True,
                )

    # --------------------------------------------------------------------------
    # MAIN READING COLUMN (Unified Continuous Lecture + Collapsed Advanced Tools)
    # --------------------------------------------------------------------------
    with col_main:
        if needs_completion and (lec_job is None or lec_job.status != "running"):
            with st.container(border=True, key="panel_incomplete_lecture"):
                col_msg, col_btn = st.columns([3, 1.3], gap="medium")
                with col_msg:
                    st.info(t("incomplete_lecture_banner"))
                with col_btn:
                    if st.button(
                        t("complete_lecture_btn"),
                        key=f"main_complete_btn_{lecture_id}",
                        type="primary",
                        icon=":material/play_arrow:",
                        use_container_width=True,
                        disabled=any_running is not None,
                    ):
                        if require_api_key():
                            if missing_text > 0:
                                job = start_resume(
                                    lecture_id,
                                    api_key=st.session_state["api_key"],
                                    model=st.session_state["model"],
                                    voice=st.session_state["voice"],
                                    with_audio=bool(st.session_state.get("auto_audio", True)),
                                )
                            else:
                                job = start_audio(
                                    lecture_id,
                                    api_key=st.session_state["api_key"],
                                    voice=st.session_state["voice"],
                                    regenerate=False,
                                )
                            st.session_state[f"lec_job_{lecture_id}"] = job.id
                            st.rerun()

        if not segs:
            st.info(t("no_segments_yet"))
            return

        with st.container(border=True, key="panel_full_lecture"):
            st.subheader(t("lecture_script_heading"))
            continuous_body = "\n\n".join(str(s.get("lecture") or "").strip() for s in segs if s.get("lecture"))
            with st.container(key="lectext_full"):
                st.markdown(continuous_body)

        with st.expander(t("advanced_tools_expander"), expanded=False):
            for idx, seg in enumerate(segs, 1):
                c_head, c_act = st.columns([3, 1.5])
                with c_head:
                    st.markdown(f"**{idx}. {seg['title']}**")
                    st.caption(t("word_count_label", words=seg.get("word_count", 0)))
                with c_act:
                    has_audio = bool(seg.get("audio_path"))
                    seg_btn_label = t("regen_segment_audio") if has_audio else t("gen_segment_audio")
                    if st.button(
                        seg_btn_label,
                        key=f"tts_one_{lecture_id}_{seg['segment_id']}",
                        icon=":material/refresh:",
                        type="tertiary",
                        use_container_width=True,
                        disabled=any_running is not None,
                    ):
                        if require_api_key():
                            with st.spinner(t("regen_segment_spinner")):
                                try:
                                    render_audio_for_segment(
                                        lecture_id,
                                        seg,
                                        st.session_state["voice"],
                                        st.session_state["api_key"],
                                    )
                                    refreshed = load_lecture_bundle(lecture_id)
                                    part_mp3s = [
                                        Path(s["audio_path"])
                                        for s in refreshed["segments"]
                                        if s.get("audio_path")
                                    ]
                                    if len(part_mp3s) == len(refreshed["segments"]) and part_mp3s:
                                        full_mp3 = LECTURES_DIR / lecture_id / "full_lecture.mp3"
                                        merge_audio_segments(part_mp3s, full_mp3)
                                    st.rerun()
                                except Exception as exc:
                                    st.error(t("regen_segment_error", exc=exc))
                if seg.get("audio_path"):
                    st.audio(seg["audio_path"], format="audio/mp3")
                if idx < len(segs):
                    st.divider()
