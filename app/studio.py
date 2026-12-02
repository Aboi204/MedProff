from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv, set_key

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.studio.lecture_engine import (
    DEPTH_PRESETS,
    LECTURES_DIR,
    generate_segment,
    import_demo_alpha_blockers_lecture,
    init_concept_ledger,
    list_saved_lectures,
    load_lecture_bundle,
    make_lecture_id,
    plan_lecture,
    save_lecture_plan,
    save_segment_result,
    update_concept_ledger,
)
from src.studio.pdf_parser import extract_pdf_pages
from src.studio.tts_engine import (
    merge_audio_segments,
    synthesize_gemini_tts,
)

ENV_PATH = REPO_ROOT / ".env"
load_dotenv(ENV_PATH)

st.set_page_config(
    page_title="MedProff Studio — شرح جميع مواد الطب بمنهجية د. فودة",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"], .stMarkdown, .stTextInput, .stSelectbox, .stRadio, .stAlert {
        direction: rtl;
        text-align: right;
    }
    .stMarkdown p, .stMarkdown li {
        font-size: 1.04rem;
        line-height: 1.9;
    }
    .thinking-box {
        background: #0b1220;
        border-right: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        color: #cbd5e1;
        font-size: 0.95rem;
        margin-bottom: 0.8rem;
    }
    code, pre {
        direction: ltr;
        unicode-bidi: embed;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

VOICE_PERSONAS = {
    "Charon": "Charon — أستاذ جامعي هادئ ورصين (مُوصى به)",
    "Orus": "Orus — صوت عميق وقور",
    "Fenrir": "Fenrir — صوت دافئ واضح",
    "Puck": "Puck — نبرة أسرع ونشيطة",
}


def _require_api_key(api_key: str) -> bool:
    if not api_key or not api_key.strip():
        st.error(
            "مطلوب إدخال مفتاح `GEMINI_API_KEY` المجاني في الشريط الجانبي لتشغيل الشرح والصوت العصبي الحديث "
            "(`Gemini Native TTS`). احصل عليه مجاناً بدون بطاقة من: https://aistudio.google.com/apikey"
        )
        return False
    return True


def _render_audio_for_segment(lecture_id: str, seg: dict, voice_name: str, api_key: str) -> tuple[Path, str]:
    out_mp3 = LECTURES_DIR / lecture_id / "audio" / f"{seg['segment_id']}.mp3"
    return synthesize_gemini_tts(
        seg["lecture"],
        out_mp3,
        api_key=api_key.strip(),
        voice_name=voice_name,
    )


# ==============================================================================
# SIDEBAR: API Key, Model, Modern Voice Persona, & Local Lecture Library
# ==============================================================================
with st.sidebar:
    st.title("🩺 MedProff Studio")
    st.caption("شرح جميع مواد الطب بالمنهجية الاستنباطية لأ.د. فودة + Gemini Native Audio")

    st.subheader("🔑 إعدادات الذكاء الاصطناعي")
    default_key = os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "مفتاح Google AI Studio المجاني (GEMINI_API_KEY)",
        value=default_key,
        type="password",
        help="يمكنك إدخال أكثر من مفتاح مفصولين بفاصلة (key1,key2) للتدوير التلقائي عند حد الحصة المجانية.",
    )
    if st.button("💾 حفظ المفتاح محلياً في .env", use_container_width=True):
        if api_key.strip():
            ENV_PATH.touch(exist_ok=True)
            set_key(str(ENV_PATH), "GEMINI_API_KEY", api_key.strip())
            os.environ["GEMINI_API_KEY"] = api_key.strip()
            st.success("تم حفظ المفتاح محلياً بنجاح!")
        else:
            st.warning("أدخل المفتاح أولاً.")

    model_name = st.selectbox(
        "النموذج المستخدم للشرح",
        options=["gemini-3-flash-preview", "gemini-flash-latest", "gemini-3.5-flash", "gemini-flash-lite-latest"],
        index=0,
        help="يفضّل استخدام نماذج Flash الكاملة أولاً للحفاظ على العمق الطبي، مع تبديل تلقائي عند ازدحام الخوادم.",
    )

    st.divider()
    st.subheader("🎙️ الصوت العصبي الحديث (Gemini 2.5 Native TTS)")
    voice_name = st.selectbox(
        "اختر نبرة الصوت",
        options=list(VOICE_PERSONAS.keys()),
        index=0,
        format_func=lambda k: VOICE_PERSONAS[k],
    )
    st.caption("صوت عصبي توليدي هادئ وموحد الشدة ينطق العامية المصرية والمصطلحات الإنجليزية بسلاسة.")

    st.divider()
    st.subheader("📚 مكتبة محاضراتك المحفوظة")
    if st.button("🎧 تحميل محاضرة تجريبية جاهزة (Alpha Blockers 4.4/5)", use_container_width=True):
        try:
            demo_id = import_demo_alpha_blockers_lecture()
            st.session_state["selected_lecture_id"] = demo_id
            st.success("تم تحميل المحاضرة التجريبية! افتح تبويب 'المشغل الصوتي والمكتبة' لتجربة الصوت.")
            st.rerun()
        except Exception as exc:
            st.error(f"تعذر تحميل المحاضرة التجريبية: {exc}")

    saved = list_saved_lectures()
    if saved:
        options = [item["lecture_id"] for item in saved]
        labels = {
            item["lecture_id"]: f"{item['title'][:36]} ({item['segments_done']}/{item['segments_total']}){' 🔊' if item['has_full_audio'] else ''}"
            for item in saved
        }
        cur_sel = st.session_state.get("selected_lecture_id")
        idx = options.index(cur_sel) if cur_sel in options else 0
        chosen_id = st.selectbox(
            "اختر محاضرة محفوظة",
            options=options,
            index=idx,
            format_func=lambda x: labels[x],
        )
        st.session_state["selected_lecture_id"] = chosen_id
    else:
        st.info("لا توجد محاضرات محفوظة بعد. جرّب المحاضرة التجريبية أعلاه أو ارفع PDF جديداً.")


# ==============================================================================
# MAIN TABS
# ==============================================================================
st.title("🎓 MedProff — استوديو شرح جميع المحاضرات الطبية بالمنهجية الاستنباطية لأ.د. عبد المتعال فودة")

tab_new, tab_player = st.tabs(["📄 رفع محاضرة جديدة (PDF ← شرح + صوت)", "🎧 المشغل الصوتي والمكتبة"])

# ------------------------------------------------------------------------------
# TAB 1: UPLOAD PDF -> PLAN -> GENERATE LECTURE & AUDIO
# ------------------------------------------------------------------------------
with tab_new:
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded_pdf = st.file_uploader("ارفع ملف الـ PDF الخاص بالمحاضرة", type=["pdf"])
    with col2:
        depth_key = st.selectbox(
            "مستوى العمق المطلوب",
            options=list(DEPTH_PRESETS.keys()),
            index=1,
            format_func=lambda k: DEPTH_PRESETS[k]["label"],
        )

    if uploaded_pdf is not None:
        raw_bytes = uploaded_pdf.getvalue()
        if st.session_state.get("parsed_pdf_name") != uploaded_pdf.name:
            with st.spinner("جارٍ قراءة واستخراج صفحات الـ PDF ورصد المخططات البصرية..."):
                pdf_data = extract_pdf_pages(raw_bytes, filename=uploaded_pdf.name)
                st.session_state["parsed_pdf"] = pdf_data
                st.session_state["parsed_pdf_bytes"] = raw_bytes
                st.session_state["parsed_pdf_name"] = uploaded_pdf.name
                st.session_state.pop("draft_plan", None)

        pdf_data = st.session_state["parsed_pdf"]
        vis_count = len(pdf_data.get("visual_pages", []))
        vis_note = (
            f" | تم رصد **{vis_count}** صفحة تحتوي على مخططات/رسومات بصرية سيتم قراءتها بالرؤية الحاسوبية تلقائياً عند التخطيط."
            if vis_count
            else ""
        )
        st.info(
            f"تم استخراج الملف بنجاح: **{pdf_data['title']}** — "
            f"**{pdf_data['total_pages']}** صفحة (**{pdf_data['total_words']:,}** كلمة){vis_note}"
        )

        if st.button("🧠 1. بناء خطة المحاضرة (Macro Plan منهجي)", type="primary"):
            if _require_api_key(api_key):
                with st.spinner("جارٍ تحليل الـ PDF وقراءة المخططات وبناء الخريطة السببية والفرشة التأسيسية..."):
                    try:
                        plan = plan_lecture(
                            pdf_data,
                            depth_key,
                            api_key=api_key.strip(),
                            model_name=model_name,
                            pdf_source=st.session_state.get("parsed_pdf_bytes"),
                        )
                        st.session_state["draft_plan"] = plan
                        st.session_state["parsed_pdf"] = pdf_data
                        st.success(f"تم بناء خطة المحاضرة ({len(plan['segments'])} مقاطع مترابطة عبر {plan.get('planner_model_used', model_name)})!")
                    except Exception as exc:
                        st.error(f"حدث خطأ أثناء التخطيط: {exc}")

    if "draft_plan" in st.session_state:
        plan = st.session_state["draft_plan"]
        st.subheader(f"📋 خطة المحاضرة: {plan.get('lecture_title', '')}")
        st.write(plan.get("overview", ""))

        for i, seg in enumerate(plan["segments"]):
            with st.expander(f"المقطع {i + 1}: {seg['title']} (~{seg.get('target_words', 900)} كلمة)", expanded=(i == 0)):
                seg["title"] = st.text_input("عنوان المقطع", value=seg["title"], key=f"plan_title_{i}")
                seg["prerequisite_note"] = st.text_input(
                    "الفرشة التأسيسية / التمهيد",
                    value=seg.get("prerequisite_note", ""),
                    key=f"plan_pre_{i}",
                )

        auto_audio = st.checkbox("🔊 توليد الصوت العصبي الحديث تلقائياً لكل مقطع فور كتابته", value=True)

        if st.button("🚀 2. ابدأ توليد الشرح والصوت مقطعاً بمقطع", type="primary"):
            if _require_api_key(api_key):
                lecture_id = make_lecture_id(plan.get("lecture_title", "lecture"))
                save_lecture_plan(lecture_id, plan)
                st.session_state["selected_lecture_id"] = lecture_id

                progress_bar = st.progress(0.0)
                status_box = st.empty()
                prev_tail = ""
                ledger = init_concept_ledger()
                mp3_files: list[Path] = []
                total_segs = len(plan["segments"])
                all_audio_ok = True

                for idx in range(total_segs):
                    seg_meta = plan["segments"][idx]
                    status_box.info(f"⏳ جارٍ كتابة المقطع {idx + 1}/{total_segs}: **{seg_meta['title']}** ...")
                    try:
                        seg_res = generate_segment(
                            plan,
                            idx,
                            previous_tail=prev_tail,
                            api_key=api_key.strip(),
                            model_name=model_name,
                            ledger=ledger,
                        )
                        save_segment_result(lecture_id, seg_res)
                        ledger = update_concept_ledger(ledger, seg_res)
                        words = seg_res["lecture"].split()
                        prev_tail = " ".join(words[-60:]) if words else ""

                        st.markdown(f"### ✅ المقطع {idx + 1}: {seg_res['title']} ({seg_res['word_count']} كلمة)")
                        st.caption(f"نموذج التوليد الفعلي: {seg_res.get('model_used', model_name)}")
                        if auto_audio:
                            status_box.info(f"🎙️ جارٍ توليد الصوت العصبي للمقطع {idx + 1}/{total_segs}...")
                            mp3_path, eng_used = _render_audio_for_segment(lecture_id, seg_res, voice_name, api_key)
                            mp3_files.append(mp3_path)
                            st.audio(str(mp3_path), format="audio/mp3")
                            st.caption(f"المحرك الصوتي: {eng_used}")

                        with st.expander("عرض النص المنطوق وخطة التفكير المنهجي"):
                            if seg_res.get("thinking"):
                                st.markdown(f"<div class='thinking-box'><b>التفكير المنهجي:</b><br>{seg_res['thinking']}</div>", unsafe_allow_html=True)
                            st.write(seg_res["lecture"])

                        progress_bar.progress((idx + 1) / total_segs)
                    except Exception as exc:
                        all_audio_ok = False
                        st.error(f"توقف التوليد عند المقطع {idx + 1}: {exc}")
                        break

                if auto_audio and all_audio_ok and len(mp3_files) == total_segs and mp3_files:
                    status_box.info("🎛️ جارٍ دمج جميع المقاطع الصوتية في ملف MP3 واحد...")
                    full_mp3 = LECTURES_DIR / lecture_id / "full_lecture.mp3"
                    merge_audio_segments(mp3_files, full_mp3)
                    status_box.success("🎉 اكتملت المحاضرة بالكامل نصاً وصوتاً!")
                    st.audio(str(full_mp3), format="audio/mp3")
                    st.download_button(
                        "⬇️ تحميل المحاضرة كاملة (MP3)",
                        data=full_mp3.read_bytes(),
                        file_name=f"{lecture_id}.mp3",
                        mime="audio/mpeg",
                    )
                elif auto_audio and mp3_files:
                    status_box.warning("⚠️ تم حفظ المقاطع التي اكتمل توليدها. يمكنك استكمال البقية من تبويب 'المشغل الصوتي والمكتبة'.")
                else:
                    status_box.success("🎉 اكتمل توليد نص المحاضرة! يمكنك تحويلها لصوت من تبويب المشغل الصوتي.")

# ------------------------------------------------------------------------------
# TAB 2: AUDIO PLAYER & SAVED LIBRARY
# ------------------------------------------------------------------------------
with tab_player:
    sel_id = st.session_state.get("selected_lecture_id")
    if not sel_id:
        st.info("اختر محاضرة من الشريط الجانبي أو اضغط **'🎧 تحميل محاضرة تجريبية جاهزة'**.")
    else:
        bundle = load_lecture_bundle(sel_id)
        plan = bundle["plan"]
        segs = bundle["segments"]

        st.header(plan.get("lecture_title", sel_id))
        st.caption(f"المقاطع المكتملة: {len(segs)} / {len(plan.get('segments', []))} | إجمالي الكلمات: {sum(s.get('word_count', 0) for s in segs):,}")

        has_existing_audio = any(s.get("audio_path") for s in segs)
        skip_existing = st.checkbox(
            "⏭️ تخطي المقاطع التي لها صوت جاهز (استكمال المقاطع الناقصة فقط)",
            value=has_existing_audio,
        )

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            if st.button("🎙️ توليد / استكمال الصوت للمقاطع (Gemini TTS)", type="primary", use_container_width=True):
                if _require_api_key(api_key):
                    pbar = st.progress(0.0)
                    st_msg = st.empty()
                    had_error = False
                    eng_used = ""
                    for idx, seg in enumerate(segs):
                        if skip_existing and seg.get("audio_path"):
                            pbar.progress((idx + 1) / max(1, len(segs)))
                            continue
                        st_msg.info(f"🎙️ جارٍ تحويل المقطع {idx + 1}/{len(segs)} بصوت {voice_name}: {seg['title']} ...")
                        try:
                            _, eng_used = _render_audio_for_segment(sel_id, seg, voice_name, api_key)
                            pbar.progress((idx + 1) / max(1, len(segs)))
                        except Exception as exc:
                            had_error = True
                            st.error(f"توقف توليد الصوت عند المقطع {idx + 1}: {exc}")
                            break

                    refreshed = load_lecture_bundle(sel_id)
                    all_mp3s = [Path(s["audio_path"]) for s in refreshed["segments"] if s.get("audio_path")]
                    if len(all_mp3s) == len(refreshed["segments"]) and all_mp3s:
                        st_msg.info("🎛️ جارٍ دمج جميع المقاطع في ملف MP3 كامل...")
                        full_mp3 = LECTURES_DIR / sel_id / "full_lecture.mp3"
                        merge_audio_segments(all_mp3s, full_mp3)
                        st_msg.success(f"✅ اكتمل توليد ودمج جميع المقاطع الصوتية! {eng_used}")
                        st.rerun()
                    elif not had_error:
                        st_msg.warning("⚠️ بعض المقاطع لم تكتمل بعد؛ أعد تشغيل الاستكمال لتجهيز الملف الكامل.")

        full_script_md = "\n\n---\n\n".join(
            f"## {s['title']}\n\n{s['lecture']}" for s in segs
        )
        with col_b:
            st.download_button(
                "📄 تحميل نص المحاضرة (.md)",
                data=full_script_md.encode("utf-8"),
                file_name=f"{sel_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with col_c:
            if bundle["full_audio_path"]:
                fp = Path(bundle["full_audio_path"])
                st.download_button(
                    "⬇️ تحميل الصوت الكامل (.mp3)",
                    data=fp.read_bytes(),
                    file_name=f"{sel_id}.mp3",
                    mime="audio/mpeg",
                    use_container_width=True,
                )

        if bundle["full_audio_path"]:
            st.subheader("🔊 تشغيل المحاضرة كاملة")
            st.audio(bundle["full_audio_path"], format="audio/mp3")

        show_thinking = st.toggle("إظهار التفكير المنهجي (<pedagogical_thinking>)", value=False)
        st.divider()

        for idx, seg in enumerate(segs, 1):
            with st.expander(f"المقطع {idx}: {seg['title']} ({seg.get('word_count', 0)} كلمة)", expanded=(idx == 1)):
                if seg.get("model_used"):
                    st.caption(f"نموذج التوليد: {seg['model_used']}")
                if seg.get("audio_path"):
                    st.audio(seg["audio_path"], format="audio/mp3")
                if st.button(f"🎙️ توليد / إعادة توليد صوت هذا المقطع ({voice_name})", key=f"tts_one_{sel_id}_{seg['segment_id']}"):
                    if _require_api_key(api_key):
                        with st.spinner("جارٍ تحويل المقطع إلى صوت عصبي حديث..."):
                            try:
                                _render_audio_for_segment(sel_id, seg, voice_name, api_key)
                                st.rerun()
                            except Exception as exc:
                                st.error(f"تعذر توليد الصوت: {exc}")
                if show_thinking and seg.get("thinking"):
                    st.markdown(
                        f"<div class='thinking-box'><b>خطة التفكير المنهجي:</b><br>{seg['thinking']}</div>",
                        unsafe_allow_html=True,
                    )
                st.write(seg["lecture"])
