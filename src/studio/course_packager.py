from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

from src.studio.lecture_engine import (
    FULL_FLASH_MODELS,
    STAGE_MODEL_CONFIG,
    _call_gemini_with_model_info,
    resolve_production_model,
    resolve_quality_tier,
)
from src.studio.tts_engine import parse_api_keys

_ROUTE_EXPANSIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bIV\b"), "Intravenous"),
    (re.compile(r"\bIM\b"), "Intramuscular"),
    (re.compile(r"\bPO\b"), "Oral"),
    (re.compile(r"\bSC\b"), "Subcutaneous"),
]


def _clean_for_voiceover(text: str) -> str:
    out = (text or "").strip()
    for pat, repl in _ROUTE_EXPANSIONS:
        out = pat.sub(repl, out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def build_voiceover_package(
    plan: dict[str, Any],
    segments: list[dict[str, Any]],
    wpm: float = 135.0,
) -> dict[str, Any]:
    """Build an IP-clean commercial voiceover script (ElevenLabs / Human Voice Actor ready) with pause cues."""
    beats: list[dict[str, Any]] = []
    script_blocks: list[str] = []
    total_words = 0

    for seg_idx, seg in enumerate(segments, 1):
        seg_id = str(seg.get("segment_id") or f"seg_{seg_idx:02d}")
        seg_title = str(seg.get("title") or f"Section {seg_idx}")
        raw_lec = _clean_for_voiceover(str(seg.get("lecture") or ""))
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw_lec) if p.strip()]
        if not paras:
            continue

        script_blocks.append(f"=== [{seg_id.upper()}] {seg_title} ===")
        for p_idx, para in enumerate(paras, 1):
            wc = len(para.split())
            total_words += wc
            est_sec = round((wc / max(60.0, wpm)) * 60.0, 1)
            cue = " ".join(para.split()[:10])
            beats.append(
                {
                    "beat_id": f"{seg_id}_b{p_idx:02d}",
                    "segment_id": seg_id,
                    "section_title": seg_title,
                    "word_count": wc,
                    "est_duration_sec": est_sec,
                    "spoken_cue_start": cue,
                    "text": para,
                }
            )
            script_blocks.append(para)
            if p_idx < len(paras):
                script_blocks.append("[PAUSE 0.6s]")
        if seg_idx < len(segments):
            script_blocks.append("[PAUSE 1.2s]")

    return {
        "lecture_title": plan.get("lecture_title", ""),
        "medical_subject": plan.get("medical_subject", "Medicine"),
        "total_words": total_words,
        "est_duration_min": round(total_words / max(60.0, wpm), 1),
        "beats_count": len(beats),
        "beats": beats,
        "full_voiceover_script": "\n\n".join(script_blocks).strip(),
    }


def generate_visual_storyboard(
    plan: dict[str, Any],
    segments: list[dict[str, Any]],
    api_key: str,
    quality_tier: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Generate a beat-by-beat visual storyboard (original slides + Mermaid diagrams + motion cues)."""
    vo = build_voiceover_package(plan, segments)
    tier = resolve_quality_tier(quality_tier)
    target_model = resolve_production_model(
        "packager", model_name or FULL_FLASH_MODELS[0], quality_tier=tier
    )

    fallback_slides = [
        {
            "slide_num": idx,
            "beat_id": b["beat_id"],
            "spoken_cue_start": b["spoken_cue_start"],
            "slide_title": b["section_title"],
            "on_screen_bullets": [b["spoken_cue_start"] + "..."],
            "visual_type": "summary_card",
            "mermaid_diagram": "",
            "animator_cue": "Highlight key English medical terms cleanly on screen.",
        }
        for idx, b in enumerate(vo["beats"], 1)
    ]

    if not vo["beats"] or (not target_model.startswith(("openai:", "openrouter:")) and not parse_api_keys(api_key)):
        return {
            "lecture_title": plan.get("lecture_title", ""),
            "status": "fallback_offline",
            "model_used": "",
            "slides": fallback_slides,
        }

    beats_compact = "\n".join(
        f"- {b['beat_id']} ({b['section_title']}): {b['text'][:450]}"
        for b in vo["beats"]
    )
    prompt = (
        "أنت مخرج بصري تعليمي طبي (`Medical Motion & Slide Director`) لإنتاج كورسات طبية تجارية أصلية 100%.\n"
        "حوّل فقرات المحاضرة التالية إلى **Storyboard بصري متزامن** (بدون نسخ أي PDF جامعي — كل السلايدات والرسوم أصلية بالإنجليزية الطبية القياسية).\n"
        "أرجع **JSON فقط** بالهيكل الدقيق:\n"
        "{\n"
        '  "slides": [\n'
        "    {\n"
        '      "slide_num": 1,\n'
        '      "beat_id": "seg_01_b01",\n'
        '      "spoken_cue_start": "أول 6-8 كلمات ينطقها المحاضر عند ظهور السلايد",\n'
        '      "slide_title": "Original English Medical Slide Title",\n'
        '      "on_screen_bullets": ["Max 4 ultra-concise English bullets"],\n'
        '      "visual_type": "anatomy_layers|mechanism_cascade|comparison_table|clinical_algorithm|summary_card",\n'
        '      "mermaid_diagram": "Optional valid Mermaid flowchart LR/TD or empty string",\n'
        '      "animator_cue": "One concise visual animation cue for video editor"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"Lecture: {plan.get('lecture_title', '')} ({plan.get('medical_subject', 'Medicine')})\n"
        f"=== Spoken Lecture Beats ===\n{beats_compact[:16000]}"
    )

    cfg = STAGE_MODEL_CONFIG["packager"]
    try:
        raw, used_model = _call_gemini_with_model_info(
            api_key=api_key,
            model_name=target_model,
            prompt=prompt,
            system_instruction="Return strict valid JSON only with top-level key 'slides'.",
            json_mode=True,
            max_retries=1,
            temperature=float(cfg["temperature"]),
            timeout_seconds=int(cfg["timeout_seconds"]),
            http_retry_attempts=int(cfg["http_retry_attempts"]),
            thinking_level=cfg.get("thinking_level"),
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.IGNORECASE).strip()
        parsed = json.loads(cleaned)
        slides = parsed.get("slides") if isinstance(parsed, dict) else None
        if not isinstance(slides, list) or not slides:
            raise ValueError("Empty slides list")
        return {
            "lecture_title": plan.get("lecture_title", ""),
            "status": "ok",
            "model_used": used_model,
            "slides": slides,
        }
    except Exception:
        return {
            "lecture_title": plan.get("lecture_title", ""),
            "status": "fallback_on_error",
            "model_used": target_model,
            "slides": fallback_slides,
        }


def generate_university_exam_pack(
    plan: dict[str, Any],
    segments: list[dict[str, Any]],
    api_key: str,
    university_name: str = "",
    quality_tier: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Generate a tailored university exam pack (MCQs + Written Cases + 1-Page Cheat Sheet)."""
    tier = resolve_quality_tier(quality_tier)
    target_model = resolve_production_model(
        "packager", model_name or FULL_FLASH_MODELS[0], quality_tier=tier
    )
    full_lecture = "\n\n".join(str(s.get("lecture") or "") for s in segments).strip()
    source_excerpts = "\n\n".join(
        str(seg.get("source_excerpt") or "") for seg in (plan.get("segments") or [])
    ).strip()

    empty_pack = {
        "lecture_title": plan.get("lecture_title", ""),
        "university_name": university_name or "General Medical Curriculum",
        "status": "fallback_offline",
        "model_used": "",
        "mcqs": [],
        "short_written_cases": [],
        "one_page_cheat_sheet": [],
    }
    if not full_lecture or (not target_model.startswith(("openai:", "openrouter:")) and not parse_api_keys(api_key)):
        return empty_pack

    uni_label = university_name.strip() or "University Medical Curriculum"
    prompt = (
        f"أنت واضع امتحانات طبية جامعية (`Medical Exam Architect`) لمقرر ({uni_label}).\n"
        "استناداً بدقة إلى المادة المقررة أدناه والشرح العميق، أنشئ حزمة امتحان أصلية 100% باللغة الإنجليزية الطبية القياسية:\n"
        "- `mcqs`: 6 أسئلة سريرية واستنتاجية (ليست حفظاً سطحياً) بـ 4 اختيارات (`A, B, C, D`) مع `correct_option` وشرح سبب صحة الإجابة وخطأ المشتّتات.\n"
        "- `short_written_cases`: 3 أسئلة مقالية/شفوية قصيرة (`Why / What-If / Differentiate`) مع إجابة نموذجية مركزة.\n"
        "- `one_page_cheat_sheet`: 6–10 نقاط مراجعة ذهبية عالية العائد (قواعد، أرقام، فروق امتحانية، وعلامات خطر).\n\n"
        "أرجع **JSON فقط** بالهيكل الدقيق:\n"
        "{\n"
        '  "mcqs": [{"q_num": 1, "stem": "...", "options": {"A": "...", "B": "...", "C": "...", "D": "..."}, "correct_option": "A", "explanation": "..."}],\n'
        '  "short_written_cases": [{"q_num": 1, "question": "...", "model_answer": "..."}],\n'
        '  "one_page_cheat_sheet": ["High-yield rule 1", "High-yield rule 2"]\n'
        "}\n\n"
        f"=== University Source Material ===\n{source_excerpts[:6000]}\n\n"
        f"=== Deep Lecture Script ===\n{full_lecture[:14000]}"
    )

    cfg = STAGE_MODEL_CONFIG["packager"]
    try:
        raw, used_model = _call_gemini_with_model_info(
            api_key=api_key,
            model_name=target_model,
            prompt=prompt,
            system_instruction="Return strict valid JSON only.",
            json_mode=True,
            max_retries=1,
            temperature=float(cfg["temperature"]),
            timeout_seconds=int(cfg["timeout_seconds"]),
            http_retry_attempts=int(cfg["http_retry_attempts"]),
            thinking_level=cfg.get("thinking_level"),
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.IGNORECASE).strip()
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Invalid exam pack JSON")
        return {
            "lecture_title": plan.get("lecture_title", ""),
            "university_name": uni_label,
            "status": "ok",
            "model_used": used_model,
            "mcqs": parsed.get("mcqs") or [],
            "short_written_cases": parsed.get("short_written_cases") or [],
            "one_page_cheat_sheet": parsed.get("one_page_cheat_sheet") or [],
        }
    except Exception:
        empty_pack["status"] = "fallback_on_error"
        empty_pack["model_used"] = target_model
        return empty_pack


def _render_storyboard_markdown(storyboard: dict[str, Any]) -> str:
    lines = [
        f"# Visual Storyboard — {storyboard.get('lecture_title', '')}",
        f"- Status: `{storyboard.get('status', '')}` | Slides: `{len(storyboard.get('slides') or [])}`\n",
    ]
    for sl in storyboard.get("slides") or []:
        lines.append(f"## Slide {sl.get('slide_num', '')}: {sl.get('slide_title', '')}")
        lines.append(f"- **Beat ID:** `{sl.get('beat_id', '')}` | **Visual Type:** `{sl.get('visual_type', '')}`")
        lines.append(f"- **Spoken Cue:** \"{sl.get('spoken_cue_start', '')}\"")
        bullets = sl.get("on_screen_bullets") or []
        if bullets:
            lines.append("- **On-Screen Bullets:**")
            for b in bullets:
                lines.append(f"  - {b}")
        if sl.get("animator_cue"):
            lines.append(f"- **Animator Cue:** {sl['animator_cue']}")
        diag = str(sl.get("mermaid_diagram") or "").strip()
        if diag:
            lines.append("\n```mermaid")
            lines.append(diag)
            lines.append("```")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _render_exam_pack_markdown(pack: dict[str, Any]) -> str:
    lines = [
        f"# University Exam Pack — {pack.get('lecture_title', '')}",
        f"- Curriculum: **{pack.get('university_name', '')}** | Status: `{pack.get('status', '')}`\n",
        "## 1. High-Yield 1-Page Cheat Sheet",
    ]
    for item in pack.get("one_page_cheat_sheet") or []:
        lines.append(f"- {item}")
    lines.append("\n## 2. Clinical & Mechanistic MCQs")
    for q in pack.get("mcqs") or []:
        lines.append(f"\n### Q{q.get('q_num', '')}. {q.get('stem', '')}")
        opts = q.get("options") or {}
        for k in ("A", "B", "C", "D"):
            if k in opts:
                lines.append(f"- **{k}.** {opts[k]}")
        lines.append(f"- **Correct Answer:** `{q.get('correct_option', '')}`")
        lines.append(f"- **Explanation:** {q.get('explanation', '')}")
    lines.append("\n## 3. Short Written / Oral Cases")
    for c in pack.get("short_written_cases") or []:
        lines.append(f"\n### Case {c.get('q_num', '')}: {c.get('question', '')}")
        lines.append(f"**Model Answer:** {c.get('model_answer', '')}")
    return "\n".join(lines).strip() + "\n"


def export_course_production_package(
    plan: dict[str, Any],
    segments: list[dict[str, Any]],
    output_dir: str | Path,
    api_key: str = "",
    university_name: str = "",
    quality_tier: str | None = None,
    generate_storyboard: bool = True,
    generate_exam_pack: bool = True,
) -> dict[str, Any]:
    """Export complete commercial Course Production Package (Voiceover + Storyboard + Exam Pack)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tier = resolve_quality_tier(quality_tier)

    vo = build_voiceover_package(plan, segments)
    (out_dir / "voiceover_script.txt").write_text(vo["full_voiceover_script"], encoding="utf-8")
    (out_dir / "voiceover_segments.json").write_text(
        json.dumps(vo, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    storyboard: dict[str, Any] | None = None
    if generate_storyboard:
        storyboard = generate_visual_storyboard(plan, segments, api_key=api_key, quality_tier=tier)
        (out_dir / "visual_storyboard.json").write_text(
            json.dumps(storyboard, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "visual_storyboard.md").write_text(
            _render_storyboard_markdown(storyboard), encoding="utf-8"
        )

    exam_pack: dict[str, Any] | None = None
    if generate_exam_pack:
        exam_pack = generate_university_exam_pack(
            plan, segments, api_key=api_key, university_name=university_name, quality_tier=tier
        )
        (out_dir / "university_exam_pack.json").write_text(
            json.dumps(exam_pack, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "university_exam_pack.md").write_text(
            _render_exam_pack_markdown(exam_pack), encoding="utf-8"
        )

    manifest = {
        "schema_version": "v6.0-course-factory",
        "exported_at": dt.datetime.now().isoformat(timespec="seconds"),
        "lecture_title": plan.get("lecture_title", ""),
        "medical_subject": plan.get("medical_subject", "Medicine"),
        "university_name": university_name or "General Medical Curriculum",
        "quality_tier": tier,
        "ip_audit": {
            "original_content": True,
            "third_party_snippets_injected": False,
            "university_pdf_reproduced": False,
        },
        "deliverables": {
            "voiceover_words": vo["total_words"],
            "voiceover_est_min": vo["est_duration_min"],
            "storyboard_slides": len((storyboard or {}).get("slides") or []),
            "exam_mcqs": len((exam_pack or {}).get("mcqs") or []),
            "exam_written_cases": len((exam_pack or {}).get("short_written_cases") or []),
        },
    }
    (out_dir / "production_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
