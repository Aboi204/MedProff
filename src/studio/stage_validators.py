"""Deterministic, zero-LLM per-stage validation contracts for MedProff v4.1."""
from __future__ import annotations

import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

_AMBIGUOUS_ABBREV_RE = re.compile(r"\b(?:MS|PE|IV|PO|IM|SC|BID|TID|QID|PRN|q\d+h)\b")

_TITLE_CALQUE_RE = re.compile(
    r"(?:الحول\s+الإنسي|حول\s+إنسي|الحول\s+الوحشي|حول\s+وحشي|الحول\s+المتزامن|حول\s+متزامن|"
    r"الحول\s+الشللي|حول\s+شللي|التدبير\s+السريري|"
    r"(?:(?<=^)|(?<=[\s«\"(\[،:؛\-—]))(?:الحول|الإنذار|إنسي|وحشي)(?=$|[\s»\")\]،.؟!:؛\-—]))"
)

_ORATOR_CLICHE_RE = re.compile(
    r"(?:يا\s*دكاترة|في\s+المقطع\s+الجاي|في\s+المقطع\s+اللي\s+فات|"
    r"(?:(?<=^)|(?<=[\s«\"(\[،:؛]))(?:الحكاية|حكاية|القصة|قصة|السيارة|سيارة|الدواسة|دواسة|"
    r"المحرك|محرك|الموتور|موتور|المصنع|مصنع)(?=$|[\s»\")\]،.؟!:؛]))"
)

_ORATOR_CALQUE_RE = re.compile(
    r"(?:الحول\s+الإنسي|حول\s+إنسي|الحول\s+الوحشي|حول\s+وحشي|"
    r"الحول\s+المتزامن|حول\s+متزامن|الحول\s+الشللي|حول\s+شللي|التدبير\s+السريري|"
    r"(?:(?<=^)|(?<=[\s«\"(\[،:؛]))(?:الحول|الإنذار)(?=$|[\s»\")\]،.؟!:؛]))"
)

_MD_LINE_LEAK_RE = re.compile(r"^\s*(?:#+\s*|\*\s+|-\s+)")


def _unique_ordered(items: list[str]) -> list[str]:
    seen: list[str] = []
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.append(clean)
    return seen


def _norm_heading(text: str) -> str:
    cleaned = re.sub(r"[^\w\u0600-\u06FF]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _heading_matches(assigned: str, section_headings_norm: list[str]) -> bool:
    na = _norm_heading(assigned)
    if not na:
        return True
    a_tokens = set(na.split())
    for ns in section_headings_norm:
        if not ns:
            continue
        if na == ns or na in ns or ns in na:
            return True
        s_tokens = set(ns.split())
        if a_tokens and len(a_tokens & s_tokens) / len(a_tokens) >= 0.75:
            return True
    return False


def _probe_audio_duration_seconds(audio_path: Path) -> float:
    """Measure audio duration in seconds via ffprobe with safe non-crashing fallback."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and (proc.stdout or "").strip():
            val = float(proc.stdout.strip().splitlines()[0])
            if val >= 0:
                return val
    except FileNotFoundError:
        # Fallback estimate for 128 kbps MP3 when ffprobe binary is unavailable in minimal environments
        size = audio_path.stat().st_size if audio_path.exists() else 0
        if size > 0 and audio_path.suffix.lower() == ".mp3":
            return (size * 8.0) / 128000.0
    except Exception:
        pass
    return 0.0


def validate_ingestion_stage(pdf_data: dict[str, Any]) -> dict[str, Any]:
    """Stage 0 validator: verify PDF extraction, post-OCR word density, and scanned-page coverage."""
    data = pdf_data or {}
    pages = data.get("pages") or []
    num_pages = int(data.get("total_pages") if data.get("total_pages") is not None else len(pages))

    computed_words = sum(
        int(p.get("words") if p.get("words") is not None else len(str(p.get("text") or "").split()))
        for p in pages
    )
    total_words = int(data.get("total_words") if data.get("total_words") is not None else computed_words)

    enriched_nums = {int(x) for x in (data.get("enriched_page_nums") or []) if str(x).isdigit()}
    visual_pages_enriched_count = max(
        len(enriched_nums),
        sum(1 for p in pages if str(p.get("visual_notes") or "").strip()),
    )

    empty_pages = 0
    unenriched_scanned_pages = 0
    for p in pages:
        p_words = int(p.get("words") if p.get("words") is not None else len(str(p.get("text") or "").split()))
        if p_words < 20:
            empty_pages += 1
        dig_words = int(p.get("digital_words") if p.get("digital_words") is not None else p_words)
        is_enriched = (p.get("page_num") in enriched_nums) or bool(str(p.get("visual_notes") or "").strip())
        if dig_words < 40 and not is_enriched:
            unenriched_scanned_pages += 1

    issues: list[str] = []
    if total_words == 0 or num_pages == 0:
        status = "fail"
        issues.append("Zero extractable words across PDF pages.")
    elif empty_pages > 0 or unenriched_scanned_pages > 0:
        status = "warn"
        if empty_pages > 0:
            issues.append(f"{empty_pages} page(s) still contain <20 words after visual enrichment.")
        if unenriched_scanned_pages > 0:
            issues.append(f"{unenriched_scanned_pages} low-digital-text page(s) (<40 words) were not visually enriched.")
    else:
        status = "pass"

    return {
        "stage": "ingestion",
        "status": status,
        "metrics": {
            "num_pages": num_pages,
            "total_words": total_words,
            "empty_pages": empty_pages,
            "visual_pages_enriched_count": visual_pages_enriched_count,
            "unenriched_scanned_pages": unenriched_scanned_pages,
        },
        "issues": issues,
    }


def validate_plan_stage(plan: dict[str, Any], pdf_data: dict[str, Any]) -> dict[str, Any]:
    """Stage 1A validator: verify macro-plan segment partitioning, page coverage, and English titles."""
    plan_obj = plan or {}
    segments = plan_obj.get("segments") or []
    segments_count = len(segments)

    total_pages = int((pdf_data or {}).get("total_pages") or 0)
    if total_pages <= 0 and segments:
        total_pages = max(int(s.get("page_end") or s.get("page_start") or 1) for s in segments)
    total_pages = max(1, total_pages)

    all_norm_headings: list[str] = []
    covered_pages: set[int] = set()
    titles_to_scan: list[str] = [str(plan_obj.get("lecture_title") or "")]

    for seg in segments:
        titles_to_scan.append(str(seg.get("title") or ""))
        for h in seg.get("assigned_headings") or []:
            nh = _norm_heading(str(h))
            if nh:
                all_norm_headings.append(nh)
        ps = int(seg.get("page_start") or 1)
        pe = int(seg.get("page_end") or ps)
        lo, hi = min(ps, pe), max(ps, pe)
        for pnum in range(lo, hi + 1):
            if 1 <= pnum <= total_pages:
                covered_pages.add(pnum)

    heading_counts = Counter(all_norm_headings)
    duplicate_headings_count = sum(cnt - 1 for cnt in heading_counts.values() if cnt > 1)
    page_coverage_ratio = round(len(covered_pages) / total_pages, 4) if segments_count > 0 else 0.0

    combined_titles = " | ".join(t for t in titles_to_scan if t.strip())
    calque_hits = _unique_ordered(_TITLE_CALQUE_RE.findall(combined_titles))

    issues: list[str] = []
    if segments_count == 0:
        status = "fail"
        issues.append("Macro-plan produced 0 segments.")
    else:
        if duplicate_headings_count > 0:
            issues.append(f"{duplicate_headings_count} duplicate assigned heading(s) across segments.")
        if page_coverage_ratio < 1.0:
            issues.append(f"Incomplete page coverage ({page_coverage_ratio:.0%} of {total_pages} pages).")
        if calque_hits:
            issues.append(f"Arabic medical calque(s) in titles: {', '.join(calque_hits)}.")
        status = "warn" if issues else "pass"

    return {
        "stage": "plan",
        "status": status,
        "metrics": {
            "segments_count": segments_count,
            "assigned_headings_total": len(all_norm_headings),
            "duplicate_headings_count": duplicate_headings_count,
            "page_coverage_ratio": page_coverage_ratio,
            "title_arabic_calque_hits": calque_hits,
        },
        "issues": issues,
    }


def validate_blueprint_stage(
    blueprint: dict[str, Any],
    assigned_headings: list[str],
    *,
    fallback_used: bool = False,
) -> dict[str, Any]:
    """Stage 1B validator: verify Medical Architect JSON blueprint completeness and pathophysiology depth."""
    bp = blueprint or {}
    sections = [s for s in (bp.get("ordered_sections") or []) if isinstance(s, dict)]
    sections_count = len(sections)
    is_fallback = bool(fallback_used or bp.get("_fallback_used", False))

    clean_assigned = [str(h).strip() for h in (assigned_headings or []) if str(h).strip()]
    sec_headings_norm = [_norm_heading(str(s.get("heading") or "")) for s in sections]

    if clean_assigned:
        matched = sum(1 for ah in clean_assigned if _heading_matches(ah, sec_headings_norm))
        heading_coverage_ratio = round(matched / len(clean_assigned), 4)
    else:
        heading_coverage_ratio = 1.0 if sections_count > 0 else 0.0

    if sections_count > 0:
        pop_count = sum(
            1 for s in sections if len(str(s.get("pathophysiology_mechanism") or "").strip()) >= 25
        )
        pathophysiology_populated_ratio = round(pop_count / sections_count, 4)
    else:
        pathophysiology_populated_ratio = 0.0

    english_terms_count = len([t for t in (bp.get("english_terms_to_keep") or []) if str(t).strip()])

    issues: list[str] = []
    if sections_count == 0:
        status = "fail"
        issues.append("Medical Architect blueprint contains 0 ordered_sections.")
    else:
        if is_fallback:
            issues.append("Fallback deterministic blueprint was used after JSON failure.")
        if heading_coverage_ratio < 0.85:
            issues.append(f"Assigned heading coverage below threshold ({heading_coverage_ratio:.0%} < 85%).")
        if pathophysiology_populated_ratio < 0.80:
            issues.append(
                f"Pathophysiology mechanism populated ratio below threshold ({pathophysiology_populated_ratio:.0%} < 80%)."
            )
        status = "warn" if issues else "pass"

    return {
        "stage": "blueprint",
        "status": status,
        "metrics": {
            "sections_count": sections_count,
            "heading_coverage_ratio": heading_coverage_ratio,
            "pathophysiology_populated_ratio": pathophysiology_populated_ratio,
            "english_terms_count": english_terms_count,
            "fallback_used": is_fallback,
        },
        "issues": issues,
    }


def validate_orator_stage(
    spoken_text: str,
    blueprint: dict[str, Any],
    target_words: int,
) -> dict[str, Any]:
    """Stage 2/3 validator: verify spoken prose word budget, zero clichés/calques, TTS-clean formatting, and abbrevs."""
    _ = blueprint  # reserved for future cross-section structural checks while preserving contract signature
    text = (spoken_text or "").strip()
    actual_words = len(text.split())
    safe_target = max(int(target_words or 1), 1)
    length_ratio = round(actual_words / safe_target, 4)

    banned_cliche_hits = _unique_ordered(_ORATOR_CLICHE_RE.findall(text))
    arabic_calque_hits = _unique_ordered(_ORATOR_CALQUE_RE.findall(text))

    line_leaks = sum(1 for ln in text.splitlines() if _MD_LINE_LEAK_RE.match(ln))
    bold_leaks = len(re.findall(r"\*\*[^*\n]+\*\*", text))
    if bold_leaks == 0 and "**" in text:
        bold_leaks = text.count("**")
    markdown_leak_count = line_leaks + bold_leaks

    remaining_ambiguous_abbrevs = _unique_ordered(_AMBIGUOUS_ABBREV_RE.findall(text))

    issues: list[str] = []
    if actual_words < 50:
        status = "fail"
        issues.append(f"Spoken output critically short ({actual_words} words < 50).")
    else:
        if length_ratio < 0.65 or length_ratio > 1.35:
            issues.append(
                f"Word count ratio out of [0.65, 1.35] target band ({actual_words}/{safe_target} = {length_ratio:.2f})."
            )
        if banned_cliche_hits:
            issues.append(f"Banned cliché(s) detected: {', '.join(banned_cliche_hits)}.")
        if arabic_calque_hits:
            issues.append(f"Leaked Arabic calque(s) detected: {', '.join(arabic_calque_hits)}.")
        if markdown_leak_count > 0:
            issues.append(f"Markdown formatting leaked into spoken prose ({markdown_leak_count} hit(s)).")
        if remaining_ambiguous_abbrevs:
            issues.append(f"Ambiguous TTS abbreviation(s) remaining: {', '.join(remaining_ambiguous_abbrevs)}.")
        status = "warn" if issues else "pass"

    return {
        "stage": "orator",
        "status": status,
        "metrics": {
            "actual_words": actual_words,
            "target_words": safe_target,
            "length_ratio": length_ratio,
            "banned_cliche_hits": banned_cliche_hits,
            "arabic_calque_hits": arabic_calque_hits,
            "markdown_leak_count": markdown_leak_count,
            "remaining_ambiguous_abbrevs": remaining_ambiguous_abbrevs,
        },
        "issues": issues,
    }


def validate_audio_stage(
    audio_path: str | Path | None,
    spoken_text: str,
    tts_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 4 validator: audit synthesized MP3 completeness via actual duration and effective spoken WPM."""
    meta = tts_meta or {}
    spoken_words = len((spoken_text or "").split())
    total_chunks = int(meta.get("total_chunks") or 0)
    model_switched = bool(meta.get("model_switched", False))

    p = Path(audio_path) if audio_path else None
    exists = bool(p is not None and p.exists() and p.is_file())
    file_size_bytes = int(p.stat().st_size) if exists and p is not None else 0
    duration_seconds = round(_probe_audio_duration_seconds(p), 2) if (exists and file_size_bytes > 0 and p is not None) else 0.0
    effective_wpm = round(spoken_words / (duration_seconds / 60.0), 1) if duration_seconds > 0 else 0.0

    issues: list[str] = []
    if not exists or file_size_bytes <= 0 or duration_seconds <= 1.0:
        status = "fail"
        if not exists:
            issues.append("Audio file does not exist.")
        elif file_size_bytes <= 0:
            issues.append("Audio file is 0 bytes.")
        else:
            issues.append(f"Audio duration critically short ({duration_seconds:.2f}s <= 1.0s).")
    else:
        if effective_wpm > 220.0:
            issues.append(
                f"Effective WPM abnormally high ({effective_wpm} > 220 WPM) — probable dropped/truncated audio chunks."
            )
        elif effective_wpm < 75.0:
            issues.append(
                f"Effective WPM abnormally low ({effective_wpm} < 75 WPM) — probable excessive silence or repetition."
            )
        if model_switched:
            issues.append("TTS model switched mid-segment (potential voice timbre shift).")
        status = "warn" if issues else "pass"

    return {
        "stage": "audio",
        "status": status,
        "metrics": {
            "exists": exists,
            "file_size_bytes": file_size_bytes,
            "duration_seconds": duration_seconds,
            "spoken_words": spoken_words,
            "effective_wpm": effective_wpm,
            "total_chunks": total_chunks,
            "model_switched": model_switched,
        },
        "issues": issues,
    }
