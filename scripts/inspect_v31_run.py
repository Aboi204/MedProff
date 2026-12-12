"""Read-only v3.1 telemetry and spoken-text inspection CLI for saved MedProff lectures."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.studio.lecture_engine import LECTURES_DIR
from src.studio.stage_validators import (
    validate_audio_stage,
    validate_blueprint_stage,
    validate_ingestion_stage,
    validate_orator_stage,
    validate_plan_stage,
)
from src.studio.tts_engine import extract_spoken_lecture

_REMAINING_ABBREV_RE = re.compile(r"\b(?:MS|PE|IV|PO|IM|SC|BID|TID|QID|PRN|q\d+h)\b")


def find_ambiguous_abbreviations(text: str) -> list[str]:
    """Return unique ordered medical abbreviations in spoken text that may confuse TTS pronunciation."""
    seen: list[str] = []
    for match in _REMAINING_ABBREV_RE.findall(text or ""):
        if match not in seen:
            seen.append(match)
    return seen


def _format_audit(audit: dict[str, Any] | None) -> str:
    if not isinstance(audit, dict) or not audit:
        return "-"
    status = str(audit.get("status") or "-")
    changed = audit.get("changed")
    patches = audit.get("patches_applied")
    if status == "ok":
        base = f"ok ({'changed' if changed else 'unchanged'})"
        if patches is not None:
            return f"{base} [patches={int(patches)}]"
        return base
    if patches is not None:
        return f"{status} [patches={int(patches)}]"
    return status


def _format_tts_meta(tts_meta: dict[str, Any] | None) -> str:
    if not isinstance(tts_meta, dict) or not tts_meta:
        return "-"
    models = tts_meta.get("models_used") or []
    models_str = ", ".join(str(m) for m in models) if models else str(tts_meta.get("active_model") or "-")
    switched = tts_meta.get("model_switched")
    return f"{models_str} (switched={bool(switched)})"


def _infer_legacy_pdf_data(plan: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct minimal pdf_data for legacy lectures saved prior to v4.1 stage_validations."""
    segs = plan.get("segments") or []
    max_page = max([int(s.get("page_end") or s.get("page_start") or 1) for s in segs], default=1)
    max_page = max(1, max_page)
    enriched = [int(x) for x in (plan.get("visual_pages_enriched") or []) if str(x).isdigit()]
    excerpt_words = sum(len(str(s.get("source_excerpt") or "").split()) for s in segs)
    words_per_page = max(50, excerpt_words // max_page) if excerpt_words > 0 else 100
    pages = [
        {
            "page_num": pnum,
            "words": words_per_page,
            "digital_words": words_per_page,
        }
        for pnum in range(1, max_page + 1)
    ]
    return {
        "total_pages": max_page,
        "total_words": words_per_page * max_page,
        "pages": pages,
        "enriched_page_nums": enriched,
    }


def _status_badge(status: str) -> str:
    up = (status or "").upper()
    if up in ("PASS", "WARN", "FAIL"):
        return up
    return up or "N/A"


def inspect_lecture_dir(lecture_dir: Path) -> str:
    """Build a concise read-only Markdown telemetry report and v4.1 Multi-Metric Stage Scorecard."""
    plan_path = lecture_dir / "plan.json"
    if not plan_path.exists():
        raise FileNotFoundError(f"plan.json not found in {lecture_dir}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_segs = {str(s.get("segment_id") or ""): s for s in plan.get("segments", [])}
    seg_files = sorted((lecture_dir / "segments").glob("seg_*.json")) if (lecture_dir / "segments").exists() else []

    title = str(plan.get("lecture_title") or lecture_dir.name)
    planned_count = len(plan.get("segments", []))
    done_count = len(seg_files)

    lines = [
        f"## {title}",
        f"- **Directory:** `{lecture_dir.name}`",
        f"- **Segments:** `{done_count} / {planned_count}`",
        "",
        "| Segment | Pipeline | Epistemic Mode | Cognitive Role | Blueprint Sections | Orator Sys Chars | Target / Actual Words | Grounding Audit | TTS Meta | Remaining Abbrevs |",
        "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |",
    ]

    flagged: list[str] = []
    parsed_segments: list[tuple[str, dict[str, Any], dict[str, Any], str]] = []

    for sp in seg_files:
        seg_data = json.loads(sp.read_text(encoding="utf-8"))
        sid = str(seg_data.get("segment_id") or sp.stem)
        pseg = plan_segs.get(sid, {})

        pipeline_ver = str(seg_data.get("pipeline_version") or "-")
        epistemic_mode = str(seg_data.get("epistemic_mode") or pseg.get("epistemic_mode") or "-")
        cognitive_role = str(pseg.get("cognitive_role") or seg_data.get("cognitive_role") or "-")
        blueprint = seg_data.get("architect_blueprint")
        if isinstance(blueprint, dict) and isinstance(blueprint.get("ordered_sections"), list):
            bp_sections = str(len(blueprint["ordered_sections"]))
        else:
            bp_sections = "-"
        orator_sys = seg_data.get("educator_system_chars")
        if orator_sys is None:
            orator_sys = seg_data.get("orator_system_chars")
        orator_sys_str = str(orator_sys) if orator_sys is not None else "-"
        target_words = pseg.get("target_words", "-")
        actual_words = seg_data.get("word_count")
        if actual_words is None:
            actual_words = len(str(seg_data.get("lecture") or "").split())

        audit_str = _format_audit(seg_data.get("grounding_audit"))
        tts_str = _format_tts_meta(seg_data.get("tts_meta"))

        spoken_src = str(seg_data.get("lecture") or "")
        if not spoken_src and seg_data.get("raw_output"):
            _, spoken_src = extract_spoken_lecture(str(seg_data["raw_output"]))
        elif "<fouda_lecture" in spoken_src.lower() or "<pedagogical_thinking" in spoken_src.lower():
            _, spoken_src = extract_spoken_lecture(spoken_src)

        abbrevs = find_ambiguous_abbreviations(spoken_src)
        abbrev_str = ", ".join(f"`{a}`" for a in abbrevs) if abbrevs else "none"
        if abbrevs:
            flagged.append(f"{sid}: {', '.join(abbrevs)}")

        lines.append(
            f"| `{sid}` | `{pipeline_ver}` | `{epistemic_mode}` | `{cognitive_role}` | `{bp_sections}` | `{orator_sys_str}` | `{target_words}` / `{actual_words}` | "
            f"{audit_str} | {tts_str} | {abbrev_str} |"
        )
        parsed_segments.append((sid, seg_data, pseg, spoken_src))

    # --- Multi-Metric Stage Scorecard (v4.1) ---
    plan_stage_vals = plan.get("stage_validations") or {}
    legacy_pdf = _infer_legacy_pdf_data(plan)

    ing_val = plan_stage_vals.get("ingestion") or validate_ingestion_stage(legacy_pdf)
    plan_val = plan_stage_vals.get("plan") or validate_plan_stage(plan, legacy_pdf)

    score_rows: list[tuple[str, str, str]] = []
    suspects: list[str] = []

    def _record_stage(label: str, val: dict[str, Any], summary_metrics: str) -> None:
        st = _status_badge(str(val.get("status") or ""))
        score_rows.append((label, st, summary_metrics))
        if st in ("WARN", "FAIL"):
            issue_txt = "; ".join(str(x) for x in (val.get("issues") or [])) or "Threshold violation"
            suspects.append(f"`{label}` [{st}]: {issue_txt}")

    im = ing_val.get("metrics") or {}
    ocr_tel = plan.get("ocr_telemetry") or {}
    high_dpi_retries = sum(1 for v in ocr_tel.values() if isinstance(v, dict) and v.get("retried_high_dpi"))
    ing_summary = (
        f"pages=`{im.get('num_pages', '-')}`, words=`{im.get('total_words', '-')}`, "
        f"empty_pages=`{im.get('empty_pages', 0)}`, enriched_visuals=`{im.get('visual_pages_enriched_count', 0)}`"
        + (f", high_dpi_retries=`{high_dpi_retries}`" if ocr_tel else "")
    )
    _record_stage("Ingestion", ing_val, ing_summary)

    pm = plan_val.get("metrics") or {}
    t_calques = pm.get("title_arabic_calque_hits") or []
    plan_summary = (
        f"segments=`{pm.get('segments_count', '-')}`, page_coverage=`{pm.get('page_coverage_ratio', 0):.0%}`, "
        f"dup_headings=`{pm.get('duplicate_headings_count', 0)}`, title_calques=`{len(t_calques)}`"
    )
    _record_stage("Plan", plan_val, plan_summary)

    audio_dir = lecture_dir / "audio"
    full_mp3 = lecture_dir / "full_lecture.mp3"

    for sid, seg_data, pseg, spoken_src in parsed_segments:
        seg_vals = seg_data.get("stage_validations") or {}
        assigned = seg_data.get("assigned_headings") or pseg.get("assigned_headings") or []
        bp = seg_data.get("architect_blueprint")

        # Stage 1B: Architect (v4) or Unified Clinical Educator config (v5)
        bp_val = seg_vals.get("blueprint")
        if not bp_val and isinstance(bp, dict):
            bp_val = validate_blueprint_stage(bp, assigned)
        if bp_val:
            bm = bp_val.get("metrics") or {}
            arch_summary = (
                f"sections=`{bm.get('sections_count', 0)}`, "
                f"Heading Coverage=`{bm.get('heading_coverage_ratio', 0):.0%}`, "
                f"Pathophys Ratio=`{bm.get('pathophysiology_populated_ratio', 0):.0%}`, "
                f"fallback=`{bm.get('fallback_used', False)}`"
            )
            _record_stage(f"Architect ({sid})", bp_val, arch_summary)
        elif str(seg_data.get("pipeline_version") or "").startswith("v5"):
            dkey = seg_data.get("depth_key") or plan.get("depth_key") or "standard"
            gmode = seg_data.get("grounding_mode") or plan.get("grounding_mode") or "exam_anchored"
            tlvl = seg_data.get("thinking_level") or "-"
            mused = seg_data.get("model_used") or "-"
            score_rows.append(
                (
                    f"Educator ({sid})",
                    "PASS",
                    f"Unified v5.0: depth=`{dkey}`, grounding=`{gmode}`, thinking=`{tlvl}`, model=`{mused}`",
                )
            )
        else:
            score_rows.append((f"Architect ({sid})", "N/A", "pre-v4 segment (no architect_blueprint)"))

        # Stage 2/3: Orator
        raw_tw = pseg.get("target_words", seg_data.get("target_words"))
        tw_int = int(raw_tw) if str(raw_tw or "").isdigit() and int(raw_tw) > 0 else max(len(spoken_src.split()), 1)
        orator_val = seg_vals.get("orator") or validate_orator_stage(spoken_src, bp or {}, tw_int)
        om = orator_val.get("metrics") or {}
        cliche_n = len(om.get("banned_cliche_hits") or [])
        calque_n = len(om.get("arabic_calque_hits") or [])
        orator_summary = (
            f"Length Ratio=`{om.get('length_ratio', 0):.2f}` (`{om.get('actual_words', 0)}`/`{tw_int}`), "
            f"Cliché/Calque Hits=`{cliche_n}/{calque_n}`, "
            f"md_leaks=`{om.get('markdown_leak_count', 0)}`, "
            f"abbrevs=`{len(om.get('remaining_ambiguous_abbrevs') or [])}`"
        )
        _record_stage(f"Orator ({sid})", orator_val, orator_summary)

        # Stage 4: Audio
        aud_val = seg_vals.get("audio")
        seg_mp3 = audio_dir / f"{sid}.mp3"
        if not aud_val:
            candidate_mp3 = seg_mp3 if seg_mp3.exists() else (full_mp3 if len(parsed_segments) == 1 and full_mp3.exists() else seg_mp3)
            if candidate_mp3.exists() or seg_data.get("tts_meta") or audio_dir.exists() or full_mp3.exists():
                aud_val = validate_audio_stage(candidate_mp3, spoken_src, seg_data.get("tts_meta"))
        if aud_val:
            am = aud_val.get("metrics") or {}
            aud_summary = (
                f"Audio Duration & WPM=`{am.get('duration_seconds', 0):.1f}s` @ `{am.get('effective_wpm', 0):.1f} WPM`, "
                f"chunks=`{am.get('total_chunks', 0)}`, switched=`{am.get('model_switched', False)}`"
            )
            _record_stage(f"Audio ({sid})", aud_val, aud_summary)
        else:
            score_rows.append((f"Audio ({sid})", "N/A", "text-only run (no audio generated)"))

    lines.extend(
        [
            "",
            "### Multi-Metric Stage Scorecard",
            "",
            "| Stage | Status | Key Diagnostic Metrics |",
            "| :--- | :---: | :--- |",
        ]
    )
    for stg_label, stg_status, stg_metrics in score_rows:
        lines.append(f"| **{stg_label}** | `{stg_status}` | {stg_metrics} |")

    if suspects:
        lines.append("")
        lines.append(f"**Root-Cause Suspects:** {' | '.join(suspects)}")

    lines.append("")
    if flagged:
        lines.append(f"**Attention — Remaining abbreviations found:** {'; '.join(flagged)}")
    else:
        lines.append("**Abbreviation check:** Clean (no target ambiguous abbreviations detected in spoken text).")
    return "\n".join(lines)


def _resolve_target_dirs(lecture_arg: str | None, latest_n: int) -> list[Path]:
    if lecture_arg:
        p = Path(lecture_arg)
        if not p.exists():
            alt = LECTURES_DIR / lecture_arg
            if alt.exists():
                p = alt
            else:
                raise FileNotFoundError(f"Lecture path not found: {lecture_arg}")
        return [p]

    if not LECTURES_DIR.exists():
        return []
    candidates = [d for d in LECTURES_DIR.iterdir() if d.is_dir() and (d / "plan.json").exists()]
    candidates.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    non_demo = [d for d in candidates if not d.name.startswith("demo_")]
    ordered = non_demo if non_demo else candidates
    return ordered[: max(1, latest_n)]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Inspect v3.1 telemetry for saved MedProff lectures (read-only).")
    parser.add_argument("lecture_dir", nargs="?", help="Path or ID of a specific lecture under data/lectures/.")
    parser.add_argument("--latest", type=int, default=1, help="Inspect latest N lectures when lecture_dir is omitted.")
    args = parser.parse_args()

    targets = _resolve_target_dirs(args.lecture_dir, args.latest)
    if not targets:
        print("No saved lectures found under data/lectures/.")
        return 0

    reports = [inspect_lecture_dir(t) for t in targets]
    print("\n\n---\n\n".join(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
