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


def inspect_lecture_dir(lecture_dir: Path) -> str:
    """Build a concise read-only Markdown telemetry report for a single lecture directory."""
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
