from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.factory.common import MANIFEST_PATH, clean_noise, load_json, save_json

_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


def _to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_vtt_to_raw(vtt_path: Path, video_id: str) -> dict:
    raw_lines = vtt_path.read_text(encoding="utf-8").splitlines()
    blocks: list[tuple[float, float, list[str]]] = []
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i].strip()
        m = _TIME_RE.match(line)
        if m:
            start = _to_seconds(*m.groups()[:4])
            end = _to_seconds(*m.groups()[4:])
            i += 1
            cue_lines: list[str] = []
            while i < len(raw_lines) and raw_lines[i].strip():
                cue_lines.append(raw_lines[i])
                i += 1
            if (end - start) > 0.05:
                blocks.append((start, end, cue_lines))
        else:
            i += 1

    # Extract last non-empty line per cue, strip <...> tags, deduplicate consecutive identical lines
    micro_cues: list[tuple[float, float, str]] = []
    prev_text = ""
    for start, end, cue_lines in blocks:
        non_empty = [ln.strip() for ln in cue_lines if ln.strip()]
        if not non_empty:
            continue
        last_line = _TAG_RE.sub("", non_empty[-1]).strip()
        last_line = re.sub(r"\s+", " ", last_line)
        if not last_line or last_line == prev_text:
            continue
        # Remove music/noise only cues? Keep raw for restorer, or leave as-is
        prev_text = last_line
        micro_cues.append((start, end, last_line))

    # Merge into ~12s segments
    segments: list[dict] = []
    cur_start: float | None = None
    cur_end: float = 0.0
    cur_texts: list[str] = []

    for start, end, txt in micro_cues:
        if cur_start is None:
            cur_start = start
            cur_end = end
            cur_texts = [txt]
        elif (end - cur_start) <= 12.0:
            cur_end = end
            cur_texts.append(txt)
        else:
            segments.append(
                {
                    "id": len(segments) + 1,
                    "start": round(cur_start, 2),
                    "end": round(cur_end, 2),
                    "text": clean_noise(" ".join(cur_texts)),
                }
            )
            cur_start = start
            cur_end = end
            cur_texts = [txt]

    if cur_start is not None and cur_texts:
        segments.append(
            {
                "id": len(segments) + 1,
                "start": round(cur_start, 2),
                "end": round(cur_end, 2),
                "text": clean_noise(" ".join(cur_texts)),
            }
        )

    title = video_id
    duration = int(segments[-1]["end"]) if segments else 0
    if MANIFEST_PATH.exists():
        manifest = load_json(MANIFEST_PATH)
        for v in manifest.get("videos", []):
            if v.get("video_id") == video_id:
                title = v.get("title", title)
                duration = v.get("duration", duration)
                break

    return {
        "video_id": video_id,
        "title": title,
        "duration": duration,
        "model": "yt-ar-orig",
        "language": "ar",
        "segments": segments,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YouTube ar-orig VTT to raw transcript JSON")
    parser.add_argument("vtt", type=Path)
    parser.add_argument("video_id", type=str)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    raw = parse_vtt_to_raw(args.vtt, args.video_id)
    save_json(args.out, raw)
    print(f"Converted {args.vtt} -> {args.out} ({len(raw['segments'])} segments)")


if __name__ == "__main__":
    main()
