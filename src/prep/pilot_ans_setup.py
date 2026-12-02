from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "data" / "pilot_ch02"
HOLDOUT_DIR = REPO_ROOT / "data" / "holdout"
BOOK_FILE_ID = "1blsKAOtp3dPEhQDoWXwUTMYmjjEQFKFH"
BOOK_PDF_PATH = PILOT_DIR / "book" / "02_Chapter_02_Autonomic_Pharmacology.pdf"
MANIFEST_PATH = PILOT_DIR / "pilot_manifest.json"
BOOK_SECTIONS_PATH = PILOT_DIR / "book_sections.json"
BOOK_INDEX_PATH = PILOT_DIR / "book_index.json"
GLOSSARY_PATH = PILOT_DIR / "ans_medical_glossary.json"

GDRIVE_FALLBACK = r"C:\Users\ISLAM\.gemini\config\plugins\gdrive\skills\gdrive\scripts\gdrive.cmd"

TRAIN_VIDEOS = [
    {
        "video_id": "2rsFkNBmkfw",
        "title": "ANS Pharmacology [01] Review of Physiology | Enhanced Quality",
        "duration": 1761,
        "split": "train",
        "order": 1,
        "audio_drive_name": "2rsFkNBmkfw.opus",
    },
    {
        "video_id": "i9pZcPXgtFo",
        "title": "ANS Pharmacology [02] Review of Physiology | Enhanced Quality",
        "duration": 1778,
        "split": "train",
        "order": 2,
        "audio_drive_name": "i9pZcPXgtFo.opus",
    },
    {
        "video_id": "VluAFc8S1fM",
        "title": "ANS Pharmacology [03] Adrenergic Receptors | Enhanced Quality",
        "duration": 2173,
        "split": "train",
        "order": 3,
        "audio_drive_name": "VluAFc8S1fM.opus",
    },
    {
        "video_id": "vvwf7eJ09yU",
        "title": "ANS Pharmacology [04] Epinephrine | Enhanced Quality",
        "duration": 4097,
        "split": "train",
        "order": 4,
        "audio_drive_name": "vvwf7eJ09yU.opus",
    },
    {
        "video_id": "kcFQQv0nqDA",
        "title": "Autonomic Pharmacology (Ar) - Lec 04 - Other direct-acting sympathomimetics",
        "duration": 4198,
        "split": "train",
        "order": 5,
        "audio_drive_name": "kcFQQv0nqDA.opus",
    },
]

HOLDOUT_VIDEO = {
    "video_id": "H8rE8wl2Ybw",
    "title": "Autonomic Pharmacology (Ar) - Lec 06 - Alpha adrenergic blockers",
    "duration": 2720,
    "split": "holdout",
    "order": 6,
    "audio_drive_name": "H8rE8wl2Ybw.opus",
    "topic_keywords": ["alpha", "blocker"],
}

EXCLUDED_DUPLICATES = [
    {"video_id": "WrHuN0hSNEA", "superseded_by": "2rsFkNBmkfw"},
    {"video_id": "byvnvC3bX4Q", "superseded_by": "i9pZcPXgtFo"},
    {"video_id": "7kueifZEW-I", "superseded_by": "VluAFc8S1fM"},
    {"video_id": "vwXHnJznAjE", "superseded_by": "vvwf7eJ09yU"},
]

RESERVED_UNUSED = ["qS_wgYel4qE"]

ENGLISH_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her",
    "was", "one", "our", "out", "day", "get", "has", "him", "his", "how", "its",
    "may", "new", "now", "old", "see", "two", "way", "who", "boy", "did", "let",
    "put", "say", "she", "too", "use", "used", "uses", "with", "that", "this",
    "from", "they", "will", "have", "been", "more", "when", "what", "make",
    "like", "time", "just", "know", "take", "into", "year", "your", "good",
    "some", "could", "them", "than", "then", "look", "only", "come", "over",
    "also", "back", "after", "well", "many", "must", "even", "such", "here",
    "most", "made", "both", "each", "between", "under", "very", "much", "through",
    "before", "where", "while", "should", "during", "without", "because", "other",
    "which", "their", "there", "these", "those", "about", "being", "where",
    "causes", "cause", "effect", "effects", "action", "actions", "drug", "drugs",
    "patient", "patients", "treatment", "therapy", "dose", "doses", "clinical",
    "chapter", "part", "review", "questions", "table", "figure", "mansoura",
    "pharmacology", "clinical", "case", "high", "low", "increase", "increased",
    "decrease", "decreased", "leading", "leads", "due", "given", "oral", "iv",
    "following", "including", "usually", "especially", "often", "sometimes",
    "however", "therefore", "thus", "note", "notes", "e.g", "i.e", "etc",
    "first", "second", "third", "main", "major", "minor", "type", "types",
    "normal", "acute", "chronic", "severe", "mild", "moderate", "common",
    "system", "body", "tissue", "tissues", "smooth", "muscle", "muscles",
    "blood", "pressure", "heart", "rate", "cells", "cell", "levels", "level",
    "activity", "agent", "agents", "mechanism", "clinical", "medical", "students",
    "page", "volume", "update", "simplified", "approach", "same", "only",
    "long", "short", "large", "small", "less", "greater", "higher", "lower",
    "above", "below", "within", "around", "against", "away", "upon", "into",
}

DRUG_SUFFIXES = (
    "ine", "ol", "olol", "azosin", "amine", "ate", "ide", "ium", "pine",
    "pril", "sartan", "statin", "mycin", "cillin", "prazole", "done",
)


def get_gdrive_cmd() -> str:
    found = shutil.which("gdrive")
    if found:
        return found
    if os.path.exists(GDRIVE_FALLBACK):
        return GDRIVE_FALLBACK
    raise FileNotFoundError("gdrive CLI not found on PATH or fallback path")


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cmd_manifest() -> dict[str, Any]:
    existing_prompt = ""
    if MANIFEST_PATH.exists():
        try:
            existing_prompt = load_json(MANIFEST_PATH).get("whisper_initial_prompt", "")
        except Exception:
            existing_prompt = ""
    manifest = {
        "chapter": "02_autonomic",
        "videos": TRAIN_VIDEOS + [HOLDOUT_VIDEO],
        "excluded_duplicates": EXCLUDED_DUPLICATES,
        "reserved_unused": RESERVED_UNUSED,
        "whisper_initial_prompt": existing_prompt,
    }
    save_json(MANIFEST_PATH, manifest)
    print(f"Saved manifest to {MANIFEST_PATH} (videos={len(manifest['videos'])})")
    return manifest


def _is_running_header_or_pagenum(line_text: str) -> bool:
    t = line_text.strip()
    if not t:
        return True
    if t.isdigit() and len(t) <= 4:
        return True
    lower = t.lower()
    if lower in {"mansoura", "clinical pharmacology", "mansoura clinical pharmacology"}:
        return True
    if re.fullmatch(r"chapter\s*\d+", lower):
        return False
    return False


def cmd_book() -> list[dict[str, Any]]:
    BOOK_PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not BOOK_PDF_PATH.exists() or BOOK_PDF_PATH.stat().st_size < 10_000:
        gdrive = get_gdrive_cmd()
        print(f"Downloading Chapter 02 PDF via {gdrive}...")
        subprocess.run(
            [gdrive, "readonly", "download", BOOK_FILE_ID, "--out", str(BOOK_PDF_PATH)],
            check=True,
        )

    doc = pymupdf.open(str(BOOK_PDF_PATH))
    char_sizes: list[float] = []
    page_lines: list[tuple[int, str, float, bool]] = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_num = page_idx + 1
        pdict = page.get_text("rawdict")
        chars: list[tuple[float, float, float, float, bool, str]] = []
        for block in pdict.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                for sp in line.get("spans", []):
                    sz = round(float(sp.get("size", 0.0)), 1)
                    flags = int(sp.get("flags", 0))
                    font_name = str(sp.get("font", "")).lower()
                    is_bold = bool(flags & 16) or ("bold" in font_name) or ("black" in font_name)
                    for ch in sp.get("chars", []):
                        c = ch.get("c", "")
                        if not c.strip():
                            continue
                        bbox = ch.get("bbox", (0, 0, 0, 0))
                        y_mid = round((bbox[1] + bbox[3]) / 2.0, 1)
                        chars.append((y_mid, float(bbox[0]), float(bbox[2]), sz, is_bold, c))
                        char_sizes.append(sz)

        chars.sort(key=lambda item: (item[0], item[1]))
        clustered_lines: list[list[tuple[float, float, float, float, bool, str]]] = []
        for ch_item in chars:
            if clustered_lines and abs(ch_item[0] - clustered_lines[-1][0][0]) <= 3.5:
                clustered_lines[-1].append(ch_item)
            else:
                clustered_lines.append([ch_item])

        for cl in clustered_lines:
            cl.sort(key=lambda item: item[1])
            kept: list[tuple[float, float, float, float, bool, str]] = []
            for ch_item in cl:
                if kept and kept[-1][5] == ch_item[5] and abs(ch_item[1] - kept[-1][1]) < 1.2:
                    continue
                kept.append(ch_item)
            if not kept:
                continue
            pieces: list[str] = []
            prev_x2: float | None = None
            max_size = 0.0
            bold_chars = 0
            for _, x0, x2, sz, is_bold, c in kept:
                if prev_x2 is not None:
                    gap = x0 - prev_x2
                    if gap > 18.0:
                        pieces.append(" | ")
                    elif gap > 1.8:
                        pieces.append(" ")
                pieces.append(c)
                prev_x2 = x2
                if sz > max_size:
                    max_size = sz
                if is_bold:
                    bold_chars += 1
            line_text = re.sub(r"\s+", " ", "".join(pieces)).strip()
            if not line_text or _is_running_header_or_pagenum(line_text):
                continue
            line_bold = (bold_chars / len(kept)) >= 0.7
            page_lines.append((page_num, line_text, max_size, line_bold))

    if not char_sizes:
        raise RuntimeError("PDF has no extractable text spans.")

    body_size = statistics.median(char_sizes)
    heading_candidates: list[tuple[int, str, float]] = []
    is_heading_flags: list[bool] = []

    for page_num, line_text, max_size, line_bold in page_lines:
        words = line_text.split()
        looks_bullet = line_text.startswith(("•", "-", "▪", "", "*"))
        is_heading = False
        if not looks_bullet and len(line_text) >= 2:
            if max_size >= body_size + 1.5 and len(words) <= 18:
                is_heading = True
            elif line_bold and len(words) <= 12 and not line_text.endswith("."):
                is_heading = True
        is_heading_flags.append(is_heading)
        if is_heading:
            heading_candidates.append((page_num, line_text, max_size))

    distinct_sizes = sorted({sz for _, _, sz in heading_candidates}, reverse=True)
    size_to_level = {sz: idx + 1 for idx, sz in enumerate(distinct_sizes[:5])}

    sections: list[dict[str, Any]] = []
    cur_title = "Chapter 2 Overview"
    cur_level = 1
    cur_page_start = 1
    cur_page_end = 1
    cur_lines: list[str] = []

    def flush_section() -> None:
        text = "\n".join(cur_lines).strip()
        if not text and sections:
            return
        if not text and not sections:
            return
        sec_id = f"ch02_s{len(sections) + 1:03d}"
        sections.append(
            {
                "section_id": sec_id,
                "title": cur_title,
                "level": cur_level,
                "page_start": cur_page_start,
                "page_end": cur_page_end,
                "text": text,
            }
        )

    for (page_num, line_text, max_size, _), is_h in zip(page_lines, is_heading_flags):
        if is_h:
            # Merge consecutive heading lines on same page if current body is empty
            if not cur_lines and sections is not None and cur_title != "Chapter 2 Overview" and page_num == cur_page_start and len(cur_title.split()) <= 5:
                cur_title = f"{cur_title} - {line_text}"
                continue
            flush_section()
            cur_title = line_text
            cur_level = size_to_level.get(max_size, min(len(distinct_sizes) + 1, 4))
            cur_page_start = page_num
            cur_page_end = page_num
            cur_lines = []
        else:
            cur_lines.append(line_text)
            cur_page_end = page_num

    flush_section()

    # If sections are overly fragmented (>200), merge tiny sections (<150 chars) into previous
    if len(sections) > 180:
        merged: list[dict[str, Any]] = []
        for sec in sections:
            if merged and len(merged[-1]["text"]) < 150:
                merged[-1]["title"] = f"{merged[-1]['title']} / {sec['title']}"
                merged[-1]["text"] = (merged[-1]["text"] + "\n" + sec["text"]).strip()
                merged[-1]["page_end"] = max(merged[-1]["page_end"], sec["page_end"])
            else:
                merged.append(sec)
        for idx, sec in enumerate(merged, 1):
            sec["section_id"] = f"ch02_s{idx:03d}"
        sections = merged

    total_chars = sum(len(s["text"]) for s in sections)
    save_json(BOOK_SECTIONS_PATH, sections)

    index = [
        {
            "section_id": s["section_id"],
            "title": s["title"],
            "level": s["level"],
            "page_start": s["page_start"],
            "chars": len(s["text"]),
            "preview": s["text"][:200],
        }
        for s in sections
    ]
    save_json(BOOK_INDEX_PATH, index)

    print(f"Book parsed: body_size={body_size}, sections={len(sections)}, total_chars={total_chars}")
    if total_chars < 20_000:
        raise RuntimeError(f"Extracted text too short ({total_chars} chars); PDF may be scanned.")

    has_alpha_blocker = any(
        ("alpha" in s["title"].lower() or "α" in s["title"].lower()) and "block" in s["title"].lower()
        for s in sections
    )
    if not has_alpha_blocker:
        # Also check text headers if title merged
        has_alpha_blocker = any(
            ("alpha" in s["title"].lower() or "α" in s["title"].lower() or "adrenergic" in s["title"].lower())
            and "block" in (s["title"] + " " + s["text"][:300]).lower()
            for s in sections
        )
    print(f"Alpha-blocker section present: {has_alpha_blocker}")
    if not has_alpha_blocker:
        raise RuntimeError("No alpha-blocker section found in Chapter 02.")
    return sections


def _normalize_greek(text: str) -> str:
    text = text.replace("α", "alpha").replace("β", "beta").replace("γ", "gamma")
    text = text.replace("Α", "Alpha").replace("Β", "Beta")
    return text


def cmd_glossary() -> dict[str, Any]:
    if not BOOK_SECTIONS_PATH.exists():
        cmd_book()
    sections = load_json(BOOK_SECTIONS_PATH)

    term_counts: dict[str, int] = defaultdict(int)
    term_display: dict[str, str] = {}
    term_sections: dict[str, set[str]] = defaultdict(set)

    multiword_re = re.compile(
        r"\b(?:alpha|beta)[-\s]?[123]?\s*(?:receptors?|agonists?|blockers?|antagonists?|adrenergic)?\b"
        r"|\b(?:muscarinic|nicotinic)\s*(?:M[1-5]|N[NM]|receptors?|agonists?|antagonists?|blockers?)?\b"
        r"|\bM[1-5]\s+receptors?\b"
        r"|\bN[NM]\s+receptors?\b",
        re.IGNORECASE,
    )
    word_re = re.compile(r"\b[A-Za-z][A-Za-z0-9\-]{2,}\b")

    for sec in sections:
        sid = sec["section_id"]
        norm_text = _normalize_greek(f"{sec['title']}\n{sec['text']}")

        for m in multiword_re.finditer(norm_text):
            phrase = re.sub(r"\s+", " ", m.group(0).strip())
            if len(phrase) < 3:
                continue
            key = phrase.lower()
            term_counts[key] += 1
            term_sections[key].add(sid)
            term_display.setdefault(key, phrase)

        for m in word_re.finditer(norm_text):
            tok = m.group(0).strip("-")
            key = tok.lower()
            if len(key) < 3 or key in ENGLISH_STOPWORDS:
                continue
            if key.isdigit():
                continue
            term_counts[key] += 1
            term_sections[key].add(sid)
            # Prefer capitalized/mixed form if seen
            if key not in term_display or (tok[0].isupper() and not term_display[key][0].isupper()):
                term_display[key] = tok

    filtered: list[dict[str, Any]] = []
    for key, cnt in term_counts.items():
        if key in ENGLISH_STOPWORDS:
            continue
        is_drug_like = any(key.endswith(suf) for suf in DRUG_SUFFIXES)
        is_receptor = any(r in key for r in ("alpha", "beta", "muscarinic", "nicotinic", "receptor", "m1", "m2", "m3"))
        if cnt >= 2 or is_drug_like or is_receptor:
            filtered.append(
                {
                    "term": term_display[key],
                    "count": cnt,
                    "sections": sorted(term_sections[key]),
                }
            )

    filtered.sort(key=lambda x: (-x["count"], x["term"].lower()))
    glossary = {"terms": filtered}
    save_json(GLOSSARY_PATH, glossary)

    # Build whisper_initial_prompt <= 800 chars
    prefix = "بسم الله الرحمن الرحيم، النهارده في ال autonomic pharmacology هنتكلم عن ال sympathetic وال parasympathetic، وال receptors زي "
    chosen_terms: list[str] = []
    cur_len = len(prefix) + 1
    seen_lower = {"autonomic", "pharmacology", "sympathetic", "parasympathetic", "receptors", "receptor"}
    for item in filtered:
        t = item["term"]
        tl = t.lower()
        if tl in seen_lower or len(t) < 4:
            continue
        sep = " و " if chosen_terms else ""
        if cur_len + len(sep) + len(t) > 790:
            break
        chosen_terms.append(t)
        seen_lower.add(tl)
        cur_len += len(sep) + len(t)
        if len(chosen_terms) >= 38:
            break

    prompt = prefix + " و ".join(chosen_terms) + "."
    if len(prompt) > 800:
        prompt = prompt[:799] + "."

    manifest = load_json(MANIFEST_PATH) if MANIFEST_PATH.exists() else cmd_manifest()
    manifest["whisper_initial_prompt"] = prompt
    save_json(MANIFEST_PATH, manifest)

    print(f"Glossary saved: {len(filtered)} terms. Initial prompt length: {len(prompt)} chars")
    print("Top 30 terms:", ", ".join(x["term"] for x in filtered[:30]))
    return glossary


def _download_audio_for_video(video: dict[str, Any]) -> Path:
    vid = video["video_id"]
    split = video["split"]
    dest_dir = HOLDOUT_DIR / "audio" if split == "holdout" else PILOT_DIR / "audio"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{vid}.opus"
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[SKIP] Audio exists: {dest}")
        return dest

    url = f"https://www.youtube.com/watch?v={vid}"
    with tempfile.TemporaryDirectory() as tmpdir:
        out_tpl = str(Path(tmpdir) / f"{vid}.%(ext)s")
        cmd_js = [
            "yt-dlp", "--no-update", "--js-runtimes", "node",
            "-f", "bestaudio", "-o", out_tpl, url,
        ]
        res = subprocess.run(cmd_js, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"yt-dlp with --js-runtimes failed for {vid}, retrying without it...")
            cmd_plain = ["yt-dlp", "--no-update", "-f", "bestaudio", "-o", out_tpl, url]
            res2 = subprocess.run(cmd_plain, capture_output=True, text=True)
            if res2.returncode != 0:
                raise RuntimeError(f"yt-dlp audio download failed for {vid}:\n{res2.stderr}")

        downloaded_files = glob.glob(str(Path(tmpdir) / f"{vid}.*"))
        if not downloaded_files:
            raise RuntimeError(f"No downloaded audio file found for {vid}")
        src_audio = downloaded_files[0]

        ff_cmd = [
            "ffmpeg", "-y", "-i", src_audio,
            "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "32k",
            str(dest),
        ]
        subprocess.run(ff_cmd, check=True, capture_output=True, text=True)

    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[OK] {vid} ({split}) -> {dest} ({size_mb:.2f} MB)")
    return dest


def cmd_audio() -> None:
    manifest = load_json(MANIFEST_PATH) if MANIFEST_PATH.exists() else cmd_manifest()
    for vid in manifest["videos"]:
        _download_audio_for_video(vid)


def cmd_captions() -> None:
    manifest = load_json(MANIFEST_PATH) if MANIFEST_PATH.exists() else cmd_manifest()
    cap_dir = PILOT_DIR / "yt_captions"
    cap_dir.mkdir(parents=True, exist_ok=True)
    for vid in manifest["videos"]:
        if vid["split"] != "train":
            continue
        vid_id = vid["video_id"]
        target = cap_dir / f"{vid_id}.ar-orig.vtt"
        if target.exists() and target.stat().st_size > 1000:
            print(f"[SKIP] Caption exists: {target}")
            continue
        url = f"https://www.youtube.com/watch?v={vid_id}"
        out_base = str(cap_dir / vid_id)
        cmd = [
            "yt-dlp", "--no-update", "--write-auto-subs",
            "--sub-lang", "ar-orig", "--sub-format", "vtt",
            "--skip-download", "-o", out_base, url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[WARN] Caption download issue for {vid_id}: {res.stderr[:300]}")
        else:
            print(f"[OK] Downloaded caption for {vid_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MedProff Pilot Chapter 02 setup")
    parser.add_argument(
        "command",
        choices=["manifest", "book", "glossary", "audio", "captions", "all"],
    )
    args = parser.parse_args()

    if args.command == "manifest":
        cmd_manifest()
    elif args.command == "book":
        cmd_book()
    elif args.command == "glossary":
        cmd_glossary()
    elif args.command == "audio":
        cmd_audio()
    elif args.command == "captions":
        cmd_captions()
    elif args.command == "all":
        cmd_manifest()
        cmd_book()
        cmd_glossary()
        cmd_audio()
        cmd_captions()


if __name__ == "__main__":
    main()
