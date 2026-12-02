from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE2_DIR = REPO_ROOT / "data" / "phase2_multichapter"
BOOK_DIR = PHASE2_DIR / "book"
BOOK_SECTIONS_DIR = PHASE2_DIR / "book_sections"
AUDIO_DIR = PHASE2_DIR / "audio"
MANIFEST_PATH = PHASE2_DIR / "phase2_manifest.json"
GLOSSARY_PATH = PHASE2_DIR / "phase2_glossary.json"

GDRIVE_FALLBACK = r"C:\Users\ISLAM\.gemini\config\plugins\gdrive\skills\gdrive\scripts\gdrive.cmd"

CHAPTERS: list[dict[str, str]] = [
    {
        "chapter_key": "ch01_general",
        "file_id": "11ddp-T0jDKKjilHQaaBd1BeDZfweBdfQ",
        "filename": "01_Chapter_01_General_Principles.pdf",
        "topic_hint": "General Principles of Clinical Pharmacology, pKa, Absorption, Distribution, Metabolism, Elimination",
    },
    {
        "chapter_key": "ch04_autacoids",
        "file_id": "106azECp1CKuw3i0A0BMz3R4E1tVpWHDV",
        "filename": "04_Chapter_04_Autacoids_and_Antiinflammatory_Drugs.pdf",
        "topic_hint": "Autacoids, Histamine, Serotonin, Eicosanoids, Prostaglandins, Leukotrienes, NSAIDs",
    },
    {
        "chapter_key": "ch05_cardio",
        "file_id": "1PFBIGx2ue3IPwB3xOS0GgQMW9lpzKjKs",
        "filename": "05_Chapter_05_Cardiovascular_Pharmacology.pdf",
        "topic_hint": "Cardiovascular Pathophysiology, Heart Failure, Ischemic Heart Disease, Hypertension, Shock",
    },
    {
        "chapter_key": "ch07_respiratory",
        "file_id": "1xHUDsQjn2y3JrXIxrYclD9cHduVg6t1C",
        "filename": "07_Chapter_07_Respiratory_Pharmacology.pdf",
        "topic_hint": "Respiratory Pharmacology, Asthma, Cough, Arterial Blood Gases (ABG), Oxygen Therapy",
    },
    {
        "chapter_key": "ch09_endocrine",
        "file_id": "1dt61ihJ2QRQbGAGk35rEWN_viFRbzDbO",
        "filename": "09_Chapter_09_Endocrine_Pharmacology.pdf",
        "topic_hint": "Endocrine Pharmacology, HPA Axis, Glucocorticoids, Thyroid, Menstrual Cycle, Diabetes",
    },
    {
        "chapter_key": "ch10_cns",
        "file_id": "1pL9y4ZHpSCkLlpDGFPg-cOemalecLOQ0",
        "filename": "10_Chapter_10_CNS_Pharmacology.pdf",
        "topic_hint": "CNS Pharmacology, Neurotransmitters, Seizures, Epilepsy, Parkinsonism, Anesthetics",
    },
    {
        "chapter_key": "ch11_antimicrobial",
        "file_id": "1Q_-hVCyxBmFtf6B9BIRpfmxWQ_LcA1DX",
        "filename": "11_Chapter_11_Antimicrobial_Drugs.pdf",
        "topic_hint": "Antimicrobial Drugs, Beta-lactams, Cephalosporins, Carbapenems, Urinary Tract Infection",
    },
]

VIDEOS: list[dict[str, Any]] = [
    {
        "video_id": "zZYHZKfreCA",
        "duration": 2841,
        "chapter_key": "ch01_general",
        "target_archetype": "quantitative_cutoff",
        "title": "General Principles of Pharmacology (Ar) - 05 - Drug absorption and the pKa",
    },
    {
        "video_id": "NV5uiC7tt6o",
        "duration": 3529,
        "chapter_key": "ch01_general",
        "target_archetype": "quantitative_cutoff",
        "title": "General Principles of Pharmacology (Ar) - 08 - Drug elimination",
    },
    {
        "video_id": "xV-sM9XSLlE",
        "duration": 2482,
        "chapter_key": "ch05_cardio",
        "target_archetype": "disease_to_management",
        "title": "Cardiovascular Pharmacology (Ar)- 09 - Congestive heart failure - Pathophysiology",
    },
    {
        "video_id": "c39hWgCDiU4",
        "duration": 2318,
        "chapter_key": "ch05_cardio",
        "target_archetype": "disease_to_management",
        "title": "Cardiovascular Pharmacology (Ar) - 06 - Ischemic heart disease pathophysiology",
    },
    {
        "video_id": "N3ViU5z9J1o",
        "duration": 3486,
        "chapter_key": "ch04_autacoids",
        "target_archetype": "pathway_cascade",
        "title": "Autacoids (Ar) - 03 - Prostaglandins, TXA2, leukotrienes",
    },
    {
        "video_id": "zrqaJ7yJOOc",
        "duration": 1990,
        "chapter_key": "ch07_respiratory",
        "target_archetype": "clinical_reasoning_case",
        "title": "Respiratory Pharmacology (Ar) - 03 - ABG and Oxygen Therapy",
    },
    {
        "video_id": "31sPXCuMfu8",
        "duration": 3206,
        "chapter_key": "ch09_endocrine",
        "target_archetype": "homeostatic_axis",
        "title": "Endocrine Pharmacology (Ar) - Lec 05: Glucocorticoids (Part 1)",
    },
    {
        "video_id": "DbXL_C0VfvY",
        "duration": 1873,
        "chapter_key": "ch09_endocrine",
        "target_archetype": "homeostatic_axis",
        "title": "Pharmacology of Sex Hormones - Lec 07 (Part 1): Physiology of Menstrual Cycle",
    },
    {
        "video_id": "10D-NZH-_Tw",
        "duration": 4012,
        "chapter_key": "ch10_cns",
        "target_archetype": "spatial_anatomical",
        "title": "CNS Pharmacology (Ar) - Lec 08: Therapy of epilepsy (Part 1): Pathophysiology and clinical aspects",
    },
    {
        "video_id": "WPOX5nsAqf8",
        "duration": 2711,
        "chapter_key": "ch11_antimicrobial",
        "target_archetype": "comparative_classification",
        "title": "Antimicrobial Chemotherapy (Ar): Lecture 03: Cephalosporins, Monobactams, and Carbapenems",
    },
    {
        "video_id": "Q38xdzKLVvw",
        "duration": 3447,
        "chapter_key": "ch11_antimicrobial",
        "target_archetype": "disease_to_management",
        "title": "Antimicrobial Chemotherapy (Ar) : Lecture 13: Management of Urinary Tract Infection",
    },
]

ENGLISH_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her",
    "was", "one", "our", "out", "day", "get", "has", "him", "his", "how", "its",
    "may", "new", "now", "old", "see", "two", "way", "who", "did", "let", "put",
    "say", "she", "too", "use", "used", "uses", "with", "that", "this", "from",
    "they", "will", "have", "been", "more", "when", "what", "make", "like", "time",
    "just", "know", "take", "into", "year", "your", "good", "some", "could", "them",
    "than", "then", "look", "only", "come", "over", "also", "back", "after", "well",
    "many", "must", "even", "such", "here", "most", "made", "both", "each", "between",
    "under", "very", "much", "through", "before", "where", "while", "should", "during",
    "without", "because", "other", "which", "their", "there", "these", "those", "about",
    "being", "causes", "cause", "effect", "effects", "action", "actions", "drug", "drugs",
    "patient", "patients", "treatment", "therapy", "dose", "doses", "clinical", "chapter",
    "part", "review", "questions", "table", "figure", "mansoura", "pharmacology", "case",
    "high", "low", "increase", "increased", "decrease", "decreased", "leading", "leads",
    "due", "given", "oral", "following", "including", "usually", "especially", "often",
    "sometimes", "however", "therefore", "thus", "note", "notes", "first", "second",
    "third", "main", "major", "minor", "type", "types", "normal", "acute", "chronic",
    "severe", "mild", "moderate", "common", "system", "body", "tissue", "tissues",
    "blood", "pressure", "heart", "rate", "cells", "cell", "levels", "level", "activity",
    "agent", "agents", "mechanism", "medical", "students", "page", "volume", "update",
    "simplified", "approach", "same", "long", "short", "large", "small", "less", "greater",
    "higher", "lower", "above", "below", "within", "around", "against", "away", "upon",
}

MED_SUFFIXES = (
    "ine", "ol", "olol", "azosin", "amine", "ate", "ide", "ium", "pine",
    "pril", "sartan", "statin", "mycin", "cillin", "prazole", "done",
    "vir", "azole", "itis", "osis", "emia", "pathy", "megaly", "uria",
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
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_running_header_or_pagenum(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if s.isdigit() and len(s) <= 4:
        return True
    sl = s.lower()
    if "mansoura clinical pharmacology" in sl or sl.startswith("chapter ") and len(s) < 35:
        return True
    return False


def parse_chapter_pdf(pdf_path: Path, chapter_key: str) -> list[dict[str, Any]]:
    doc = pymupdf.open(str(pdf_path))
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

    doc.close()
    if not char_sizes:
        raise RuntimeError(f"PDF has no extractable text spans: {pdf_path}")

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
    cur_title = f"{chapter_key} Overview"
    cur_level = 1
    cur_page_start = 1
    cur_page_end = 1
    cur_lines: list[str] = []

    def flush_section() -> None:
        text = "\n".join(cur_lines).strip()
        if not text:
            return
        sections.append(
            {
                "section_id": f"{chapter_key}_s{len(sections) + 1:03d}",
                "title": cur_title,
                "level": cur_level,
                "page_start": cur_page_start,
                "page_end": cur_page_end,
                "text": text,
            }
        )

    for (page_num, line_text, max_size, _), is_h in zip(page_lines, is_heading_flags):
        if is_h:
            if not cur_lines and cur_title != f"{chapter_key} Overview" and page_num == cur_page_start and len(cur_title.split()) <= 5:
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

    # Merge tiny sections if overly fragmented
    if len(sections) > 220:
        merged: list[dict[str, Any]] = []
        for sec in sections:
            if merged and len(merged[-1]["text"]) < 150:
                merged[-1]["title"] = f"{merged[-1]['title']} / {sec['title']}"
                merged[-1]["text"] = (merged[-1]["text"] + "\n" + sec["text"]).strip()
                merged[-1]["page_end"] = max(merged[-1]["page_end"], sec["page_end"])
            else:
                merged.append(sec)
        for idx, sec in enumerate(merged, 1):
            sec["section_id"] = f"{chapter_key}_s{idx:03d}"
        sections = merged

    return sections


def cmd_books() -> dict[str, list[dict[str, Any]]]:
    BOOK_DIR.mkdir(parents=True, exist_ok=True)
    BOOK_SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    gdrive = get_gdrive_cmd()
    subprocess.run([gdrive, "--version"], check=True, capture_output=True)

    all_sections: dict[str, list[dict[str, Any]]] = {}
    for ch in CHAPTERS:
        ckey = ch["chapter_key"]
        pdf_path = BOOK_DIR / ch["filename"]
        sec_path = BOOK_SECTIONS_DIR / f"{ckey}.json"

        if not pdf_path.exists() or pdf_path.stat().st_size < 50_000:
            print(f"[DL] {ch['filename']} ...")
            import time
            for attempt in range(4):
                res = subprocess.run(
                    [gdrive, "readonly", "download", ch["file_id"], "--out", str(pdf_path)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0:
                    break
                if "ratelimitexceeded" in (res.stderr + res.stdout).lower() and attempt < 3:
                    wait_s = 15 * (attempt + 1)
                    print(f"   Drive rate limit hit; retrying in {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"gdrive download failed for {ch['filename']}:\n{res.stderr}\n{res.stdout}")
        else:
            print(f"[SKIP] PDF exists: {pdf_path.name}")

        sections = parse_chapter_pdf(pdf_path, ckey)
        save_json(sec_path, sections)
        all_sections[ckey] = sections
        total_chars = sum(len(s["text"]) for s in sections)
        print(f"   parsed {ckey}: {len(sections)} sections, {total_chars:,} chars")
        if total_chars < 15_000:
            raise RuntimeError(f"Parsed text too short for {ckey}: {total_chars} chars")

    return all_sections


def _extract_chapter_glossary(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = defaultdict(int)
    display: dict[str, str] = {}
    word_re = re.compile(r"\b[A-Za-z][A-Za-z0-9\-]{2,}\b")

    for sec in sections:
        text = f"{sec['title']}\n{sec['text']}".replace("α", "alpha").replace("β", "beta").replace("γ", "gamma")
        for m in word_re.finditer(text):
            tok = m.group(0).strip("-")
            key = tok.lower()
            if len(key) < 3 or key in ENGLISH_STOPWORDS or key.isdigit():
                continue
            counts[key] += 1
            if key not in display or (tok[0].isupper() and not display[key][0].isupper()):
                display[key] = tok

    items: list[dict[str, Any]] = []
    for key, cnt in counts.items():
        if cnt >= 2 or any(key.endswith(s) for s in MED_SUFFIXES):
            items.append({"term": display[key], "count": cnt})
    items.sort(key=lambda x: (-x["count"], x["term"].lower()))
    return items[:400]


def _build_whisper_prompt(topic_hint: str, glossary_items: list[dict[str, Any]]) -> str:
    prefix = f"محاضرة طبية بالعربية والإنجليزية حول {topic_hint}: "
    terms: list[str] = []
    cur = len(prefix) + 2
    seen: set[str] = set()
    for it in glossary_items:
        t = it["term"]
        tl = t.lower()
        if tl in seen or len(t) < 4:
            continue
        sep = "، " if terms else ""
        if cur + len(sep) + len(t) > 515:
            break
        terms.append(t)
        seen.add(tl)
        cur += len(sep) + len(t)
        if len(terms) >= 24:
            break
    prompt = prefix + "، ".join(terms) + "."
    return prompt[:520]


def cmd_manifest() -> dict[str, Any]:
    glossary_by_chapter: dict[str, list[dict[str, Any]]] = {}
    prompts_by_chapter: dict[str, str] = {}

    for ch in CHAPTERS:
        ckey = ch["chapter_key"]
        sec_path = BOOK_SECTIONS_DIR / f"{ckey}.json"
        if not sec_path.exists():
            cmd_books()
        sections = load_json(sec_path)
        items = _extract_chapter_glossary(sections)
        glossary_by_chapter[ckey] = items
        prompts_by_chapter[ckey] = _build_whisper_prompt(ch["topic_hint"], items)

    save_json(GLOSSARY_PATH, {"chapters": glossary_by_chapter})

    videos_out: list[dict[str, Any]] = []
    for order, v in enumerate(VIDEOS, 1):
        entry = dict(v)
        entry["order"] = order
        entry["split"] = "train"
        entry["audio_drive_name"] = f"{v['video_id']}.opus"
        entry["whisper_prompt"] = prompts_by_chapter[v["chapter_key"]]
        videos_out.append(entry)

    manifest = {
        "phase": "phase2_multichapter",
        "chapters": CHAPTERS,
        "videos": videos_out,
    }
    save_json(MANIFEST_PATH, manifest)
    print(f"Saved manifest ({len(videos_out)} videos across {len(CHAPTERS)} chapters) -> {MANIFEST_PATH}")
    return manifest


def _download_audio(vid_entry: dict[str, Any]) -> Path:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    vid = vid_entry["video_id"]
    dest = AUDIO_DIR / f"{vid}.opus"
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[SKIP] Audio exists: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    url = f"https://www.youtube.com/watch?v={vid}"
    with tempfile.TemporaryDirectory() as tmpdir:
        out_tpl = str(Path(tmpdir) / f"{vid}.%(ext)s")
        for extra in (["--js-runtimes", "node"], []):
            cmd = ["yt-dlp", "--no-update", *extra, "-f", "ba[acodec=opus]/bestaudio", "-o", out_tpl, url]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                break
        else:
            raise RuntimeError(f"yt-dlp failed for {vid}: {res.stderr[:400]}")

        files = glob.glob(str(Path(tmpdir) / f"{vid}.*"))
        if not files:
            raise RuntimeError(f"No downloaded audio file for {vid}")

        subprocess.run(
            [
                "ffmpeg", "-y", "-i", files[0],
                "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "32k",
                str(dest),
            ],
            check=True,
            capture_output=True,
        )
    print(f"[OK] {vid} ({vid_entry['chapter_key']}) -> {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def cmd_audio() -> None:
    manifest = load_json(MANIFEST_PATH) if MANIFEST_PATH.exists() else cmd_manifest()
    for v in manifest["videos"]:
        _download_audio(v)


def main() -> None:
    parser = argparse.ArgumentParser(description="MedProff Phase 2 Multi-Chapter Setup")
    parser.add_argument("command", choices=["books", "manifest", "audio", "all"])
    args = parser.parse_args()
    if args.command == "books":
        cmd_books()
    elif args.command == "manifest":
        cmd_manifest()
    elif args.command == "audio":
        cmd_audio()
    elif args.command == "all":
        cmd_books()
        cmd_manifest()
        cmd_audio()


if __name__ == "__main__":
    main()
