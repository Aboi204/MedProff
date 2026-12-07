from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from src.prep.phase2_multichapter_setup import (
    _build_whisper_prompt,
    _extract_chapter_glossary,
    get_gdrive_cmd,
    load_json,
    parse_chapter_pdf,
    save_json,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = REPO_ROOT / "data" / "phase3_fouda_remaining"
BOOK_DIR = PHASE3_DIR / "book"
BOOK_SECTIONS_DIR = PHASE3_DIR / "book_sections"
AUDIO_DIR = PHASE3_DIR / "audio"
MANIFEST_PATH = PHASE3_DIR / "phase3_manifest.json"
GLOSSARY_PATH = PHASE3_DIR / "phase3_glossary.json"

CHAPTERS: list[dict[str, str]] = [
    {
        "chapter_key": "ch03_diuretics",
        "file_id": "1_8s92LYJONId89Z_Do6wIpQlS3TgBigi",
        "filename": "03_Chapter_03_Diuretic_Agents_and_Volume_Balance.pdf",
        "topic_hint": "Renal Physiology, Nephron Segments, Loop Diuretics, Thiazides, Potassium-Sparing Diuretics, Edema",
    },
    {
        "chapter_key": "ch06_blood",
        "file_id": "1Z5R8cOxbpYuLuJ28m1snPEUd2vTKx-Nr",
        "filename": "06_Chapter_06_Pharmacology_of_the_Blood.pdf",
        "topic_hint": "Coagulation Cascade, Anticoagulants, Heparin, Warfarin, Fibrinolytics, Hyperlipidemia, Statins",
    },
    {
        "chapter_key": "ch08_git",
        "file_id": "1y_A8uXIM4tzIpj5vrW2k2r_ZllecF5Aj",
        "filename": "08_Chapter_08_Gastrointestinal_Pharmacology.pdf",
        "topic_hint": "Peptic Ulcer Disease, PPIs, H2 Blockers, GERD, Hepatic Encephalopathy, Variceal Bleeding, Constipation",
    },
]

VIDEOS: list[dict[str, Any]] = [
    {
        "video_id": "8m_CEaRnwVI",
        "duration": 2492,
        "chapter_key": "ch03_diuretics",
        "target_archetype": "homeostatic_axis",
        "title": "Renal Pharmacology (Ar) - 01 - Review of physiology and pathophysiology",
    },
    {
        "video_id": "mdUqhak8I3E",
        "duration": 3980,
        "chapter_key": "ch03_diuretics",
        "target_archetype": "spatial_anatomical",
        "title": "Renal Pharmacology (Ar) - 02 - Loop diuretics and thiazides",
    },
    {
        "video_id": "lXp-smNY9C0",
        "duration": 2731,
        "chapter_key": "ch03_diuretics",
        "target_archetype": "comparative_classification",
        "title": "Renal Pharmacology (Ar) - 03 - K sparing and less commonly used diuretics",
    },
    {
        "video_id": "IfvK9rG1HuU",
        "duration": 3674,
        "chapter_key": "ch06_blood",
        "target_archetype": "pathway_cascade",
        "title": "Pharmacology of Blood (Ar) - Anticoagulants",
    },
    {
        "video_id": "N0tPfozwFzc",
        "duration": 1530,
        "chapter_key": "ch06_blood",
        "target_archetype": "clinical_reasoning_case",
        "title": "Pharmacology of Blood (Ar): Fibrinolytics (Thrombolytics)",
    },
    {
        "video_id": "6Ah1jyT-Ug0",
        "duration": 3232,
        "chapter_key": "ch06_blood",
        "target_archetype": "pathway_cascade",
        "title": "Pharmacology of the Blood - Lec 01: Therapy of hyperlipidemia (Part 1: Physiology and biochemistry)",
    },
    {
        "video_id": "_fsCTzWQDw8",
        "duration": 6986,
        "chapter_key": "ch08_git",
        "target_archetype": "disease_to_management",
        "title": "GIT Pharmacology (Ar) - 01 - Therapy of peptic ulcer disease",
    },
    {
        "video_id": "2fqmDv_UlnA",
        "duration": 2285,
        "chapter_key": "ch08_git",
        "target_archetype": "disease_to_management",
        "title": "GIT Pharmacology (Ar) - 03 - Hepatic encephalopathy and variceal bleeding",
    },
]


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
        "phase": "phase3_fouda_remaining",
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
    parser = argparse.ArgumentParser(description="MedProff Phase 3 Remaining Fouda Chapters Setup")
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
