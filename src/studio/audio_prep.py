from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from src.studio.tts_engine import _strip_thinking_and_isolate_lecture, parse_api_keys

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEXICON_PATH = REPO_ROOT / "data" / "pedagogy" / "v6_lean" / "med_pronunciation_lexicon.json"

PAUSE_MS_MAP: dict[str, int] = {
    "[P_MICRO]": 350,
    "[P_BEAT]": 600,
    "[P_SECTION]": 950,
}
_PAUSE_TOKEN_RE = re.compile(r"(\[P_MICRO\]|\[P_BEAT\]|\[P_SECTION\])")
_ENGLISH_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9+-]{3,}\b")


def _load_lexicon(lexicon_path: Path | None = None) -> dict[str, Any]:
    path = lexicon_path or DEFAULT_LEXICON_PATH
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _strip_markdown_preserve_pauses(text: str) -> str:
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    t = re.sub(r"^\s*#{1,6}\s*", "", t, flags=re.MULTILINE)
    t = re.sub(r"^\s*[-*_]{3,}\s*$", "", t, flags=re.MULTILINE)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = t.replace("`", "")
    t = re.sub(r"^\s*[-•▪●]\s+", "", t, flags=re.MULTILINE)
    return t


def build_clean_and_tts_scripts(
    raw_verified_script: str,
    lexicon_path: Path | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Produce dual archival clean_script.md and Stage 2.5 normalized tts_render_script.txt."""
    stripped = _strip_thinking_and_isolate_lecture(raw_verified_script or "")
    base_no_md = _strip_markdown_preserve_pauses(stripped)

    # 1. Archival clean_script: human-readable paragraphs with pause markers removed cleanly
    clean_txt = base_no_md.replace("[P_SECTION]", "\n\n")
    clean_txt = clean_txt.replace("[P_BEAT]", "\n")
    clean_txt = clean_txt.replace("[P_MICRO]", " ")
    clean_txt = re.sub(r"[ \t]+", " ", clean_txt)
    clean_txt = re.sub(r"\n{3,}", "\n\n", clean_txt).strip()

    # 2. Acoustic tts_render_script: deterministic Pass 1 lexicon + Pass 2 minimal homographs
    lex = _load_lexicon(lexicon_path)
    tts_txt = base_no_md

    # Protect pause tags with ASCII sentinel tokens during punctuation/symbol cleanup
    tts_txt = tts_txt.replace("[P_MICRO]", " __PMICRO__ ")
    tts_txt = tts_txt.replace("[P_BEAT]", " __PBEAT__ ")
    tts_txt = tts_txt.replace("[P_SECTION]", " __PSECTION__ ")

    # Order matters:
    # (a) Letter-spelled codes before generic Greek replacement (e.g., 11β-HSD2)
    letter_codes = lex.get("letter_spelled_codes") or {}
    for src in sorted(letter_codes, key=len, reverse=True):
        dst = letter_codes[src]
        tts_txt = re.sub(rf"(?<![A-Za-z0-9]){re.escape(src)}(?![A-Za-z0-9])", f" {dst} ", tts_txt)

    # (b) Pronounceable medical acronyms
    acronyms = lex.get("pronounceable_acronyms") or {}
    for src in sorted(acronyms, key=len, reverse=True):
        dst = acronyms[src]
        tts_txt = re.sub(rf"\b{re.escape(src)}\b", f" {dst} ", tts_txt)

    # (c) Electrolytes & compound ions before slash/symbol rules
    for src, dst in lex.get("electrolytes_and_compounds") or []:
        tts_txt = tts_txt.replace(src, f" {dst} ")

    # (d) Clinical units & dosing
    for src, dst in lex.get("units_and_dosing") or []:
        tts_txt = re.sub(rf"\b{re.escape(src)}\b", f" {dst} ", tts_txt, flags=re.IGNORECASE)

    # (e) Contextual Roman numerals ONLY after whitelisted prefixes (BEFORE IV->intravenous!)
    prefixes = lex.get("roman_numeral_prefixes") or []
    roman_map = lex.get("roman_map") or {}
    if prefixes and roman_map:
        pref_alt = "|".join(re.escape(p) for p in sorted(prefixes, key=len, reverse=True))
        rom_alt = "|".join(sorted(roman_map.keys(), key=len, reverse=True))
        roman_pat = re.compile(rf"\b({pref_alt})\s+({rom_alt})\b")
        tts_txt = roman_pat.sub(lambda m: f"{m.group(1)} {roman_map.get(m.group(2), m.group(2))}", tts_txt)

    # (f) Routes & schedules
    tts_txt = re.sub(r"\bq(4|6|8|12|24)h\b", r" كل \1 ساعات ", tts_txt, flags=re.IGNORECASE)
    for src, dst in (lex.get("route_and_schedule_regex") or {}).items():
        tts_txt = re.sub(rf"\b{re.escape(src)}\b", f" {dst} ", tts_txt)

    # (g) Percentages & numeric clinical ratios (e.g., 140/90 -> 140 على 90)
    tts_txt = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 في المية ", tts_txt)
    tts_txt = re.sub(r"\b(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\b", r"\1 على \2", tts_txt)

    # (h) Latin shorthand & Greek symbols
    tts_txt = re.sub(r"\bvs\.?\b", " مقابل ", tts_txt, flags=re.IGNORECASE)
    tts_txt = re.sub(r"\be\.g\.,?", " مثلاً ", tts_txt, flags=re.IGNORECASE)
    tts_txt = re.sub(r"\bi\.e\.,?", " يعني ", tts_txt, flags=re.IGNORECASE)
    for src, dst in lex.get("greek_and_symbols") or []:
        tts_txt = tts_txt.replace(src, f" {dst} ")

    # (i) Stabilize Arabic الـ / ال boundary before English words
    tts_txt = re.sub(r"(?:الـ|ال)([A-Za-z][A-Za-z0-9-]*)", r"ال \1", tts_txt)

    # (j) Pass 2: closed-whitelist minimal homograph diacritics (internal only, never full diacritization)
    homographs = lex.get("homograph_whitelist") or {}
    if homographs:
        homo_alt = "|".join(re.escape(w) for w in sorted(homographs, key=len, reverse=True))
        homo_re = re.compile(rf"(?<![\u0600-\u06FF])({homo_alt})(?![\u0600-\u06FF])")
        tts_txt = homo_re.sub(lambda m: homographs.get(m.group(1), m.group(1)), tts_txt)

    # Restore pause tags cleanly
    tts_txt = tts_txt.replace("__PMICRO__", "[P_MICRO]")
    tts_txt = tts_txt.replace("__PBEAT__", "[P_BEAT]")
    tts_txt = tts_txt.replace("__PSECTION__", "[P_SECTION]")
    tts_txt = re.sub(r"[ \t]+", " ", tts_txt)
    tts_txt = re.sub(r"\n{3,}", "\n\n", tts_txt).strip()

    meta = {
        "clean_words": len(clean_txt.split()),
        "pause_counts": {k: tts_txt.count(k) for k in PAUSE_MS_MAP},
    }
    return clean_txt, tts_txt, meta


def _split_long_text_sentences(text: str, max_words: int) -> list[str]:
    sents = re.split(r"(?<=[.؟!\n])\s+", text.strip())
    out: list[str] = []
    cur: list[str] = []
    cur_wc = 0
    for s in sents:
        s_clean = s.strip()
        if not s_clean:
            continue
        wc = len(s_clean.split())
        if cur and cur_wc + wc > max_words:
            out.append(" ".join(cur))
            cur = [s_clean]
            cur_wc = wc
        else:
            cur.append(s_clean)
            cur_wc += wc
    if cur:
        out.append(" ".join(cur))
    return out


def parse_pause_budgeted_chunks(
    tts_render_script: str,
    min_words: int = 100,
    max_words: int = 210,
) -> list[dict[str, Any]]:
    """Split tts_render_script into ~100-210 word synthesis chunks honoring pause tag durations."""
    tokens = _PAUSE_TOKEN_RE.split((tts_render_script or "").strip())
    atomic_blocks: list[tuple[str, int, str]] = []
    for i in range(0, len(tokens), 2):
        seg_text = (tokens[i] or "").strip()
        marker = tokens[i + 1] if i + 1 < len(tokens) else ""
        pause_ms = PAUSE_MS_MAP.get(marker, 350)
        if not seg_text:
            if atomic_blocks and marker:
                prev_t, prev_ms, prev_m = atomic_blocks[-1]
                if pause_ms > prev_ms:
                    atomic_blocks[-1] = (prev_t, pause_ms, marker)
            continue
        wc = len(seg_text.split())
        if wc > max_words:
            parts = _split_long_text_sentences(seg_text, max_words=max_words)
            for j, part in enumerate(parts):
                is_last = j == len(parts) - 1
                atomic_blocks.append(
                    (part, pause_ms if is_last else 350, marker if is_last else "sentence_split")
                )
        else:
            atomic_blocks.append((seg_text, pause_ms, marker or "end"))

    if not atomic_blocks:
        return []

    chunks: list[dict[str, Any]] = []
    buf_texts: list[str] = []
    buf_wc = 0

    def _flush(pause_after_ms: int, pause_tag: str) -> None:
        nonlocal buf_texts, buf_wc
        if not buf_texts:
            return
        combined = " ".join(buf_texts).strip()
        # Defensive safety check: never leak literal pause tokens into synthesized speech
        combined = _PAUSE_TOKEN_RE.sub(" ", combined).strip()
        chunks.append(
            {
                "index": len(chunks),
                "text": combined,
                "word_count": len(combined.split()),
                "pause_after_ms": pause_after_ms,
                "pause_tag": pause_tag,
            }
        )
        buf_texts = []
        buf_wc = 0

    for text_blk, pause_ms, marker in atomic_blocks:
        wc = len(text_blk.split())
        if buf_texts and buf_wc + wc > max_words:
            _flush(350, "micro_wrap")
        buf_texts.append(text_blk)
        buf_wc += wc
        if marker in {"[P_SECTION]", "[P_BEAT]"} and buf_wc >= max(35, min_words // 2):
            _flush(pause_ms, marker)
        elif buf_wc >= min_words and pause_ms >= 350:
            _flush(pause_ms, marker)

    if buf_texts:
        last_ms = atomic_blocks[-1][1]
        last_tag = atomic_blocks[-1][2]
        _flush(last_ms, last_tag)

    return chunks


def _probe_duration_seconds(mp3_path: Path) -> float:
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(mp3_path),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            return round(float(res.stdout.strip()), 2)
    except Exception:
        pass
    return 0.0


def _measure_silence_ratio(mp3_path: Path, total_duration: float) -> float:
    if total_duration <= 0:
        return 0.0
    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-i",
                str(mp3_path),
                "-af",
                "silencedetect=noise=-42dB:d=0.18",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        sil_durs = [
            float(m.group(1))
            for m in re.finditer(r"silence_duration:\s*([0-9]+(?:\.[0-9]+)?)", res.stderr or "")
        ]
        # Subtract tiny outer padding margin (< 0.1s) safely
        return round(min(1.0, sum(sil_durs) / max(total_duration, 0.01)), 4)
    except Exception:
        return 0.0


def _transcribe_mp3_slice_gemini(
    slice_mp3: Path,
    api_key: str,
    expected_terms: list[str],
) -> str:
    keys = parse_api_keys(api_key)
    if not keys or not slice_mp3.exists():
        return ""
    try:
        from google import genai
        from google.genai import types
    except Exception:
        return ""

    audio_bytes = slice_mp3.read_bytes()
    prompt = (
        "Transcribe accurately what is spoken in this 60-second Egyptian Arabic + English medical audio clip. "
        "Keep ALL English medical, anatomical, and drug names spelled in standard Latin characters "
        f"(reference vocabulary hints if heard: {', '.join(expected_terms[:25])}). Return plain transcript text only."
    )
    parts = [prompt, types.Part.from_bytes(data=audio_bytes, mime_type="audio/mpeg")]
    for m_name in ("gemini-flash-latest", "gemini-3-flash-preview", "gemini-flash-lite-latest"):
        for k in keys:
            try:
                client = genai.Client(
                    api_key=k,
                    http_options=types.HttpOptions(timeout=45000, retry_options=types.HttpRetryOptions(attempts=1)),
                )
                resp = client.models.generate_content(
                    model=m_name,
                    contents=parts,
                    config=types.GenerateContentConfig(temperature=0.0),
                )
                if getattr(resp, "text", None):
                    return str(resp.text).strip()
            except Exception:
                continue
    return ""


def _phonetic_norm(term: str) -> str:
    t = term.lower()
    t = t.replace("ph", "f").replace("ae", "e").replace("oe", "e").replace("y", "i")
    t = re.sub(r"[^a-z0-9]", "", t)
    return t


def _best_term_similarity(term: str, asr_text: str) -> float:
    low = asr_text.lower()
    t_low = term.lower()
    if t_low in low:
        return 1.0
    t_ph = _phonetic_norm(term)
    cand_tokens = re.findall(r"[A-Za-z0-9-]+", asr_text)
    best = 0.0
    for tok in cand_tokens:
        r1 = SequenceMatcher(None, t_low, tok.lower()).ratio()
        r2 = SequenceMatcher(None, t_ph, _phonetic_norm(tok)).ratio() if t_ph else 0.0
        best = max(best, r1, r2)
    return round(best, 3)


def audit_rendered_mp3_qc(
    mp3_path: Path,
    clean_script: str,
    boundary_rms_diffs_db: list[float] | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run Post-MP3 QC: duration, effective WPM, pause ratio, stitch jump, and 3-slice MTPR."""
    path = Path(mp3_path)
    duration_sec = _probe_duration_seconds(path)
    spoken_words = len((clean_script or "").split())
    effective_wpm = round(spoken_words / (duration_sec / 60.0), 1) if duration_sec > 0 else 0.0
    pause_ratio = _measure_silence_ratio(path, duration_sec)
    max_jump_db = round(max((abs(x) for x in (boundary_rms_diffs_db or [0.0])), default=0.0), 2)

    all_terms: list[str] = []
    seen_t: set[str] = set()
    for m in _ENGLISH_TERM_RE.finditer(clean_script or ""):
        tok = m.group(0)
        low = tok.lower()
        if low not in seen_t and not tok.isdigit():
            seen_t.add(low)
            all_terms.append(tok)

    slice_results: list[dict[str, Any]] = []
    flagged_terms: list[dict[str, Any]] = []
    mtpr: float | None = None

    if duration_sec > 15.0 and api_key and parse_api_keys(api_key):
        starts = [
            0.0,
            max(0.0, (duration_sec / 2.0) - 30.0),
            max(0.0, duration_sec - 60.0),
        ]
        slice_labels = ["opening", "middle_dense", "closing"]
        word_list = (clean_script or "").split()
        total_verified = 0
        total_checked = 0

        with tempfile.TemporaryDirectory() as tmp_d:
            tmp_dir = Path(tmp_d)
            for label, start_s in zip(slice_labels, starts):
                dur_slice = min(60.0, max(5.0, duration_sec - start_s))
                sl_path = tmp_dir / f"{label}.mp3"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-ss",
                        f"{start_s:.2f}",
                        "-t",
                        f"{dur_slice:.2f}",
                        "-i",
                        str(path),
                        "-c:a",
                        "libmp3lame",
                        "-b:a",
                        "128k",
                        str(sl_path),
                    ],
                    capture_output=True,
                )
                inner_s = (start_s + 10.0) if start_s > 0.0 else 0.0
                inner_e = (start_s + dur_slice - 10.0) if (start_s + dur_slice) < (duration_sec - 1.0) else (start_s + dur_slice)
                if inner_e <= inner_s + 2.0:
                    inner_s = start_s
                    inner_e = start_s + dur_slice
                frac_s = inner_s / max(duration_sec, 1.0)
                frac_e = min(1.0, inner_e / max(duration_sec, 1.0))
                w_slice = " ".join(
                    word_list[int(frac_s * len(word_list)) : max(int(frac_e * len(word_list)), int(frac_s * len(word_list)) + 1)]
                )
                expected_slice_terms = []
                for m in _ENGLISH_TERM_RE.finditer(w_slice):
                    term = m.group(0)
                    if term not in expected_slice_terms:
                        expected_slice_terms.append(term)
                asr_txt = _transcribe_mp3_slice_gemini(sl_path, api_key=api_key, expected_terms=expected_slice_terms)
                slice_checked = 0
                slice_passed = 0
                if asr_txt and expected_slice_terms:
                    for term in expected_slice_terms[:20]:
                        sim = _best_term_similarity(term, asr_txt)
                        slice_checked += 1
                        total_checked += 1
                        if sim >= 0.75:
                            slice_passed += 1
                            total_verified += 1
                        else:
                            mm = int(start_s // 60)
                            ss = int(start_s % 60)
                            flagged_terms.append(
                                {
                                    "slice": label,
                                    "timestamp": f"{mm:02d}:{ss:02d}",
                                    "term": term,
                                    "similarity": sim,
                                }
                            )
                slice_results.append(
                    {
                        "slice": label,
                        "start_sec": round(start_s, 1),
                        "asr_chars": len(asr_txt),
                        "terms_checked": slice_checked,
                        "terms_passed": slice_passed,
                    }
                )
        if total_checked > 0:
            mtpr = round(total_verified / total_checked, 3)

    return {
        "exists": path.exists(),
        "file_size_bytes": path.stat().st_size if path.exists() else 0,
        "duration_seconds": duration_sec,
        "spoken_words": spoken_words,
        "effective_wpm": effective_wpm,
        "pause_ratio": pause_ratio,
        "max_boundary_jump_db": max_jump_db,
        "english_terms_detected": len(all_terms),
        "mtpr": mtpr,
        "flagged_terms": flagged_terms,
        "slices": slice_results,
    }
