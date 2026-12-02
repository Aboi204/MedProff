from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "data" / "pilot_ch02"
HOLDOUT_DIR = REPO_ROOT / "data" / "holdout"
MANIFEST_PATH = PILOT_DIR / "pilot_manifest.json"

VERBATIM_GATE = 0.90

_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_BRACKET_NOISE_RE = re.compile(r"\[(?:موسيقى|Music|تصفيق|Applause|ضحك|Laughter|__+)\]", re.IGNORECASE)
_ANY_BRACKET_RE = re.compile(r"\[[^\]]{1,40}\]")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def est_tokens(text: str) -> float:
    return len(text) / 3.0


def normalize_ar(token: str) -> str:
    t = _TASHKEEL_RE.sub("", token)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ة", "ه").replace("ى", "ي")
    # Remove non-Arabic punctuation around token
    t = re.sub(r"[^\u0600-\u06FF0-9]", "", t)
    return t


def clean_noise(text: str) -> str:
    t = _BRACKET_NOISE_RE.sub(" ", text)
    # Remove any stray music/stutter tags
    t = re.sub(r"\s+", " ", t).strip()
    # Collapse immediately repeated identical 3+ word phrases
    words = t.split()
    if len(words) >= 6:
        out: list[str] = []
        i = 0
        while i < len(words):
            collapsed = False
            max_n = min(12, (len(words) - i) // 2)
            for n in range(max_n, 2, -1):
                if words[i : i + n] == words[i + n : i + 2 * n]:
                    out.extend(words[i : i + n])
                    i += 2 * n
                    while i + n <= len(words) and words[i : i + n] == out[-n:]:
                        i += n
                    collapsed = True
                    break
            if not collapsed:
                out.append(words[i])
                i += 1
        t = " ".join(out)
    return t.strip()


def arabic_tokens(text: str) -> list[str]:
    stripped = _ANY_BRACKET_RE.sub(" ", text)
    tokens: list[str] = []
    for raw_tok in stripped.split():
        if _ARABIC_CHAR_RE.search(raw_tok):
            norm = normalize_ar(raw_tok)
            if norm:
                tokens.append(norm)
    return tokens


def verbatim_ratio(
    raw: str,
    restored: str,
    term_fixes: list[dict[str, str]] | None = None,
) -> float:
    raw_toks = arabic_tokens(raw)
    restored_toks = arabic_tokens(restored)

    if term_fixes:
        fix_from_tokens: set[str] = set()
        fix_to_tokens: set[str] = set()
        for fix in term_fixes:
            src = fix.get("from", "")
            dst = fix.get("to", "")
            for tok in arabic_tokens(src):
                fix_from_tokens.add(tok)
            for tok in arabic_tokens(dst):
                fix_to_tokens.add(tok)
        if fix_from_tokens:
            raw_toks = [t for t in raw_toks if t not in fix_from_tokens]
        if fix_to_tokens:
            restored_toks = [t for t in restored_toks if t not in fix_to_tokens]

    if not raw_toks and not restored_toks:
        return 1.0
    if not raw_toks or not restored_toks:
        return 0.0
    return difflib.SequenceMatcher(None, raw_toks, restored_toks).ratio()


def get_holdout_ids(manifest_path: Path = MANIFEST_PATH) -> set[str]:
    if not manifest_path.exists():
        return {"H8rE8wl2Ybw"}
    manifest = load_json(manifest_path)
    return {
        v["video_id"]
        for v in manifest.get("videos", [])
        if v.get("split") == "holdout"
    }
