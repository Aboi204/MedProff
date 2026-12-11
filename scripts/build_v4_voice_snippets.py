"""Deterministically extract 12 verbatim sentence-bounded golden voice snippets for MedProff v4.0."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE2_WINDOWS_PATH = REPO_ROOT / "data" / "phase2_multichapter" / "restored_windows.json"
PHASE3_WINDOWS_PATH = REPO_ROOT / "data" / "phase3_fouda_remaining" / "restored_windows.json"
OUT_SNIPPETS_PATH = REPO_ROOT / "data" / "pedagogy" / "v4" / "golden_voice_snippets.json"

HOLDOUT_VIDEO_ID = "H8rE8wl2Ybw"
MIN_WORDS = 120
MAX_WORDS = 180
TARGET_COUNT = 12
MAX_PER_VIDEO = 2

FORBIDDEN_RE = re.compile(
    r"يا\s*دكاترة|يا\s*بطل|يا\s*حبيبي|شفوي|بيلطش|تلطش|ممتحن|في\s+العيادة|في\s+الامتحان\s+الشفوي",
    flags=re.IGNORECASE,
)

# Avoid classroom/recording logistics, exam talk, or meta-references inside style exemplars
CLASSROOM_NOISE_RE = re.compile(
    r"المحاضرة\s+اللي\s+فاتت|الفيديو\s+اللي\s+فات|المرة\s+اللي\s+فاتت|الجزء\s+اللي\s+فات|الجزء\s+الثاني|النص\s+الثاني|"
    r"ويومها\s+قلت\s+لك|السلايد|صفحة\s+كام|الكتاب\s+صفحة|يا\s+شباب|إن\s+شاء\s+الله\s+المرة\s+الجاية|"
    r"تذاكر\s+لي|ذاكر\s+لي|\bMCQ\b|امتحان|اسئلة|أسئلة",
    flags=re.IGNORECASE,
)

# Disprefer slices that open abruptly with continuation particles or ASR fragments
ABRUPT_OPEN_RE = re.compile(
    r"^(?:وبعدين|ويومها|وده|ودي|يبقى\s+كده|ده\s+مستوى|ما\s+بخرجش|انما|إنما|يس\s|اعرف\s+بس)\b"
)

STYLE_TAGS = ("opening_hook", "causal_buildup", "vivid_analogy", "clinical_contrast")


def _split_complete_sentences(text: str) -> list[str]:
    """Split text into complete punctuated sentences without splitting English abbreviations like 'E. coli'."""
    protected = re.sub(r"\b([A-Za-z]{1,3})\.\s+(?=[A-Za-z])", r"\1<DOT> ", (text or "").strip())
    raw_parts = [p.replace("<DOT>", ".").strip() for p in re.split(r"(?<=[.؟!])\s+", protected) if p.strip()]
    if len(raw_parts) <= 2:
        return []
    # Drop the very first fragment (often starts mid-sentence at window start) and require terminal punctuation
    interior = raw_parts[1:]
    return [s for s in interior if s.endswith((".", "؟", "!")) and len(s.split()) >= 4]


def _classify_style_tag(snippet: str, window_role: str, target_archetype: str) -> str:
    """Deterministically assign one of the 4 v4.0 orator style tags."""
    analogy_hits = len(
        re.findall(r"(?:كأن|كأنه|كأنها|تخيل|شبه|بالظبط\s+زي|زي\s+ما\s+يكون|زي\s+اللي|\bزي\s+)", snippet)
    )
    contrast_hits = len(
        re.findall(r"(?:الفرق|مقابل|عكس|بينما|إنما|انما|على\s+عكس|أمال|امال|ميزة|عيب)", snippet)
    )
    hook_hits = len(
        re.findall(r"(?:تعالوا|خلينا|الأول|أول\s+سؤال|نسأل\s+نفسنا|يعني\s+ايه|يعني\s+إيه|قبل\s+ما)", snippet)
    )

    if analogy_hits >= 2 or (analogy_hits >= 1 and "تخيل" in snippet):
        return "vivid_analogy"
    if target_archetype == "comparative_classification" or contrast_hits >= 2:
        return "clinical_contrast"
    if window_role == "opening_foundation" or hook_hits >= 2:
        return "opening_hook"
    return "causal_buildup"


def _score_candidate(snippet: str, sents: list[str], verbatim_ratio: float) -> float:
    """Score natural spoken Egyptian flow, sentence rhythm, and English medical code-switching."""
    words = snippet.split()
    wc = len(words)
    max_sent = max(len(s.split()) for s in sents)
    if max_sent > 165:
        return -1.0

    eng_terms = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b", snippet))
    if len(eng_terms) < 2:
        return -1.0

    egyptian_markers = len(
        re.findall(
            r"(?:عشان|يعني|طيب|ليه|إزاي|ازاي|لو|لما|بقى|خلي\s+بالك|بص|ده|دي|اللي|بتاع|بيعمل|مش)",
            snippet,
        )
    )
    if egyptian_markers < 3:
        return -1.0

    questions = snippet.count("؟")
    abrupt_penalty = 6.0 if ABRUPT_OPEN_RE.search(snippet) else 0.0
    punct_bonus = min(8.0, len(sents) * 1.4) - max(0.0, (max_sent - 45) * 0.08)
    ideal_len_bonus = 10.0 - abs(wc - 150) * 0.12
    return (
        ideal_len_bonus
        + punct_bonus
        - abrupt_penalty
        + min(12.0, egyptian_markers * 0.9)
        + min(8.0, len(eng_terms) * 1.0)
        + min(5.0, questions * 1.5)
        + float(verbatim_ratio) * 5.0
    )


def extract_golden_snippets() -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    for path in (PHASE2_WINDOWS_PATH, PHASE3_WINDOWS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing restored windows file: {path}")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        windows.extend(loaded)

    # Gate 1: Hard programmatic assertion excluding Holdout lecture H8rE8wl2Ybw
    assert all(
        HOLDOUT_VIDEO_ID not in str(w.get("video_id", ""))
        and HOLDOUT_VIDEO_ID not in str(w.get("window_id", ""))
        for w in windows
    ), f"Holdout violation detected: {HOLDOUT_VIDEO_ID} present in input windows!"

    candidates: list[dict[str, Any]] = []
    for w in windows:
        ratio = float(w.get("verbatim_ratio") or 0.0)
        if ratio < 0.90 or bool(w.get("fallback_raw", False)):
            continue
        restored = str(w.get("restored_text") or "").strip()
        if not restored or FORBIDDEN_RE.search(restored):
            continue

        sents = _split_complete_sentences(restored)
        if len(sents) < 1:
            continue

        best_for_window: dict[str, Any] | None = None
        for i in range(len(sents)):
            acc: list[str] = []
            wc = 0
            for j in range(i, len(sents)):
                acc.append(sents[j])
                wc += len(sents[j].split())
                if wc < MIN_WORDS:
                    continue
                if wc > MAX_WORDS:
                    break

                snippet_txt = " ".join(acc).strip()
                if FORBIDDEN_RE.search(snippet_txt) or CLASSROOM_NOISE_RE.search(snippet_txt):
                    continue

                score = _score_candidate(snippet_txt, acc, ratio)
                if score < 0:
                    continue

                tag = _classify_style_tag(
                    snippet_txt,
                    str(w.get("window_role") or ""),
                    str(w.get("target_archetype") or ""),
                )
                cand = {
                    "window_id": str(w["window_id"]),
                    "video_id": str(w["video_id"]),
                    "style_tag": tag,
                    "chapter_key": str(w["chapter_key"]),
                    "target_archetype": str(w["target_archetype"]),
                    "word_count": wc,
                    "verbatim_ratio": round(ratio, 4),
                    "snippet_text": snippet_txt,
                    "_score": round(score, 4),
                }
                if best_for_window is None or cand["_score"] > best_for_window["_score"]:
                    best_for_window = cand

        if best_for_window is not None:
            candidates.append(best_for_window)

    # Deterministic sort by score descending, then window_id ascending
    candidates.sort(key=lambda c: (-c["_score"], c["window_id"]))

    selected: list[dict[str, Any]] = []
    used_windows: set[str] = set()
    video_counts: Counter[str] = Counter()
    chapter_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()

    # Pass 1: Aim for balanced style_tags (up to 3 per tag) while prioritizing unseen chapters
    for target_per_tag in (1, 2, 3):
        for tag in STYLE_TAGS:
            if len(selected) >= TARGET_COUNT or tag_counts[tag] >= target_per_tag:
                continue
            viable = [
                c
                for c in candidates
                if c["style_tag"] == tag
                and c["window_id"] not in used_windows
                and video_counts[c["video_id"]] < MAX_PER_VIDEO
            ]
            if not viable:
                continue
            # Prefer chapters with 0 selections so far, then highest score
            viable.sort(key=lambda c: (chapter_counts[c["chapter_key"]], -c["_score"], c["window_id"]))
            pick = viable[0]
            selected.append(pick)
            used_windows.add(pick["window_id"])
            video_counts[pick["video_id"]] += 1
            chapter_counts[pick["chapter_key"]] += 1
            tag_counts[tag] += 1

    # Pass 2: Top up to TARGET_COUNT if any style tag had fewer than 3 candidates
    for c in candidates:
        if len(selected) >= TARGET_COUNT:
            break
        if c["window_id"] in used_windows or video_counts[c["video_id"]] >= MAX_PER_VIDEO:
            continue
        selected.append(c)
        used_windows.add(c["window_id"])
        video_counts[c["video_id"]] += 1
        chapter_counts[c["chapter_key"]] += 1
        tag_counts[c["style_tag"]] += 1

    assert len(selected) == TARGET_COUNT, f"Expected {TARGET_COUNT} snippets, got {len(selected)}"

    output: list[dict[str, Any]] = []
    for idx, item in enumerate(selected, 1):
        assert HOLDOUT_VIDEO_ID not in item["video_id"]
        assert MIN_WORDS <= item["word_count"] <= MAX_WORDS
        assert item["verbatim_ratio"] >= 0.90
        assert not FORBIDDEN_RE.search(item["snippet_text"])
        output.append(
            {
                "id": f"fouda_voice_{idx:02d}",
                "style_tag": item["style_tag"],
                "chapter_key": item["chapter_key"],
                "target_archetype": item["target_archetype"],
                "word_count": item["word_count"],
                "verbatim_ratio": item["verbatim_ratio"],
                "snippet_text": item["snippet_text"],
            }
        )
    return output


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    snippets = extract_golden_snippets()
    OUT_SNIPPETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_SNIPPETS_PATH.write_text(json.dumps(snippets, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(snippets)} golden voice snippets to {OUT_SNIPPETS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
