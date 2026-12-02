from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE2_DIR = REPO_ROOT / "data" / "phase2_multichapter"
MANIFEST_PATH = PHASE2_DIR / "phase2_manifest.json"
RAW_TX_DIR = PHASE2_DIR / "raw_transcripts"
BOOK_SECTIONS_DIR = PHASE2_DIR / "book_sections"
OUT_WINDOWS_PATH = PHASE2_DIR / "selected_windows.json"

_BRACKET_NOISE_RE = re.compile(r"\[(?:موسيقى|Music|تصفيق|Applause|ضحك|Laughter|__+)\]", re.IGNORECASE)
_EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")

_CAUSAL_CUES = (
    "يعني", "لأن", "عشان", "بالتالي", "السبب", "تخيل", "خلينا", "الفرق", "مقارنة",
    "المشكلة", "النتيجة", "خطوة", "الأول", "تاني", "القاعدة", "فاكر", "عكس",
    "مريض", "عيان", "أعراض", "تشخيص", "علاج", "خطر", "معادلة", "نسبة",
)

_CLINICAL_CUES = (
    "مريض", "عيان", "طوارئ", "مستشفى", "أعراض", "علامات", "تشخيص", "فحص",
    "علاج", "جرعة", "مضاعفات", "ممنوع", "خطورة", "تحليل", "ضغط", "حالة",
)


def clean_noise(text: str) -> str:
    t = _BRACKET_NOISE_RE.sub(" ", text)
    t = re.sub(r"\s+", " ", t).strip()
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


def _en_tokens(text: str) -> list[str]:
    norm = text.replace("α", "alpha").replace("β", "beta").replace("γ", "gamma")
    return [tok.lower().strip("-") for tok in _EN_WORD_RE.findall(norm) if len(tok) >= 3]


def _group_segments_into_windows(
    segments: list[dict[str, Any]],
    target_words: int = 750,
    min_words: int = 550,
    max_words: int = 980,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    cur_segs: list[dict[str, Any]] = []
    cur_words = 0

    for seg in segments:
        cleaned = clean_noise(seg.get("text", ""))
        if not cleaned:
            continue
        wcnt = len(cleaned.split())
        if cur_segs and (cur_words + wcnt > max_words or (cur_words >= target_words and (seg["end"] - cur_segs[0]["start"]) >= 260)):
            if cur_words >= min_words or (seg["end"] - cur_segs[0]["start"]) >= 240:
                windows.append(
                    {
                        "start": cur_segs[0]["start"],
                        "end": cur_segs[-1]["end"],
                        "word_count": cur_words,
                        "segment_count": len(cur_segs),
                        "raw_text": " ".join(s["cleaned"] for s in cur_segs),
                    }
                )
                cur_segs = []
                cur_words = 0
        cur_segs.append({"start": seg["start"], "end": seg["end"], "cleaned": cleaned})
        cur_words += wcnt

    if cur_segs and cur_words >= 320:
        windows.append(
            {
                "start": cur_segs[0]["start"],
                "end": cur_segs[-1]["end"],
                "word_count": cur_words,
                "segment_count": len(cur_segs),
                "raw_text": " ".join(s["cleaned"] for s in cur_segs),
            }
        )
    return windows


def _align_window_to_book(window_text: str, sections: list[dict[str, Any]], idf: dict[str, float]) -> dict[str, Any]:
    wtoks = Counter(_en_tokens(window_text))
    scored: list[tuple[float, int, list[str]]] = []
    for idx, sec in enumerate(sections):
        stoks = set(_en_tokens(f"{sec['title']} {sec['text']}"))
        overlap = [t for t in wtoks if t in stoks]
        if not overlap:
            continue
        score = sum(idf.get(t, 1.0) * (1.0 + math.log1p(wtoks[t])) for t in overlap)
        scored.append((score, idx, sorted(overlap)[:12]))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_indices = [idx for _, idx, _ in scored[:3]]
    if not top_indices:
        top_indices = [0]

    # Maintain book order among matched sections & keep excerpt <= 4500 chars
    top_indices_sorted = sorted(set(top_indices))
    titles = [sections[i]["title"] for i in top_indices_sorted]
    parts = [f"[{sections[i]['title']}]\n{sections[i]['text']}" for i in top_indices_sorted]
    excerpt = "\n\n".join(parts)
    if len(excerpt) > 4500:
        excerpt = excerpt[:4500].rstrip() + "\n..."

    overlap_terms = sorted({t for _, _, ts in scored[:3] for t in ts})[:15]
    best_score = scored[0][0] if scored else 0.0
    return {
        "align_score": round(best_score, 2),
        "section_titles": titles,
        "overlap_terms": overlap_terms,
        "book_excerpt": excerpt,
    }


def _pedagogical_signal_score(win: dict[str, Any], align_score: float) -> tuple[float, float]:
    txt = win["raw_text"]
    causal_hits = sum(txt.count(cue) for cue in _CAUSAL_CUES)
    clinical_hits = sum(txt.count(cue) for cue in _CLINICAL_CUES)
    en_count = len(_en_tokens(txt))
    sig_score = causal_hits * 1.4 + min(en_count, 70) * 0.45 + min(align_score, 40.0) * 0.6
    clin_score = clinical_hits * 2.0 + causal_hits * 0.8 + min(align_score, 30.0) * 0.4
    return sig_score, clin_score


def build_selected_windows() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    book_cache: dict[str, tuple[list[dict[str, Any]], dict[str, float]]] = {}

    for ch in manifest["chapters"]:
        ckey = ch["chapter_key"]
        sections = json.loads((BOOK_SECTIONS_DIR / f"{ckey}.json").read_text(encoding="utf-8"))
        df: Counter[str] = Counter()
        for sec in sections:
            for tok in set(_en_tokens(f"{sec['title']} {sec['text']}")):
                df[tok] += 1
        n_docs = max(1, len(sections))
        idf = {tok: math.log((n_docs + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}
        book_cache[ckey] = (sections, idf)

    selected_all: list[dict[str, Any]] = []
    stats_per_video: list[dict[str, Any]] = []

    for v in manifest["videos"]:
        vid = v["video_id"]
        tx_path = RAW_TX_DIR / f"{vid}.json"
        if not tx_path.exists():
            raise FileNotFoundError(f"Missing Phase 2 raw transcript: {tx_path}")
        tx = json.loads(tx_path.read_text(encoding="utf-8"))
        segments = tx.get("segments", [])
        if len(segments) < 40:
            raise RuntimeError(f"Transcript too small ({len(segments)} segments): {vid}")

        windows = _group_segments_into_windows(segments)
        sections, idf = book_cache[v["chapter_key"]]

        enriched: list[dict[str, Any]] = []
        for wi, w in enumerate(windows):
            al = _align_window_to_book(w["raw_text"], sections, idf)
            sig_s, clin_s = _pedagogical_signal_score(w, al["align_score"])
            enriched.append(
                {
                    "idx": wi,
                    **w,
                    **al,
                    "signal_score": sig_s,
                    "clinical_score": clin_s,
                }
            )

        if not enriched:
            continue

        chosen_indices: list[int] = [0]  # Opening / Prerequisite window

        # Target 4 windows for longer lectures (>= 6 windows), else 3 windows
        want_total = 4 if len(enriched) >= 6 else min(3, len(enriched))
        total_dur = max(1.0, float(v.get("duration") or enriched[-1]["end"]))

        # Clinical / Synthesis window from final 40%
        late_cands = [w for w in enriched if w["idx"] not in chosen_indices and w["start"] >= total_dur * 0.55]
        if late_cands:
            best_clin = max(late_cands, key=lambda x: x["clinical_score"])
            chosen_indices.append(best_clin["idx"])

        # Remaining high-signal mechanistic / comparative / quantitative windows spaced apart
        while len(chosen_indices) < want_total:
            rem = [w for w in enriched if w["idx"] not in chosen_indices]
            if not rem:
                break
            rem_spaced = [w for w in rem if all(abs(w["idx"] - ci) >= 2 for ci in chosen_indices)]
            pool = rem_spaced or rem
            best = max(pool, key=lambda x: x["signal_score"])
            chosen_indices.append(best["idx"])

        chosen_indices.sort()
        for rank, ci in enumerate(chosen_indices, 1):
            w = enriched[ci]
            role_tag = "opening_foundation" if ci == 0 else ("clinical_synthesis" if w["start"] >= total_dur * 0.55 else "mechanistic_core")
            selected_all.append(
                {
                    "window_id": f"{vid}_w{rank:02d}",
                    "video_id": vid,
                    "video_title": v["title"],
                    "chapter_key": v["chapter_key"],
                    "target_archetype": v["target_archetype"],
                    "window_role": role_tag,
                    "start": w["start"],
                    "end": w["end"],
                    "word_count": w["word_count"],
                    "raw_text": w["raw_text"],
                    "section_titles": w["section_titles"],
                    "overlap_terms": w["overlap_terms"],
                    "book_excerpt": w["book_excerpt"],
                }
            )

        stats_per_video.append({"video_id": vid, "total_windows": len(enriched), "selected": len(chosen_indices)})
        print(f"   {vid} ({v['chapter_key']}): {len(chosen_indices)}/{len(enriched)} windows selected")

    payload = {
        "phase": "phase2_multichapter",
        "total_windows": len(selected_all),
        "video_stats": stats_per_video,
        "windows": selected_all,
    }
    OUT_WINDOWS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {len(selected_all)} high-signal windows -> {OUT_WINDOWS_PATH}")
    return payload


if __name__ == "__main__":
    build_selected_windows()
