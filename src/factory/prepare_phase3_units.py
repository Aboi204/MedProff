from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from src.factory.prepare_phase2_units import (
    _align_window_to_book,
    _en_tokens,
    _group_segments_into_windows,
    _pedagogical_signal_score,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = REPO_ROOT / "data" / "phase3_fouda_remaining"
MANIFEST_PATH = PHASE3_DIR / "phase3_manifest.json"
RAW_TX_DIR = PHASE3_DIR / "raw_transcripts"
BOOK_SECTIONS_DIR = PHASE3_DIR / "book_sections"
OUT_WINDOWS_PATH = PHASE3_DIR / "selected_windows.json"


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
    for v in manifest["videos"]:
        vid = v["video_id"]
        tx_path = RAW_TX_DIR / f"{vid}.json"
        if not tx_path.exists():
            raise FileNotFoundError(f"Missing Phase 3 raw transcript: {tx_path}")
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
            enriched.append({"idx": wi, **w, **al, "signal_score": sig_s, "clinical_score": clin_s})

        if not enriched:
            continue

        chosen_indices: list[int] = [0]
        want_total = 4 if len(enriched) >= 6 else min(3, len(enriched))
        total_dur = max(1.0, float(v.get("duration") or enriched[-1]["end"]))

        late_cands = [w for w in enriched if w["idx"] not in chosen_indices and w["start"] >= total_dur * 0.55]
        if late_cands:
            best_clin = max(late_cands, key=lambda x: x["clinical_score"])
            chosen_indices.append(best_clin["idx"])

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
            role_tag = (
                "opening_foundation"
                if ci == 0
                else ("clinical_synthesis" if w["start"] >= total_dur * 0.55 else "mechanistic_core")
            )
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
        print(f"   {vid} ({v['chapter_key']}): {len(chosen_indices)}/{len(enriched)} windows selected")

    payload = {
        "phase": "phase3_fouda_remaining",
        "total_windows": len(selected_all),
        "windows": selected_all,
    }
    OUT_WINDOWS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {len(selected_all)} high-signal windows -> {OUT_WINDOWS_PATH}")
    return payload


if __name__ == "__main__":
    build_selected_windows()
