from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUT_MANIFEST = DATA_DIR / "pharma_105_manifest.json"

RAW_BUCKETS: dict[str, Path] = {
    "pilot_ch02": DATA_DIR / "pilot_ch02" / "raw_transcripts",
    "holdout": DATA_DIR / "holdout" / "raw_transcripts",
    "phase2_multichapter": DATA_DIR / "phase2_multichapter" / "raw_transcripts",
    "phase3_fouda_remaining": DATA_DIR / "phase3_fouda_remaining" / "raw_transcripts",
    "phase4_all_arabic": DATA_DIR / "phase4_all_arabic" / "raw_transcripts",
}

CHAPTER_BOOK_MAP: dict[str, str] = {
    "ch01_general": "data/phase2_multichapter/book/01_Chapter_01_General_Principles.pdf",
    "ch02_ans": "data/pilot_ch02/book/02_Chapter_02_Autonomic_Pharmacology.pdf",
    "ch03_diuretics": "data/phase3_fouda_remaining/book/03_Chapter_03_Diuretic_Agents_and_Volume_Balance.pdf",
    "ch04_autacoids": "data/phase2_multichapter/book/04_Chapter_04_Autacoids_and_Antiinflammatory_Drugs.pdf",
    "ch05_cardio": "data/phase2_multichapter/book/05_Chapter_05_Cardiovascular_Pharmacology.pdf",
    "ch06_blood": "data/phase3_fouda_remaining/book/06_Chapter_06_Pharmacology_of_the_Blood.pdf",
    "ch07_respiratory": "data/phase2_multichapter/book/07_Chapter_07_Respiratory_Pharmacology.pdf",
    "ch08_git": "data/phase3_fouda_remaining/book/08_Chapter_08_Gastrointestinal_Pharmacology.pdf",
    "ch09_endocrine": "data/phase2_multichapter/book/09_Chapter_09_Endocrine_Pharmacology.pdf",
    "ch10_cns": "data/phase2_multichapter/book/10_Chapter_10_CNS_Pharmacology.pdf",
    "ch11_antimicrobial": "data/phase2_multichapter/book/11_Chapter_11_Antimicrobial_Drugs.pdf",
}

EXCLUDED_NON_BOOK_OR_DUPLICATE: dict[str, str] = {
    "wFwJolhI6Z0": "cancer_short_topic_no_book_section",
    "1-Ulyp73XaA": "cancer_short_topic_no_book_section",
    "4gwOm-PuR0U": "immunomodulatory_no_book_section_in_ch06",
    "WrHuN0hSNEA": "older_duplicate_of_2rsFkNBmkfw",
    "byvnvC3bX4Q": "older_duplicate_of_i9pZcPXgtFo",
    "7kueifZEW-I": "older_duplicate_of_VluAFc8S1fM",
    "vwXHnJznAjE": "older_duplicate_of_vvwf7eJ09yU",
}

CHAPTER_REASSIGNMENTS: dict[str, str] = {
    "S8DzfS-BhIU": "ch04_autacoids",
    "YHs73MnL8ro": "ch04_autacoids",
    "Gc13IlkS5L8": "ch05_cardio",
}

HOLDOUT_IDS = frozenset(
    {
        # Entire unseen chapter ch07_respiratory (3)
        "9SRM9RKla8M",
        "M6QQMmk4BRE",
        "zrqaJ7yJOOc",
        # Original locked ch02_ans holdout (1)
        "H8rE8wl2Ybw",
        # Stratified unseen lectures across the remaining 9 chapters (12)
        "6Ut_DMOIQ_0",
        "zR8ifcdivlY",
        "z_io5g8OYxg",
        "EwWyc28FtSQ",
        "6vZsakEUdpA",
        "9AQJa709ABo",
        "N0tPfozwFzc",
        "jCVw_OwZHwE",
        "G-XYAkm7U7E",
        "3JtQfThOjU8",
        "ZrP707wUwoI",
        "-xJMgm81A-A",
    }
)

DEV_IDS = frozenset(
    {
        "mdUqhak8I3E",
        "DuhRAY3Wuq0",
        "31sPXCuMfu8",
        "WPOX5nsAqf8",
    }
)


def build_manifest() -> dict[str, Any]:
    assert HOLDOUT_IDS.isdisjoint(DEV_IDS), "Holdout and Dev sets must be strictly disjoint."
    p4_meta = {
        v["video_id"]: v
        for v in json.loads((DATA_DIR / "phase4_all_arabic" / "phase4_manifest.json").read_text(encoding="utf-8")).get("videos", [])
    }

    records: list[dict[str, Any]] = []
    excluded_records: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for bucket, folder in RAW_BUCKETS.items():
        for jf in sorted(folder.glob("*.json")):
            vid = jf.stem
            assert vid not in seen_ids, f"Duplicate video_id across buckets: {vid}"
            seen_ids.add(vid)
            raw = json.loads(jf.read_text(encoding="utf-8"))
            ch_raw = str(raw.get("chapter_key") or p4_meta.get(vid, {}).get("chapter_key") or "").strip()
            title = str(raw.get("title") or p4_meta.get(vid, {}).get("title") or "").strip()

            if ch_raw == "ch12_cancer":
                excluded_records.append({"video_id": vid, "reason": "ch12_cancer_no_book_pdf", "title": title})
                continue
            if vid in EXCLUDED_NON_BOOK_OR_DUPLICATE:
                excluded_records.append({"video_id": vid, "reason": EXCLUDED_NON_BOOK_OR_DUPLICATE[vid], "title": title})
                continue

            true_ch = CHAPTER_REASSIGNMENTS.get(vid) or ch_raw or "ch02_ans"
            assert true_ch in CHAPTER_BOOK_MAP, f"Unmapped chapter {true_ch!r} for {vid}"
            book_rel = CHAPTER_BOOK_MAP[true_ch]
            assert (REPO_ROOT / book_rel).exists(), f"Missing textbook PDF: {book_rel}"

            if vid in HOLDOUT_IDS:
                split = "holdout"
            elif vid in DEV_IDS:
                split = "dev"
            else:
                split = "train"

            full_text = raw.get("full_text") or " ".join(str(s.get("text", "")) for s in (raw.get("segments") or []))
            dur = float(raw.get("duration_sec") or raw.get("duration") or p4_meta.get(vid, {}).get("duration") or 0.0)
            records.append(
                {
                    "video_id": vid,
                    "title": title,
                    "true_chapter": true_ch,
                    "source_bucket": bucket,
                    "split": split,
                    "duration_sec": round(dur, 1),
                    "word_count": len(full_text.split()),
                    "raw_transcript_path": str(jf.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "book_pdf": book_rel,
                }
            )

    records.sort(key=lambda r: (r["true_chapter"], r["split"], r["title"], r["video_id"]))
    split_counts = Counter(r["split"] for r in records)
    chapter_counts = Counter(r["true_chapter"] for r in records)

    assert len(records) == 105, f"Expected 105 book-matched lectures, got {len(records)}"
    assert split_counts["holdout"] == 16, f"Expected 16 holdout, got {split_counts['holdout']}"
    assert split_counts["dev"] == 4, f"Expected 4 dev, got {split_counts['dev']}"
    assert split_counts["train"] == 85, f"Expected 85 train, got {split_counts['train']}"

    manifest = {
        "version": "pharma_105_v1",
        "total_lectures": len(records),
        "excluded_count": len(excluded_records),
        "split_counts": dict(split_counts),
        "chapter_counts": dict(sorted(chapter_counts.items())),
        "holdout_ids": sorted(HOLDOUT_IDS),
        "dev_ids": sorted(DEV_IDS),
        "lectures": records,
        "excluded": excluded_records,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_manifest()
    print(
        f"Manifest locked: total={m['total_lectures']}, split={m['split_counts']}, "
        f"excluded={m['excluded_count']}, chapters={len(m['chapter_counts'])}"
    )
