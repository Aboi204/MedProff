---
name: medproff-book-transcript-aligner
description: >-
  Use this skill when downloading chapter PDFs from Google Drive to
  `data/cache_books/`, mapping FULL lecture transcripts (0s to end) 1-to-1 to
  exact start and end textbook pages, cleaning filler catchphrases without
  altering medical content, or locking the ~15% Holdout exam split.
---

# MedProff Full Book-to-Transcript Aligner & Holdout Lock (Stage 2)

Creates exact `1-to-1` pairs between textbook PDF pages and **complete** lecturer transcripts (never partial sampled windows!) while enforcing strict Holdout isolation.

## Non-Negotiable Rules
1. **FULL Transcripts Only:** Always align from `raw_transcripts/<video_id>.json` spanning second `0` to the final second. Never use partial sampled windows for evaluation or alignment.
2. **Clean Extraction:** Always extract textbook pages using `src.studio.pdf_parser.extract_pdf_pages` (which handles `_looks_fragmented_layout` and `_extract_page_rawdict_dedup` on boxed/2-column pages).
3. **Strict Holdout Isolation (~15%):** Maintain a locked `holdout_registry.json` containing:
   - Existing `Alpha Blockers` (`H8rE8wl2Ybw`)
   - One complete held-out chapter
   - Scattered held-out lectures across remaining chapters
   Holdout files MUST NEVER be read during pedagogy extraction or prompt refinement.
4. **Copyright Hygiene:** Keep downloaded textbook PDFs inside `data/cache_books/` (gitignored) and never commit full copyrighted book text or raw third-party transcripts to public repos.

## Alignment Procedure
1. Download missing chapter PDFs from Drive folder `1mBLwPpCrOmLTW8BPgM58RUFM-WCbFCCx` into `data/cache_books/`.
2. For each training lecture, inspect the opening 5 minutes and closing 5 minutes of `raw_transcripts/<video_id>.json` to locate the exact first heading and exact last heading/line in the chapter PDF.
3. Record `{video_id, chapter_key, split, book_pdf, page_start, page_end, start_heading, end_heading, duration_sec}` in the chapter alignment index.
4. Strip non-pedagogical filler catchphrases (`يا دكاترة`, viva banter) into a cleaned reference view ONLY during evaluation — never paraphrase or standardize the lecturer's core explanation.
