---
name: medproff-pro-lecture-runner
description: >-
  Use this skill when generating a deep medical lecture directly inside
  Antigravity using the user's Pro models (PDF -> 2-Agent Pro Educator +
  Independent Medical Fact-Checker -> clean script + free mastered MP3 audio via
  `src/studio/tts_engine.py`).
---

# MedProff Antigravity Pro Lecture Runner (Script + Free MP3)

Produces a high-depth, IP-clean medical lecture script using Antigravity's Pro models (zero Gemini Free API 20-req/day cap) paired with free mastered `.mp3` audio via `src/studio/tts_engine.py`.

## Scope (Lean Experimental Phase)
- Deliverables ONLY:
  1. Clean spoken lecture script (`lecture_script.md` / `.txt`).
  2. Clean mastered `.mp3` audio (`lecture_audio.mp3`) generated free via `tts_engine.py`.
- Do NOT generate Storyboards, slides, or Exam Packs unless explicitly requested by the user.

## Execution Pipeline

### Step 1 — Local PDF Ingestion (Zero Cost)
Parse the input medical PDF via `src.studio.pdf_parser.extract_pdf_pages`:
- Confirms fragmented boxed columns are recovered via `_looks_fragmented_layout` + `_extract_page_rawdict_dedup`.
- If scanned pages (`is_scanned_page=True`) exist, run `enrich_pdf_visuals_with_vision` (`Full Medical OCR` with adaptive `180 -> 280 DPI`).
- Compute `estimate_concept_density` and partition headings monotonically (`mutually exclusive`, zero overlap).

### Step 2 — 2-Agent Antigravity Pro Brain
Load clean core pedagogy from `data/pedagogy/v5/educator_core_prompt.md` and the active epistemic lens from `data/pedagogy/v5/architect_lenses.json`:
1. **Agent 1 — Pro Unified Clinical Educator:**
   - Generates `<pedagogical_thinking>` + `<fouda_lecture>` strictly obeying:
     - Exact PDF heading order + inline enrichment only (no post-ending dumps).
     - Depth mode (`deep` = Two-Layer Reference Mastery; `standard` = Exam-Anchored Clarity).
     - Close every opening hook explicitly within the same segment.
     - High-yield anatomical/histological maps, memory anchors, and classic exam differentiators (`Syndrome vs Disease`, etc.) over sterile IUPAC jargon.
     - Crisp Egyptian academic Arabic + strict English medical terminology + breathable oral sentences (`12–18w` target, `< 15%` over `30w`).
     - Zero verbatim third-party lecturer quotes (100% IP-clean).
2. **Agent 2 — Pro Independent Medical Fact-Checker:**
   - Reviews Agent 1's output coldly against standard medical references (`Guyton / Katzung / Goodman & Gilman / Harrison / Robbins / Kanski`) and the uploaded PDF.
   - Patches ONLY genuine medical/biochemical/emergency errors (organ/enzyme mislocalization, emergency triage overclaims, inverted physiology, PDF number contradictions) and unexpanded clinical route abbreviations (`IV/IM/PO/SC`), while strictly preserving `PEPCK`, `GLUT4`, `HSP90`, `Striae`, and the Egyptian academic tone.

### Step 3 — Deterministic Hygiene Check & Free Audio Mastering
1. Run `src.studio.stage_validators.validate_orator_stage` on the verified script.
2. Synthesize speech free via `src.studio.tts_engine.synthesize_gemini_tts` (disk checkpointing + sticky model lock + edge `silenceremove` + single-pass `loudnorm=I=-16:TP=-1.5:LRA=11`) and merge segments via `merge_audio_segments`.
3. Validate audio completeness (`effective_wpm` inside `[85, 220]`) via `validate_audio_stage`.
