---
name: medproff-pro-lecture-runner
description: >-
  Use this skill when generating a deep medical lecture directly inside
  Antigravity using the user's Pro models (`v2026-Lean`: Step 0 Visual Triage
  -> Scoped Agent 1 -> StatPearls/OpenFDA Agent 2 -> Stage 2.5 Bilingual Audio
  Prep + Room-Tone Mastered MP3).
---

# MedProff `v2026-Lean` Lecture Runner (Clean Script + Mastered MP3)

Produces a deeply deductive, IP-clean medical lecture (`PDF-Open Companion Mode`) using Antigravity's Pro models paired with Stage 2.5 bilingual audio normalization and free mastered `.mp3` rendering via `src/studio/tts_engine.py`.

## Scope (Lean Experimental Phase)
- Deliverables ONLY:
  1. `step0_blueprint.json` (structural directives + `visual_canvas_map` + `compression_directives` + `hook_ledger`).
  2. `clean_script.md` (archival study orthography, clean paragraphs) & `tts_render_script.txt` (Stage 2.5 acoustic script).
  3. `audit_report.json` (Agent 2 high-risk claim provenance & `Verify-or-Prune` ledger).
  4. `full_lecture.mp3` + `audio_qc_report.json` (`MTPR`, `effective_wpm`, `pause_ratio`, `max_boundary_jump_db`).
- Do NOT generate Storyboards, slides, Streamlit UI, or Exam Packs unless explicitly requested.

## Execution Pipeline

### Step 0 — Two-Stage Visual Triage & Scoped Macro-Blueprint
1. Extract text via `src.studio.pdf_parser.extract_pdf_pages`.
2. Render `120 DPI` overview thumbnails (`render_triage_pages_120dpi`) to triage non-trivial visuals, then render ONLY critical visual pages (`<= 8` pages) tightly cropped at `220 DPI` (`render_critical_pages_220dpi`).
3. Inspect the `220 DPI` images and author `step0_blueprint.json`, validating via `validate_step0_blueprint`:
   - Label blurry arrows `"confidence": "low_blur"` (strictly forbid citing uncorroborated tiny arrows).
   - Explicitly list `must_name_exam_exceptions` inside `compression_directives`.
   - Reference visuals conceptually (*"عند الرسمة بتاعة..."*), NEVER brittle column geometry.

### Step 1 — Scoped Segment Authoring (`Agent 1` + `~6.5 KB` Always-On Brain)
Load the active Brain via `load_v6_lean_brain(epistemic_lens)` (`data/pedagogy/v6_lean/`):
- **NEVER** pass the full `Step 0` JSON to Agent 1. Call `project_brief(blueprint, seg_id, prior_segments)` to inject strictly scoped headings, hooks, visual frames, `forbidden_future_headings`, and the rolling `used_openers_banlist`.
- Embed `[P_MICRO]`, `[P_BEAT]`, and `[P_SECTION]` pause tags naturally; keep spoken sentences crisp (`12–18w` mean, `< 15%` over `30w`) in pure Egyptian Academic Arabic + standard English medical terms.
- Verify `0` matches with `check_5gram_ip_leakage`.

### Step 2 — Non-Pharma & Clinical Fact Verification (`Agent 2`: `StatPearls` / `OpenFDA`)
1. Extract high-risk `L1_PDF` vs `L2_ADDED` claims across the 7 critical categories (`EMERGENCY_PRIORITY`, `ORGAN_ENZYME_PATHWAY`, `ANATOMICAL_SPATIAL_RELATION`, `NUMERIC_CUTOFF_DOSE`, `CONTRAINDICATION_SAFETY`, `DIAGNOSTIC_INITIAL_VS_GOLD`, `MICRO_PATH_HALLMARK`).
2. Query `query_ncbi_statpearls` (`db=books statpearls[book]` / `PubMed`) and `query_openfda_drug_label`.
3. Enforce **`Verify-or-Prune`** via `apply_fact_check_verdicts` (`anti_downgrade_guard` + `Dual-Framing` Tier A/B templates + halt TTS on `[HUMAN_VERIFY_REQUIRED]`).

### Step 3 — Stage 2.5 Bilingual Audio-Prep & Room-Tone Mastering + QC
1. Generate `clean_script.md` & `tts_render_script.txt` via `build_clean_and_tts_scripts` (Greek symbols, letter-spelled codes, contextual Roman numerals, `<num1> على <num2>`, `الـ` boundary cleanup, internal-only minimal homograph diacritics).
2. Validate `clean_script.md` via `validate_orator_stage`.
3. Render `full_lecture.mp3` via `synthesize_stage25_tts` (edge-only `silenceremove`, `-65 dBFS` pink room-tone pause splicing at `350/600/950 ms`, single-pass `loudnorm=I=-16:TP=-1.5:LRA=8`).
4. Run `audit_rendered_mp3_qc` verifying `MTPR >= 95%`, `125–155 WPM`, `12–20%` pause ratio, and `<= 6 dB` stitch jump.
