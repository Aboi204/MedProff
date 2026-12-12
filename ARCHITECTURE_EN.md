# MedProff Technical Architecture (`v4.1`)

MedProff converts dense or scanned medical PDFs across any medical specialty into structured, causally grounded spoken Egyptian academic Arabic audio lectures while keeping standard English medical and anatomical terminology intact.

---

## 1. System Overview & Runtime

### Runtime Footprint
- **Local-First Execution:** Runs locally on standard CPU hardware (`Python 3.11+`, `Streamlit`, `PyMuPDF`, `FFmpeg`, `google-genai` SDK). **Zero local GPU** and zero paid server hosting are required.
- **API Layer:** Uses Gemini Flash models for multimodal OCR, macro-planning, decoupled two-stage generation, surgical JSON patching, and native TTS synthesis with automatic multi-key rotation and disk checkpointing.

### Why Context Engineering + Decoupled Pipeline Outperformed 7B QLoRA/DPO (`4.4/5` vs `1.2/5`)
During Phase 1–3 empirical evaluation, we constructed a domain-aligned corpus across 11 pharmacology chapters taught by Prof. Abdel-Motaal Fouda (`faster-whisper large-v3-turbo` ASR + textbook-aligned restoration gated at `>= 0.90` verbatim Arabic token overlap), holding out the unseen `Alpha Blockers` lecture (`H8rE8wl2Ybw`) for blind evaluation:
- **7B QLoRA + DPO Post-Training (`1.2/5` blind holdout score):** Adapter tuning on a 7B base model mimicked surface dialect markers ("يا دكاترة", conversational fillers) while suffering severe factual drift, pharmacodynamic confabulation, and domain overfitting to training chapters.
- **Monolithic Prompting (`v3.x`):** Packing a 26.5 KB pedagogical constitution plus dialect exemplars into a single generation call caused instruction competition—either flattening spoken Egyptian flow into stiff translated MSA or sacrificing pathophysiological depth for superficial everyday analogies.
- **Decoupled Cognitive Distillation (`v4.1` — `4.4/5` blind holdout score):** Separating **scientific reasoning** (`Stage 1 Medical Architect`, `temp=0.2`, pure JSON, zero dialect rules) from **spoken academic rendering** (`Stage 2 Egyptian Orator`, `temp=0.65`, `< 4 KB` style prompt + 2 curated verbatim rhythm snippets) and **non-destructive verification** (`Stage 3 Surgical JSON Patcher`, `temp=0.05`) preserves deep causal deduction, natural spoken Egyptian cadence, and zero-shot generalization to non-pharmacology specialties (Ophthalmology, Internal Medicine, Surgery, Anatomy, Pathology).

---

## 2. `v4.1` Decoupled Pipeline Diagram

```text
+-----------------------------------------------------------------------------------+
| 0. PDF Ingestion & Adaptive Medical OCR (src/studio/pdf_parser.py)                |
|    PyMuPDF digital text + visual detector -> Scanned pages (<40 digital words)    |
|    run Full Medical OCR at 180 DPI, auto-retrying at 280 DPI if <80 words return. |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v  [Gate 1: validate_ingestion_stage]
+-----------------------------------------------------------------------------------+
| 1A. Macro Planner & Epistemic Router (plan_lecture in lecture_engine.py)          |
|     Dynamic segment bounds ((1,1) lock for 1-page/<550w PDFs), mutually-exclusive |
|     assigned_headings, 4-mode epistemic routing, English medical title policy.    |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v  [Gate 2: validate_plan_stage]
+-----------------------------------------------------------------------------------+
| 1B. Medical Architect (build_medical_blueprint | temp=0.2 | JSON | THINKING=MED)  |
|     Zero dialect rules. Applies active epistemic lens (architect_lenses.json) to  |
|     solve ordered_sections, pathophysiology_mechanism, classification_rationales, |
|     unpacked_shorthand, and orphan_term_hints in strict JSON (with fail-safe).    |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v  [Gate 3: validate_blueprint_stage]
+-----------------------------------------------------------------------------------+
| 2. Egyptian Orator (render_egyptian_lecture | temp=0.65 | <4K sys | THINKING=LOW) |
|    Receives ONLY solved JSON blueprint + orator_style_card.md (<=2.6K chars) +    |
|    2 curated verbatim rhythm snippets (golden_voice_snippets.json). Renders       |
|    continuous TTS-ready Egyptian academic prose with strict English medical terms.|
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 3. Surgical JSON Patcher (audit_grounding_and_abbreviations | temp=0.05 | 35s)    |
|    Emits {"patches": [{"find", "replace", "reason"}]} to fix ONLY factual/dosing  |
|    mismatches, TTS-ambiguous abbrevs (MS, PE, IV, q8h), or leaked Arabic calques  |
|    without rewriting surrounding Egyptian prose ([0.85, 1.15] length fail-safe).  |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v  [Gate 4: validate_orator_stage]
+-----------------------------------------------------------------------------------+
| 4. Gemini Native TTS + Single-Pass FFmpeg Mastering (src/studio/tts_engine.py)    |
|    Clinical unit regex prep -> Key rotation within top model -> Lecture-wide      |
|    Sticky Model Lock -> SHA-256 atomic chunk checkpointing (.tts_ckpt_*) ->       |
|    Edge-hiss trim + micro-fades -> Single-pass filter_complex concat + loudnorm   |
|    (-16 LUFS, 24kHz mono 128k MP3) -> full_lecture.mp3.                           |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v  [Gate 5: validate_audio_stage]
```

---

## 3. 5-Stage Deterministic Validation & Multi-Metric Telemetry

Instead of relying on a single aggregate judge score, `src/studio/stage_validators.py` enforces **five zero-LLM deterministic contracts** (`status: "pass" | "warn" | "fail"`, structured `metrics`, and human-readable `issues`) persisted directly inside `plan.json` and `segments/seg_*.json`:

1. **`validate_ingestion_stage` (`Ingestion`):** Checks `num_pages`, `total_words`, `empty_pages` (`< 20` words post-OCR), `visual_pages_enriched_count`, and `unenriched_scanned_pages` (`< 40` digital words without Vision OCR).
2. **`validate_plan_stage` (`Plan`):** Checks `segments_count`, `assigned_headings_total`, cross-segment `duplicate_headings_count`, `page_coverage_ratio`, and `title_arabic_calque_hits`.
3. **`validate_blueprint_stage` (`Architect`):** Checks `sections_count`, flexible `heading_coverage_ratio` (`>= 85%`), `pathophysiology_populated_ratio` (`>= 80%` of sections with `>= 25` chars of causal mechanism), `english_terms_count`, and `fallback_used`.
4. **`validate_orator_stage` (`Orator`):** Checks `actual_words`, `length_ratio` (`[0.65, 1.35]` band vs. `target_words`), `banned_cliche_hits` (naive analogies/storytelling clichés), `arabic_calque_hits`, `markdown_leak_count`, and `remaining_ambiguous_abbrevs`.
5. **`validate_audio_stage` (`Audio`):** Probes actual MP3 duration via `ffprobe` to compute `duration_seconds` and **`effective_wpm`** (`spoken_words / (duration_seconds / 60)`), flagging `WARN` when `effective_wpm > 220` (dropped/truncated audio chunks), `effective_wpm < 75` (excessive silence/stutter), or `model_switched == True`.

### CLI Diagnostic Scorecard
`scripts/inspect_v31_run.py` renders both segment-level telemetry and a **Multi-Metric Stage Scorecard** (including retroactive evaluation on legacy lecture directories) plus a **`Root-Cause Suspects`** line isolating the exact stage and metric whenever any check degrades.

---

## 4. Quickstart for Contributors

### Setup & Environment
Requirements: `Python 3.11+` and `ffmpeg` / `ffprobe` on `PATH`.

```bash
pip install -r requirements.txt
cp .env.example .env
# Add GEMINI_API_KEY=your_key_1,your_key_2 (comma-separated pool supported)
# Optional: MEDPROFF_OCR_DPI=180 (auto-escalates to 280 DPI on sparse scanned pages)
```

### Run Studio, Tests & Telemetry Inspector
```bash
# Run full deterministic unit test suite (no live API calls required)
pytest tests/ -v

# Launch local Streamlit Studio on http://localhost:8501
python -m streamlit run app/studio.py --server.port 8501

# Inspect latest generated lecture & Multi-Metric Stage Scorecard (read-only)
python scripts/inspect_v31_run.py --latest 1
```

### Key Repository Paths
- `src/studio/pdf_parser.py` — Hybrid PyMuPDF extractor, scanned-page detector, and adaptive `180 -> 280 DPI` Vision OCR.
- `src/studio/lecture_engine.py` — Macro-planner, Stage 1 Medical Architect, Stage 2 Egyptian Orator, Stage 3 Surgical JSON Patcher, and rolling Concept Ledger.
- `src/studio/stage_validators.py` — 5-stage deterministic validation contracts and `ffprobe` WPM audio completeness auditor.
- `src/studio/tts_engine.py` — Clinical unit normalization, sticky model lock, atomic disk checkpointing, and single-pass `FFmpeg` EBU R128 mastering.
- `data/pedagogy/v4/` — `architect_lenses.json`, `orator_style_card.md`, and curated `golden_voice_snippets.json`.
- `app/` — Streamlit Material 3 single-lecture Studio UI and background job orchestrator (`app/ui/jobs.py`).

### Open Engineering & Research Tracks
1. **Pluggable TTS Adapters:** Abstracting `tts_engine.py` behind a provider interface to benchmark Gemini Native TTS against local/open Arabic-English code-switching TTS engines while retaining atomic chunk checkpointing and `FFmpeg` mastering.
2. **`Gemma 4` / Local Open-Weight Benchmarking:** Evaluating open-weight models (`Gemma 4`, `Qwen`, `Llama`) inside the decoupled Stage 1 (`Medical Architect` JSON) vs. Stage 2 (`Egyptian Orator`) slots against the 5-stage deterministic scorecard and blind holdout rubric.
3. **Sub-Specialty Epistemic Lenses:** Expanding `data/pedagogy/v4/architect_lenses.json` with fine-grained lenses for ECG/radiology interpretation, surgical operative steps, and pediatric weight-based dosing algorithms.
