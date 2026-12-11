# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary users:** Both medical students studying dense medical PDFs/slides and medical educators/instructors preparing structured audio lectures.
- **Situation & job:** Turning dense, static medical lecture PDFs and visual diagrams into deep, methodical Arabic explanations and listenable audio lectures on a local machine.

## Product Purpose

MedProff Studio is a zero-cost (`$0`) local-first web application that converts any medical lecture PDF into a deep, causal, methodical Arabic audio explanation across all medical subjects. Success means a student or educator can upload a medical PDF, inspect or generate a pedagogically structured lecture script, and listen to or export normalized audio without paid APIs or cloud lock-in.

## Positioning

Unlike generic PDF summarizers or surface-level TTS readers, MedProff Studio applies a multi-stage deductive pedagogy (`v2.0 General Medical Constitution` + 7 archetypes / 28 subpatterns) with `Gemini Vision` diagram reading, a `Rolling Concept Ledger` for cross-segment continuity, and `Gemini Native TTS` + `ffmpeg loudnorm` audio mastering—at `$0` cost using free-tier Gemini API keys.

## Operating Context

- **Runtime:** Local Streamlit Studio UI (`app/studio.py`) served at `http://localhost:8501` (launched via `run_studio.bat` or `python -m streamlit run app/studio.py --server.port 8501`).
- **Core pipeline:** `src/studio/pdf_parser.py` (text + `rawdict` overlap fix + Gemini Vision for diagrams) -> `src/studio/lecture_engine.py` (Macro Planner + Subpattern Routing + Rolling Concept Ledger + Guardrails) -> `src/studio/tts_engine.py` (Gemini Native TTS + medical symbol normalization + `ffmpeg loudnorm`).
- **Prerequisites:** Python `3.11+`, `ffmpeg` & `ffprobe` on `PATH`, and one or more free `GEMINI_API_KEY` values in `.env`.

## Capabilities and Constraints

- **Zero-cost (`$0`) local-first constraint:** Must operate entirely on free-tier Gemini API keys (supporting comma-separated multi-key rotation for rate limits) and local `ffmpeg`; never introduce paid APIs, paid cloud storage, or paid inference endpoints.
- **Pedagogical fidelity:** Explanations follow Dr. Abdel-Motaal Fouda's deductive causal method without personal catchphrases or oral roleplay.
- **Terminology:** Arabic explanations with embedded English medical and pharmacological terms.

## Brand Commitments

- **Shell & visual reference:** UI modeled on Google NotebookLM's shell and Material 3 light workspace (user directive, 2026-12-08).
- **Zero emojis:** No Unicode emojis anywhere in titles, navigation, buttons, labels, page icons, or status messages (user directive).
- **Iconography:** Streamlit Material icons (`:material/<name>:`) only.

## Evidence on Hand

- `app/studio.py`: Existing Streamlit Studio UI.
- `data/pedagogy/general_medical_constitution.md` and `data/pedagogy/archetype_exemplars.json`: Pedagogical constitution and 7 archetypes / 28 subpatterns.
- `README.md` and `GEMINI.md`: Architecture, quickstart, and workspace rules.

## Product Principles

1. **Zero-cost by design:** Every workflow, API integration, and media step must remain `$0` using free-tier keys and local tools.
2. **Causal depth over summary:** Preserve deductive medical reasoning and cross-segment continuity rather than producing shallow bulleted summaries.
3. **Local-first reliability:** Handle free-tier rate limits gracefully (multi-key rotation, clear status) and keep heavy processing transparent.
4. **Bilingual clarity:** Support seamless switching between Arabic RTL and English LTR while keeping embedded English medical terminology readable.

## Accessibility & Inclusion

- **Full bilingual toggle:** The UI must support both **Arabic (RTL)** and **English (LTR)**, including proper bidirectional text handling for embedded English medical/pharmacological terms inside Arabic prose.
