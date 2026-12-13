# MedProff (`v2026-Lean`)

**A zero-cost (`$0`) medical pedagogy & audio-lecture engine that transforms dense university medical PDFs into deductive, authoritative Egyptian Academic Arabic + 100% standard English medical terminology spoken lectures (`PDF-Open Companion Mode`).**

---

## Current Status (`feat/v6.0-course-factory`)

- **Active Living Brain:** `brain_v6.3` (`<= 8,370` UTF-8 bytes across all 4 epistemic lenses, `0` `5-gram` IP matches across `650,077` non-holdout corpus 5-grams).
- **Automated Test Suite:** `pytest tests/ -v` — **`10/10 PASSED`**.
- **Locked Corpus Manifest:** `data/pharma_105_manifest.json` — **`105`** unique 100%-book-matched Pharmacology lectures (`85` `train`, `4` `dev`, `16` sealed `holdout`).
- **Contrastive Discovery Saturation:** Completed `4` diverse Pharmacology lectures (`Ch01 pKa`, `Ch05 ACEIs`, `Ch02 Epinephrine`, `Ch11 Penicillins`), reaching **`~88%`** pre-upgrade coverage saturation on `brain_v6.3` (with `brain_v6.4` candidate verified at `<= 8,424B`).

---

## `v2026-Lean` Architecture

```text
University Medical PDF
   ├── src/studio/step0_blueprint.py   (120 DPI Visual Triage -> 220 DPI Cropped Diagrams -> Scoped Segment Projector)
   ├── data/pedagogy/v6_lean/          (Core Laws + 8 Universal Operators + 4 Epistemic Lenses + IP-Clean Voice Anchor)
   ├── src/studio/fact_checker_v2.py   (PubMed StatPearls + OpenFDA + Verify-or-Prune + Tier A/B Dual-Framing)
   ├── src/studio/audio_prep.py        (Phonetic Normalization Lexicon + Minimal Homograph Diacritization + [P_MICRO/BEAT/SECTION])
   └── src/studio/tts_engine.py        (Gemini Native TTS + Edge-Only Silenceremove + -65 dBFS Room Tone + EBU R128 Loudnorm + MTPR QC)
```

---

## Quickstart

### 1. Prerequisites
- Python `3.11+`
- `ffmpeg` and `ffprobe` on `PATH`
- Free `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey) (supports comma-separated keys for automatic rotation)

### 2. Setup
```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
# Add your GEMINI_API_KEY in .env
```

### 3. Run Tests
```powershell
pytest tests/ -v
```

---

## Key Repository Paths

| Path | Description |
| :--- | :--- |
| `src/studio/step0_blueprint.py` | Multimodal `Step 0` visual triage (`120 -> 220 DPI`), scoped segment projector, `v6_lean` loader, and `5-gram` IP leakage gate |
| `src/studio/fact_checker_v2.py` | Multi-specialty `PubMed StatPearls` & `OpenFDA` verifier with `Verify-or-Prune` and `Dual-Framing` |
| `src/studio/audio_prep.py` | Stage `2.5` bilingual phonetic normalizer (`med_pronunciation_lexicon.json`) and pause-token parser |
| `src/studio/tts_engine.py` | Gemini Native TTS synthesis, room-tone stitching, EBU R128 `loudnorm`, and `faster-whisper` post-MP3 `MTPR/WPM` QC |
| `data/pedagogy/v6_lean/` | Living versioned Brain (`core_laws.md`, `universal_operators.md`, `epistemic_lenses.json`, `golden_voice_anchor.md`, `brain_changelog.md`) |
| `data/pharma_105_manifest.json` | Stratified `105`-lecture Pharmacology manifest (`85 train / 4 dev / 16 sealed holdout`) |
| `ARCHITECTURE_EN.md` | Detailed technical architecture for contributors |
