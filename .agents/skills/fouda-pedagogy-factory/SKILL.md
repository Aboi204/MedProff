---
name: fouda-pedagogy-factory
description: >-
  Use this skill when running the multi-agent dataset construction pipeline
  (transcript restoration, book-to-lecture alignment, Chain-of-Pedagogy SFT
  extraction, Contrastive DPO hard-negative generation, quality auditing, or
  blind holdout evaluation) inside Antigravity.
---

# Fouda Multi-Agent Pedagogy Factory

This skill orchestrates the Antigravity `run_workflow` pipelines that transform raw Whisper transcripts + textbook chapters into `SFT` + `DPO` training datasets and `Gemini Pro Custom Gem` packs.

## Workflow Stages

### 1. Pre-Flight Check
Before launching `workflows/build_pilot_dataset.py`, confirm:
1. `data/pilot_ch02/book_sections.json` and `data/pilot_ch02/ans_medical_glossary.json` exist.
2. Raw Whisper transcripts for the training split exist in `data/pilot_ch02/raw_transcripts/` (and the holdout transcript is isolated in `data/holdout/`).

### 2. Execute Dataset Construction Workflow
Invoke the `run_workflow` tool with:
- `ScriptPath`: `c:\Users\ISLAM\Desktop\MedProff\workflows\build_pilot_dataset.py`
- `Cwd`: `c:\Users\ISLAM\Desktop\MedProff`
- `Description`: `"Build Pilot Ch02 CoP-SFT + DPO Dataset and Fouda Playbook"`

The workflow coordinates 5 agent phases automatically:
1. **Parallel Bilingual Transcript Restoration** (`model="flash"`) + deterministic Arabic verbatim check.
2. **Semantic Book-to-Lecture Alignment** (mapping video segments to `book_sections.json` + tagging `prerequisite_expansion` moves).
3. **Chain-of-Pedagogy & Slide-Bullet Deconstruction** (producing Macro plans + Micro `<pedagogical_thinking>` + `<fouda_lecture>`).
4. **Contrastive Hard-Negative DPO Generation** (`lazy_summarizer` and `surface_mimic` negatives).
5. **Stateful Chief Pedagogical Auditor & Playbook Synthesis** (producing `fouda_master_playbook.md` and `gemini_gem_pack/`).

### 3. Post-Workflow Quality Gates
Always run the integrity test suite after exporting JSONL datasets:
```powershell
pytest tests/ -v
```

### 4. Blind Holdout Evaluation
Once candidate holdout lectures are generated (from `Gemini Pro Gem` and/or Colab `QLoRA SFT+DPO`), invoke `run_workflow` on `c:\Users\ISLAM\Desktop\MedProff\workflows\evaluate_holdout_mastery.py`.
