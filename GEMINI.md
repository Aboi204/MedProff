# MedProff Workspace Rules (Dr. Abdel-Motaal Fouda Pedagogical Alignment)

These rules govern every agent, subagent, and workflow operating inside the `MedProff` repository.

## 1. Verbatim Sanctity of Spoken Arabic (`قدسية النص المنطوق`)
- **NEVER** rewrite, "modernize", standardize into Modern Standard Arabic (MSA / فصحى), summarize, or paraphrase Dr. Abdel-Motaal Fouda's spoken Egyptian Arabic phrasing in any lecture transcript or target training sample (`fouda_verbatim_output`).
- Transcript restoration agents are ONLY permitted to:
  1. Correct phonetically garbled or missing **English medical/pharmacological terms** (drug names, receptor subtypes, enzymes, anatomical/physiological terms) using the aligned textbook chapter (`book_sections.json`) and `ans_medical_glossary.json`.
  2. Remove ASR noise artifacts such as `[موسيقى]`, repeated VTT stutter lines, or Whisper timestamp hallucinations.
- Every restored chunk MUST pass the automated Arabic token similarity gate (`>= 0.90` normalized Arabic word overlap against raw Whisper output).

## 2. Strict Holdout Isolation (`عزل العينة المحجوبة`)
- Any lecture marked `"split": "holdout"` in `data/pilot_ch02/pilot_manifest.json` or stored under `data/holdout/` is **STRICTLY OFF-LIMITS** to all training-data, SFT, DPO, Playbook-synthesis, and Exemplar-RAG agents.
- Holdout transcripts may ONLY be read inside `workflows/evaluate_holdout_mastery.py` AFTER candidate explanations have already been generated from raw book/slide inputs.

## 3. Zero-Cost Policy (`مجانية المشروع بالكامل`)
- Never introduce paid APIs, paid cloud storage, or paid inference endpoints.
- Heavy GPU tasks (`faster-whisper large-v3-turbo` transcription and `Unsloth QLoRA SFT + DPO` post-training) run via generated `.ipynb` notebooks on **Google Colab Free T4 GPU**, bridged automatically through the workspace `gdrive` CLI.
- Multi-agent alignment, restoration, `Chain-of-Pedagogy` extraction, and DPO hard-negative generation run natively inside **Antigravity (`run_workflow` & subagents)**.

## 4. Pedagogical Training Format (`CoP-SFT + Contrastive DPO`)
- Every SFT training record MUST map `(Raw Book Text OR Dense Slide Bullets + Optional Previous Segment Tail)` -> `<pedagogical_thinking>...</pedagogical_thinking>\n<fouda_lecture>...</fouda_lecture>`.
- Every DPO preference record MUST pair Dr. Fouda's authentic explanation (`chosen`) against realistic failure modes (`rejected`: either a `lazy_summarizer` bullet-list explanation or a `surface_dialect_mimic` that translates linearly without causal deduction).
