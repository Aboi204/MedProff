---
name: medproff-4tier-eval-lab
description: >-
  Use this skill when running the official 4-Tier Academic Comparison Pyramid
  (Tier 1 deterministic gates, Tier 2 independent Frontier pedagogical & medical
  accuracy audit, Tier 3 3-way closed-book student exam, Tier 4 stage attribution
  and 5-minute film review) to benchmark MedProff against full expert lectures or
  validate non-pharmacology generalization.
---

# MedProff 4-Tier Academic Eval Lab (Stages 3–6)

Objective, zero-sycophancy diagnostic protocol for measuring true pedagogical & medical mastery. Never use the generator model to grade itself; run Tiers 2–4 with independent Frontier reasoning.

## The 4 Tiers

### Tier 1 — Hard Deterministic Gates (Pure Python)
Run automated checks on the generated lecture:
- **Page-Sync Heading Order:** Strictly monotonic heading progression matching the uploaded PDF (`100%`).
- **Anti-Loop Isolation:** Zero cross-segment topic/table repetition (`0%`).
- **Book Fact/Number Lock:** Verify every drug, threshold, number, and endpoint from the aligned book slice appears accurately.
- **Oral Ergonomics:** Measure mean sentence length (`target 12–18w`) and `% sentences > 30 words` (`target < 15%`).
- **Validator Hygiene:** Run `src.studio.stage_validators.validate_orator_stage` (zero Markdown, zero Arabic calques, zero unexpanded `IV/IM/PO/SC`).

### Tier 2 — Independent Frontier Pedagogical Audit
- **2A. Pure Signal vs. Illusion of Explanation:** Label every paragraph (`TRUE_DERIVATION`, `VALID_COVERAGE`, `ILLUSION_OF_EXPLANATION`, `FLUFF`). Verify EVERY opening hook is explicitly closed.
- **2B. Blind Atomic Move Matrix (`0/1/2`):** Extract atomic moves (`PREREQ`, `DERIVE`, `UNPACK`, `SILENT_STUDENT_Q`) from `Book + Full Cleaned Expert Transcript` and grade MedProff with verbatim dual quotes.
- **2C. Model-Only Medical Accuracy Audit:** Classify every addition beyond the expert transcript as `✅ Beneficial Reference Enrichment`, `⚠️ Unnecessary Digression`, or `❌ Medical Error` (hunt specifically for organ/enzyme mislocalization and emergency-triage overclaims).

### Tier 3 — Behavioral Learning Proof (3-Way Closed-Book Exam)
Design 10 hard university exam questions (`Why / What-If / Compare / Apply`) and answer them strictly closed-book (`PASS=1.0`, `PARTIAL=0.5`, `CANNOT_DEDUCE=0.0`) across:
1. **Book-Only Baseline**
2. **Full Cleaned Expert Transcript**
3. **MedProff Candidate**

### Tier 4 — Stage Root-Cause Attribution & Generalization Gate
- Trace every failure to its exact stage (`Ingestion`, `Planner`, `Thinking`, `Execution`, `Auditor/Fact-Checker`).
- Present the **Top 5 Side-by-Side Film Review Excerpts** for 5-minute human calibration.
- **Anti-Overfitting Gate (Stage 5):** Re-run Tiers 1, 2A/2C, and 3 on 3–4 non-pharmacology sheets (Anatomy, Ophthalmology, Internal Medicine, Surgery) confirming zero pharmacology bias.

## Extraction Rule (Domain-Agnostic Only)
When updating the Brain from Eval Lab findings, extract ONLY abstract domain-agnostic teaching laws (never specialty-specific hardcoded hacks and never verbatim third-party quotes). Re-run the exact same frozen benchmark to prove a real quantitative delta before moving to the next chapter.
