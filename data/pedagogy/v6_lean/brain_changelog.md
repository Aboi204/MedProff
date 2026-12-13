# MedProff Living Brain Changelog (`Versioned Ratchet Log`)

## `brain_v6.3` — 2026-12-13
- **Source Discovery Lecture:** `#3` — `vvwf7eJ09yU` (*Ch02: ANS Pharmacology [04] Epinephrine*, Pages 10–12 + 220 DPI visuals vs. 68.3-min transcript vs. multimodal Gemini Flash baseline; `v6.2` pre-coverage saturation `~73%`).
- **Upgrades Applied (Zero Operator-Count Bloat — Merged & Compressed into `OP-02`, `OP-03`, `OP-07`, `OP-08`):**
  1. **Sharpened `[OP-02]` & `[OP-08]`:** Added root-structure deduction of kinetic/functional bundles (eliminating rote PK bullet lists) and bedside decoding of clinical dilution/ratio notation (`1:1000` -> `1 mg/mL` ready ampoule math) to prevent dangerous dilution errors.
  2. **Sharpened `[OP-03]`:** Added differential receptor affinity/saturation explanation for dose-dependent vector reversals (plus accounting for masked/silent targets) and cross-specialty drug-interaction patient vignettes.
  3. **Sharpened `[OP-07]`:** Added `#1` immediate lethal hazard ranking (`VF` vs. survivable morbidity), mirror-therapy unification of contraindication lists, and handout-typo Dual-Framing.
- **Verification Gates:** Static Brain `8,286–8,370` bytes across all 4 lenses (`<= 8,500B`); `check_5gram_ip_leakage` = `0` matches across `650,077` non-holdout corpus 5-grams; `pytest tests/ -v` = `10/10 PASSED`.

## `brain_v6.2` — 2026-12-13
- **Source Discovery Lecture:** `#2` — `JNrI_bFzOZ8` (*Ch05: Cardiovascular — ACEIs Part 1*, Pages 6–7 + 220 DPI diagrams vs. 45-min transcript vs. multimodal Gemini Flash baseline).
- **Upgrades Applied (Zero Operator-Count Bloat — Merged into `OP-02`, `OP-03`, `OP-07`):**
  1. **Sharpened `[OP-02]`:** Added 1-sentence counterfactual wrong-branch proof whenever physiological/pharmacological selectivity targets branch A over adjacent branch B (e.g., efferent vs. afferent arteriole).
  2. **Sharpened `[OP-03]`:** Added upfront separation of shared class constants (PD) vs. differentiating axes (PK) in multi-item tables + translating table outliers into 1-line comorbid patient-selection rules (e.g., prodrug vs. unchanged elimination in hepatic failure).
  3. **Sharpened `[OP-07]`:** Upgraded static clinical cutoffs into dynamic clinical gates (`baseline gate -> follow-up delta-% stopping trigger -> safe escape alternative`) and added explicit separation of collateral/indirect suppressors from target-specific inhibitors.
- **Verification Gates:** Static Brain `<= 8,500` bytes across all 4 lenses; `check_5gram_ip_leakage` = `0` matches across `650,077` non-holdout corpus 5-grams; `pytest tests/ -v` = `10/10 PASSED`.

## `brain_v6.1` — 2026-12-13
- **Source Discovery Lecture:** `#1` — `zZYHZKfreCA` (*Ch01: Drug Absorption & pKa*, Pages 15–16 vs. 47-min transcript vs. empirical Gemini Flash baseline).
- **Upgrades Applied:**
  1. **Added `[OP-08: INTUITION-AND-TRUE-THRESHOLD-BEFORE-FORMULA]`:** Enforces 3-step qualitative reasoning relative to an entity's *true* balance anchor (rather than generic neutral midpoints) + concrete magnitude jumps before reading mathematical/logarithmic formulas.
  2. **Sharpened `[OP-01]`:** Added 1-sentence macro-map placement + stripping narrow subtype conflations (e.g., general process vs. most common route) prior to formal definitions.
  3. **Sharpened `[OP-03]`:** Added weighted factor triage with practical clinical stakes + explicit resolution when theoretical ratios collide with physiological capacity (preventing one-sided overstatements).
  4. **Sharpened `[OP-04]`:** Added sequential two-compartment gradient-trap tracing + immediate resolution of implicit kinetic paradoxes.
- **Verification Gates:** Static Brain `<= 8,500` bytes across all 4 lenses; `check_5gram_ip_leakage` = `0` matches across `650,077` non-holdout corpus 5-grams; `pytest tests/ -v` = `10/10 PASSED`.

## `brain_v6.0` — 2026-12-13
- Initial `v2026-Lean` baseline (`core_laws.md` + `OP-01..07` + `4` epistemic lenses + IP-clean `golden_voice_anchor.md` + `med_pronunciation_lexicon.json`).
