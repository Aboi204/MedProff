---
name: medproff-4tier-eval-lab
description: >-
  Use this skill when running the `v2026-Lean` Academic & Audio Eval Lab
  (Gate 1/2 Student Testing, Tier 1 deterministic gates, De-Biased Double-Swapped
  Pairwise Ranking with stripped `<pedagogical_thinking>`, StatPearls/OpenFDA
  medical audit, and Post-MP3 Whisper/Acoustic QC).
---

# MedProff `v2026-Lean` Academic & Audio Eval Lab

Objective, zero-sycophancy diagnostic protocol for measuring pedagogical mastery, non-pharmacology generalization, IP cleanliness, and real-world Egyptian audio intelligibility.

## Mandatory Pre-Eval Hygiene
- **Strip `<pedagogical_thinking>` completely** before any LLM grading or human/pairwise ranking (`A/B` outputs must be indistinguishable pure spoken scripts).
- **Double-Swapped Blind Pairwise Ranking:** Grade `(A vs B)` AND `(B vs A)` on the 4-lecture Multi-Specialty Dev Suite (`2 Pharma + 1 Anatomy + 1 Med/Surg`) to cancel position bias, plus reserve `5%` Claude quota as blind pairwise referee on contested pairs.
- **Anti-Sycopancy Rule:** Never grade an output with the same prompt/persona that authored it without external ground truth (`PDF + StatPearls/OpenFDA` + student closed-book test).

## Evaluation Tiers & Quantitative Gates

### Tier 1 — Deterministic Script, Projector & IP Gates (Pure Python)
- **Step 0 & Scoped Fence:** Monotonic `owned_headings`, zero previewed `forbidden_future_headings`, `0%` cross-segment loops, and active `used_openers_banlist`.
- **Book & Exception Lock:** All numbers, thresholds, and `must_name_exam_exceptions` present accurately.
- **Oral Ergonomics & Hygiene:** `validate_orator_stage` pass, mean sentence length `12–18w`, `< 15%` sentences `> 30w`, zero stiff MSA transitions.
- **IP Cleanliness Gate:** `check_5gram_ip_leakage` returns `0` matches across non-holdout Fouda transcripts (never touching `data/holdout/`).

### Tier 2 — Independent Medical & Pedagogical Audit
- **2A. Pure Signal & Hook Closure:** Every `hook_ledger` paradox opened in `seg_i` resolves cleanly in its locked `payoff_in_seg`.
- **2B. Confused-Student Critic:** Attack the script looking for jumps, undefined jargon, or visual disorientation (`PDF-Open Companion Mode`).
- **2C. `Agent 2` Non-Pharma Ground Truth:** `100%` of `L2_ADDED` claims across the 7 high-risk categories either `VERIFIED_OK` via `OpenFDA / NCBI StatPearls[Book]` or cleanly pruned (`0` unverified clinical/anatomical claims, exact Tier A/B `Dual-Framing` where needed).

### Tier 3 — Stage 2.5 Acoustic & Post-MP3 QC
Run `audit_rendered_mp3_qc`:
- **Medical Term Preservation Rate (`MTPR`):** `>= 95%` across 3 stratified `60s` MP3 slices (Opening, Densest Block, Closing).
- **Acoustic Pacing & Pause Ratio:** `125–155 WPM` effective rate and `12–20%` silence/breath ratio.
- **Stitch Integrity:** Max boundary RMS loudness jump `<= 6.0 dB`.

### Tier 4 — Behavioral Proof ("First 2 MP3s" & Holdout Gates)
- **Founder `1.0x` Eyes-Closed Audit:** Full `1.0x` playback (`0–10 min` with PDF + highlighter; `10–15 min` eyes closed).
- **10-Min Blind Student Test (`2–3` real Egyptian med students):**
  - Closed-book *"Why / What-If"* transfer (`>= 2/3` pass on BOTH Pharma & Anatomy).
  - PDF-companion disorientation (`<= 1` lost-on-page event per 10 min).
  - Real pull signal (`>= 2/3` genuinely ask for the rest of the lecture).
- **Balanced Discovery & Sealed Holdout:** Contrastive Discovery (`10–12` balanced lectures) promotes ONLY operators passing the **2-Specialty Transfer Test** (`<= 2.5 KB` total); final Holdout evaluation (`50%` non-Pharma + untouched `H8rE8wl2Ybw`) runs once at Stage 6.
