---
version: 1
slug: "app-studio-py"
primary_target: "app/studio.py"
related_targets: ["app/views/library.py","app/views/lecture.py","app/views/new_lecture.py","app/views/settings.py"]
---

# MedProff Studio Surface Brief

- **Scope:** MedProff Studio (`app/studio.py`, `app/views/library.py`, `app/views/lecture.py`, `app/views/new_lecture.py`, `app/views/settings.py`)
- **Visitor Mode:** Operate
- **Audience & Job:** Arabic-speaking medical students and educators turning dense medical PDF lectures into deep deductive Arabic audio explanations and listening/exporting them locally.
- **Constraints:** Zero-cost `$0` local-first Gemini API + `ffmpeg`, Arabic RTL primary with English LTR toggle, zero emojis anywhere, no changes to `src/` business logic.

## Direction contract

- **THESIS:** MedProff Studio operates as a clean two-part audio notebook—a lecture library home and a split reading/audio studio workspace—refusing cluttered sidebars and dark-mode developer dashboards.
- **OWN-WORLD:** Google NotebookLM-derived Material 3 light canvas (`#F0F4F9`), crisp `#FFFFFF` rounded panels (`16px` / `12px`), `#E9EEF6` subtle containers, `#DDE3EA` 1px borders, `#0B57D0` pill primary actions, `Noto Sans Arabic`, and Material symbols (`:material/*:`).
- **STORY:** Users land on their lecture cards, open any lecture to read structured segments alongside a dedicated Studio Audio & Chapters panel, or follow a 3-step Source → Plan → Generate flow for new PDFs.
- **FIRST VIEWPORT:** Top navigation bar (`My lectures`, `New lecture`, `Settings`), header row with primary `New lecture` pill button, and a 3-column grid of lecture cards with 2-line clamped titles, segment counts, and status pills.
- **FORM:** Google NotebookLM-modeled Material 3 Operate shell; `seed: none (pinned)` — "اختار تصميم يكون من اشهر موقع بيأدي وظيفة مماثلة او مشابهة".
- **FINISH:** unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
