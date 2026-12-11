# Design System — MedProff Studio

## 1. Visual World & Mode

- **Surface Mode:** `Operate` (local-first medical lecture notebook and audio synthesis studio).
- **Visual World:** **Google NotebookLM–Derived Material 3 Light Workspace** — soft blue-grey canvas (`#F0F4F9`), clean `#FFFFFF` rounded panels, Google Blue (`#0B57D0`) pill primary actions, top navigation bar (no persistent sidebar), and Material Symbols iconography.

---

## 2. Color Tokens

| Token | Value | Role |
|---|---|---|
| `--mp-canvas` (`backgroundColor`) | `#F0F4F9` | App workspace background |
| `--mp-surface` | `#FFFFFF` | Panels, lecture cards, segment cards, top bar |
| `--mp-surface-container` (`secondaryBackgroundColor`) | `#E9EEF6` | Inputs, stat tiles, neutral status pills, step badges |
| `--mp-border` (`borderColor`) | `#DDE3EA` | 1px structural borders and dividers |
| `--mp-on-surface` (`textColor`) | `#1F1F1F` | Primary headings and body text |
| `--mp-on-surface-variant` | `#444746` | Secondary labels, metadata, captions |
| `--mp-primary` (`primaryColor`) | `#0B57D0` | Primary pill CTAs, links, active stepper/chapters |
| `--mp-primary-container` | `#D3E3FD` | Selection highlight & primary container tint (`#041E49` ink) |
| `--mp-success-bg` / `--mp-success-fg` | `#C4EED0` / `#146C2E` | `Audio ready` status pill |
| `--mp-warn-bg` / `--mp-warn-fg` | `#FFE5A8` / `#7A4F01` | `Incomplete` status pill |
| `--mp-error` | `#B3261E` | Error alerts |

---

## 3. Typography & RTL/LTR Rules

- **Font Stack:** `"Noto Sans Arabic", "Noto Sans", system-ui, sans-serif` (base `15px` via `.streamlit/config.toml`).
- **Lecture Prose:** `1.0625rem` (`17px`), `line-height: 1.9`, `max-width: 72ch`.
- **Bidirectionality:**
  - App shell switches `direction: rtl | ltr` based on UI language (`ar` default / `en` toggle in Settings).
  - Lecture explanation prose (`st-key-lectext_*`) always uses `direction: rtl; text-align: right; unicode-bidi: plaintext;` so embedded English pharmacological/medical terms render cleanly inline regardless of UI language.
  - Audio players, `code`/`pre`, and `input[type="password"]` stay `direction: ltr`.

---

## 4. Spacing & Radii

- **Spacing Scale:** `4px`, `8px`, `12px`, `16px`, `24px`, `32px`, `48px`.
- **Corner Radii:**
  - Workspace & Studio panels (`st-key-studio_panel`, `st-key-seg_*`, `st-key-panel_*`): `16px`
  - Library cards (`st-key-lec_card_*`): `12px`
  - Buttons & status pills: `full` (`9999px`)

---

## 5. Components

- **Top Navigation (`st.navigation(position="top")`):** `My lectures` (`:material/library_books:`), `New lecture` (`:material/add_circle:`), `Settings` (`:material/settings:`). No sidebar.
- **Library Card (`lec_card_*`):** 2-line clamped title, segment progress metadata, status pill (`Audio ready`, `Incomplete`, `Text only`), full-width open button, subtle hover shadow (`0 1px 3px rgba(31,31,31,0.12)`).
- **Studio Audio Panel (`studio_panel`):** Full-lecture audio player, smart primary/secondary audio action (`Generate` / `Complete (n left)` / `Regenerate`), MP3 & `.md` downloads, voice link to Settings, and a **Chapters** dot list (`mp-dot--ready` / `mp-dot--pending`).
- **Segment Panel (`seg_*`):** Numbered heading + word count, inline per-segment audio player + regenerate action, and a collapsed `Segment text` (`نص المقطع`) expander containing the readable RTL lecture body.
- **3-Step Stepper (`mp-stepper`):** Numbered Material circles for `Source` → `File anatomy` → `Generate`.
- **Browser Surfaces:** Custom `::selection` (`#D3E3FD` / `#041E49`), `:focus-visible` (`2px solid #0B57D0`), and `8px` `#C4C7C5` scrollbar.

---

## 6. Strict Bans

- Zero Unicode emojis anywhere in the UI (Material icons `:material/*:` only).
- No gradients, no glassmorphism, no one-sided colored stripes on rounded boxes, no eyebrow/kicker labels above headings.
