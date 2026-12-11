from __future__ import annotations

import streamlit as st

from app.ui.i18n import is_rtl


def inject_css() -> None:
    rtl = is_rtl()
    dir_css = "rtl" if rtl else "ltr"
    align_css = "right" if rtl else "left"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Arabic:wght@400;500;600;700&display=swap');

        :root {{
            --mp-canvas: #F0F4F9;
            --mp-surface: #FFFFFF;
            --mp-surface-container: #E9EEF6;
            --mp-border: #DDE3EA;
            --mp-on-surface: #1F1F1F;
            --mp-on-surface-variant: #444746;
            --mp-primary: #0B57D0;
            --mp-primary-container: #D3E3FD;
            --mp-on-primary-container: #041E49;
            --mp-success-bg: #C4EED0;
            --mp-success-fg: #146C2E;
            --mp-warn-bg: #FFE5A8;
            --mp-warn-fg: #7A4F01;
            --mp-error: #B3261E;
        }}

        ::selection {{
            background: var(--mp-primary-container);
            color: var(--mp-on-primary-container);
        }}

        :focus-visible {{
            outline: 2px solid var(--mp-primary);
            outline-offset: 2px;
        }}

        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        ::-webkit-scrollbar-track {{
            background: transparent;
        }}
        ::-webkit-scrollbar-thumb {{
            background: #C4C7C5;
            border-radius: 9999px;
        }}

        [data-testid="stDecoration"],
        #MainMenu {{
            display: none;
        }}

        .stApp {{
            background-color: var(--mp-canvas);
            color: var(--mp-on-surface);
            font-family: "Noto Sans Arabic", "Noto Sans", system-ui, sans-serif;
            direction: {dir_css};
        }}

        .stApp .main .block-container {{
            max-width: 1200px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }}

        [data-testid="stMarkdownContainer"],
        .stTextInput,
        .stSelectbox,
        .stRadio,
        .stAlert {{
            direction: {dir_css};
            text-align: {align_css};
        }}

        /* Top navigation bar */
        header[data-testid="stHeader"] {{
            background-color: var(--mp-surface);
            border-bottom: 1px solid var(--mp-border);
        }}

        /* Keep audio controls, code, and password fields LTR */
        [data-testid="stAudio"],
        audio,
        code,
        pre,
        input[type="password"] {{
            direction: ltr;
        }}
        code, pre {{
            unicode-bidi: embed;
        }}

        /* Surface panels and cards */
        div[class*="st-key-studio_panel"],
        div[class*="st-key-seg_"],
        div[class*="st-key-panel_"] {{
            background-color: var(--mp-surface);
            border: 1px solid var(--mp-border);
            border-radius: 16px;
            padding: 20px 24px;
        }}

        div[class*="st-key-lec_card_"] {{
            background-color: var(--mp-surface);
            border: 1px solid var(--mp-border);
            border-radius: 12px;
            padding: 18px 20px;
            transition: box-shadow 0.15s ease, border-color 0.15s ease;
        }}
        div[class*="st-key-lec_card_"]:hover {{
            border-color: #C4C7C5;
            box-shadow: 0 1px 3px rgba(31, 31, 31, 0.12);
        }}

        /* Readable lecture prose (always RTL with bidirectional inline medical terms) */
        div[class*="st-key-lectext_"] p,
        div[class*="st-key-lectext_"] li {{
            direction: rtl;
            text-align: right;
            unicode-bidi: plaintext;
            font-size: 1.0625rem;
            line-height: 1.9;
            max-width: 72ch;
            color: var(--mp-on-surface);
        }}

        /* Card title 2-line clamp */
        .mp-card-title {{
            font-size: 1.0625rem;
            font-weight: 600;
            line-height: 1.45;
            color: var(--mp-on-surface);
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            min-height: 2.9em;
            margin-bottom: 6px;
            unicode-bidi: plaintext;
        }}

        .mp-card-meta {{
            font-size: 0.875rem;
            color: var(--mp-on-surface-variant);
            margin-bottom: 10px;
        }}

        .mp-subtitle {{
            font-size: 0.95rem;
            color: var(--mp-on-surface-variant);
            margin-top: -8px;
            margin-bottom: 16px;
        }}

        /* Status pills */
        .mp-pill {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.4;
            margin-bottom: 12px;
        }}
        .mp-pill--ok {{
            background-color: var(--mp-success-bg);
            color: var(--mp-success-fg);
        }}
        .mp-pill--warn {{
            background-color: var(--mp-warn-bg);
            color: var(--mp-warn-fg);
        }}
        .mp-pill--neutral {{
            background-color: var(--mp-surface-container);
            color: var(--mp-on-surface-variant);
        }}

        /* Chapters list in Studio panel */
        .mp-chapters {{
            display: flex;
            flex-direction: column;
            gap: 8px;
            margin-top: 8px;
        }}
        .mp-chapter-row {{
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 0.9rem;
            color: var(--mp-on-surface);
            line-height: 1.45;
        }}
        .mp-dot {{
            width: 9px;
            height: 9px;
            border-radius: 9999px;
            flex-shrink: 0;
        }}
        .mp-dot--ready {{
            background-color: var(--mp-primary);
            border: 1.5px solid var(--mp-primary);
        }}
        .mp-dot--pending {{
            background-color: transparent;
            border: 1.5px solid #9AA0A6;
        }}

        /* 3-step stepper in New Lecture */
        .mp-stepper {{
            display: flex;
            align-items: center;
            gap: 16px;
            margin: 8px 0 20px 0;
            flex-wrap: wrap;
        }}
        .mp-step {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-size: 0.9rem;
            color: var(--mp-on-surface-variant);
            font-weight: 500;
        }}
        .mp-step--active,
        .mp-step--done {{
            color: var(--mp-on-surface);
            font-weight: 600;
        }}
        .mp-step-num {{
            width: 26px;
            height: 26px;
            border-radius: 9999px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.82rem;
            font-weight: 600;
            background-color: var(--mp-surface-container);
            color: var(--mp-on-surface-variant);
        }}
        .mp-step--active .mp-step-num,
        .mp-step--done .mp-step-num {{
            background-color: var(--mp-primary);
            color: #FFFFFF;
        }}
        .mp-step-sep {{
            width: 24px;
            height: 1px;
            background-color: var(--mp-border);
        }}

        /* Source summary stat strip */
        .mp-stats {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            margin: 12px 0 16px 0;
        }}
        .mp-stats--4 {{
            grid-template-columns: repeat(4, minmax(0, 1fr));
        }}
        .mp-stats--2 {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
        .mp-stat {{
            background-color: var(--mp-surface-container);
            border-radius: 12px;
            padding: 12px 14px;
        }}
        .mp-stat-val {{
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--mp-on-surface);
        }}
        .mp-stat-lbl {{
            font-size: 0.8rem;
            color: var(--mp-on-surface-variant);
            margin-top: 2px;
        }}

        /* Symmetric RTL/LTR pill buttons inside segmented control */
        [data-testid="stButtonGroup"] {{
            width: 100%;
        }}
        [data-testid="stButtonGroup"] > div {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            width: 100%;
        }}
        [data-testid="stButtonGroup"] button {{
            border-radius: 9999px !important;
            border: 1px solid var(--mp-border) !important;
            padding: 6px 16px !important;
            font-weight: 500 !important;
        }}

        @media (max-width: 768px) {{
            header[data-testid="stHeader"] {{
                direction: ltr;
            }}
        }}

        @media (max-width: 640px) {{
            .mp-stats {{
                grid-template-columns: 1fr;
            }}
            .mp-stats--4 {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
