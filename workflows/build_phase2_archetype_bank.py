import asyncio
import difflib
import json
import re
from pathlib import Path

args = globals().get("args", {}) or {}
PHASE2_DIR = Path(args.get("phase2_dir") or "data/phase2_multichapter")
PEDAGOGY_DIR = Path(args.get("pedagogy_dir") or "data/pedagogy")
WINDOWS_PATH = PHASE2_DIR / "selected_windows.json"
_g_arg = args.get("glossary_path")
if _g_arg:
    GLOSSARY_PATH = Path(_g_arg)
elif (PHASE2_DIR / "phase2_glossary.json").exists():
    GLOSSARY_PATH = PHASE2_DIR / "phase2_glossary.json"
else:
    GLOSSARY_PATH = PHASE2_DIR / "phase3_glossary.json"

VERBATIM_GATE = 0.90
_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_BRACKET_NOISE_RE = re.compile(r"\[(?:موسيقى|Music|تصفيق|Applause|ضحك|Laughter|__+)\]", re.IGNORECASE)
_ANY_BRACKET_RE = re.compile(r"\[[^\]]{1,40}\]")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

FORBIDDEN_WORDS = (
    "يا بطل",
    "بيلطش",
    "تلطش",
    "يلطش",
    "في منتهى الندالة",
    "حركة ندالة",
    "مادة ملعونة",
    "الكلب اللي قاعد",
    "بنفخ في قربة مقطوعة",
    "الممتحن اللئيم",
    "الممتحن",
    "في الامتحان الشفوي",
    "أستاذ الشفوي",
    "في الشفوي",
    "لو شفوي",
    "حد يصطادك",
)

ARCHETYPE_DEFS = [
    ("pathway_cascade", "المسارات والتفاعلات المتسلسلة (Pathway & Cascade)"),
    ("homeostatic_axis", "محاور التوازن والتغذية الراجعة (Homeostatic Axis & Feedback)"),
    ("comparative_classification", "التصنيفات والمقارنات الكبرى (Comparative Classification)"),
    ("disease_to_management", "من السبب إلى التدبير العلاجي (Disease-to-Management Arc)"),
    ("quantitative_cutoff", "المعايير الكمية والمنحنيات (Quantitative Cutoffs & Curves)"),
    ("spatial_anatomical", "البنية المكانية والمخططات التشريحية (Spatial & Anatomical Mapping)"),
    ("clinical_reasoning_case", "الاستدلال السريري والحالات التطبيقية (Clinical Reasoning & Applied Cases)"),
]
ARCHETYPE_IDS = [a[0] for a in ARCHETYPE_DEFS]


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def scrub_forbidden(text: str) -> str:
    t = text
    replacements = [
        (r"يا\s+بطل", "يا دكتور"),
        (r"بيلطش", "بيأثر على"),
        (r"تلطش", "تأثر على"),
        (r"يلطش", "يأثر على"),
        (r"في\s+منتهى\s+الندالة", "بأسلوب التفافي غير متوقع"),
        (r"حركة\s+ندالة", "تداخل غير متوقع"),
        (r"مادة\s+ملعونة", "مادة مثيرة للاضطراب"),
        (r"الكلب\s+اللي\s+قاعد", "الإنزيم المستعد"),
        (r"بنفخ\s+في\s+قربة\s+مقطوعة", "بذل جهد ضائع بلا عائد"),
        (r"لو\s+(?:في\s+)?(?:ال)?شفوي\s+(?:و)?حد\s+يصطادك", "وهنا يظهر تساؤل إكلينيكي دقيق"),
        (r"أستاذ\s+(?:ال)?شفوي", "الطبيب المدقق"),
        (r"الممتحن\s+اللئيم", "التقييم السريري الدقيق"),
        (r"الممتحن", "التقييم السريري"),
        (r"(?:في|من)\s+الامتحان\s+(?:ال)?شفوي", "في التقييم الإكلينيكي"),
        (r"(?:في|لو)\s+(?:ال)?شفوي", "في التطبيق الإكلينيكي"),
        (r"حد\s+يصطادك", "يظهر سؤال دقيق"),
    ]
    for pat, rep in replacements:
        t = re.sub(pat, rep, t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


def normalize_ar(token: str) -> str:
    t = _TASHKEEL_RE.sub("", token)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[^\u0600-\u06FF0-9]", "", t)


def arabic_tokens(text: str) -> list[str]:
    stripped = _ANY_BRACKET_RE.sub(" ", text)
    out = []
    for tok in stripped.split():
        if _ARABIC_CHAR_RE.search(tok):
            n = normalize_ar(tok)
            if n:
                out.append(n)
    return out


def compute_verbatim_ratio(raw: str, restored: str, term_fixes: list[dict]) -> float:
    raw_toks = arabic_tokens(raw)
    res_toks = arabic_tokens(restored)
    if term_fixes:
        from_toks = {tok for fx in term_fixes for tok in arabic_tokens(fx.get("from", ""))}
        to_toks = {tok for fx in term_fixes for tok in arabic_tokens(fx.get("to", ""))}
        if from_toks:
            raw_toks = [t for t in raw_toks if t not in from_toks]
        if to_toks:
            res_toks = [t for t in res_toks if t not in to_toks]
    if not raw_toks and not res_toks:
        return 1.0
    if not raw_toks or not res_toks:
        return 0.0
    return difflib.SequenceMatcher(None, raw_toks, res_toks).ratio()


async def batched(items, fn, size=8):
    results = []
    for i in range(0, len(items), size):
        batch = items[i : i + size]
        res = await parallel(batch, fn)
        results.extend(res)
    return results


# Guard Holdout Isolation
assert WINDOWS_PATH.exists(), f"Missing {WINDOWS_PATH}"
windows_payload = load_json(WINDOWS_PATH)
windows = windows_payload["windows"]
glossary_data = load_json(GLOSSARY_PATH)["chapters"]

for w in windows:
    assert "H8rE8wl2Ybw" not in w["video_id"] and "holdout" not in w["video_id"].lower(), "Holdout leak!"


# ==============================================================================
# PHASE 1: Bilingual English Term Restoration (>= 0.90 Arabic Verbatim Gate)
# ==============================================================================
phase("1. Parallel Bilingual Term Restoration (>=0.90 Verbatim Gate)")

RESTORE_SCHEMA = {
    "type": "object",
    "properties": {
        "restored_text": {"type": "string"},
        "term_fixes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"from": {"type": "string"}, "to": {"type": "string"}},
                "required": ["from", "to"],
            },
        },
    },
    "required": ["restored_text", "term_fixes"],
}

restored_dir = PHASE2_DIR / "restored_per_window"


async def restore_window(w: dict):
    wid = w["window_id"]
    ckpt = restored_dir / f"{wid}.json"
    if ckpt.exists():
        return load_json(ckpt)

    ch_terms = ", ".join(it["term"] for it in glossary_data.get(w["chapter_key"], [])[:80])
    raw_clean = _BRACKET_NOISE_RE.sub(" ", w["raw_text"]).strip()
    prompt = (
        f"Restore garbled/transliterated ENGLISH medical/scientific terms inside this spoken Arabic lecture window `{wid}`.\n"
        "STRICT RULES (`GEMINI.md`):\n"
        "1. NEVER rewrite, modernize into MSA, summarize, or paraphrase ANY spoken Egyptian Arabic phrasing.\n"
        "2. ONLY fix phonetically garbled or missing English medical/physiological/biochemical terms using the aligned textbook excerpt and chapter glossary below.\n"
        "3. Leave all Egyptian Arabic phrasing 100% verbatim!\n\n"
        f"Chapter Glossary Hints: {ch_terms}\n\n"
        f"Aligned Textbook Excerpt:\n{w['book_excerpt'][:2500]}\n\n"
        f"Raw Whisper Window:\n{raw_clean}"
    )
    res = await agent(prompt, schema=RESTORE_SCHEMA, role=f"Restore [{wid}]", model="flash")
    ratio = compute_verbatim_ratio(raw_clean, res["restored_text"], res.get("term_fixes", []))
    used_fallback = ratio < VERBATIM_GATE
    final_txt = raw_clean if used_fallback else res["restored_text"]
    final_fixes = [] if used_fallback else res.get("term_fixes", [])
    final_ratio = compute_verbatim_ratio(raw_clean, final_txt, final_fixes)

    out = {
        **w,
        "restored_text": final_txt,
        "term_fixes": final_fixes,
        "verbatim_ratio": round(final_ratio, 4),
        "fallback_raw": used_fallback,
    }
    save_json(ckpt, out)
    return out


restored_windows = await batched(windows, restore_window, size=8)
save_json(PHASE2_DIR / "restored_windows.json", restored_windows)
fallbacks = sum(1 for r in restored_windows if r.get("fallback_raw"))
log(f"Phase 1 complete: {len(restored_windows)} restored windows (fallbacks={fallbacks}, all >= {VERBATIM_GATE}).")


# ==============================================================================
# PHASE 2: Parallel 5-Axis Domain-Agnostic Pedagogical Delta Extraction
# ==============================================================================
phase("2. Parallel 5-Axis Domain-Agnostic Pedagogical Delta Extraction")

DELTA_SCHEMA = {
    "type": "object",
    "properties": {
        "window_id": {"type": "string"},
        "primary_archetype": {"type": "string", "enum": ARCHETYPE_IDS},
        "secondary_archetype": {"type": "string", "enum": ARCHETYPE_IDS},
        "structural_tags": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 6},
        "axis_1_reordering": {"type": "string"},
        "axis_2_prerequisite": {"type": "string"},
        "axis_3_causal_deduction": {"type": "string"},
        "axis_4_calm_socratic_chalkboard": {"type": "string"},
        "axis_5_pacing_profile": {
            "type": "object",
            "properties": {
                "expansion_ratio": {"type": "number"},
                "density_type": {"type": "string"},
                "pacing_rule": {"type": "string"},
            },
            "required": ["expansion_ratio", "density_type", "pacing_rule"],
        },
        "abstracted_subpattern": {
            "type": "object",
            "properties": {
                "subpattern_id": {"type": "string"},
                "title": {"type": "string"},
                "when_to_use": {"type": "string"},
                "pacing_guide": {"type": "string"},
                "structural_recipe": {"type": "string"},
                "thinking_exemplar": {"type": "string"},
                "lecture_exemplar": {"type": "string"},
            },
            "required": [
                "subpattern_id",
                "title",
                "when_to_use",
                "pacing_guide",
                "structural_recipe",
                "thinking_exemplar",
                "lecture_exemplar",
            ],
        },
    },
    "required": [
        "window_id",
        "primary_archetype",
        "secondary_archetype",
        "structural_tags",
        "axis_1_reordering",
        "axis_2_prerequisite",
        "axis_3_causal_deduction",
        "axis_4_calm_socratic_chalkboard",
        "axis_5_pacing_profile",
        "abstracted_subpattern",
    ],
}

deltas_dir = PHASE2_DIR / "deltas_per_window"


async def extract_delta(rw: dict):
    wid = rw["window_id"]
    ckpt = deltas_dir / f"{wid}.json"
    if ckpt.exists():
        return load_json(ckpt)

    prompt = (
        f"You are analyzing teaching window `{wid}` from `{rw['video_title']}` (chapter `{rw['chapter_key']}`, "
        f"role `{rw['window_role']}`, suggested focus `{rw['target_archetype']}`).\n\n"
        "Compare the raw textbook excerpt vs Dr. Fouda's actual restored spoken explanation to extract the **5-Axis Domain-Agnostic Pedagogical Delta**:\n"
        "1. `axis_1_reordering`: How did he reorder/invert/compress the textbook flow instead of linear reading?\n"
        "2. `axis_2_prerequisite`: What missing foundation (physiology/physics/anatomy/pathophysiology) did he build BEFORE the textbook topic?\n"
        "3. `axis_3_causal_deduction`: How did he turn numbers, lists, axes, or mechanisms into pure cause-and-effect deduction?\n"
        "4. `axis_4_calm_socratic_chalkboard`: Extract his calm Socratic questions, thought experiments, and spatial mental-chalkboard visual cues — STRICTLY REMOVE any personal slang/catchphrases and ANY oral-exam/viva interviewer roleplay.\n"
        "5. `axis_5_pacing_profile`: Estimate `expansion_ratio`, `density_type`, and a reusable `pacing_rule`.\n\n"
        "Then synthesize `abstracted_subpattern` so it transfers to **ANY medical subject** (Internal Medicine, Surgery, Pathology, Physiology, etc.):\n"
        "- Choose the best `primary_archetype` & `secondary_archetype` from: " + ", ".join(ARCHETYPE_IDS) + "\n"
        "- Write `thinking_exemplar` (~90-130 words in Arabic+English) and `lecture_exemplar` (~180-230 words of pure calm academic Egyptian Arabic prose + English medical terms in Latin script, ZERO Markdown bullets, ZERO slang catchphrases, ZERO oral-exam theater, generalized to a clear physiological/clinical teaching example rather than memorizing drugs!).\n\n"
        f"=== TEXTBOOK EXCERPT ===\n{rw['book_excerpt'][:3200]}\n\n"
        f"=== PROF. FOUDA SPOKEN TRANSCRIPT ===\n{rw['restored_text']}"
    )
    res = await agent(prompt, schema=DELTA_SCHEMA, role=f"5-Axis Delta [{wid}]", model="flash")

    # Enforce hygiene scrub on extracted subpattern & axis_4
    res["axis_4_calm_socratic_chalkboard"] = scrub_forbidden(res["axis_4_calm_socratic_chalkboard"])
    sp = res["abstracted_subpattern"]
    for k in ("title", "when_to_use", "pacing_guide", "structural_recipe", "thinking_exemplar", "lecture_exemplar"):
        sp[k] = scrub_forbidden(sp[k])
    sp["source_chapter"] = rw["chapter_key"]
    sp["source_video_id"] = rw["video_id"]
    sp["tags"] = [t.lower().strip() for t in res.get("structural_tags", [])]

    out = {
        **res,
        "window_id": wid,
        "video_id": rw["video_id"],
        "chapter_key": rw["chapter_key"],
        "window_role": rw["window_role"],
    }
    save_json(ckpt, out)
    return out


extracted_deltas = await batched(restored_windows, extract_delta, size=8)
save_json(PHASE2_DIR / "extracted_deltas.json", extracted_deltas)
log(f"Phase 2 complete: {len(extracted_deltas)} 5-axis deltas extracted.")


# ==============================================================================
# PHASE 3: Chief Pedagogical Synthesis -> v2 Constitution & 7-Archetype Bank
# ==============================================================================
phase("3. Chief Pedagogical Synthesis -> v2 Constitution & Archetype Bank")

existing_const = (PEDAGOGY_DIR / "general_medical_constitution.md").read_text(encoding="utf-8")
existing_arch = load_json(PEDAGOGY_DIR / "archetype_exemplars.json")

# Group deltas per archetype (include secondary match if a bucket has <3 primary deltas)
deltas_by_arch = {aid: [] for aid in ARCHETYPE_IDS}
for d in extracted_deltas:
    deltas_by_arch[d["primary_archetype"]].append(d)
for d in extracted_deltas:
    sec = d.get("secondary_archetype")
    if sec in deltas_by_arch and len(deltas_by_arch[sec]) < 4 and d not in deltas_by_arch[sec]:
        deltas_by_arch[sec].append(d)

digest_for_const = [
    {
        "window_id": d["window_id"],
        "chapter": d["chapter_key"],
        "archetype": d["primary_archetype"],
        "reordering": d["axis_1_reordering"][:240],
        "prerequisite": d["axis_2_prerequisite"][:240],
        "deduction": d["axis_3_causal_deduction"][:240],
        "pacing": d["axis_5_pacing_profile"],
    }
    for d in extracted_deltas
]

CONST_SYNTH_SCHEMA = {
    "type": "object",
    "properties": {
        "constitution_v2_md": {"type": "string"},
        "synthesis_report_md": {"type": "string"},
    },
    "required": ["constitution_v2_md", "synthesis_report_md"],
}

const_res = await agent(
    "You are the Chief Medical Pedagogical Architect.\n"
    "Upgrade the existing `general_medical_constitution.md` to **Version 2.0** by integrating the empirical multi-chapter teaching laws discovered across ALL 7 medical chapters (PK/Curves, Cardiovascular Pathophysiology, Eicosanoid Cascades, ABG Clinical Reasoning, Endocrine Feedback Axes, CNS Epilepsy/Anatomy, Antimicrobial Classifications).\n"
    "REQUIREMENTS:\n"
    "1. Preserve every structural & linguistic strength of v1 while adding clear empirical rules for equations/curves, multi-branch cascades, feedback axes vs compensation, spatial neuro/anatomical maps, and compressing huge classifications.\n"
    "2. Keep it **100% Domain-Agnostic for ALL medical subjects** (no Pharmacology lock-in).\n"
    "3. STRICTLY ZERO personal slang catchphrases and ZERO oral-exam / viva interviewer framing (do NOT quote banned slang words as literal examples inside the document either)!\n"
    "4. Write `synthesis_report_md` in structured Arabic summarizing what each of the 7 chapters contributed to our teaching engine.\n\n"
    f"Existing v1 Constitution:\n{existing_const}\n\n"
    f"Multi-Chapter Delta Digest ({len(digest_for_const)} windows):\n{json.dumps(digest_for_const, ensure_ascii=False)}",
    schema=CONST_SYNTH_SCHEMA,
    role="Chief Constitution Architect",
    model="pro",
)

ARCH_GROUP_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "when_to_use": {"type": "string"},
        "structural_recipe": {"type": "string"},
        "thinking_exemplar": {"type": "string"},
        "lecture_exemplar": {"type": "string"},
        "subpatterns": {
            "type": "array",
            "minItems": 3,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "subpattern_id": {"type": "string"},
                    "title": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}, "minItems": 3},
                    "when_to_use": {"type": "string"},
                    "pacing_guide": {"type": "string"},
                    "structural_recipe": {"type": "string"},
                    "thinking_exemplar": {"type": "string"},
                    "lecture_exemplar": {"type": "string"},
                    "source_chapter": {"type": "string"},
                    "source_video_id": {"type": "string"},
                },
                "required": [
                    "subpattern_id",
                    "title",
                    "tags",
                    "when_to_use",
                    "pacing_guide",
                    "structural_recipe",
                    "thinking_exemplar",
                    "lecture_exemplar",
                    "source_chapter",
                    "source_video_id",
                ],
            },
        },
    },
    "required": ["id", "when_to_use", "structural_recipe", "thinking_exemplar", "lecture_exemplar", "subpatterns"],
}

existing_by_id = {a["id"]: a for a in existing_arch.get("archetypes", [])}


async def synthesize_archetype(arch_pair: tuple[str, str]):
    aid, aname = arch_pair
    bucket = deltas_by_arch[aid]
    # Include backup context from top extracted deltas if bucket < 3
    if len(bucket) < 3:
        for d in extracted_deltas:
            if d not in bucket:
                bucket.append(d)
            if len(bucket) >= 3:
                break

    base = existing_by_id.get(aid, {})
    prompt = (
        f"Synthesize **Version 2.0** of Archetype `{aid}` ({aname}) for `archetype_exemplars.json`.\n"
        "You must output:\n"
        "- Refined archetype-level `when_to_use`, `structural_recipe`, `thinking_exemplar`, `lecture_exemplar`.\n"
        "- `subpatterns`: **3 to 4 distinct, empirically grounded sub-patterns** distilled from the multi-chapter deltas below, each generalized for **ALL medical subjects** (calm Egyptian academic prose + Latin English medical terms, ZERO Markdown bullets inside `lecture_exemplar`, ZERO slang catchphrases, ZERO oral-exam roleplay), preserving authentic `source_chapter` and `source_video_id` from the evidence windows!\n"
        "- Include rich domain-agnostic lowercase search `tags` (e.g., `equation`, `curve`, `ratio`, `axis`, `feedback`, `table`, `stages`, `cascade`, `emergency`, `diagnosis`, `imaging`, etc.) for context-aware retrieval.\n\n"
        f"Existing Base Archetype:\n{json.dumps(base, ensure_ascii=False)}\n\n"
        f"Empirical Multi-Chapter Evidence ({len(bucket)} windows):\n{json.dumps(bucket[:6], ensure_ascii=False)}"
    )
    res = await agent(prompt, schema=ARCH_GROUP_SCHEMA, role=f"Synthesize [{aid}]", model="pro")

    # Scrub forbidden phrases deterministically across every string field
    for k in ("when_to_use", "structural_recipe", "thinking_exemplar", "lecture_exemplar"):
        res[k] = scrub_forbidden(res[k])
    for sp in res["subpatterns"]:
        for k in ("title", "when_to_use", "pacing_guide", "structural_recipe", "thinking_exemplar", "lecture_exemplar"):
            sp[k] = scrub_forbidden(sp[k])
        sp["tags"] = [t.lower().strip() for t in sp.get("tags", []) if t.strip()]

    return {
        "id": aid,
        "name": aname,
        "when_to_use": res["when_to_use"],
        "structural_recipe": res["structural_recipe"],
        "thinking_exemplar": res["thinking_exemplar"],
        "lecture_exemplar": res["lecture_exemplar"],
        "subpatterns": res["subpatterns"],
    }


synthesized_archetypes = await parallel(ARCHETYPE_DEFS, synthesize_archetype)

clean_const_v2 = scrub_forbidden(const_res["constitution_v2_md"])
clean_report_md = scrub_forbidden(const_res["synthesis_report_md"])

v2_bank = {
    "version": "2.0",
    "description": "Multi-chapter empirical 7-archetype domain-agnostic medical pedagogy bank with sub-pattern provenance.",
    "archetypes": synthesized_archetypes,
}

# Deterministic Gate Checks
const_lower = clean_const_v2.lower()
bank_str = json.dumps(v2_bank, ensure_ascii=False)
for bad in FORBIDDEN_WORDS:
    assert bad not in const_lower, f"Forbidden phrase in v2 constitution: {bad}"
    assert bad not in bank_str, f"Forbidden phrase in v2 archetype bank: {bad}"

total_subpatterns = sum(len(a["subpatterns"]) for a in synthesized_archetypes)
assert len(synthesized_archetypes) == 7, f"Expected 7 archetypes, got {len(synthesized_archetypes)}"
assert total_subpatterns >= 21, f"Expected >=21 subpatterns, got {total_subpatterns}"

PEDAGOGY_DIR.mkdir(parents=True, exist_ok=True)
(PEDAGOGY_DIR / "general_medical_constitution.md").write_text(clean_const_v2, encoding="utf-8")
save_json(PEDAGOGY_DIR / "archetype_exemplars.json", v2_bank)
(PHASE2_DIR / "phase2_synthesis_report.md").write_text(clean_report_md, encoding="utf-8")

log(f"Phase 3 complete: v2 Constitution + 7 archetypes ({total_subpatterns} subpatterns) saved & verified!")
