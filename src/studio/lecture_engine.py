from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from src.studio.pdf_parser import enrich_pdf_visuals_with_vision
from src.studio.stage_validators import (
    validate_blueprint_stage,
    validate_ingestion_stage,
    validate_orator_stage,
    validate_plan_stage,
)
from src.studio.tts_engine import extract_spoken_lecture, parse_api_keys

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
PEDAGOGY_DIR = REPO_ROOT / "data" / "pedagogy"
V4_PEDAGOGY_DIR = PEDAGOGY_DIR / "v4"
V5_PEDAGOGY_DIR = PEDAGOGY_DIR / "v5"
GEM_PACK_DIR = REPO_ROOT / "data" / "pilot_ch02" / "gemini_gem_pack"
LECTURES_DIR = REPO_ROOT / "data" / "lectures"
DEMO_GEM_DIR = REPO_ROOT / "data" / "pilot_ch02" / "candidates" / "gem"
HOLDOUT_INPUTS_PATH = REPO_ROOT / "data" / "pilot_ch02" / "dataset" / "holdout_inputs.json"

PRO_MODELS = ("gemini-2.5-pro",)
FULL_FLASH_MODELS = ("gemini-3-flash-preview", "gemini-flash-latest", "gemini-3.5-flash")
LITE_MODEL = "gemini-flash-lite-latest"

QUALITY_TIERS: dict[str, dict[str, Any]] = {
    "experimental_free": {
        "label": "تجريبي مجاني ($0 Gemini Free Tier)",
        "use_external_provider": False,
        "enable_medical_fact_check_default": False,
    },
    "production_frontier": {
        "label": "إنتاج تجاري فائق الجودة (Frontier Pro / Multi-Provider + Medical Fact-Checker)",
        "use_external_provider": True,
        "enable_medical_fact_check_default": True,
    },
}

STAGE_MODEL_CONFIG: dict[str, dict[str, Any]] = {
    "planner": {
        "temperature": 0.2,
        "timeout_seconds": 75,
        "http_retry_attempts": 2,
        "thinking_level": "LOW",
    },
    "educator_quick": {
        "temperature": 0.45,
        "timeout_seconds": 90,
        "http_retry_attempts": 2,
        "thinking_level": "LOW",
    },
    "educator_standard": {
        "temperature": 0.5,
        "timeout_seconds": 110,
        "http_retry_attempts": 2,
        "thinking_level": "MEDIUM",
    },
    "educator_deep": {
        "temperature": 0.55,
        "timeout_seconds": 135,
        "http_retry_attempts": 2,
        "thinking_level": "HIGH",
    },
    "architect": {
        "temperature": 0.2,
        "timeout_seconds": 95,
        "http_retry_attempts": 2,
        "thinking_level": "MEDIUM",
    },
    "orator": {
        "temperature": 0.65,
        "timeout_seconds": 95,
        "http_retry_attempts": 2,
        "thinking_level": "LOW",
    },
    "auditor": {
        "temperature": 0.05,
        "timeout_seconds": 35,
        "http_retry_attempts": 1,
        "thinking_level": "MINIMAL",
    },
    "fact_checker": {
        "temperature": 0.05,
        "timeout_seconds": 60,
        "http_retry_attempts": 1,
        "thinking_level": "MEDIUM",
    },
    "packager": {
        "temperature": 0.25,
        "timeout_seconds": 95,
        "http_retry_attempts": 2,
        "thinking_level": "LOW",
    },
}

DEFAULT_EPISTEMIC_MODE = "mechanistic_deductive"

EPISTEMIC_MODES: dict[str, dict[str, Any]] = {
    "mechanistic_deductive": {
        "label": "استنباطي آلي (فيسيولوجي / فارما / باثوفسيولوجي)",
        "directive": "شغّل منظومة المحركات السبعة والتسلسل السداسي الكامل من الفيزياء والميكانيكا حتى بوابة السلامة.",
        "exemplar_max_k": 2,
    },
    "spatial_morphological": {
        "label": "مكاني تشريحي (أناتومي / هستوباثولوجي / أشعة)",
        "directive": "ابنِ خريطة علاقات مكانية وطبقات ومعالم تشريحية وربطاً إكلينيكياً واضحاً؛ ويُمنع افتعال قوانين فيزيائية وهمية.",
        "exemplar_max_k": 1,
    },
    "clinical_algorithmic": {
        "label": "خوارزمي سريري (باطنة / جراحة / أطفال)",
        "directive": "ركّز على التفكير الاحتمالي وعلامات الخطر Red Flags والفحص الأولي مقابل المؤكِّد First-line vs Gold Standard وتسلسل التدبير.",
        "exemplar_max_k": 1,
    },
    "taxonomic_contrastive": {
        "label": "تصنيفي تبايني (ميكروبيولوجي / تصنيفات / جداول كثيفة)",
        "directive": "ركّز على الفروق الحاسمة Contrastive Anchoring والمفتاح المميّز لكل مجموعة بدون حشو إنشائي أو افتعال قوانين فيزيائية.",
        "exemplar_max_k": 1,
    },
}


def normalize_epistemic_mode(raw_mode: Any) -> str:
    """Validate and normalize a segment's epistemic_mode with safe backward-compatible default."""
    key = str(raw_mode or "").strip()
    if key in EPISTEMIC_MODES:
        return key
    return DEFAULT_EPISTEMIC_MODE

DEPTH_PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "label": "مراجعة مركزة (المفاتيح الجوهرية بإيجاز)",
        "grounding_mode": "strict_source",
        "thinking_level": "LOW",
        "prefer_pro": False,
        "min_segments": 3,
        "max_segments": 4,
        "words_per_seg": 650,
    },
    "standard": {
        "label": "قياسي عالقد (فهم مباشر لحدود الملزمة بدون استطراد)",
        "grounding_mode": "exam_anchored",
        "thinking_level": "MEDIUM",
        "prefer_pro": False,
        "min_segments": 5,
        "max_segments": 8,
        "words_per_seg": 950,
    },
    "deep": {
        "label": "عميق ومفصّل (تأسيس مرجعي كامل من الفسيولوجيا والباثوفسيولوجي)",
        "grounding_mode": "two_layer_reference",
        "thinking_level": "HIGH",
        "prefer_pro": True,
        "min_segments": 10,
        "max_segments": 16,
        "words_per_seg": 1300,
    },
}

_TERMINAL_PUNCT = (".", "؟", "!", "…", '"', "»", ")", "”", "؟»", '."')

_FORBIDDEN_SCRUB_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bيا\s+بطل\b"), "يا دكتور"),
    (re.compile(r"يا\s+بطل"), "يا دكتور"),
    (re.compile(r"بيلطش"), "بيأثر على"),
    (re.compile(r"تلطش"), "تأثر على"),
    (re.compile(r"يلطش"), "يأثر على"),
    (re.compile(r"في\s+منتهى\s+الندالة"), "بأسلوب التفافي غير متوقع"),
    (re.compile(r"حركة\s+ندالة"), "تداخل غير متوقع"),
    (re.compile(r"مادة\s+ملعونة"), "مادة مثيرة للاضطراب"),
    (re.compile(r"الكلب\s+اللي\s+قاعد"), "الإنزيم المستعد"),
    (re.compile(r"بنفخ\s+في\s+قربة\s+مقطوعة"), "بذل جهد ضائع بلا عائد فسيولوجي"),
    (re.compile(r"لو\s+(?:في\s+)?(?:ال)?شفوي\s+(?:و)?حد\s+يصطادك"), "وهنا يظهر تساؤل إكلينيكي دقيق"),
    (re.compile(r"أستاذ\s+(?:ال)?شفوي"), "الطبيب المدقق"),
    (re.compile(r"الممتحن\s+اللئيم"), "التقييم السريري الدقيق"),
    (re.compile(r"(?:في|من)\s+الامتحان\s+(?:ال)?شفوي"), "في التقييم الإكلينيكي"),
    (re.compile(r"(?:في|لو)\s+(?:ال)?شفوي"), "في التطبيق الإكلينيكي"),
    (re.compile(r"(?:،\s*)?\bيا\s+دكاترة\b(?:\s*،)?"), " "),
    (re.compile(r"(?:في|من)\s+آخر\s+السلايد"), "في ختام هذه الجزئية"),
    (re.compile(r"(?:في|من|على)\s+السلايد(?:\s+ده|\s+دي)?"), "في هذه الجزئية"),
    (re.compile(r"السلايد\s+الجاي"), "الجزئية التالية"),
    (re.compile(r"أول\s+عنوان\s+معانا\s+في\s+الماتيريال\s+هو"), "نبدأ أولاً مع"),
    (re.compile(r"العنوان\s+التالي\s+(?:في\s+الماتيريال\s+)?هو"), "وننتقل دلوقتي إلى"),
    (re.compile(r"الجدول\s+اللي\s+قدامنا\s+في\s+الماتيريال"), "المقارنة المهمة دي"),
    (re.compile(r"الماتيريال\s+بتوضح"), "القاعدة هنا بتوضح"),
    (re.compile(r"في\s+المقطع\s+(?:الجاي|القادم)"), "لاحقاً"),
    (re.compile(r"في\s+المقطع\s+(?:اللي\s+فات|السابق)"), "سابقاً"),
    (re.compile(r"في\s+الجزء\s+(?:الجاي|القادم)"), "لاحقاً"),
    (re.compile(r"في\s+الأجزاء\s+(?:الجاية|القادمة)"), "لاحقاً"),
    (re.compile(r"في\s+الجزء\s+(?:اللي\s+فات|السابق)"), "سابقاً"),
]


def load_pedagogy_knowledge() -> dict[str, Any]:
    """Load the domain-agnostic General Medical Constitution and 7-Archetype Exemplar Bank."""
    const_path = PEDAGOGY_DIR / "general_medical_constitution.md"
    arch_path = PEDAGOGY_DIR / "archetype_exemplars.json"

    constitution = const_path.read_text(encoding="utf-8") if const_path.exists() else ""
    archetypes: list[dict[str, str]] = []
    if arch_path.exists():
        data = json.loads(arch_path.read_text(encoding="utf-8"))
        archetypes = data.get("archetypes", [])
    return {
        "constitution": constitution,
        "archetypes": archetypes,
    }


def load_v4_pedagogy_assets() -> dict[str, Any]:
    """Load the lean v4.0 decoupled assets (orator style card, architect lenses, golden voice snippets)."""
    style_path = V4_PEDAGOGY_DIR / "orator_style_card.md"
    lenses_path = V4_PEDAGOGY_DIR / "architect_lenses.json"
    snippets_path = V4_PEDAGOGY_DIR / "golden_voice_snippets.json"

    style_card = style_path.read_text(encoding="utf-8").strip() if style_path.exists() else ""
    lenses_data = json.loads(lenses_path.read_text(encoding="utf-8")) if lenses_path.exists() else {}
    snippets = json.loads(snippets_path.read_text(encoding="utf-8")) if snippets_path.exists() else []
    return {
        "orator_style_card": style_card,
        "architect_lenses": lenses_data,
        "golden_voice_snippets": snippets,
    }


def select_v4_voice_snippets(
    epistemic_mode: str,
    cognitive_role: str = "",
    max_k: int = 2,
) -> list[dict[str, Any]]:
    """Select max_k diverse verbatim voice snippets suited to the segment's mode and role."""
    assets = load_v4_pedagogy_assets()
    snippets = assets.get("golden_voice_snippets") or []
    if not snippets or max_k <= 0:
        return []

    mode = normalize_epistemic_mode(epistemic_mode)
    role = str(cognitive_role or "").strip()

    if role == "bottleneck_foundation":
        preferred_tags = ("opening_hook", "causal_buildup", "clinical_contrast", "vivid_analogy")
    elif mode == "taxonomic_contrastive":
        preferred_tags = ("clinical_contrast", "opening_hook", "causal_buildup", "vivid_analogy")
    elif mode == "clinical_algorithmic":
        preferred_tags = ("causal_buildup", "clinical_contrast", "opening_hook", "vivid_analogy")
    elif mode == "spatial_morphological":
        preferred_tags = ("opening_hook", "causal_buildup", "clinical_contrast", "vivid_analogy")
    else:
        preferred_tags = ("causal_buildup", "opening_hook", "clinical_contrast", "vivid_analogy")

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_chapters: set[str] = set()

    for tag in preferred_tags:
        if len(selected) >= max_k:
            break
        matches = [
            s for s in snippets if s.get("style_tag") == tag and s.get("id") not in used_ids
        ]
        if not matches:
            continue
        # Prefer unseen chapter for topical variety, then lean char length
        matches.sort(
            key=lambda s: (
                1 if s.get("chapter_key") in used_chapters else 0,
                len(str(s.get("snippet_text") or "")),
                str(s.get("id") or ""),
            )
        )
        pick = matches[0]
        selected.append(pick)
        used_ids.add(str(pick.get("id") or ""))
        used_chapters.add(str(pick.get("chapter_key") or ""))

    for s in snippets:
        if len(selected) >= max_k:
            break
        sid = str(s.get("id") or "")
        if sid not in used_ids:
            selected.append(s)
            used_ids.add(sid)

    return selected[:max_k]


def _build_orator_system_instruction(epistemic_mode: str, cognitive_role: str = "") -> str:
    """Build the lean (< 5,500 chars) Orator system prompt from style card + 2 golden voice snippets ONLY."""
    assets = load_v4_pedagogy_assets()
    style_card = assets.get("orator_style_card", "").strip()
    snippets = select_v4_voice_snippets(epistemic_mode, cognitive_role=cognitive_role, max_k=2)

    parts = [style_card]
    if snippets:
        parts.append("\n## عينات صوتية حقيقية للإيقاع والدفء المصري الأكاديمي (حاكِ الرصانة والانسياب فقط دون نسخ المحتوى):")
        for idx, sn in enumerate(snippets, 1):
            parts.append(f"### عينة {idx}:\n{sn.get('snippet_text', '').strip()}")
    return "\n\n".join(p for p in parts if p).strip()


def load_v5_pedagogy_assets() -> dict[str, Any]:
    """Load the clean v5.0 positive core prompt, active epistemic lenses, and domain-diverse transformations."""
    core_path = V5_PEDAGOGY_DIR / "educator_core_prompt.md"
    trans_path = V5_PEDAGOGY_DIR / "positive_transformations.json"
    lenses_path = V4_PEDAGOGY_DIR / "architect_lenses.json"

    core_prompt = core_path.read_text(encoding="utf-8").strip() if core_path.exists() else ""
    transformations = json.loads(trans_path.read_text(encoding="utf-8")) if trans_path.exists() else []
    lenses_data = json.loads(lenses_path.read_text(encoding="utf-8")) if lenses_path.exists() else {}
    return {
        "core_prompt": core_prompt,
        "positive_transformations": transformations,
        "lenses": lenses_data.get("lenses") or {},
    }


def _build_v5_educator_system_instruction(depth_key: str, epistemic_mode: str) -> str:
    """Build the clean v5.0 Unified Clinical Educator system prompt (positive principles + lens + 1-2 examples)."""
    assets = load_v5_pedagogy_assets()
    mode = normalize_epistemic_mode(epistemic_mode)
    dkey = depth_key if depth_key in DEPTH_PRESETS else "standard"
    parts = [assets.get("core_prompt", "").strip()]

    active_lens = str((assets.get("lenses") or {}).get(mode) or "").strip()
    if active_lens:
        parts.append(f"## العدسة التحليلية النشطة لهذا الجزء (`{mode}`)\n{active_lens}")

    examples = assets.get("positive_transformations") or []
    ex_count = 2 if dkey == "deep" else 1
    if examples:
        ex_blocks = [
            "## أمثلة إيجابية مرجعية لطريقة التحويل التربوي العميق (حاكِ العمق الاستنباطي والرصانة فقط دون نسخ الموضوع):"
        ]
        for idx, ex in enumerate(examples[:ex_count], 1):
            ex_blocks.append(
                f"### مثال {idx} ({ex.get('specialty', 'Medicine')}):\n"
                f"- نص مصدري مختزل:\n{ex.get('source_skeleton', '').strip()}\n"
                f"- <pedagogical_thinking>\n{ex.get('pedagogical_thinking', '').strip()}\n</pedagogical_thinking>\n"
                f"- <fouda_lecture>\n{ex.get('spoken_lecture', '').strip()}\n</fouda_lecture>"
            )
        parts.append("\n\n".join(ex_blocks))

    return "\n\n".join(p for p in parts if p).strip()


def load_fouda_knowledge() -> dict[str, str]:
    """Backward-compatible helper returning pedagogical knowledge strings."""
    ped = load_pedagogy_knowledge()
    return {
        "constitution": ped["constitution"],
        "instructions": ped["constitution"],
        "playbook": ped["constitution"],
        "golden": select_archetype_exemplars(["pathway_cascade", "clinical_reasoning_case"], max_k=2),
    }


def _score_subpattern(sp: dict[str, Any], arch_id: str, ctx_lower: str, arch_rank: int) -> tuple[float, int]:
    """Score a sub-pattern against segment context text using tags, structural signals, and archetype rank."""
    score = 1.0 if arch_rank == 0 else 0.4
    if not ctx_lower:
        return score, -arch_rank

    tags = [str(t).lower() for t in sp.get("tags", [])]
    tags_joined = " ".join(tags)
    for tag in tags:
        clean_tag = tag.replace("_", " ")
        if clean_tag and clean_tag in ctx_lower:
            score += 3.0
        elif "_" in tag:
            parts = [p for p in tag.split("_") if len(p) >= 4]
            score += sum(1.2 for p in parts if p in ctx_lower)

    # Heuristic structural signal boosts across all medical subjects
    if any(sig in ctx_lower for sig in ("%", "=", "mmhg", "pka", "t1/2", "curve", "clearance", "half-life", "ratio", "threshold", "عتبة", "منحنى", "معادلة")):
        if re.search(r"equation|curve|cutoff|ratio|quant|threshold|linear|saturation|gray_zone|hysteresis|numeric", tags_joined):
            score += 4.0
    if any(sig in ctx_lower for sig in (" vs", "vs.", "table", "type ", "generation", "classif", "subtype", "مقارنة", "جدول", "تصنيف")):
        if re.search(r"table|comparison|classification|stages|prototype|generations|sibling|matrix", tags_joined):
            score += 4.0
    if any(sig in ctx_lower for sig in ("->", "→", "cascade", "pathway", "enzyme", "obstruction", "مسار", "تسلسل")):
        if re.search(r"cascade|pathway|sequence|obstruction|backpressure|branching|recycling|compartment", tags_joined):
            score += 4.0
    if any(sig in ctx_lower for sig in ("patient", "case", "emergency", "history", "diagnosis", "مريض", "عيان", "طوارئ", "تشخيص")):
        if re.search(r"case|clinical|diagnosis|emergency|diagnostic|mimic|safety|bedside", tags_joined):
            score += 4.0

    when_words = {w for w in re.findall(r"[a-z]{4,}", sp.get("when_to_use", "").lower())}
    ctx_words = {w for w in re.findall(r"[a-z]{4,}", ctx_lower)}
    score += 0.5 * len(when_words & ctx_words)
    return score, -arch_rank


def select_archetype_exemplars(
    archetype_ids: list[str] | None,
    max_k: int = 2,
    context_text: str = "",
    max_chars: int | None = None,
) -> str:
    """Select the Top-K matching domain-agnostic sub-patterns (or base archetypes) for prompt conditioning."""
    ped = load_pedagogy_knowledge()
    all_archs = ped.get("archetypes", [])
    if not all_archs:
        return ""

    by_id = {a["id"]: a for a in all_archs}
    chosen: list[dict[str, Any]] = []
    for aid in archetype_ids or []:
        if aid in by_id and by_id[aid] not in chosen:
            chosen.append(by_id[aid])
        if len(chosen) >= max(max_k, 2):
            break

    if not chosen:
        for fallback_id in ("pathway_cascade", "clinical_reasoning_case"):
            if fallback_id in by_id and by_id[fallback_id] not in chosen:
                chosen.append(by_id[fallback_id])
            if len(chosen) >= max(max_k, 2):
                break

    # Check if v2 subpatterns exist inside matched archetypes
    candidates: list[tuple[tuple[float, int], dict[str, Any], dict[str, Any]]] = []
    ctx_lower = context_text.lower().strip()
    for arch_rank, arch in enumerate(chosen):
        for sp in arch.get("subpatterns", []) or []:
            sc = _score_subpattern(sp, arch["id"], ctx_lower, arch_rank)
            candidates.append((sc, arch, sp))

    blocks: list[str] = []
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        picked_ids: set[str] = set()
        picked: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for _, arch, sp in candidates:
            sp_id = sp.get("subpattern_id", sp.get("title", ""))
            if sp_id in picked_ids:
                continue
            picked_ids.add(sp_id)
            picked.append((arch, sp))
            if len(picked) >= max_k:
                break

        for arch, sp in picked:
            blocks.append(
                f"### نمط فرعي: {sp['title']} (`{arch['id']} / {sp.get('subpattern_id', '')}` — مصدر المنهجية: `{sp.get('source_chapter', '')}`)\n"
                f"- دليل الإيقاع والتوسع: {sp.get('pacing_guide', '')}\n"
                f"- الوصفة البنائية:\n{sp['structural_recipe']}\n"
                f"- نموذج تفكير (<pedagogical_thinking>): {sp['thinking_exemplar']}\n"
                f"- نموذج شرح متصل: {sp['lecture_exemplar']}"
            )
    else:
        for arch in chosen[:max_k]:
            blocks.append(
                f"### نمط: {arch['name']} (`{arch['id']}`)\n"
                f"- الوصفة البنائية: {arch['structural_recipe']}\n"
                f"- نموذج تفكير (<pedagogical_thinking>): {arch['thinking_exemplar']}\n"
                f"- نموذج شرح متصل: {arch['lecture_exemplar']}"
            )

    out = "\n\n".join(blocks)
    if max_chars is not None and max_chars > 3 and len(out) > max_chars:
        budget = max_chars - 3
        cut = out.rfind("\n", 0, budget)
        if cut < int(budget * 0.6):
            cut = out.rfind(" ", 0, budget)
        if cut < int(budget * 0.5):
            cut = budget
        out = out[:cut].rstrip() + "..."
    return out


def init_concept_ledger() -> dict[str, list[str]]:
    """Create an empty Rolling Concept Ledger to prevent cross-segment repetition."""
    return {
        "covered_concepts": [],
        "used_analogies": [],
    }


def _extract_segment_ledger(raw_output: str, seg_title: str) -> dict[str, list[str]]:
    m = re.search(r"<segment_ledger\b[^>]*>(.*?)</segment_ledger>", raw_output, flags=re.DOTALL | re.IGNORECASE)
    covered: list[str] = []
    analogies: list[str] = []
    if m:
        txt = m.group(1).strip()
        txt = re.sub(r"^```json\s*|\s*```$", "", txt, flags=re.IGNORECASE).strip()
        try:
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                covered = [str(x).strip() for x in parsed.get("covered_concepts", []) if str(x).strip()]
                analogies = [str(x).strip() for x in parsed.get("used_analogies", []) if str(x).strip()]
        except Exception:
            pass
    if not covered and seg_title:
        covered = [seg_title.strip()]
    return {"covered_concepts": covered[:8], "used_analogies": analogies[:5]}


def update_concept_ledger(ledger: dict[str, list[str]] | None, seg_result: dict[str, Any]) -> dict[str, list[str]]:
    """Merge a completed segment's newly explained concepts and analogies into the rolling ledger."""
    base = {
        "covered_concepts": list((ledger or {}).get("covered_concepts", [])),
        "used_analogies": list((ledger or {}).get("used_analogies", [])),
    }
    delta = seg_result.get("ledger_delta") or {"covered_concepts": [seg_result.get("title", "")], "used_analogies": []}
    blueprint = seg_result.get("architect_blueprint") or {}
    blueprint_concepts = [
        str(x).strip()
        for x in (blueprint.get("key_concepts_covered") or [])
        if str(x).strip()
    ]
    for item in [*delta.get("covered_concepts", []), *blueprint_concepts]:
        if item and item not in base["covered_concepts"]:
            base["covered_concepts"].append(item)
    for item in delta.get("used_analogies", []):
        if item and item not in base["used_analogies"]:
            base["used_analogies"].append(item)
    base["covered_concepts"] = base["covered_concepts"][-25:]
    base["used_analogies"] = base["used_analogies"][-15:]
    return base


def resolve_quality_tier(quality_tier: str | None = None) -> str:
    raw = (quality_tier or os.environ.get("MEDPROFF_QUALITY_TIER") or "experimental_free").strip().lower()
    return raw if raw in QUALITY_TIERS else "experimental_free"


def resolve_production_model(
    stage: str,
    fallback_model: str,
    quality_tier: str | None = None,
) -> str:
    """Resolve model name cleanly for experimental_free ($0) vs production_frontier (paid Pro/Claude/GPT)."""
    tier = resolve_quality_tier(quality_tier)
    if tier == "production_frontier":
        ext_base = os.environ.get("MEDPROFF_LLM_BASE_URL", "").strip()
        ext_key = os.environ.get("MEDPROFF_LLM_API_KEY", "").strip()
        ext_model = os.environ.get("MEDPROFF_LLM_MODEL", "").strip()
        if ext_base and ext_key and ext_model and stage in ("planner", "educator_deep", "educator_standard", "fact_checker", "packager"):
            return f"openai:{ext_model}"
        pro_override = os.environ.get("MEDPROFF_PRO_MODEL", "").strip()
        if pro_override and stage in ("planner", "educator_deep", "fact_checker", "packager"):
            return pro_override
        if stage in ("educator_deep", "fact_checker"):
            return PRO_MODELS[0]
    return fallback_model


def _call_openai_compat(
    model_name: str,
    prompt: str,
    system_instruction: str | None = None,
    json_mode: bool = False,
    temperature: float = 0.5,
    timeout_seconds: int = 95,
) -> tuple[str, str]:
    """Call any OpenAI-compatible Frontier LLM (Claude via OpenRouter/LiteLLM, GPT-4o/o3, etc.) with stdlib only."""
    base_url = os.environ.get("MEDPROFF_LLM_BASE_URL", "").strip().rstrip("/")
    api_key = os.environ.get("MEDPROFF_LLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise RuntimeError("MEDPROFF_LLM_BASE_URL and MEDPROFF_LLM_API_KEY must be set for external provider calls.")
    clean_model = model_name.split(":", 1)[1] if ":" in model_name else model_name
    messages: list[dict[str, str]] = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {
        "model": clean_model,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=max(10, int(timeout_seconds))) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
    if not content:
        raise RuntimeError(f"Empty response from OpenAI-compatible model {clean_model}")
    return str(content), f"openai:{clean_model}"


def _build_model_priority(model_name: str) -> list[str]:
    """Order full-strength Flash models first and keep Lite strictly as a last resort."""
    req = (model_name or FULL_FLASH_MODELS[0]).strip()
    chain: list[str] = [req]
    if req != LITE_MODEL:
        for m in FULL_FLASH_MODELS:
            if m not in chain:
                chain.append(m)
        chain.append(LITE_MODEL)
    else:
        for m in FULL_FLASH_MODELS:
            if m not in chain:
                chain.append(m)
    return chain


def _call_gemini_with_model_info(
    api_key: str,
    model_name: str,
    prompt: str,
    system_instruction: str | None = None,
    json_mode: bool = False,
    max_retries: int = 2,
    temperature: float = 0.65,
    timeout_seconds: int = 95,
    http_retry_attempts: int = 2,
    thinking_level: str | None = None,
) -> tuple[str, str]:
    from google import genai
    from google.genai import types

    if (model_name or "").strip().startswith(("openai:", "openrouter:")):
        return _call_openai_compat(
            model_name=model_name.strip(),
            prompt=prompt,
            system_instruction=system_instruction,
            json_mode=json_mode,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
        )

    keys = parse_api_keys(api_key)
    if not keys:
        raise ValueError("أدخل مفتاح GEMINI_API_KEY أولاً.")

    cfg_kwargs: dict[str, Any] = {"temperature": temperature}
    if system_instruction:
        cfg_kwargs["system_instruction"] = system_instruction
    if json_mode:
        cfg_kwargs["response_mime_type"] = "application/json"
    if thinking_level:
        try:
            tc_cls = getattr(types, "ThinkingConfig", None)
            tl_enum = getattr(types, "ThinkingLevel", None)
            if tc_cls is not None and tl_enum is not None:
                lvl = getattr(tl_enum, str(thinking_level).upper(), None)
                if lvl is not None:
                    cfg_kwargs["thinking_config"] = tc_cls(thinking_level=lvl)
        except Exception:
            pass

    models_to_try = _build_model_priority(model_name)
    last_exc: Exception | None = None

    for m_name in models_to_try:
        model_cfg = dict(cfg_kwargs)
        for key_idx, key in enumerate(keys):
            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    timeout=max(5, int(timeout_seconds)) * 1000,
                    retry_options=types.HttpRetryOptions(attempts=max(1, int(http_retry_attempts))),
                ),
            )
            attempt = 0
            while attempt < max_retries:
                try:
                    resp = client.models.generate_content(
                        model=m_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**model_cfg),
                    )
                    txt = getattr(resp, "text", None)
                    if txt:
                        return txt, m_name
                    raise RuntimeError("Empty response text from Gemini.")
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc).lower()
                    if "thinking_config" in model_cfg and any(
                        k in msg for k in ("thinking", "invalid_argument", "400")
                    ):
                        logger.warning(
                            "Gemini model %s rejected thinking_config (%s); retrying without it.",
                            m_name,
                            exc,
                        )
                        model_cfg.pop("thinking_config", None)
                        continue
                    logger.warning(
                        "Gemini model %s (key #%d, attempt %d) failed: %s",
                        m_name,
                        key_idx + 1,
                        attempt + 1,
                        exc,
                    )
                    if any(k in msg for k in ("perday", "429", "resource_exhausted", "quota", "404", "not_found")):
                        break
                    if any(k in msg for k in ("503", "unavailable", "rate", "deadline", "timed out", "timeout")):
                        if attempt + 1 < max_retries:
                            time.sleep(min(8, 3 * (attempt + 1)))
                            attempt += 1
                            continue
                        break
                    raise
                attempt += 1

    raise RuntimeError(f"Gemini call failed across {models_to_try}: {last_exc}")


def _call_gemini_with_retry(
    api_key: str,
    model_name: str,
    prompt: str,
    system_instruction: str | None = None,
    json_mode: bool = False,
    max_retries: int = 2,
) -> str:
    txt, _ = _call_gemini_with_model_info(
        api_key=api_key,
        model_name=model_name,
        prompt=prompt,
        system_instruction=system_instruction,
        json_mode=json_mode,
        max_retries=max_retries,
    )
    return txt


def _build_planner_input(pdf_data: dict[str, Any], max_chars: int = 120000) -> str:
    full_text = pdf_data.get("full_text", "")
    if len(full_text) <= max_chars:
        return full_text

    pages = [p for p in pdf_data.get("pages", []) if p.get("text")]
    if not pages:
        return full_text[:max_chars]

    per_page_budget = max(250, (max_chars - len(pages) * 24) // len(pages))
    blocks: list[str] = []
    for p in pages:
        ptxt = p["text"]
        if len(ptxt) > per_page_budget:
            ptxt = ptxt[:per_page_budget].rstrip() + " ..."
        blocks.append(f"--- Page {p['page_num']} ---\n{ptxt}")
    return "\n\n".join(blocks)[:max_chars]


def _gather_pages_excerpt(pdf_data: dict[str, Any], page_start: int, page_end: int, max_chars: int = 14000) -> str:
    pages = pdf_data.get("pages", [])
    if not pages:
        return ""
    total = len(pages)
    ps = max(1, min(total, int(page_start or 1)))
    pe = max(ps, min(total, int(page_end or ps)))
    chunks: list[str] = []
    for p in pages:
        if ps <= p["page_num"] <= pe and p.get("text"):
            chunks.append(f"[Page {p['page_num']}]\n{p['text']}")
    joined = "\n\n".join(chunks)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip() + "\n..."
    return joined


def _find_heading_line_offset(text: str, heading: str) -> int | None:
    """Locate the start character offset of a heading line inside an excerpt (for non-overlapping slicing)."""
    raw_h = str(heading or "").strip()
    if not raw_h or not text:
        return None
    candidates = [raw_h]
    stem = re.split(r"[\(:—–]", raw_h, maxsplit=1)[0].strip()
    if stem and stem != raw_h and len(stem) >= 4:
        candidates.append(stem)

    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^\w\u0600-\u06FF]+", " ", s.lower())).strip()

    norm_cands = [_norm(c) for c in candidates if _norm(c)]
    if not norm_cands:
        return None

    lines = text.splitlines(keepends=True)
    pos = 0
    best_non_heading: int | None = None
    for ln in lines:
        stripped = ln.strip()
        n_ln = _norm(stripped)
        is_heading_line = bool(
            re.match(r"^(?:#{1,6}\s+|\*{2}[^*]+\*{2}\s*$|[A-Z][A-Z0-9\s/()&-]{3,}$)", stripped)
        )
        for nc in norm_cands:
            if n_ln == nc or (is_heading_line and nc in n_ln):
                return pos
            if best_non_heading is None and nc in n_ln and len(n_ln) <= len(nc) + 45:
                best_non_heading = pos
        pos += len(ln)
    return best_non_heading


def _slice_excerpt_by_headings(
    full_slice: str,
    own_headings: list[str],
    next_headings: list[str],
    *,
    trim_before_own: bool,
    trim_before_next: bool,
) -> str:
    """Physically slice a shared-page excerpt at heading boundaries so segments never overlap or repeat."""
    sliced = full_slice
    if trim_before_own and own_headings:
        start_pos = _find_heading_line_offset(sliced, own_headings[0])
        if start_pos is not None and start_pos > 0:
            sliced = sliced[start_pos:].lstrip()
    if trim_before_next and next_headings:
        end_pos = _find_heading_line_offset(sliced, next_headings[0])
        if end_pos is not None and end_pos > 40:
            sliced = sliced[:end_pos].rstrip()
    return sliced


def sanitize_and_complete_lecture(
    lecture: str,
    api_key: str | None = None,
    model_name: str = FULL_FLASH_MODELS[0],
    complete_if_truncated: bool = True,
) -> str:
    """Scrub forbidden catchphrases/viva idioms and complete mid-sentence cutoffs if needed."""
    cleaned = lecture.strip()
    for pat, repl in _FORBIDDEN_SCRUB_RULES:
        cleaned = pat.sub(repl, cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    if complete_if_truncated and cleaned and api_key and not cleaned.endswith(_TERMINAL_PUNCT):
        tail_ctx = cleaned[-450:]
        cont_prompt = (
            "الفقرة التعليمية التالية توقفت قبل اكتمال الجملة أو الفكرة الأخيرة. "
            "أكمل فقط الخاتمة الناقصة مباشرة من موضع التوقف (حوالي 30 إلى 90 كلمة) بنفس النبرة الهادئة والعامية المصرية "
            "الأكاديمية السليمة مع المصطلحات الإنجليزية في موضعها، واختم بجملة تامة ونقطة. لا تعِد كتابة ما سبق.\n\n"
            f"نهاية النص:\n{tail_ctx}"
        )
        try:
            raw_cont, _ = _call_gemini_with_model_info(
                api_key=api_key,
                model_name=model_name,
                prompt=cont_prompt,
                system_instruction="أكمل الجملة الناقصة بسلاسة داخل <fouda_lecture>...</fouda_lecture> فقط.",
                json_mode=False,
                max_retries=1,
            )
            _, cont_text = extract_spoken_lecture(raw_cont)
            for pat, repl in _FORBIDDEN_SCRUB_RULES:
                cont_text = pat.sub(repl, cont_text)
            cont_text = cont_text.strip()
            if cont_text:
                needs_space = not cleaned.endswith((" ", "\n"))
                cleaned = f"{cleaned}{' ' if needs_space else ''}{cont_text}".strip()
        except Exception:
            pass

    return cleaned


_COGNITIVE_ROLE_DEFAULTS: dict[str, float] = {
    "bottleneck_foundation": 1.35,
    "core_deduction": 1.0,
    "compressed_trivia": 0.65,
}


def _clamp_asymmetric_target_words(raw_target: Any, base_words: int, cognitive_role: str) -> int:
    """Compute and clamp asymmetric segment word budget according to its cognitive role."""
    role = str(cognitive_role or "core_deduction").strip()
    factor = _COGNITIVE_ROLE_DEFAULTS.get(role, 1.0)
    try:
        val = int(raw_target) if raw_target is not None else int(round(base_words * factor))
        if val <= 0:
            val = int(round(base_words * factor))
    except (TypeError, ValueError):
        val = int(round(base_words * factor))

    min_budget = max(300, int(round(base_words * 0.5)))
    max_budget = max(min_budget, int(round(base_words * 1.65)))
    return max(min_budget, min(max_budget, val))


def _build_segment_cognitive_brief(seg: dict[str, Any]) -> str:
    """Format optional epistemic/cognitive blueprint fields without inventing fake rules for empty fields."""
    raw_mode = str(seg.get("epistemic_mode") or "").strip()
    role = str(seg.get("cognitive_role") or "").strip()
    misconception = str(seg.get("misconception_to_destroy") or "").strip()
    law = str(seg.get("generative_law") or "").strip()
    gate = str(seg.get("paradox_or_safety_gate") or "").strip()

    role_labels = {
        "bottleneck_foundation": "عنق زجاجة وتأسيس محوري (توسع عميق وبناء المحرك المولّد)",
        "core_deduction": "استنتاج سببي متسلسل (اشتقاق من المحرك وبناء الجداول رأسياً)",
        "compressed_trivia": "فرع ثانوي مضغوط (فرز قاسٍ وضغط الحشو غير الفارق)",
    }

    lines: list[str] = []
    if raw_mode:
        mode_key = normalize_epistemic_mode(raw_mode)
        mode_cfg = EPISTEMIC_MODES[mode_key]
        lines.append(f"- النمط المعرفي للمقطع: {mode_cfg['label']} (`{mode_key}`)")
        lines.append(f"- قاعدة التوجيه المعرفي: {mode_cfg['directive']}")
    if role:
        lines.append(f"- الدور المعرفي للمقطع: {role_labels.get(role, role)}")
    if misconception:
        lines.append(f"- التصور المغلوط المطلوب هدمه أولاً: {misconception}")
    if law:
        lines.append(f"- القانون المولّد / المحرك المركزي: {law}")
    if gate:
        lines.append(f"- المفارقة أو بوابة السلامة السريرية: {gate}")

    if not lines:
        return ""
    return "## المخطط المعرفي لهذا المقطع:\n" + "\n".join(lines) + "\n"


def _build_thinking_instruction(epistemic_mode: str) -> str:
    """Build mode-aware instructions for the hidden <pedagogical_thinking> block."""
    mode = normalize_epistemic_mode(epistemic_mode)
    if mode == "spatial_morphological":
        return (
            "1. `<pedagogical_thinking>...</pedagogical_thinking>`: نظّم الخريطة المكانية للمقطع بوضوح: "
            "(1) الفرز القاسي وتحديد المعالم الأساسية مقابل التفاصيل الثانوية، "
            "(2) تثبيت الحدود والطبقات والمسار المكاني (`Macro-to-Micro` / ثلاثي الأبعاد)، "
            "(3) الربط بين البنية والوظيفة أو الدلالة الإكلينيكية أو الأشعة، "
            "(4) تأجيل المصطلح الثقيل بعد رسم الصورة وجملة الإغلاق المرحلي "
            "(ممنوع اختلاق قوانين فيزيائية وهمية، وممنوع كتابة أسماء وسوم XML داخل هذا القسم!).\n"
        )
    if mode == "clinical_algorithmic":
        return (
            "1. `<pedagogical_thinking>...</pedagogical_thinking>`: خطّط للاستدلال السريري المنضبط: "
            "(1) ترتيب الفرز الاحتمالي والأنماط السريرية الحاكمة، "
            "(2) علامات الخطورة (`Red Flags`) ونفي المقلدات القاتلة (`Mimics`)، "
            "(3) مفاضلة الفحص الأولي مقابل المؤكِّد (`First-line vs Gold Standard`)، "
            "(4) تسلسل أولوية التدبير السريري وجملة الإغلاق المرحلي "
            "(تنبيه: لا تكتب أسماء وسوم XML داخل هذا القسم!).\n"
        )
    if mode == "taxonomic_contrastive":
        return (
            "1. `<pedagogical_thinking>...</pedagogical_thinking>`: اضغط التصنيف بذكاء دون حشو: "
            "(1) عزل النواة الثابتة المشتركة مرة واحدة، "
            "(2) اختيار الممثل القياسي (`Prototype`) أو الفروق الحاسمة (`Contrastive Anchoring`) بين كل عنصر وشقيقه، "
            "(3) تطبيق قاعدة «النواة + الاستثناء المفرد» دون اختراع قوانين فيزيائية قسرية، "
            "(4) الإغلاق المرحلي السريع (تنبيه: لا تكتب أسماء وسوم XML داخل هذا القسم!).\n"
        )
    return (
        "1. `<pedagogical_thinking>...</pedagogical_thinking>`: نفّذ خطة التفكير المعرفية السداسية بوضوح: "
        "(1) الفرز القاسي للحشو وتحديد ما يُضغط وما يُوسّع، "
        "(2) هدم المغالطة وتجريد المصطلح، "
        "(3) المحرك المولّد والسبورة المكانية أو البرهان الرقمي البسيط، "
        "(4) مسار الاستنتاج الصفر-حفظ وتأجيل المصطلح الثقيل، "
        "(5) المفارقة وبوابة السلامة السريرية ونفي المقلدات، "
        "(6) جملة الإغلاق المرحلي قبل الانتقال (تنبيه: لا تكتب أسماء وسوم XML داخل هذا القسم!).\n"
    )


def audit_grounding_and_abbreviations(
    lecture_text: str,
    source_excerpt: str,
    api_keys: str | list[str] | None,
    preferred_model: str | None = None,
    grounding_mode: str = "exam_anchored",
) -> tuple[str, dict[str, Any]]:
    """Apply surgical JSON patches for factual contradictions, ambiguous abbreviations, and literal calques."""
    original = (lecture_text or "").strip()
    source = (source_excerpt or "").strip()

    if isinstance(api_keys, (list, tuple)):
        api_key_str = ",".join(str(k).strip() for k in api_keys if str(k).strip())
    else:
        api_key_str = str(api_keys or "").strip()

    if not original or not source or not parse_api_keys(api_key_str):
        return lecture_text, {
            "ran": False,
            "status": "skipped",
            "changed": False,
            "model": "",
            "patches_applied": 0,
        }

    target_model = (preferred_model or FULL_FLASH_MODELS[0]).strip() or FULL_FLASH_MODELS[0]
    deep_note = (
        "ملاحظة حاسمة لوضع الشرح العميق (`two_layer_reference`): يُسمح ويُشجَّع بوجود شرح فسيولوجي وتشريحي وباثوفسيولوجي مرجعي سليم يوضح «لماذا وكيف» حتى لو لم يُكتب حرفياً في الملزمة المختزلة؛ "
        "لا تعتبر التفسير العلمي السليم خطأً ولا تحذفه، وتدخّل فقط عند وجود **تناقض صريح** مع أرقام أو جرعات أو تصنيفات `source_excerpt`.\n"
        if grounding_mode == "two_layer_reference"
        else ""
    )
    audit_prompt = (
        "أنت مدقق علمي ولغوي جراحي. راجع نص المحاضرة أدناه مقارنةً بالنص المصدري، "
        "وأرجع **JSON فقط** بالهيكل التالي دون إعادة كتابة النص أو تغيير أسلوب الأستاذ المصري أو عاميته الدافئة:\n"
        '{"patches": [{"find": "النص الحرفي الدقيق الموجود داخل المحاضرة", "replace": "التصحيح الدقيق فقط", "reason": "factual|abbrev|calque"}]}\n'
        'وإذا لم توجد أخطاء تستحق التدخل أرجع فقط: {"patches": []}\n\n'
        f"{deep_note}"
        "يُسمح لك بإصدار باتش فقط في الحالات الثلاث التالية (وممنوع تماماً المساس بصياغة الجمل السليمة):\n"
        "1. `factual`: تصحيح خطأ علمي أو رقمي صريح يناقض `source_excerpt`، أو خطأ أمان سريري واضح (مثل نسب إنقاذ الحياة الفوري في `Anaphylactic shock` للكورتيزون بدون ذكر `Epinephrine`).\n"
        "2. `abbrev`: فك اختصارات الطرق والجرعات والأمراض الإكلينيكية الملتبسة للنطق فقط (`IV` -> `Intravenous`, `IM` -> `Intramuscular`, `PO` -> `Oral`, `SC` -> `Subcutaneous`, `MS` -> `Mitral Stenosis` أو `Multiple Sclerosis`, `PE` -> `Pulmonary Embolism`, `q8h` -> `every 8 hours`, `CN VII` -> `Cranial Nerve seven`).\n"
        "   - **حظر صارم:** ممنوع تماماً فك الاختصارات البيوكيميائية والجينية القياسية إلى أسماء كيميائية طويلة ثقيلة النطق — أبقِ `PEPCK`, `GLUT4`, `HSP90`, `CBG`, `HPA`, `ACTH`, `CRH`, `SRE`, `DNA`, `mRNA`, `ATP`, `ECG`, `MRI`, `pH`, `11β-HSD2` كما هي.\n"
        "3. `calque`: استبدال أي تعريب أو ترجمة عربية حرفية متسرّبة لمصطلح طبي أو تشريحي بالمصطلح الإنجليزي القياسي المقابل له في `source_excerpt` "
        "(مثل: «الإنذار» -> `Prognosis`, «التدبير السريري» -> `Management`).\n"
        "   - **حظر صارم:** ممنوع تماماً استبدال مصطلح طبي إنجليزي قياسي بمرادف عامي إنجليزي (مثلاً ممنوع استبدال `Striae` بـ `Stretch marks` أو `Edema` بـ `Swelling`).\n\n"
        f"=== النص المصدري للمقطع ===\n{source[:12000]}\n\n"
        f"=== نص المحاضرة للمراجعة ===\n{original}"
    )

    aud_cfg = STAGE_MODEL_CONFIG["auditor"]
    try:
        raw_aud, used_model = _call_gemini_with_model_info(
            api_key=api_key_str,
            model_name=target_model,
            prompt=audit_prompt,
            system_instruction='أرجع JSON فقط بصيغة {"patches": [...]} بدون أي نص إضافي.',
            json_mode=True,
            max_retries=1,
            temperature=float(aud_cfg["temperature"]),
            timeout_seconds=int(aud_cfg["timeout_seconds"]),
            http_retry_attempts=int(aud_cfg["http_retry_attempts"]),
            thinking_level=aud_cfg.get("thinking_level"),
        )
    except Exception as exc:
        logger.warning("Grounding audit failed (%s); falling back to cleaned draft.", exc)
        return lecture_text, {
            "ran": True,
            "status": "fallback_on_error",
            "changed": False,
            "model": target_model,
            "patches_applied": 0,
        }

    cleaned_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_aud or "").strip(), flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned_json)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("patches"), list):
            raise ValueError("Invalid surgical patches JSON structure")
    except Exception as exc:
        logger.warning("Grounding audit returned invalid JSON (%s); keeping cleaned draft.", exc)
        return lecture_text, {
            "ran": True,
            "status": "fallback_on_error",
            "changed": False,
            "model": used_model,
            "patches_applied": 0,
        }

    _KEEP_ACRONYMS = {
        "PEPCK", "GLUT4", "HSP90", "CBG", "HPA", "ACTH", "CRH", "SRE", "SRES",
        "DNA", "RNA", "MRNA", "ATP", "ECG", "EKG", "MRI", "CT", "PH", "11Β-HSD2", "11B-HSD2",
    }
    _CLINICAL_ABBREV_ALLOW = {"IV", "IM", "PO", "SC", "SQ", "MS", "PE", "MI", "BID", "TID", "QID", "PRN", "OD", "OS", "OU"}

    candidate = original
    patches_applied = 0
    for patch in parsed["patches"][:15]:
        if not isinstance(patch, dict):
            continue
        find_txt = str(patch.get("find") or "")
        repl_txt = str(patch.get("replace") or "")
        reason = str(patch.get("reason") or "").strip().lower()
        if not find_txt or find_txt == repl_txt:
            continue
        find_stripped = find_txt.strip()
        # Guard 1: Never downgrade an already-English medical term under 'calque' (e.g. Striae -> Stretch marks)
        if reason == "calque" and find_stripped.isascii():
            continue
        # Guard 2: Never expand protected biochemical/molecular acronyms into 30-letter tongue-twisters
        if reason == "abbrev":
            upper_find = find_stripped.upper()
            if upper_find in _KEEP_ACRONYMS:
                continue
            if (
                upper_find not in _CLINICAL_ABBREV_ALLOW
                and not re.match(r"^(?:q\d+h|CN\s+[IVX]+)$", find_stripped, flags=re.IGNORECASE)
                and len(repl_txt) > len(find_txt) + 18
                and find_stripped.isascii()
            ):
                continue
        pos = candidate.find(find_txt)
        if pos != -1:
            # Guard 3: Guard against creating duplicate adjacent terms like "Amblyopia أو Amblyopia" or "Cataract (Cataract)"
            before_ctx = candidate[max(0, pos - 35) : pos].lower()
            after_ctx = candidate[pos + len(find_txt) : min(len(candidate), pos + len(find_txt) + 35)].lower()
            repl_low = repl_txt.strip().lower()
            if repl_low and len(repl_low) >= 4 and (repl_low in before_ctx or repl_low in after_ctx):
                continue
            candidate = candidate[:pos] + repl_txt + candidate[pos + len(find_txt) :]
            patches_applied += 1

    candidate = sanitize_and_complete_lecture(
        candidate,
        api_key=None,
        complete_if_truncated=False,
    )
    ratio = len(candidate) / max(1, len(original))
    if not candidate or ratio < 0.85 or ratio > 1.15:
        logger.warning(
            "Grounding audit rejected candidate (length ratio=%.2f, model=%s); keeping cleaned draft.",
            ratio,
            used_model,
        )
        return lecture_text, {
            "ran": True,
            "status": "fallback_truncated",
            "changed": False,
            "model": used_model,
            "patches_applied": 0,
        }

    return candidate, {
        "ran": True,
        "status": "ok",
        "changed": candidate.strip() != original,
        "model": used_model,
        "patches_applied": patches_applied,
    }


def verify_medical_accuracy(
    lecture_text: str,
    source_excerpt: str,
    api_keys: str | list[str] | None,
    preferred_model: str | None = None,
    quality_tier: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Independent medical fact-checker targeting Layer-2 reference/biochemical/emergency errors."""
    original = (lecture_text or "").strip()
    source = (source_excerpt or "").strip()

    if isinstance(api_keys, (list, tuple)):
        api_key_str = ",".join(str(k).strip() for k in api_keys if str(k).strip())
    else:
        api_key_str = str(api_keys or "").strip()

    tier = resolve_quality_tier(quality_tier)
    default_m = (preferred_model or FULL_FLASH_MODELS[0]).strip() or FULL_FLASH_MODELS[0]
    target_model = resolve_production_model("fact_checker", default_m, quality_tier=tier)

    if not original or (not target_model.startswith(("openai:", "openrouter:")) and not parse_api_keys(api_key_str)):
        return lecture_text, {
            "ran": False,
            "status": "skipped",
            "changed": False,
            "model": "",
            "patches_applied": 0,
            "issues_found": [],
        }

    fc_prompt = (
        "أنت مراجع طبي وأكاديمي مستقل (`Independent Medical Fact-Checker`) برتبة أستاذ فارماكولوجي وباطنة "
        "(بمعايير Guyton / Katzung / Goodman & Gilman / Harrison / Robbins).\n"
        "مهمتك الوحيدة هي فحص **الدقة العلمية والطبية الصارمة** لنص المحاضرة التالي، خصوصاً التأسيس المرجعي الإضافي (الطبقة 2) "
        "الذي لم يُذكر حرفياً في ملزمة الطالب، واصطياد أي خطأ طبي حقيقي من الأنواع الأربعة التالية فقط:\n"
        "1. **خطأ توطين عضو أو إنزيم أو مستقبل:** مثل نسب إنزيم `11β-HSD2` للكبد بدلاً من الكلية (`Distal tubules`)، أو خلط `Gs/Gi/Gq`.\n"
        "2. **خطأ أولوية طوارئ (`Emergency Overclaim`):** مثل وصف الستيرويدات بأنها الدواء المنقذ الفوري للحياة في `Anaphylactic shock` دون توضيح أن `IM Epinephrine` هو المنقذ الفوري والستيرويدات مساعدة متأخرة.\n"
        "3. **انقلاب آلية باثوفسيولوجية أو عرض جانبي:** أي خطأ صريح في اتجاه سهم فسيولوجي، أو آلية دواء، أو جرعة، أو تصنيف.\n"
        "4. **سؤال افتتاحي معلّق بلا إجابة:** إذا طرح النص سؤالاً درامياً واضحاً ثم أخطأ في جوابه أو ناقضه.\n\n"
        "**قواعد التدخل الصارمة:**\n"
        "- ممنوع تماماً المساس بالأسلوب المصري أو العامية أو اختصار النص أو استبدال المصطلحات الطبية الإنجليزية بمرادفات عامية.\n"
        "- أرجع **JSON فقط** بالهيكل التالي:\n"
        '{"patches": [{"find": "الجملة أو العبارة الحرفية الخاطئة في النص", "replace": "التصحيح العلمي الدقيق بنفس الأسلوب المصري", "severity": "critical|moderate", "rationale": "سبب التصحيح في سطر"}]}\n'
        '- وإذا كان النص سليماً طبياً 100% أرجع فقط: {"patches": []}\n\n'
        f"=== مرجعية ملف الجامعة (للتحقق من عدم التناقض) ===\n{source[:6000]}\n\n"
        f"=== نص المحاضرة للفحص الطبي ===\n{original}"
    )

    fc_cfg = STAGE_MODEL_CONFIG["fact_checker"]
    try:
        raw_fc, used_model = _call_gemini_with_model_info(
            api_key=api_key_str,
            model_name=target_model,
            prompt=fc_prompt,
            system_instruction='أرجع JSON فقط بصيغة {"patches": [...]} بدون أي نص إضافي.',
            json_mode=True,
            max_retries=1,
            temperature=float(fc_cfg["temperature"]),
            timeout_seconds=int(fc_cfg["timeout_seconds"]),
            http_retry_attempts=int(fc_cfg["http_retry_attempts"]),
            thinking_level=fc_cfg.get("thinking_level"),
        )
    except Exception as exc:
        logger.warning("Medical fact-check failed (%s); keeping audited text.", exc)
        return lecture_text, {
            "ran": True,
            "status": "fallback_on_error",
            "changed": False,
            "model": target_model,
            "patches_applied": 0,
            "issues_found": [],
        }

    cleaned_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_fc or "").strip(), flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned_json)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("patches"), list):
            raise ValueError("Invalid fact-check JSON structure")
    except Exception as exc:
        logger.warning("Medical fact-check returned invalid JSON (%s).", exc)
        return lecture_text, {
            "ran": True,
            "status": "fallback_on_error",
            "changed": False,
            "model": used_model,
            "patches_applied": 0,
            "issues_found": [],
        }

    candidate = original
    patches_applied = 0
    issues_found: list[dict[str, str]] = []
    for patch in parsed["patches"][:10]:
        if not isinstance(patch, dict):
            continue
        find_txt = str(patch.get("find") or "")
        repl_txt = str(patch.get("replace") or "")
        if not find_txt or find_txt == repl_txt:
            continue
        pos = candidate.find(find_txt)
        if pos != -1:
            candidate = candidate[:pos] + repl_txt + candidate[pos + len(find_txt) :]
            patches_applied += 1
            issues_found.append(
                {
                    "severity": str(patch.get("severity") or "moderate"),
                    "rationale": str(patch.get("rationale") or "")[:200],
                }
            )

    ratio = len(candidate) / max(1, len(original))
    if not candidate or ratio < 0.85 or ratio > 1.20:
        return lecture_text, {
            "ran": True,
            "status": "fallback_truncated",
            "changed": False,
            "model": used_model,
            "patches_applied": 0,
            "issues_found": [],
        }

    return candidate, {
        "ran": True,
        "status": "ok",
        "changed": candidate.strip() != original,
        "model": used_model,
        "patches_applied": patches_applied,
        "issues_found": issues_found,
    }


def estimate_concept_density(text: str) -> dict[str, int]:
    """Estimate conceptual density of compressed medical notes/tables independent of raw page count."""
    raw = (text or "").strip()
    if not raw:
        return {"headings": 0, "table_rows": 0, "numbered_items": 0, "concept_units": 0}

    headings = 0
    table_rows = 0
    numbered_items = 0

    for line in raw.splitlines():
        ln = line.strip()
        if not ln or ln.startswith("--- Page "):
            continue
        if re.match(r"^#{1,5}\s+\S", ln) and not ln.startswith("### ["):
            headings += 1
        elif re.match(r"^[A-Z][A-Z0-9\s/()&-]{3,55}$", ln) and any(ch.isalpha() for ch in ln):
            headings += 1
        elif re.match(r"^[A-Z][A-Za-z0-9\s/()&-]{2,52}:\s*$", ln):
            headings += 1
        elif (
            len(ln) <= 45
            and not ln.endswith(".")
            and "|" not in ln
            and re.match(r"^[A-Z][a-z]+(?:\s+(?:of|and|on|in|for|to|the|or|[A-Za-z0-9-]+)){0,4}$", ln)
        ):
            headings += 1
        elif (ln.startswith("|") and ln.endswith("|")) or ln.count("|") >= 2:
            if not re.match(r"^\|[\s:\-|]+\|$", ln):
                table_rows += 1
        elif re.match(r"^(?:\d+[.)]|[①②③④⑤⑥⑦⑧⑨⑩]|[•▪●◦-])\s*\S", ln):
            numbered_items += 1

    concept_units = headings + (table_rows // 3) + (numbered_items // 3)
    return {
        "headings": headings,
        "table_rows": table_rows,
        "numbered_items": numbered_items,
        "concept_units": concept_units,
    }


def compute_dynamic_segment_bounds(
    num_pages: int,
    total_words: int,
    depth: str,
    visual_pages_count: int = 0,
    concept_density: int = 0,
) -> tuple[int, int]:
    """Compute realistic (min_segments, max_segments) from PDF size, visual density, concept load, and depth."""
    n_pages = max(1, int(num_pages or 1))
    raw_words = max(0, int(total_words or 0))
    vis_cnt = max(0, int(visual_pages_count or 0))
    concepts = max(0, int(concept_density or 0))
    depth_key = depth if depth in DEPTH_PRESETS else "standard"
    preset = DEPTH_PRESETS[depth_key]

    eff_words = max(raw_words, vis_cnt * 250) if (vis_cnt > 0 and raw_words < vis_cnt * 120) else raw_words

    # In deep mode, dense 1-2 page exam sheets packed with many headings/tables need real breathing room
    if depth_key == "deep" and (n_pages <= 2 or eff_words < 650) and concepts >= 5:
        if concepts >= 9:
            return (2, 3)
        return (2, 2)

    if n_pages == 1 or eff_words < 550:
        return (1, 1)

    if n_pages <= 2 or eff_words < 650:
        return (1, 1) if depth_key == "quick" else (1, 2)

    if n_pages <= 6:
        if depth_key == "quick":
            return (1, 3)
        if depth_key == "deep":
            return (3, 5)
        return (2, 4)

    lo = int(preset["min_segments"])
    hi = int(preset["max_segments"])
    word_cap = max(2, math.ceil(eff_words / max(250.0, preset["words_per_seg"] * 0.6)))
    scaled_hi = min(hi, max(lo, min(n_pages, word_cap)))
    scaled_lo = min(lo, scaled_hi)
    return max(1, scaled_lo), max(scaled_lo, scaled_hi)


def plan_lecture(
    pdf_data: dict[str, Any],
    depth_key: str,
    api_key: str,
    model_name: str = FULL_FLASH_MODELS[0],
    pdf_source: bytes | str | Path | None = None,
) -> dict[str, Any]:
    """Create a domain-agnostic Macro Plan with Vision enrichment, concept-density budgeting, and depth contracts."""
    if pdf_source is not None and not pdf_data.get("visuals_enriched") and pdf_data.get("visual_pages"):
        pdf_data = enrich_pdf_visuals_with_vision(
            pdf_data,
            pdf_source,
            api_key=api_key,
            model_name=model_name,
        )

    dkey = depth_key if depth_key in DEPTH_PRESETS else "standard"
    preset = DEPTH_PRESETS[dkey]
    ped = load_pedagogy_knowledge()
    pdf_excerpt = _build_planner_input(pdf_data, max_chars=120000)
    density_info = estimate_concept_density(pdf_data.get("full_text", ""))
    min_segs, max_segs = compute_dynamic_segment_bounds(
        pdf_data.get("total_pages", 1),
        pdf_data.get("total_words", 0),
        dkey,
        len(pdf_data.get("visual_pages", [])),
        concept_density=density_info["concept_units"],
    )

    if dkey == "deep":
        depth_planning_directive = (
            "توجيه العمق التفصيلي (`deep — Two-Layer Reference Mastery`): "
            "الملف قد يكون ملزمة مكثّفة تحتوي عدة مواضيع وجداول في صفحات قليلة. "
            "وزّع العناوين في مجموعات مفهومية متماسكة بحيث يأخذ كل مقطع مساحته الكافية للتأسيس الفسيولوجي والباثوفسيولوجي المرجعي العميق، "
            "وحدّد في `prerequisite_note` لكل مقطع الأساس الفسيولوجي/التشريحي المرجعي الذي يجب بناؤه من الصفر قبل شرح نقاط الملزمة."
        )
    elif dkey == "quick":
        depth_planning_directive = (
            "توجيه المراجعة المركزة (`quick`): حافظ على عدد مقاطع موجز وركّز فقط على المفاتيح السببية والفروق الجوهرية داخل حدود الملف."
        )
    else:
        depth_planning_directive = (
            "توجيه الوضع القياسي عالقد (`standard — Exam-Anchored`): غطِّ كل عناوين وجداول الملف بوضوح ومنطق مباشر بدون استطراد مطوّل من خارج المنهج."
        )

    prompt = (
        "أنت أستاذ طب جامعي خبير تتبع المنهجية الاستنباطية في شرح أي مادة طبية "
        "(باطنة، جراحة، فسيولوجي، باثولوجي، تشريح، رمد، أطفال، ميكروبيولوجي، فارماكولوجي، أو تفكير إكلينيكي).\n"
        f"عنوان الملف: {pdf_data['title']} (إجمالي الصفحات: {pdf_data['total_pages']}، الكلمات: {pdf_data['total_words']}، وحدات الكثافة المفهومية: {density_info['concept_units']}).\n"
        f"مستوى العمق المطلوب: {preset['label']} "
        f"(قسّم المحاضرة إلى عدد مقاطع بين {min_segs} و {max_segs} مقطعاً، "
        f"بمتوسط حوالي {preset['words_per_seg']} كلمة منطوقة لكل مقطع، مع تغطية كل صفحات الملف من 1 حتى {pdf_data['total_pages']} دون إسقاط).\n"
        f"{depth_planning_directive}\n\n"
        "قواعد التخطيط الصارمة:\n"
        "1. التزم تماماً بموضوع الملف وتخصصه العلمي ولا تقحم أدوية أو فارماكولوجي إذا لم تكن في المحتوى.\n"
        "2. ابدأ بمقطع تأسيسي (الخريطة الكلية + الفرشة الوظيفية/البنيوية/المعرفية) قبل التفاصيل والتصنيفات.\n"
        "3. أعد ترتيب النقاط المبعثرة في تسلسل سببي متصل من البداية للنهاية.\n"
        "4. صنّف كل مقطع باختيار نمط أو نمطين فقط من الأنماط المعرفية السبعة التالية في حقل `archetypes`:\n"
        "   - `pathway_cascade` (مسارات وتفاعلات متسلسلة)\n"
        "   - `homeostatic_axis` (محاور توازن وتغذية راجعة)\n"
        "   - `comparative_classification` (مقارنات وتصنيفات كبرى)\n"
        "   - `disease_to_management` (من السبب للأعراض والتشخيص والعلاج)\n"
        "   - `quantitative_cutoff` (أرقام ومعايير ومنحنيات)\n"
        "   - `spatial_anatomical` (مخططات وبنية مكانية وتشريحية)\n"
        "   - `clinical_reasoning_case` (استدلال سريري وحالات تطبيقية)\n"
        "5. طبّق ميزانية التوسع غير المتكافئ (`Asymmetric Cognitive Budget`) بتحديد `cognitive_role` و`target_words` لكل مقطع:\n"
        f"   - `bottleneck_foundation`: لمفتتح الباب أو عنق الزجاجة التأسيسي (`target_words` من {int(preset['words_per_seg'] * 1.15)} إلى {int(preset['words_per_seg'] * 1.4)} كلمة).\n"
        f"   - `core_deduction`: للشرح الاستنتاجي وتفكيك الآليات والمقارنات (`target_words` قريب من {preset['words_per_seg']} كلمة).\n"
        f"   - `compressed_trivia`: للفروع الثانوية أو القوائم الروتينية المضغوطة (`target_words` من {int(preset['words_per_seg'] * 0.6)} إلى {int(preset['words_per_seg'] * 0.75)} كلمة).\n"
        "6. حدّد لكل مقطع الحقل `epistemic_mode` من الأوضاع المعرفية الأربعة التالية:\n"
        "   - `mechanistic_deductive`: للفيسيولوجي والفارما والباثوفسيولوجي.\n"
        "   - `spatial_morphological`: للأناتومي والهستوباثولوجي والأشعة.\n"
        "   - `clinical_algorithmic`: للباطنة والجراحة والأطفال والرمد السريري.\n"
        "   - `taxonomic_contrastive`: للميكروبيولوجي والتصنيفات والجداول الكثيفة.\n"
        "   تنبيه: حقول `misconception_to_destroy` و`generative_law` و`paradox_or_safety_gate` اختيارية — اتركها فارغة `\"\"` متى لم تكن نابعة فعلياً من محتوى الملف.\n"
        "7. أمانة العناوين والتوزيع الحصري (`Source Heading Fidelity & Anti-Loop Partitioning`):\n"
        "   - ضع في حقل `assigned_headings` قائمة العناوين والعناوين الفرعية الدقيقة كما وردت في الماتيريال بالترتيب نفسه.\n"
        "   - في المحاضرات متعددة المقاطع، وزّع العناوين توزيعاً حصرياً غير متداخل (`mutually exclusive`) دون تكرار عنوان واحد بين مقطعين.\n"
        "8. الالتزام الصارم بالمصطلح الطبي الإنجليزي في العناوين (`Strict English Medical Titles — Zero Arabic Calques`):\n"
        "   - يجب أن يكون عنوان المحاضرة الرئيسي `lecture_title` وعناوين المقاطع `title` مبنية مباشرةً على المصطلح الطبي الإنجليزي القياسي "
        "(مثلاً: `Heart Failure: Hemodynamics & Management` أو `Cushing Syndrome vs Cushing Disease`، وممنوع تماماً تعريب أسماء الأمراض أو المصطلحات الطبية في العناوين).\n\n"
        "أعد JSON فقط بهذا الهيكل الدقيق:\n"
        '{\n'
        '  "lecture_title": "العنوان الرئيسي بالمصطلح الطبي الإنجليزي القياسي مباشرةً",\n'
        '  "medical_subject": "التخصص الطبي للملف",\n'
        '  "overview": "ملخص قصير لخطة التسلسل المنطقي للمحاضرة",\n'
        '  "segments": [\n'
        '    {\n'
        '      "segment_id": "seg_01",\n'
        '      "title": "عنوان المقطع بالمصطلح الطبي الإنجليزي القياسي",\n'
        '      "archetypes": ["pathway_cascade"],\n'
        '      "epistemic_mode": "mechanistic_deductive",\n'
        '      "cognitive_role": "bottleneck_foundation",\n'
        '      "assigned_headings": ["العنوان الأول كما ورد في الملف"],\n'
        '      "prerequisite_note": "ما الأساس التشريحي/النسيجي أو الفسيولوجي عالي العائد أو الفرق الامتحاني الحاسم المطلوب تمهيده هنا (مثل طبقات الغدة وخطاف ذاكرة أو Syndrome vs Disease، دون استطراد كيميائي غير مفيد)؟",\n'
        '      "misconception_to_destroy": "",\n'
        '      "generative_law": "",\n'
        '      "paradox_or_safety_gate": "",\n'
        '      "page_start": 1,\n'
        '      "page_end": 3,\n'
        '      "focus_points": "النقاط العلمية المحورية التي يغطيها هذا المقطع",\n'
        f'      "target_words": {preset["words_per_seg"]}\n'
        '    }\n'
        '  ]\n'
        '}\n\n'
        f"=== نص الـ PDF الكامل ===\n{pdf_excerpt}"
    )

    plan_cfg = STAGE_MODEL_CONFIG["planner"]
    raw, used_model = _call_gemini_with_model_info(
        api_key=api_key,
        model_name=model_name,
        prompt=prompt,
        system_instruction=ped["constitution"][:12000],
        json_mode=True,
        temperature=float(plan_cfg["temperature"]),
        timeout_seconds=int(plan_cfg["timeout_seconds"]),
        http_retry_attempts=int(plan_cfg["http_retry_attempts"]),
        thinking_level=plan_cfg.get("thinking_level"),
    )
    plan = json.loads(raw)
    segs_list = plan.get("segments", [])
    for idx, seg in enumerate(segs_list, 1):
        seg["segment_id"] = f"seg_{idx:02d}"
        seg["epistemic_mode"] = normalize_epistemic_mode(seg.get("epistemic_mode"))
        default_role = "bottleneck_foundation" if idx == 1 else "core_deduction"
        raw_role = str(seg.get("cognitive_role") or default_role).strip()
        if raw_role not in _COGNITIVE_ROLE_DEFAULTS:
            raw_role = default_role
        seg["cognitive_role"] = raw_role
        seg["target_words"] = _clamp_asymmetric_target_words(
            seg.get("target_words"),
            preset["words_per_seg"],
            raw_role,
        )
        seg["misconception_to_destroy"] = str(seg.get("misconception_to_destroy") or "").strip()
        seg["generative_law"] = str(seg.get("generative_law") or "").strip()
        seg["paradox_or_safety_gate"] = str(seg.get("paradox_or_safety_gate") or "").strip()
        seg["assigned_headings"] = [
            str(h).strip() for h in (seg.get("assigned_headings") or []) if str(h).strip()
        ]
        seg.setdefault("archetypes", ["pathway_cascade"])

    # Pass 2: Build strictly non-overlapping source excerpts (heading-sliced whenever pages overlap)
    for i, seg in enumerate(segs_list):
        ps = int(seg.get("page_start") or 1)
        pe = int(seg.get("page_end") or ps)
        full_slice = _gather_pages_excerpt(pdf_data, ps, pe, max_chars=14000)
        if full_slice and len(segs_list) > 1:
            prev_overlaps = i > 0 and int(segs_list[i - 1].get("page_end") or segs_list[i - 1].get("page_start") or 1) >= ps
            next_overlaps = (i + 1 < len(segs_list)) and int(segs_list[i + 1].get("page_start") or 1) <= pe
            next_headings = segs_list[i + 1].get("assigned_headings", []) if (i + 1 < len(segs_list)) else []
            full_slice = _slice_excerpt_by_headings(
                full_slice,
                seg.get("assigned_headings", []),
                next_headings,
                trim_before_own=prev_overlaps,
                trim_before_next=next_overlaps,
            )
        focus = str(seg.get("focus_points") or "").strip()
        llm_excerpt = str(seg.get("source_excerpt") or "").strip()
        if full_slice:
            seg["source_excerpt"] = (f"محاور التركيز: {focus}\n\n{full_slice}" if focus else full_slice)
        else:
            seg["source_excerpt"] = llm_excerpt or focus

    plan["depth_key"] = dkey
    plan["depth_label"] = preset["label"]
    plan["grounding_mode"] = preset["grounding_mode"]
    plan["concept_density"] = density_info
    plan["source_pdf_title"] = pdf_data["title"]
    plan["planner_model_used"] = used_model
    plan["visual_pages_enriched"] = pdf_data.get("enriched_page_nums", [])
    plan["ocr_telemetry"] = pdf_data.get("ocr_telemetry", {})
    plan["created_at"] = dt.datetime.now().isoformat(timespec="seconds")

    ing_val = validate_ingestion_stage(pdf_data)
    plan_val = validate_plan_stage(plan, pdf_data)
    plan["stage_validations"] = {
        "ingestion": ing_val,
        "plan": plan_val,
    }
    if ing_val["status"] in ("warn", "fail"):
        logger.warning("Ingestion stage validation %s: %s", ing_val["status"].upper(), "; ".join(ing_val["issues"]))
    if plan_val["status"] in ("warn", "fail"):
        logger.warning("Plan stage validation %s: %s", plan_val["status"].upper(), "; ".join(plan_val["issues"]))
    return plan


def _build_fallback_blueprint(seg: dict[str, Any]) -> dict[str, Any]:
    """Deterministic fail-safe medical blueprint when Stage 1 JSON parsing fails."""
    headings = [str(h).strip() for h in (seg.get("assigned_headings") or []) if str(h).strip()]
    if not headings:
        headings = [str(seg.get("title") or "الموضوع الأساسي").strip()]
    excerpt = str(seg.get("source_excerpt") or "").strip()
    excerpt_lines = [ln.strip() for ln in excerpt.splitlines() if ln.strip()][:12]
    sections = []
    for idx, h in enumerate(headings):
        pts = excerpt_lines if idx == 0 and excerpt_lines else [f"Cover key clinical content under {h}."]
        sections.append(
            {
                "heading": h,
                "pathophysiology_mechanism": f"Explain the underlying causal mechanism, clinical manifestation, and physiological rationale of {h}.",
                "core_explanation_points": pts,
                "unpacked_shorthand": [],
                "orphan_term_hints": [],
                "clinical_safety_gate": str(seg.get("paradox_or_safety_gate") or "").strip(),
            }
        )
    return {
        "opening_hook_idea": str(seg.get("prerequisite_note") or seg.get("title") or "").strip(),
        "misconception_to_clear": str(seg.get("misconception_to_destroy") or "").strip(),
        "classification_rationales": [],
        "ordered_sections": sections,
        "english_terms_to_keep": [],
        "key_concepts_covered": headings[:6],
        "_fallback_used": True,
    }


def _parse_and_validate_blueprint(raw_json: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_json or "").strip(), flags=re.IGNORECASE).strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    sections = parsed.get("ordered_sections")
    if not isinstance(sections, list) or not sections:
        return None
    valid_sections: list[dict[str, Any]] = []
    for s in sections:
        if not isinstance(s, dict) or not str(s.get("heading") or "").strip():
            continue
        cleaned_sec = {k: v for k, v in s.items() if k != "analogy_or_mental_image"}
        cleaned_sec["heading"] = str(s.get("heading") or "").strip()
        cleaned_sec["pathophysiology_mechanism"] = str(s.get("pathophysiology_mechanism") or "").strip()
        valid_sections.append(cleaned_sec)
    if not valid_sections:
        return None
    return {
        "opening_hook_idea": str(parsed.get("opening_hook_idea") or "").strip(),
        "misconception_to_clear": str(parsed.get("misconception_to_clear") or "").strip(),
        "classification_rationales": parsed.get("classification_rationales")
        if isinstance(parsed.get("classification_rationales"), list)
        else [],
        "ordered_sections": valid_sections,
        "english_terms_to_keep": [
            str(x).strip() for x in (parsed.get("english_terms_to_keep") or []) if str(x).strip()
        ],
        "key_concepts_covered": [
            str(x).strip() for x in (parsed.get("key_concepts_covered") or []) if str(x).strip()
        ],
    }


def build_medical_blueprint(
    seg: dict[str, Any],
    plan: dict[str, Any],
    epistemic_mode: str,
    ledger: dict[str, list[str]] | None,
    api_key: str,
    model_name: str = FULL_FLASH_MODELS[0],
) -> tuple[dict[str, Any], str]:
    """Stage 1 (Medical Architect): build a grounded structured JSON blueprint with zero dialect rules."""
    mode = normalize_epistemic_mode(epistemic_mode)
    assets = load_v4_pedagogy_assets()
    lenses_doc = assets.get("architect_lenses") or {}
    core_rules = "\n".join(f"- {r}" for r in (lenses_doc.get("core_architect_rules") or []))
    active_lens = str((lenses_doc.get("lenses") or {}).get(mode) or "").strip()

    system_instruction = (
        "You are the Medical Architect (Stage 1). Your sole job is rigorous scientific structuring and grounding.\n"
        "Output ONLY valid JSON matching the requested schema. Do NOT write spoken lecture prose or dialect.\n\n"
        f"## Core Architect Rules\n{core_rules}\n\n"
        f"## Active Epistemic Lens (`{mode}`)\n{active_lens}"
    ).strip()

    assigned_headings = [str(h).strip() for h in (seg.get("assigned_headings") or []) if str(h).strip()]
    covered = list((ledger or {}).get("covered_concepts", []))
    covered_txt = ", ".join(covered) if covered else "None yet"
    headings_txt = " -> ".join(assigned_headings) if assigned_headings else str(seg.get("title") or "")

    user_prompt = (
        f"Lecture: {plan.get('lecture_title', '')} | Subject: {plan.get('medical_subject', 'Medicine')}\n"
        f"Segment Title: {seg.get('title', '')}\n"
        f"Epistemic Mode: {mode} | Cognitive Role: {seg.get('cognitive_role', 'core_deduction')}\n"
        f"Prerequisite Note: {seg.get('prerequisite_note', '')}\n"
        f"Assigned Headings (STRICT EXACT ORDER — cover ONLY these): {headings_txt}\n"
        f"Previously Covered Concepts (do NOT re-explain from scratch): {covered_txt}\n\n"
        "Return ONLY valid JSON with this exact schema (prioritize deep causal `pathophysiology_mechanism`, keep `unpacked_shorthand` and `orphan_term_hints` focused without micro-list bloat, and NEVER invent everyday analogies):\n"
        '{\n'
        '  "opening_hook_idea": "تمهيد علمي وفسيولوجي رصين يضع الإطار الطبي للموضوع مباشرة بدون تشبيهات مصطنعة",\n'
        '  "misconception_to_clear": "مغالطة علمية حقيقية نابعة من المحتوى أو نص فارغ",\n'
        '  "classification_rationales": [\n'
        '    {"heading": "...", "why_classified_this_way": "منطق هذا التقسيم العلمي أو الإكلينيكي في جملة واضحة"}\n'
        '  ],\n'
        '  "ordered_sections": [\n'
        '    {\n'
        '      "heading": "العنوان الحرفي من الماتيريال بالترتيب الدقيق",\n'
        '      "pathophysiology_mechanism": "السلسلة السببية والباثوفسيولوجية الكاملة وراء المرض أو التصنيف أو وسيلة العلاج (لماذا يحدث الخلل؟ كيف يظهر إكلينيكياً؟ ولماذا يعمل هذا العلاج تحديداً؟)",\n'
        '      "core_explanation_points": ["نقاط علمية دقيقة ومتسلسلة"],\n'
        '      "unpacked_shorthand": [\n'
        '        {"raw_item": "...", "plain_explanation": "تفكيك علمي موجز لماذا وكيف للعناصر المختزلة غير البديهية فقط"}\n'
        '      ],\n'
        '      "orphan_term_hints": [\n'
        '        {"term": "...", "quick_hint": "لمحة وظيفية سريعة 5-10 كلمات للمصطلح المذكور اسمه فقط دون شرح"}\n'
        '      ],\n'
        '      "clinical_safety_gate": "بوابة سلامة أو Red Flag إن وُجدت فعلياً"\n'
        '    }\n'
        '  ],\n'
        '  "english_terms_to_keep": ["قائمة المصطلحات الطبية والتشريحية والأمراض التي تبقى بالإنجليزية القياسية"],\n'
        '  "key_concepts_covered": ["قائمة المفاهيم المغطاة لتحديث الـ ledger"]\n'
        '}\n\n'
        f"=== Source Material Excerpt ===\n{seg.get('source_excerpt', '')}"
    )

    arch_cfg = STAGE_MODEL_CONFIG["architect"]
    used_model = model_name
    for attempt in range(2):
        try:
            prompt_to_send = user_prompt if attempt == 0 else (
                user_prompt
                + "\n\nIMPORTANT: Previous output was not valid JSON with non-empty `ordered_sections`. "
                "Return ONLY valid JSON matching the exact schema above."
            )
            raw, used_model = _call_gemini_with_model_info(
                api_key=api_key,
                model_name=model_name,
                prompt=prompt_to_send,
                system_instruction=system_instruction,
                json_mode=True,
                max_retries=2 if attempt == 0 else 1,
                temperature=float(arch_cfg["temperature"]),
                timeout_seconds=int(arch_cfg["timeout_seconds"]),
                http_retry_attempts=int(arch_cfg["http_retry_attempts"]),
                thinking_level=arch_cfg.get("thinking_level"),
            )
            parsed = _parse_and_validate_blueprint(raw)
            if parsed is not None:
                return parsed, used_model
            logger.warning("Architect blueprint JSON invalid on attempt %d (model=%s).", attempt + 1, used_model)
        except Exception as exc:
            logger.warning("Architect blueprint call failed on attempt %d: %s", attempt + 1, exc)
            if attempt == 1:
                break

    logger.warning("Falling back to deterministic medical blueprint for segment %s.", seg.get("segment_id", ""))
    return _build_fallback_blueprint(seg), used_model


def render_egyptian_lecture(
    blueprint: dict[str, Any],
    seg_meta: dict[str, Any],
    target_words: int,
    previous_tail: str,
    epistemic_mode: str,
    api_key: str,
    model_name: str = FULL_FLASH_MODELS[0],
) -> tuple[str, str, int]:
    """Stage 2 (Egyptian Orator): render a solved medical blueprint into warm, natural Egyptian spoken prose."""
    mode = normalize_epistemic_mode(epistemic_mode)
    cognitive_role = str(seg_meta.get("cognitive_role") or "").strip()
    system_instruction = _build_orator_system_instruction(mode, cognitive_role=cognitive_role)
    orator_system_chars = len(system_instruction)

    seg_index = int(seg_meta.get("seg_index", 0) or 0)
    is_first = seg_index == 0 and not (previous_tail or "").strip()
    if is_first:
        continuity_block = (
            "هذه بداية المحاضرة: افتتح بتمهيد علمي وسريري رصين يضع الإطار الفسيولوجي للموضوع مباشرةً بهدوء ووضوح "
            "(ممنوع البدء بتشبيهات يومية مصطنعة أو مقدمات فصحى جامدة)."
        )
    else:
        continuity_block = (
            "استكمل المحاضرة ككيان واحد متصل (يُمنع تماماً إعادة السلام أو الترحيب أو نسخ آخر جملة سابقة؛ "
            "التقط الفكرة وانطلق مباشرة في الجديد، وممنوع ذكر أي إشارة لمقاطع أو أجزاء):\n"
            f"آخر سياق سابق (للاستمرارية فقط دون تكراره): {(previous_tail or '').strip()}"
        )

    assigned_headings = [str(h).strip() for h in (seg_meta.get("assigned_headings") or []) if str(h).strip()]
    headings_line = f"العناوين الحصرية بالترتيب: {' ← '.join(assigned_headings)}\n" if assigned_headings else ""

    clean_bp = {k: v for k, v in blueprint.items() if not str(k).startswith("_")}
    blueprint_json = json.dumps(clean_bp, ensure_ascii=False, indent=2)
    user_prompt = (
        f"## عنوان المحاضرة: {seg_meta.get('lecture_title', '')} | التخصص: {seg_meta.get('medical_subject', 'طب بشري')}\n"
        f"## الجزء الحالي: {seg_meta.get('title', '')}\n"
        f"{headings_line}"
        f"## الاستمرارية:\n{continuity_block}\n"
        f"## الطول المستهدف للشرح المنطوق: حوالي {int(target_words or 900)} كلمة متدفقة.\n"
        "## تعليمات الإلقاء الصارمة:\n"
        "- ابدأ بتمهيد علمي منطقي مباشر يضع إطار الموضوع الفسيولوجي والسريري بهدوء (ممنوع تماماً التشبيهات اليومية الساذجة مثل السيارة/المحرك/المصنع، وممنوع كلمات «حكاية / قصة / رحلة»).\n"
        "- أعطِ الأولوية القصوى والمساحة الأكبر لتفكيك وشرح `pathophysiology_mechanism` والروابط السببية بعمق وهدوء، مع تغطية جميع أقسام `ordered_sections` بالترتيب الحرفي الموجود في الخريطة دون إسقاط، ودمج `classification_rationales` و`unpacked_shorthand` و`orphan_term_hints` بسلاسة دون عجلة أو تكديس قوائم.\n"
        "- التزم التزاماً تاماً بالمصطلحات الطبية والتشريحية وأسماء الأمراض بالإنجليزية القياسية (`Strict English Medical & Anatomical Terminology`) مثل `Squint`, `Comitant Squint`, `Esotropia`, `Exotropia`, `Prognosis`, `Management` — وممنوع تماماً كتابة أو نطق أي تعريب مثل «حول / الحول / حول إنسي / حول وحشي / الحول المتزامن / الإنذار».\n"
        "- أخرج نثراً منطوقاً متصلاً فقط جاهزاً للقراءة الصوتية مباشرةً (بدون Markdown، بدون قوائم، بدون لغة قارئ السلايدات، بدون «يا دكاترة»، وبدون جمل ختامية تستبق ما سيأتي `No Cliffhangers`).\n\n"
        f"## الخريطة العلمية المحلولة (Medical Blueprint JSON):\n{blueprint_json}\n\n"
        "أخرج الشرح المنطوق الصافي فقط داخل الوسم:\n"
        "<fouda_lecture>...</fouda_lecture>"
    )

    orator_cfg = STAGE_MODEL_CONFIG["orator"]
    raw_output, orator_model = _call_gemini_with_model_info(
        api_key=api_key,
        model_name=model_name,
        prompt=user_prompt,
        system_instruction=system_instruction,
        json_mode=False,
        max_retries=2,
        temperature=float(orator_cfg["temperature"]),
        timeout_seconds=int(orator_cfg["timeout_seconds"]),
        http_retry_attempts=int(orator_cfg["http_retry_attempts"]),
        thinking_level=orator_cfg.get("thinking_level"),
    )
    return raw_output, orator_model, orator_system_chars


def _generate_segment_v5_unified(
    plan: dict[str, Any],
    seg_index: int,
    previous_tail: str,
    api_key: str,
    model_name: str = FULL_FLASH_MODELS[0],
    ledger: dict[str, list[str]] | None = None,
    enable_grounding_audit: bool = True,
    quality_tier: str | None = None,
    enable_medical_fact_check: bool | None = None,
) -> dict[str, Any]:
    """Generate a segment via the v5/v6 Unified Clinical Educator (Depth-Aware Two-Layer Grounding + High Thinking)."""
    seg = plan["segments"][seg_index]
    epistemic_mode = normalize_epistemic_mode(seg.get("epistemic_mode"))
    assigned_headings = [str(h).strip() for h in (seg.get("assigned_headings") or []) if str(h).strip()]
    ledger_state = ledger or init_concept_ledger()

    depth_key = str(plan.get("depth_key") or "standard").strip()
    if depth_key not in DEPTH_PRESETS:
        depth_key = "standard"
    preset = DEPTH_PRESETS[depth_key]
    grounding_mode = str(plan.get("grounding_mode") or preset["grounding_mode"])
    stage_cfg = STAGE_MODEL_CONFIG.get(f"educator_{depth_key}", STAGE_MODEL_CONFIG["educator_standard"])
    thinking_level = str(stage_cfg.get("thinking_level") or preset.get("thinking_level") or "MEDIUM")
    tier = resolve_quality_tier(quality_tier)

    # In deep mode, preserve default PRO_MODELS routing; in production_frontier, allow Frontier provider override
    educator_target_model = model_name
    if depth_key == "deep" and preset.get("prefer_pro") and model_name in FULL_FLASH_MODELS:
        educator_target_model = PRO_MODELS[0]
    if tier == "production_frontier":
        educator_target_model = resolve_production_model(
            f"educator_{depth_key}", educator_target_model, quality_tier=tier
        )

    system_instruction = _build_v5_educator_system_instruction(depth_key, epistemic_mode)
    educator_system_chars = len(system_instruction)

    is_first = seg_index == 0 and not (previous_tail or "").strip()
    if is_first:
        continuity_block = (
            "هذه بداية المحاضرة: افتتح مباشرةً بسؤال سريري أو معضلة فسيولوجية تشد انتباه طالب الطب وتضع الإطار العلمي للموضوع."
        )
    else:
        continuity_block = (
            "استكمل المحاضرة ككيان واحد متصل (لا تُعِد السلام أو الترحيب ولا تكرر ما سبق شرحه؛ التقط الفكرة وانطلق في الجديد فقط):\n"
            f"آخر سياق سابق (للاستمرارية فقط): {(previous_tail or '').strip()}"
        )

    covered = list(ledger_state.get("covered_concepts", []))
    covered_block = (
        f"مفاهيم شُرحت بالفعل في الأجزاء السابقة (لا تُعِد تأسيسها من الصفر): {', '.join(covered)}\n"
        if covered
        else ""
    )
    headings_line = f"العناوين الحصرية المطلوب تغطيتها بهذا الجزء بالترتيب الدقيق (لا تكرر عناوين أجزاء أخرى): {' ← '.join(assigned_headings)}\n" if assigned_headings else ""

    if grounding_mode == "two_layer_reference":
        depth_contract = (
            "## العقد العلمي لهذا الجزء: الوضع العميق والمفصّل (`deep — Two-Layer Reference Mastery`)\n"
            "1. **الطبقة الأولى (مرسى ملف الطالب — ملزِم 100%):** غطِّ كل عنوان وصفّ جدول ورقم وجرعة وتصنيف وقاعدة مختزلة في النص المصدري أدناه دون إسقاط ودون أي تناقض معها.\n"
            "2. **الطبقة الثانية (التأسيس المرجعي العميق — مطلوب صراحةً):** لا تكتفِ بقراءة أو إعادة صياغة الملزمة المختزلة! "
            "استدعِ الفسيولوجيا والتشريح والباثوفسيولوجيا المرجعية الحقيقية لهذا التخصص (بمستوى المراجع الطبية المعتمدة) لتأسيس الفكرة من جذورها: "
            "اشرح الآلية الدقيقة وراء كل مرض وعرض ومضاعفة، وفسّر *لماذا* توجد الفروق في كل صف من الجدول، و*كيف* يعمل كل علاج على مستوى الأنسجة أو المستقبلات أو الميكانيكا — ثم اربط كل ذلك مباشرةً بنقاط وعناوين الملزمة."
        )
    elif grounding_mode == "strict_source":
        depth_contract = (
            "## العقد العلمي لهذا الجزء: مراجعة مركزة (`quick`)\n"
            "التزم بحدود الملف مباشرةً؛ قدّم المفاتيح السببية الأساسية والفروق الحاسمة بإيجاز ذكي وواضح دون استطراد."
        )
    else:
        depth_contract = (
            "## العقد العلمي لهذا الجزء: الوضع القياسي عالقد (`standard — Exam-Anchored Clarity`)\n"
            "التزم بحدود ملف الطالب مباشرةً دون استطراد مطوّل من خارج المنهج؛ اشرح كل عنوان وجدول وقاعدة مختزلة بوضوح ومنطق سببي محكم "
            "بحيث يفهم الطالب المعلومة ويربط أجزاءها بسهولة."
        )

    prereq = str(seg.get("prerequisite_note") or "").strip()
    prereq_line = f"الأساس الفسيولوجي/التشريحي التمهيدي المقترح: {prereq}\n" if prereq else ""
    target_words = int(seg.get("target_words", preset["words_per_seg"]))

    user_prompt = (
        f"## المحاضرة: {plan.get('lecture_title', '')} | التخصص: {plan.get('medical_subject', 'Medicine')}\n"
        f"## الجزء الحالي: {seg.get('title', '')} (`{epistemic_mode}`)\n"
        f"{headings_line}"
        f"{prereq_line}"
        f"{covered_block}"
        f"## الاستمرارية:\n{continuity_block}\n\n"
        f"{depth_contract}\n\n"
        f"## الطول المستهدف للشرح المنطوق: حوالي {target_words} كلمة متدفقة (بلا حشو وبلا اختصار مخل).\n"
        "## قواعد صارمة للحدود والترتيب:\n"
        "- التزم بترتيب عناوين ونقاط النص المصدري أدناه حرفياً دون إسقاط أي عنصر فرعي.\n"
        "- أي تأسيس فسيولوجي أو معلومات مرجعية إضافية تُدمَج *أثناء* شرح العنوان الخاص بها مباشرةً؛ ويُمنع تماماً فتح فقرات إضافية أو إعادة شرح أي موضوع بعد انتهاء آخر عنوان في النص المصدري، كما يُمنع استباق أي موضوع غير موجود أدناه أو إطلاق وعود بأجزاء قادمة.\n"
        "## التنسيق المطلوب:\n"
        "- اكتب تفكيراً تربوياً موجزاً بصوت الأستاذ داخل `<pedagogical_thinking>...</pedagogical_thinking>`.\n"
        "- ثم اكتب الشرح المنطوق المتصل الصافي داخل `<fouda_lecture>...</fouda_lecture>` (نثر متصل جاهز للصوت بدون Markdown أو قوائم أو لغة قارئ سلايدات، مع إبقاء المصطلحات الطبية بالإنجليزية القياسية).\n"
        '- ثم أضف في النهاية `<segment_ledger>{"covered_concepts": ["..."], "used_analogies": []}</segment_ledger>`.\n\n'
        f"=== النص المصدري للجزء (من ملف الطالب) ===\n{seg.get('source_excerpt', '')}"
    )

    raw, used_model = _call_gemini_with_model_info(
        api_key=api_key,
        model_name=educator_target_model,
        prompt=user_prompt,
        system_instruction=system_instruction,
        json_mode=False,
        max_retries=2,
        temperature=float(stage_cfg["temperature"]),
        timeout_seconds=int(stage_cfg["timeout_seconds"]),
        http_retry_attempts=int(stage_cfg["http_retry_attempts"]),
        thinking_level=thinking_level,
    )

    thinking, lecture = extract_spoken_lecture(raw)
    lecture = sanitize_and_complete_lecture(
        lecture,
        api_key=api_key,
        model_name=used_model,
        complete_if_truncated=True,
    )

    if enable_grounding_audit:
        audit_pref = used_model if used_model in FULL_FLASH_MODELS else FULL_FLASH_MODELS[0]
        lecture, grounding_audit = audit_grounding_and_abbreviations(
            lecture,
            seg.get("source_excerpt", ""),
            api_key,
            preferred_model=audit_pref,
            grounding_mode=grounding_mode,
        )
    else:
        grounding_audit = {
            "ran": False,
            "status": "skipped",
            "changed": False,
            "model": "",
            "patches_applied": 0,
        }

    run_fact_check = (
        enable_medical_fact_check
        if enable_medical_fact_check is not None
        else bool(QUALITY_TIERS[tier]["enable_medical_fact_check_default"])
    )
    if run_fact_check:
        fc_pref = used_model if used_model in FULL_FLASH_MODELS else FULL_FLASH_MODELS[0]
        lecture, medical_fact_check = verify_medical_accuracy(
            lecture,
            seg.get("source_excerpt", ""),
            api_key,
            preferred_model=fc_pref,
            quality_tier=tier,
        )
    else:
        medical_fact_check = {
            "ran": False,
            "status": "skipped",
            "changed": False,
            "model": "",
            "patches_applied": 0,
            "issues_found": [],
        }

    orator_val = validate_orator_stage(lecture, {}, target_words)
    if orator_val["status"] in ("warn", "fail"):
        logger.warning(
            "Educator stage validation %s (%s): %s",
            orator_val["status"].upper(),
            seg.get("segment_id", ""),
            "; ".join(orator_val["issues"]),
        )

    ledger_delta = _extract_segment_ledger(raw, seg["title"])
    return {
        "segment_id": seg["segment_id"],
        "title": seg["title"],
        "archetypes": seg.get("archetypes", []),
        "assigned_headings": assigned_headings,
        "epistemic_mode": epistemic_mode,
        "depth_key": depth_key,
        "grounding_mode": grounding_mode,
        "quality_tier": tier,
        "ip_clean": True,
        "thinking_level": thinking_level,
        "grounding_audit": grounding_audit,
        "medical_fact_check": medical_fact_check,
        "thinking": thinking,
        "lecture": lecture,
        "word_count": len(lecture.split()),
        "model_used": used_model,
        "ledger_delta": ledger_delta,
        "raw_output": raw,
        "pipeline_version": "v5.0",
        "educator_system_chars": educator_system_chars,
        "stage_validations": {
            "orator": orator_val,
        },
    }


def generate_segment(
    plan: dict[str, Any],
    seg_index: int,
    previous_tail: str,
    api_key: str,
    model_name: str = FULL_FLASH_MODELS[0],
    ledger: dict[str, list[str]] | None = None,
    enable_grounding_audit: bool = True,
    pipeline_mode: str = "v5_unified",
    quality_tier: str | None = None,
    enable_medical_fact_check: bool | None = None,
) -> dict[str, Any]:
    """Generate a lecture segment (default: v5/v6 Unified Clinical Educator; optional: v4_decoupled)."""
    if pipeline_mode != "v4_decoupled":
        return _generate_segment_v5_unified(
            plan=plan,
            seg_index=seg_index,
            previous_tail=previous_tail,
            api_key=api_key,
            model_name=model_name,
            ledger=ledger,
            enable_grounding_audit=enable_grounding_audit,
            quality_tier=quality_tier,
            enable_medical_fact_check=enable_medical_fact_check,
        )

    seg = plan["segments"][seg_index]
    epistemic_mode = normalize_epistemic_mode(seg.get("epistemic_mode"))
    assigned_headings = [str(h).strip() for h in (seg.get("assigned_headings") or []) if str(h).strip()]
    ledger_state = ledger or init_concept_ledger()

    # Stage 1: Medical Architect (pure scientific structure & grounding)
    blueprint, architect_model = build_medical_blueprint(
        seg=seg,
        plan=plan,
        epistemic_mode=epistemic_mode,
        ledger=ledger_state,
        api_key=api_key,
        model_name=model_name,
    )
    bp_val = validate_blueprint_stage(blueprint, assigned_headings)
    if bp_val["status"] in ("warn", "fail"):
        logger.warning(
            "Blueprint stage validation %s (%s): %s",
            bp_val["status"].upper(),
            seg.get("segment_id", ""),
            "; ".join(bp_val["issues"]),
        )

    # Stage 2: Egyptian Orator (lean style card + 2 golden voice snippets)
    seg_meta = {
        **seg,
        "seg_index": seg_index,
        "lecture_title": plan.get("lecture_title", ""),
        "medical_subject": plan.get("medical_subject", "طب بشري"),
        "assigned_headings": assigned_headings,
    }
    raw, orator_model, orator_system_chars = render_egyptian_lecture(
        blueprint=blueprint,
        seg_meta=seg_meta,
        target_words=int(seg.get("target_words", 900)),
        previous_tail=previous_tail,
        epistemic_mode=epistemic_mode,
        api_key=api_key,
        model_name=model_name,
    )

    thinking_raw, lecture = extract_spoken_lecture(raw)
    thinking = thinking_raw or json.dumps(blueprint, ensure_ascii=False, indent=2)
    lecture = sanitize_and_complete_lecture(
        lecture,
        api_key=api_key,
        model_name=orator_model,
        complete_if_truncated=True,
    )

    # Stage 3: Surgical JSON Patcher (factual grounding, abbreviations, calques)
    if enable_grounding_audit:
        lecture, grounding_audit = audit_grounding_and_abbreviations(
            lecture,
            seg.get("source_excerpt", ""),
            api_key,
            preferred_model=orator_model,
        )
    else:
        grounding_audit = {
            "ran": False,
            "status": "skipped",
            "changed": False,
            "model": "",
            "patches_applied": 0,
        }

    orator_val = validate_orator_stage(
        lecture,
        blueprint,
        int(seg.get("target_words", 900)),
    )
    if orator_val["status"] in ("warn", "fail"):
        logger.warning(
            "Orator stage validation %s (%s): %s",
            orator_val["status"].upper(),
            seg.get("segment_id", ""),
            "; ".join(orator_val["issues"]),
        )

    # Build rolling ledger delta from both blueprint & optional raw tag
    raw_delta = _extract_segment_ledger(raw, seg["title"])
    covered_concepts: list[str] = []
    for c in [*(blueprint.get("key_concepts_covered") or []), *raw_delta.get("covered_concepts", [])]:
        cs = str(c).strip()
        if cs and cs not in covered_concepts:
            covered_concepts.append(cs)
    used_analogies: list[str] = list(raw_delta.get("used_analogies", []))
    ledger_delta = {
        "covered_concepts": covered_concepts[:8],
        "used_analogies": used_analogies[:5],
    }

    return {
        "segment_id": seg["segment_id"],
        "title": seg["title"],
        "archetypes": seg.get("archetypes", []),
        "assigned_headings": assigned_headings,
        "epistemic_mode": epistemic_mode,
        "grounding_audit": grounding_audit,
        "thinking": thinking,
        "lecture": lecture,
        "word_count": len(lecture.split()),
        "model_used": orator_model,
        "ledger_delta": ledger_delta,
        "raw_output": raw,
        "pipeline_version": "v4.0",
        "architect_blueprint": blueprint,
        "architect_model_used": architect_model,
        "orator_model_used": orator_model,
        "orator_system_chars": orator_system_chars,
        "stage_validations": {
            "blueprint": bp_val,
            "orator": orator_val,
        },
    }


def make_lecture_id(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9\u0600-\u06FF]+", "_", title).strip("_")[:40]
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{slug or 'lecture'}"


def save_lecture_plan(lecture_id: str, plan: dict[str, Any]) -> Path:
    ldir = LECTURES_DIR / lecture_id
    ldir.mkdir(parents=True, exist_ok=True)
    p = ldir / "plan.json"
    p.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def save_segment_result(lecture_id: str, seg_result: dict[str, Any]) -> Path:
    sdir = LECTURES_DIR / lecture_id / "segments"
    sdir.mkdir(parents=True, exist_ok=True)
    p = sdir / f"{seg_result['segment_id']}.json"
    p.write_text(json.dumps(seg_result, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def load_lecture_bundle(lecture_id: str) -> dict[str, Any]:
    ldir = LECTURES_DIR / lecture_id
    plan = json.loads((ldir / "plan.json").read_text(encoding="utf-8"))
    segs_dir = ldir / "segments"
    audio_dir = ldir / "audio"
    segments: list[dict[str, Any]] = []
    if segs_dir.exists():
        for sp in sorted(segs_dir.glob("seg_*.json")):
            sd = json.loads(sp.read_text(encoding="utf-8"))
            mp3 = audio_dir / f"{sd['segment_id']}.mp3"
            sd["audio_path"] = str(mp3) if mp3.exists() else None
            segments.append(sd)
    full_mp3 = ldir / "full_lecture.mp3"
    return {
        "lecture_id": lecture_id,
        "dir": ldir,
        "plan": plan,
        "segments": segments,
        "full_audio_path": str(full_mp3) if full_mp3.exists() else None,
    }


def list_saved_lectures() -> list[dict[str, Any]]:
    if not LECTURES_DIR.exists():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(LECTURES_DIR.iterdir(), reverse=True):
        if d.is_dir() and (d / "plan.json").exists():
            try:
                plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
                n_segs = len(list((d / "segments").glob("seg_*.json"))) if (d / "segments").exists() else 0
                has_full_mp3 = (d / "full_lecture.mp3").exists()
                out.append(
                    {
                        "lecture_id": d.name,
                        "title": plan.get("lecture_title", d.name),
                        "segments_done": n_segs,
                        "segments_total": len(plan.get("segments", [])),
                        "has_full_audio": has_full_mp3,
                    }
                )
            except Exception:
                continue
    return out


def import_demo_alpha_blockers_lecture() -> str:
    """Import the verified 4.4/5 Alpha Blockers holdout explanation as an instant zero-API-key audio demo."""
    lecture_id = "demo_alpha_blockers_fouda_4_4"
    ldir = LECTURES_DIR / lecture_id
    if (ldir / "plan.json").exists() and len(list((ldir / "segments").glob("seg_*.json"))) >= 6:
        return lecture_id

    topics = {}
    if HOLDOUT_INPUTS_PATH.exists():
        for item in json.loads(HOLDOUT_INPUTS_PATH.read_text(encoding="utf-8")).get("inputs", []):
            topics[item["input_id"]] = item["topic"]

    gem_files = sorted(DEMO_GEM_DIR.glob("gem_holdout_alpha_*_slides.md"))
    if not gem_files:
        raise FileNotFoundError(f"Demo Gem files not found under {DEMO_GEM_DIR}")

    plan_segments = []
    for idx, gf in enumerate(gem_files, 1):
        seg_id = f"seg_{idx:02d}"
        iid = gf.stem.replace("gem_", "").replace("_slides", "")
        topic = topics.get(iid, f"Alpha Blockers Part {idx}")
        raw_txt = gf.read_text(encoding="utf-8")
        thinking, lecture = extract_spoken_lecture(raw_txt)
        plan_segments.append(
            {
                "segment_id": seg_id,
                "title": topic,
                "prerequisite_note": "محاضرة تجريبية جاهزة (تقييم 4.4/5 ضد محاضرة د. فودة الحقيقية)",
                "page_start": idx,
                "page_end": idx,
                "source_excerpt": "",
                "target_words": len(lecture.split()),
            }
        )
        save_segment_result(
            lecture_id,
            {
                "segment_id": seg_id,
                "title": topic,
                "thinking": thinking,
                "lecture": lecture,
                "word_count": len(lecture.split()),
                "raw_output": raw_txt,
            },
        )

    plan = {
        "lecture_title": "Alpha Adrenergic Blockers (محاضرة تجريبية جاهزة — تقييم 4.4/5)",
        "overview": "محاضرة كاملة مولّدة بأسلوب أ.د. عبد المتعال فودة على شابتر Alpha Blockers بدون الحاجة لمفتاح API لتجربة الصوت والمشغل فوراً.",
        "depth_key": "standard",
        "depth_label": DEPTH_PRESETS["standard"]["label"],
        "source_pdf_title": "Chapter 02 — Alpha Adrenergic Blockers",
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "segments": plan_segments,
    }
    save_lecture_plan(lecture_id, plan)
    return lecture_id
