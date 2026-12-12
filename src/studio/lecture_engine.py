from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
import time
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
GEM_PACK_DIR = REPO_ROOT / "data" / "pilot_ch02" / "gemini_gem_pack"
LECTURES_DIR = REPO_ROOT / "data" / "lectures"
DEMO_GEM_DIR = REPO_ROOT / "data" / "pilot_ch02" / "candidates" / "gem"
HOLDOUT_INPUTS_PATH = REPO_ROOT / "data" / "pilot_ch02" / "dataset" / "holdout_inputs.json"

FULL_FLASH_MODELS = ("gemini-3-flash-preview", "gemini-flash-latest", "gemini-3.5-flash")
LITE_MODEL = "gemini-flash-lite-latest"

STAGE_MODEL_CONFIG: dict[str, dict[str, Any]] = {
    "planner": {
        "temperature": 0.2,
        "timeout_seconds": 75,
        "http_retry_attempts": 2,
        "thinking_level": "LOW",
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
        "label": "مراجعة مركزة (~20-30 دقيقة)",
        "min_segments": 3,
        "max_segments": 4,
        "words_per_seg": 650,
    },
    "standard": {
        "label": "محاضرة قياسية متعمقة (~60 دقيقة)",
        "min_segments": 5,
        "max_segments": 8,
        "words_per_seg": 900,
    },
    "deep": {
        "label": "شرح تفصيلي كامل بالساعات (2+ ساعة)",
        "min_segments": 10,
        "max_segments": 16,
        "words_per_seg": 1100,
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
) -> tuple[str, dict[str, Any]]:
    """Apply surgical JSON patches for factual errors, ambiguous abbreviations, and literal calques while preserving Egyptian flow."""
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
    audit_prompt = (
        "أنت مدقق علمي ولغوي جراحي. راجع نص المحاضرة أدناه مقارنةً بالنص المصدري، "
        "وأرجع **JSON فقط** بالهيكل التالي دون إعادة كتابة النص أو تغيير أسلوب الأستاذ المصري أو عاميته الدافئة:\n"
        '{"patches": [{"find": "النص الحرفي الدقيق الموجود داخل المحاضرة", "replace": "التصحيح الدقيق فقط", "reason": "factual|abbrev|calque"}]}\n'
        'وإذا لم توجد أخطاء تستحق التدخل أرجع فقط: {"patches": []}\n\n'
        "يُسمح لك بإصدار باتش فقط في الحالات الثلاث التالية (وممنوع تماماً المساس بصياغة الجمل السليمة):\n"
        "1. `factual`: تصحيح خطأ علمي أو رقمي صريح يناقض `source_excerpt`.\n"
        "2. `abbrev`: فك اختصار إكلينيكي ملتبس للنطق حسب السياق (`MS` -> `Mitral Stenosis` أو `Multiple Sclerosis`, `PE` -> `Pulmonary Embolism`, `IV` -> `intravenous`, `PO` -> `oral`, `q8h` -> `every 8 hours`, `CN VII` -> `Cranial Nerve seven`) مع إبقاء `ECG`, `MRI`, `DNA`, `ATP`, `pH` كما هي.\n"
        "3. `calque`: استبدال أي تعريب أو ترجمة عربية حرفية متسرّبة لمصطلح طبي أو تشريحي أو مرضي بالمصطلح الإنجليزي القياسي المقابل له فوراً "
        "(مثل: «الحول الإنسي» أو «حول إنسي» -> `Esotropia`, «الحول الوحشي» أو «حول وحشي» -> `Exotropia`, "
        "«الحول المتزامن» أو «حول متزامن» -> `Comitant Squint`, «الحول الشللي» أو «حول شللي» -> `Paralytic Squint`, "
        "«الحول» -> `Squint`, «الإنذار» -> `Prognosis`, «التدبير السريري» -> `Management`).\n\n"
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

    candidate = original
    patches_applied = 0
    for patch in parsed["patches"][:15]:
        if not isinstance(patch, dict):
            continue
        find_txt = str(patch.get("find") or "")
        repl_txt = str(patch.get("replace") or "")
        if not find_txt or find_txt == repl_txt:
            continue
        if find_txt in candidate:
            candidate = candidate.replace(find_txt, repl_txt, 1)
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


def compute_dynamic_segment_bounds(
    num_pages: int,
    total_words: int,
    depth: str,
    visual_pages_count: int = 0,
) -> tuple[int, int]:
    """Compute realistic (min_segments, max_segments) from PDF size, effective content, and depth."""
    n_pages = max(1, int(num_pages or 1))
    raw_words = max(0, int(total_words or 0))
    vis_cnt = max(0, int(visual_pages_count or 0))
    depth_key = depth if depth in DEPTH_PRESETS else "standard"
    preset = DEPTH_PRESETS[depth_key]

    eff_words = max(raw_words, vis_cnt * 250) if (vis_cnt > 0 and raw_words < vis_cnt * 120) else raw_words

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
    """Create a domain-agnostic Fouda-style Macro Plan with Vision enrichment and full page coverage."""
    if pdf_source is not None and not pdf_data.get("visuals_enriched") and pdf_data.get("visual_pages"):
        pdf_data = enrich_pdf_visuals_with_vision(
            pdf_data,
            pdf_source,
            api_key=api_key,
            model_name=model_name,
        )

    preset = DEPTH_PRESETS[depth_key]
    ped = load_pedagogy_knowledge()
    pdf_excerpt = _build_planner_input(pdf_data, max_chars=120000)
    min_segs, max_segs = compute_dynamic_segment_bounds(
        pdf_data.get("total_pages", 1),
        pdf_data.get("total_words", 0),
        depth_key,
        len(pdf_data.get("visual_pages", [])),
    )

    prompt = (
        "أنت أستاذ طب جامعي خبير تتبع المنهجية الاستنباطية لأ.د. عبد المتعال فودة في شرح أي مادة طبية "
        "(باطنة، جراحة، فسيولوجي، باثولوجي، تشريح، ميكروبيولوجي، فارماكولوجي، أو تفكير إكلينيكي).\n"
        f"عنوان الملف: {pdf_data['title']} (إجمالي الصفحات: {pdf_data['total_pages']}، الكلمات: {pdf_data['total_words']}).\n"
        f"مستوى العمق المطلوب: {preset['label']} "
        f"(قسّم المحاضرة إلى عدد مقاطع بين {min_segs} و {max_segs} مقطعاً، "
        f"بمتوسط حوالي {preset['words_per_seg']} كلمة منطوقة لكل مقطع، مع تغطية كل صفحات الملف من 1 حتى {pdf_data['total_pages']} دون إسقاط).\n\n"
        "قواعد التخطيط الصارمة:\n"
        "1. التزم تماماً بموضوع الملف وتخصصه العلمي ولا تقحم أدوية أو فارماكولوجي إذا لم تكن في المحتوى.\n"
        "2. ابدأ بمقطع تأسيسي (الخريطة الكلية + الفرشة الوظيفية/البنيوية/المعرفية) قبل التفاصيل والتصنيفات.\n"
        "3. أعد ترتيب النقاط المبعثرة في قصة سببية متصلة من البداية للنهاية.\n"
        "4. صنّف كل مقطع باختيار نمط أو نمطين فقط من الأنماط المعرفية السبعة التالية في حقل `archetypes`:\n"
        "   - `pathway_cascade` (مسارات وتفاعلات متسلسلة)\n"
        "   - `homeostatic_axis` (محاور توازن وتغذية راجعة)\n"
        "   - `comparative_classification` (مقارنات وتصنيفات كبرى)\n"
        "   - `disease_to_management` (من السبب للأعراض والتشخيص والعلاج)\n"
        "   - `quantitative_cutoff` (أرقام ومعايير ومنحنيات)\n"
        "   - `spatial_anatomical` (مخططات وبنية مكانية وتشريحية)\n"
        "   - `clinical_reasoning_case` (استدلال سريري وحالات تطبيقية)\n"
        "5. طبّق ميزانية التوسع غير المتكافئ (`Asymmetric Cognitive Budget`) بتحديد `cognitive_role` و`target_words` لكل مقطع:\n"
        f"   - `bottleneck_foundation`: لمفتتح الباب أو عنق الزجاجة التأسيسي (`target_words` من {int(preset['words_per_seg'] * 1.3)} إلى {int(preset['words_per_seg'] * 1.5)} كلمة).\n"
        f"   - `core_deduction`: للشرح الاستنتاجي وتفكيك الآليات والمقارنات (`target_words` قريب من {preset['words_per_seg']} كلمة).\n"
        f"   - `compressed_trivia`: للفروع الثانوية أو القوائم الروتينية المضغوطة (`target_words` من {int(preset['words_per_seg'] * 0.55)} إلى {int(preset['words_per_seg'] * 0.7)} كلمة).\n"
        "6. حدّد لكل مقطع الحقل `epistemic_mode` من الأوضاع المعرفية الأربعة التالية:\n"
        "   - `mechanistic_deductive`: للفيسيولوجي والفارما والباثوفسيولوجي (يُفعّل المحركات السبعة والتسلسل السداسي الكامل).\n"
        "   - `spatial_morphological`: للأناتومي والهستوباثولوجي والأشعة (خريطة علاقات مكانية وطبقات ومعالم تشريحية وربط إكلينيكي بدون اختلاق قوانين فيزيائية).\n"
        "   - `clinical_algorithmic`: للباطنة والجراحة والأطفال (التفكير الاحتمالي، `Red Flags`، الفحص الأولي مقابل المؤكِّد، وتسلسل التدبير).\n"
        "   - `taxonomic_contrastive`: للميكروبيولوجي والتصنيفات والجداول الكثيفة (الفروق الحاسمة `Contrastive Anchoring` بدون حشو إنشائي).\n"
        "   تنبيه: حقول `misconception_to_destroy` و`generative_law` و`paradox_or_safety_gate` اختيارية — اتركها فارغة `\"\"` متى لم تكن نابعة فعلياً من محتوى الشرائح.\n"
        "7. أمانة العناوين والتوزيع الحصري (`Source Heading Fidelity & Anti-Loop Partitioning`):\n"
        "   - ضع في حقل `assigned_headings` قائمة العناوين والعناوين الفرعية الدقيقة كما وردت في الماتيريال بالترتيب نفسه.\n"
        "   - في المحاضرات متعددة المقاطع، وزّع العناوين توزيعاً حصرياً غير متداخل (`mutually exclusive`) دون تكرار عنوان واحد بين مقطعين.\n"
        "8. الالتزام الصارم بالمصطلح الطبي الإنجليزي في العناوين (`Strict English Medical Titles — Zero Arabic Calques`):\n"
        "   - يجب أن يكون عنوان المحاضرة الرئيسي `lecture_title` وعناوين المقاطع `title` مبنية مباشرةً على المصطلح الطبي الإنجليزي القياسي "
        "(مثلاً: `Comitant Squint (Non-Paralytic Strabismus)` وليس `الحول المتزامن: الميكانيكا والتدبير السريري`، وممنوع تماماً تعريب أسماء الأمراض أو الاتجاهات التشريحية في العناوين).\n\n"
        "أعد JSON فقط بهذا الهيكل الدقيق:\n"
        '{\n'
        '  "lecture_title": "العنوان الرئيسي بالمصطلح الطبي الإنجليزي القياسي مباشرةً (مثل Comitant Squint)",\n'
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
        '      "prerequisite_note": "ما الفرشة أو الرابط المنطقي المطلوب تمهيده هنا؟",\n'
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
    for idx, seg in enumerate(plan.get("segments", []), 1):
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
        ps = int(seg.get("page_start") or 1)
        pe = int(seg.get("page_end") or ps)
        full_slice = _gather_pages_excerpt(pdf_data, ps, pe, max_chars=14000)
        focus = str(seg.get("focus_points") or "").strip()
        llm_excerpt = str(seg.get("source_excerpt") or "").strip()
        if full_slice:
            seg["source_excerpt"] = (f"محاور التركيز: {focus}\n\n{full_slice}" if focus else full_slice)
        else:
            seg["source_excerpt"] = llm_excerpt or focus

    plan["depth_key"] = depth_key
    plan["depth_label"] = preset["label"]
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


def generate_segment(
    plan: dict[str, Any],
    seg_index: int,
    previous_tail: str,
    api_key: str,
    model_name: str = FULL_FLASH_MODELS[0],
    ledger: dict[str, list[str]] | None = None,
    enable_grounding_audit: bool = True,
) -> dict[str, Any]:
    """Generate a lecture segment via the v4.0 decoupled pipeline: Medical Architect -> Egyptian Orator -> Surgical Patcher."""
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
