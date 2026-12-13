from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
V6_LEAN_DIR = REPO_ROOT / "data" / "pedagogy" / "v6_lean"
DATA_DIR = REPO_ROOT / "data"

VALID_LENSES = frozenset(
    {
        "mechanistic_deductive",
        "spatial_morphological",
        "clinical_algorithmic",
        "taxonomic_contrastive",
    }
)

_EGYPTIAN_OPENERS = (
    "بص بقى",
    "تخيل معايا",
    "خلي بالك",
    "الفكرة كلها",
    "تعال نفهم",
    "النقطة المهمة",
    "عشان كده",
    "السؤال هنا",
    "بمنتهى البساطة",
    "خلينا نمسك",
    "المفاجأة بقى",
    "ودلوقتي تعال",
    "نركز بقى",
    "التريكة هنا",
    "بس استنى",
)

_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF]", re.UNICODE)
_ARABIC_WORD_RE = re.compile(r"[\u0600-\u06FF]{2,}")

_NON_HOLDOUT_TRANSCRIPT_DIRS = (
    Path("pilot_ch02") / "raw_transcripts",
    Path("phase2_multichapter") / "raw_transcripts",
    Path("phase3_fouda_remaining") / "raw_transcripts",
    Path("phase4_all_arabic") / "raw_transcripts",
)


def _resize_max_edge(img: Image.Image, max_edge: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_edge:
        return img
    scale = max_edge / float(longest)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)


def render_triage_pages_120dpi(
    pdf_path: str | Path,
    out_dir: str | Path,
    max_edge: int = 1280,
) -> list[dict[str, Any]]:
    """Render all PDF pages at 120 DPI JPEG thumbnails for cheap visual triage."""
    src = Path(pdf_path)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(src))
    results: list[dict[str, Any]] = []
    try:
        for idx in range(len(doc)):
            page_num = idx + 1
            page = doc[idx]
            pix = page.get_pixmap(dpi=120)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            img = _resize_max_edge(img, max_edge=max_edge)
            out_file = target / f"page_{page_num:02d}_120dpi.jpg"
            img.save(str(out_file), format="JPEG", quality=80, optimize=True)
            results.append(
                {
                    "page_num": page_num,
                    "path": str(out_file),
                    "width": img.width,
                    "height": img.height,
                    "text_words": len((page.get_text("text") or "").split()),
                    "image_count": len(page.get_images()),
                }
            )
    finally:
        doc.close()
    return results


def render_critical_pages_220dpi(
    pdf_path: str | Path,
    page_nums: list[int],
    out_dir: str | Path,
    max_pages: int = 8,
    max_edge: int = 1800,
) -> dict[int, Path]:
    """Render visually critical pages tightly cropped at 220 DPI (capped at max_pages)."""
    src = Path(pdf_path)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    unique_pages = sorted({int(p) for p in page_nums if int(p) >= 1})[:max_pages]
    rendered: dict[int, Path] = {}
    if not unique_pages:
        return rendered

    doc = pymupdf.open(str(src))
    try:
        for pnum in unique_pages:
            if pnum > len(doc):
                continue
            pix = doc[pnum - 1].get_pixmap(dpi=220)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            # Tight crop white margins with safe 16px padding
            gray = img.convert("L")
            inv = ImageOps.invert(gray).point(lambda v: 255 if v > 12 else 0)
            bbox = inv.getbbox()
            if bbox:
                l, t, r, b = bbox
                pad = 16
                img = img.crop(
                    (
                        max(0, l - pad),
                        max(0, t - pad),
                        min(img.width, r + pad),
                        min(img.height, b + pad),
                    )
                )
            img = _resize_max_edge(img, max_edge=max_edge)
            out_file = target / f"page_{pnum:02d}_220dpi.png"
            img.save(str(out_file), format="PNG", optimize=True)
            rendered[pnum] = out_file
    finally:
        doc.close()
    return rendered


def validate_step0_blueprint(blueprint: dict[str, Any]) -> dict[str, Any]:
    """Validate Step 0 JSON schema, segment heading disjointness, and token budget."""
    issues: list[str] = []
    if not isinstance(blueprint, dict):
        return {"valid": False, "issues": ["Blueprint must be a dict"], "approx_tokens": 0}

    meta = blueprint.get("meta")
    if not isinstance(meta, dict):
        issues.append("Missing 'meta' object")
    else:
        lens = str(meta.get("epistemic_lens") or "").strip()
        if lens not in VALID_LENSES:
            issues.append(f"Invalid meta.epistemic_lens: {lens!r}")
        if not str(meta.get("master_spine") or "").strip():
            issues.append("Missing meta.master_spine")

    for entry in blueprint.get("visual_canvas_map") or []:
        if not isinstance(entry, dict):
            issues.append("Non-dict entry in visual_canvas_map")
            continue
        if entry.get("confidence") not in {"high", "low_blur"}:
            issues.append(f"Invalid confidence in visual_canvas_map: {entry.get('confidence')!r}")

    for comp in blueprint.get("compression_directives") or []:
        if not isinstance(comp, dict) or not isinstance(comp.get("must_name_exam_exceptions"), list):
            issues.append("compression_directives entry missing must_name_exam_exceptions list")

    segments = blueprint.get("segments")
    seen_headings: set[str] = set()
    if not isinstance(segments, list) or not segments:
        issues.append("Missing or empty 'segments' list")
    else:
        for seg in segments:
            if not isinstance(seg, dict) or not seg.get("seg_id"):
                issues.append("Segment missing 'seg_id'")
                continue
            owned = seg.get("owned_headings")
            if not isinstance(owned, list) or not owned:
                issues.append(f"Segment {seg.get('seg_id')} has empty owned_headings")
                continue
            for h in owned:
                norm_h = re.sub(r"\s+", " ", str(h).strip().lower())
                if norm_h in seen_headings:
                    issues.append(f"Duplicate heading across segments: {h!r}")
                seen_headings.add(norm_h)

    raw_json = json.dumps(blueprint, ensure_ascii=False)
    approx_tokens = len(raw_json) // 3
    if approx_tokens > 950:
        issues.append(f"Blueprint exceeds lean budget (~{approx_tokens} tokens > 950)")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "approx_tokens": approx_tokens,
        "segments_count": len(segments) if isinstance(segments, list) else 0,
    }


def extract_used_openers_banlist(
    prior_segments_texts: list[str],
    threshold: int = 2,
) -> list[str]:
    """Return Egyptian transitional openers occurring >= threshold times across prior segments."""
    if not prior_segments_texts:
        return []
    combined = "\n".join(str(t or "") for t in prior_segments_texts)
    banned: list[str] = []
    for phrase in _EGYPTIAN_OPENERS:
        hits = len(re.findall(re.escape(phrase), combined))
        if hits >= threshold:
            banned.append(phrase)
    return banned


def project_brief(
    blueprint: dict[str, Any],
    seg_id: str,
    prior_segments_texts: list[str] | None = None,
) -> dict[str, Any]:
    """Project Step 0 strictly to seg_id, hiding future hooks and forbidden future headings."""
    meta = blueprint.get("meta") or {}
    segments = list(blueprint.get("segments") or [])
    cur_idx = next((i for i, s in enumerate(segments) if s.get("seg_id") == seg_id), -1)
    if cur_idx == -1:
        raise ValueError(f"Segment {seg_id!r} not found in Step 0 blueprint.")

    cur_seg = segments[cur_idx]
    forbidden_future: list[str] = []
    for later in segments[cur_idx + 1 :]:
        forbidden_future.extend(str(h) for h in (later.get("owned_headings") or []))

    visual_canvas: list[dict[str, Any]] = []
    for vc in blueprint.get("visual_canvas_map") or []:
        if vc.get("seg_id") == seg_id:
            item = dict(vc)
            if item.get("confidence") == "low_blur":
                item["blur_guard"] = "LOW_BLUR: forbid citing unverified tiny arrows not corroborated by body text."
            visual_canvas.append(item)

    compression = [
        dict(c) for c in (blueprint.get("compression_directives") or []) if c.get("seg_id") == seg_id
    ]

    hook_directives: list[dict[str, Any]] = []
    for h in blueprint.get("hook_ledger") or []:
        open_s = h.get("open_in_seg")
        pay_s = h.get("payoff_in_seg")
        if open_s == seg_id and pay_s != seg_id:
            hook_directives.append(
                {
                    "hook_id": h.get("hook_id"),
                    "paradox": h.get("paradox"),
                    "instruction": "PLANT HOOK NOW — leave unresolved; payoff is locked to later segment.",
                }
            )
        elif open_s == seg_id and pay_s == seg_id:
            hook_directives.append(
                {
                    "hook_id": h.get("hook_id"),
                    "paradox": h.get("paradox"),
                    "instruction": "PLANT AND RESOLVE HOOK WITHIN THIS SEGMENT.",
                }
            )
        elif pay_s == seg_id and open_s != seg_id:
            hook_directives.append(
                {
                    "hook_id": h.get("hook_id"),
                    "paradox": h.get("paradox"),
                    "instruction": "CLOSE HOOK NOW — explicitly callback the opening paradox and resolve it.",
                }
            )

    brief: dict[str, Any] = {
        "seg_id": seg_id,
        "epistemic_lens": meta.get("epistemic_lens"),
        "master_spine": meta.get("master_spine"),
        "master_spine_rule": "Implicit compass only; explicitly re-reference at most ONCE after seg_01.",
        "pages": cur_seg.get("pages") or [],
        "owned_headings": list(cur_seg.get("owned_headings") or []),
        "stop_before_heading": cur_seg.get("stop_before_heading") or "",
        "forbidden_future_headings": forbidden_future,
        "visual_canvas": visual_canvas,
        "compression_directives": compression,
        "hook_directives": hook_directives,
        "used_openers_banlist": extract_used_openers_banlist(prior_segments_texts or [], threshold=2),
    }
    if cur_idx == 0 and meta.get("opening_anchors"):
        brief["opening_anchors"] = list(meta["opening_anchors"])
    return brief


def load_v6_lean_brain(
    epistemic_lens: str,
    brain_dir: Path | None = None,
    max_bytes: int = 8500,
) -> tuple[str, dict[str, int]]:
    """Load the static <= 7.5 KB v6_lean Brain for the requested epistemic lens."""
    if epistemic_lens not in VALID_LENSES:
        raise ValueError(f"Unsupported epistemic_lens: {epistemic_lens!r}")
    base = brain_dir or V6_LEAN_DIR

    core_txt = (base / "core_laws.md").read_text(encoding="utf-8").strip()
    ops_txt = (base / "universal_operators.md").read_text(encoding="utf-8").strip()
    lenses_data = json.loads((base / "epistemic_lenses.json").read_text(encoding="utf-8"))
    lens_txt = str(lenses_data["lenses"][epistemic_lens]).strip()
    voice_txt = (base / "golden_voice_anchor.md").read_text(encoding="utf-8").strip()

    combined = "\n\n---\n\n".join([core_txt, ops_txt, lens_txt, voice_txt])
    breakdown = {
        "core_laws_bytes": len(core_txt.encode("utf-8")),
        "universal_operators_bytes": len(ops_txt.encode("utf-8")),
        "lens_bytes": len(lens_txt.encode("utf-8")),
        "voice_anchor_bytes": len(voice_txt.encode("utf-8")),
        "total_bytes": len(combined.encode("utf-8")),
    }
    if breakdown["total_bytes"] > max_bytes:
        raise ValueError(
            f"v6_lean Brain exceeds static budget: {breakdown['total_bytes']}B > {max_bytes}B"
        )
    return combined, breakdown


def _normalize_for_ngram(text: str) -> list[str]:
    t = _ARABIC_DIACRITICS_RE.sub("", text or "")
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    t = _PUNCT_RE.sub(" ", t.lower())
    return [w for w in t.split() if w]


def _load_locked_holdout_ids(corpus_root: Path) -> set[str]:
    holdout_ids: set[str] = {"H8rE8wl2Ybw"}
    manifest_path = corpus_root / "pharma_105_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for vid in manifest.get("holdout_ids") or []:
                if vid:
                    holdout_ids.add(str(vid))
        except Exception:
            pass
    return holdout_ids


def _extract_corpus_5grams(corpus_root: Path) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    holdout_ids = _load_locked_holdout_ids(corpus_root)
    for rel in _NON_HOLDOUT_TRANSCRIPT_DIRS:
        assert "holdout" not in str(rel).lower(), "Holdout transcripts are strictly forbidden."
        folder = corpus_root / rel
        if not folder.exists():
            continue
        for jf in sorted(folder.glob("*.json")):
            if jf.stem in holdout_ids:
                continue
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            txt = data.get("full_text") or " ".join(
                str(s.get("text", "")) for s in (data.get("segments") or [])
            )
            words = _normalize_for_ngram(txt)
            for i in range(0, max(0, len(words) - 4)):
                win = words[i : i + 5]
                if sum(1 for w in win if _ARABIC_WORD_RE.search(w)) >= 2:
                    grams.add(tuple(win))
    return grams


def check_5gram_ip_leakage(
    candidate_text: str,
    corpus_root: Path | None = None,
    corpus_5grams: set[tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Verify zero 5-word Arabic/bilingual verbatim overlap against non-holdout Fouda transcripts."""
    c_root = corpus_root or DATA_DIR
    grams = corpus_5grams if corpus_5grams is not None else _extract_corpus_5grams(c_root)
    words = _normalize_for_ngram(candidate_text)
    matches: list[str] = []
    for i in range(0, max(0, len(words) - 4)):
        win = tuple(words[i : i + 5])
        if sum(1 for w in win if _ARABIC_WORD_RE.search(w)) < 2:
            continue
        if win in grams:
            phrase = " ".join(win)
            if phrase not in matches:
                matches.append(phrase)
    return {
        "passed": len(matches) == 0,
        "match_count": len(matches),
        "matches": matches[:15],
        "corpus_5grams_indexed": len(grams),
    }
