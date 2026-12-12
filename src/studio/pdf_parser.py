from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf

DEFAULT_OCR_DPI = 180
HIGH_OCR_DPI = 280
MIN_SCANNED_PAGE_OCR_WORDS = 80

_OVERLAP_GARBLE_RE = re.compile(r"\b\w*([a-zA-Z])\1([a-zA-Z])\2\w*\b")


def _clean_page_text(text: str) -> str:
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not (ln.isdigit() and len(ln) <= 4)]
    return "\n".join(lines).strip()


def _extract_page_rawdict_dedup(page: pymupdf.Page) -> str:
    """Recover clean text on overlapping-box PDFs via character-level y-clustering."""
    pdict = page.get_text("rawdict")
    chars: list[tuple[float, float, float, str]] = []
    for block in pdict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for sp in line.get("spans", []):
                for ch in sp.get("chars", []):
                    c = ch.get("c", "")
                    if not c.strip():
                        continue
                    bbox = ch.get("bbox", (0, 0, 0, 0))
                    y_mid = round((bbox[1] + bbox[3]) / 2.0, 1)
                    chars.append((y_mid, float(bbox[0]), float(bbox[2]), c))

    if not chars:
        return ""

    chars.sort(key=lambda item: (item[0], item[1]))
    clustered_lines: list[list[tuple[float, float, float, str]]] = []
    for ch_item in chars:
        if clustered_lines and abs(ch_item[0] - clustered_lines[-1][0][0]) <= 3.5:
            clustered_lines[-1].append(ch_item)
        else:
            clustered_lines.append([ch_item])

    out_lines: list[str] = []
    for cl in clustered_lines:
        cl.sort(key=lambda item: item[1])
        kept: list[tuple[float, float, float, str]] = []
        for ch_item in cl:
            if kept and kept[-1][3] == ch_item[3] and abs(ch_item[1] - kept[-1][1]) < 1.2:
                continue
            kept.append(ch_item)
        if not kept:
            continue
        pieces: list[str] = []
        prev_x2: float | None = None
        for _, x0, x2, c in kept:
            if prev_x2 is not None:
                gap = x0 - prev_x2
                if gap > 18.0:
                    pieces.append(" | ")
                elif gap > 1.8:
                    pieces.append(" ")
            pieces.append(c)
            prev_x2 = x2
        ln = re.sub(r"\s+", " ", "".join(pieces)).strip()
        if ln and not (ln.isdigit() and len(ln) <= 4):
            out_lines.append(ln)
    return "\n".join(out_lines).strip()


def _looks_garbled_overlap(plain_text: str) -> bool:
    if not plain_text:
        return False
    # Ignore legitimate English double-letter combos like 'successfully' or 'bookkeeper'
    # Only trigger when at least 2 distinct multi-double-letter tokens appear on a page
    matches = _OVERLAP_GARBLE_RE.findall(plain_text)
    return len(matches) >= 2


def _looks_fragmented_layout(plain_text: str) -> bool:
    """Detect column/box-shattered PDF pages where PyMuPDF splits text into tiny stub lines."""
    if not plain_text:
        return False
    lines = [ln.strip() for ln in plain_text.splitlines() if ln.strip()]
    if len(lines) < 12:
        return False
    short_lines = sum(1 for ln in lines if len(ln) <= 12)
    avg_len = sum(len(ln) for ln in lines) / len(lines)
    return (short_lines / len(lines) >= 0.45 and avg_len < 18.0) or avg_len < 12.0


def detect_visual_pages(doc: pymupdf.Document, pages: list[dict[str, Any]]) -> list[int]:
    """Identify pages containing scanned content, meaningful diagrams, flowcharts, or embedded figures."""
    xref_pages: Counter[int] = Counter()
    page_images_meta: list[list[tuple[int, int, int, float]]] = []

    for idx in range(len(doc)):
        page = doc[idx]
        page_area = max(1.0, float(page.rect.width * page.rect.height))
        seen_on_page: set[int] = set()
        metas: list[tuple[int, int, int, float]] = []
        for im in page.get_images(full=True):
            xref = int(im[0])
            w, h = int(im[2]), int(im[3])
            area_frac = 0.0
            try:
                for rect in page.get_image_rects(xref):
                    area_frac = max(area_frac, float(rect.width * rect.height) / page_area)
            except Exception:
                pass
            metas.append((xref, w, h, area_frac))
            if xref not in seen_on_page:
                xref_pages[xref] += 1
                seen_on_page.add(xref)
        page_images_meta.append(metas)

    visual_page_nums: list[int] = []
    for idx, pdata in enumerate(pages):
        page = doc[idx]
        drawings_count = len(page.get_drawings())
        words = pdata["words"]

        significant_imgs = [
            (xref, w, h)
            for xref, w, h, _ in page_images_meta[idx]
            if xref_pages[xref] < 3 and w >= 180 and h >= 140
        ]
        large_unique_img = any(w >= 200 and h >= 150 for _, w, h in significant_imgs)
        has_scanned_img = any(
            (w >= 250 and h >= 250) or area_frac >= 0.20
            for _, w, h, area_frac in page_images_meta[idx]
        )
        is_scanned_page = words < 40 and has_scanned_img
        sparse_visual = words < 55 and (drawings_count >= 20 or len(significant_imgs) > 0)
        dense_vector_diagram = drawings_count >= 90 and words <= 240

        is_visual = bool(is_scanned_page or large_unique_img or sparse_visual or dense_vector_diagram)
        priority = 0
        if is_scanned_page:
            priority += 100
        if large_unique_img:
            priority += 50 + len(significant_imgs) * 15
        if sparse_visual:
            priority += 40
        if dense_vector_diagram:
            priority += min(45, drawings_count // 3)

        pdata["digital_words"] = words
        pdata["is_scanned_page"] = is_scanned_page
        pdata["drawings_count"] = drawings_count
        pdata["unique_images_count"] = len(significant_imgs)
        pdata["has_visual_diagram"] = is_visual
        pdata["visual_priority"] = priority
        pdata.setdefault("visual_notes", "")
        if is_visual:
            visual_page_nums.append(pdata["page_num"])

    return visual_page_nums


def _open_pdf_doc(source: bytes | str | Path, filename: str = "lecture.pdf") -> tuple[pymupdf.Document, str]:
    if isinstance(source, (str, Path)):
        return pymupdf.open(str(source)), Path(source).stem
    return pymupdf.open(stream=source, filetype="pdf"), Path(filename).stem


def _rebuild_full_text(pages: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for p in pages:
        if p["text"] or p.get("visual_notes"):
            blocks.append(f"--- Page {p['page_num']} ---\n{p['text']}")
    return "\n\n".join(blocks)


def extract_pdf_pages(source: bytes | str | Path, filename: str = "lecture.pdf") -> dict[str, Any]:
    """Extract clean text + visual diagram metadata page-by-page from PDF bytes or path."""
    doc, title = _open_pdf_doc(source, filename=filename)

    pages: list[dict[str, Any]] = []
    for idx in range(len(doc)):
        page = doc[idx]
        plain = _clean_page_text(page.get_text("text") or "")
        if _looks_garbled_overlap(plain) or _looks_fragmented_layout(plain) or not plain:
            deduped = _extract_page_rawdict_dedup(page)
            cleaned = deduped if len(deduped) >= len(plain) * 0.5 else plain
        else:
            cleaned = plain

        pages.append(
            {
                "page_num": idx + 1,
                "text": cleaned,
                "words": len(cleaned.split()),
            }
        )

    visual_pages = detect_visual_pages(doc, pages)
    doc.close()

    non_empty_pages = [p for p in pages if p["text"]]
    return {
        "title": title,
        "total_pages": len(pages),
        "non_empty_pages": len(non_empty_pages),
        "total_words": sum(p["words"] for p in pages),
        "pages": pages,
        "visual_pages": visual_pages,
        "visuals_enriched": False,
        "enriched_page_nums": [],
        "ocr_telemetry": {},
        "full_text": _rebuild_full_text(pages),
    }


def _resolve_ocr_dpis() -> tuple[int, int]:
    raw_base = os.environ.get("MEDPROFF_OCR_DPI", str(DEFAULT_OCR_DPI)).strip()
    try:
        base_dpi = max(72, min(600, int(raw_base)))
    except ValueError:
        base_dpi = DEFAULT_OCR_DPI
    high_dpi = max(HIGH_OCR_DPI, base_dpi)
    return base_dpi, high_dpi


def _render_pages_at_dpi(
    source: bytes | str | Path,
    title: str,
    page_dpi_map: dict[int, int],
) -> dict[int, bytes]:
    rendered: dict[int, bytes] = {}
    if not page_dpi_map:
        return rendered
    doc, _ = _open_pdf_doc(source, filename=title)
    try:
        for pnum, dpi in sorted(page_dpi_map.items()):
            pix = doc[pnum - 1].get_pixmap(dpi=dpi)
            rendered[pnum] = pix.tobytes("png")
    finally:
        doc.close()
    return rendered


def _request_vision_json(
    keys: list[str],
    models_order: list[str],
    parts: list[Any],
) -> str:
    from google import genai
    from google.genai import types

    for k in keys:
        client = genai.Client(
            api_key=k,
            http_options=types.HttpOptions(timeout=75000, retry_options=types.HttpRetryOptions(attempts=1)),
        )
        for m_name in models_order:
            try:
                resp = client.models.generate_content(
                    model=m_name,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        response_mime_type="application/json",
                    ),
                )
                if getattr(resp, "text", None):
                    return str(resp.text)
            except Exception:
                continue
    return ""


def enrich_pdf_visuals_with_vision(
    pdf_data: dict[str, Any],
    source: bytes | str | Path,
    api_key: str,
    model_name: str = "gemini-3-flash-preview",
    max_visual_pages: int = 8,
) -> dict[str, Any]:
    """Use Gemini Vision on diagram-heavy/scanned pages with adaptive 180->280 DPI retry for sparse OCR."""
    if pdf_data.get("visuals_enriched") or not api_key or not api_key.strip():
        return pdf_data

    candidates = [p for p in pdf_data.get("pages", []) if p.get("has_visual_diagram")]
    if not candidates:
        pdf_data["visuals_enriched"] = True
        pdf_data.setdefault("ocr_telemetry", {})
        return pdf_data

    scanned_candidates = [
        p
        for p in candidates
        if p.get("is_scanned_page") or p.get("digital_words", p.get("words", 0)) < 40
    ]
    diagram_candidates = [p for p in candidates if p not in scanned_candidates]

    scanned_selected = sorted(
        sorted(scanned_candidates, key=lambda p: p["page_num"])[: max(max_visual_pages, 16)],
        key=lambda p: p["page_num"],
    )
    diagram_selected = sorted(
        sorted(diagram_candidates, key=lambda p: (p.get("visual_priority", 0), -p["page_num"]), reverse=True)[:max_visual_pages],
        key=lambda p: p["page_num"],
    )
    scanned_nums = [p["page_num"] for p in scanned_selected]
    diagram_nums = [p["page_num"] for p in diagram_selected]
    selected_nums = sorted(set(scanned_nums + diagram_nums))

    from google.genai import types

    keys = [k.strip() for k in re.split(r"[,;\s]+", api_key.strip()) if k.strip()]
    if not keys:
        return pdf_data

    models_order: list[str] = []
    for m in [model_name, "gemini-3-flash-preview", "gemini-flash-latest", "gemini-3.5-flash", "gemini-flash-lite-latest"]:
        if m and m not in models_order:
            models_order.append(m)

    base_ocr_dpi, high_ocr_dpi = _resolve_ocr_dpis()
    scanned_set = set(scanned_nums)
    initial_dpi_map = {pnum: (base_ocr_dpi if pnum in scanned_set else 140) for pnum in selected_nums}
    page_images = _render_pages_at_dpi(
        source,
        title=pdf_data.get("title", "lecture.pdf"),
        page_dpi_map=initial_dpi_map,
    )

    enriched_notes: dict[int, str] = {}
    ocr_telemetry: dict[str, dict[str, Any]] = {}

    def _run_vision_batch(batch_nums: list[int], prompt_text: str, images_map: dict[int, bytes]) -> dict[int, str]:
        parts: list[Any] = [prompt_text]
        for pnum in batch_nums:
            parts.append(f"Page {pnum}:")
            parts.append(types.Part.from_bytes(data=images_map[pnum], mime_type="image/png"))

        raw_json = _request_vision_json(keys, models_order, parts)
        batch_out: dict[int, str] = {}
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                notes_map = parsed.get("page_notes", parsed) if isinstance(parsed, dict) else {}
                for k_num, note_txt in notes_map.items():
                    try:
                        p_idx = int(str(k_num).strip())
                    except ValueError:
                        continue
                    note_clean = str(note_txt or "").strip()
                    if note_clean and p_idx in batch_nums:
                        batch_out[p_idx] = note_clean
            except Exception:
                pass
        return batch_out

    def _build_ocr_prompt(batch_nums: list[int]) -> str:
        return (
            "هذه صفحات طبية مصوَّرة (Scanned PDF) من محاضرة أو كتاب أو ملزمة وتفتقر للنص الرقمي. "
            f"أرقام الصفحات بالترتيب: {batch_nums}.\n"
            "نفّذ **تفريغاً طبياً كاملاً (Full Medical OCR)** لكل صفحة بأمانة تامة دون اختصار أو تلخيص:\n"
            "- استخرج كل العناوين الرئيسية والفرعية، كل الفقرات والنقاط، وكل الجداول بكامل صفوفها وأعمدتها.\n"
            "- انقل جميع الأرقام والجرعات والمعايير والمصطلحات الإنجليزية والتسميات التشريحية واتجاهات الأسهم بدقة.\n"
            "أعد JSON فقط بصيغة: "
            '{"page_notes": {"<page_num>": "التفريغ الكامل الدقيق لنص ومحتوى الصفحة"}}'
        )

    initial_scanned_notes: dict[int, str] = {}
    for i in range(0, len(scanned_nums), 2):
        batch_nums = scanned_nums[i : i + 2]
        initial_scanned_notes.update(_run_vision_batch(batch_nums, _build_ocr_prompt(batch_nums), page_images))

    retry_scanned_nums: list[int] = []
    for pnum in scanned_nums:
        note_init = initial_scanned_notes.get(pnum, "")
        wc_init = len(note_init.split())
        if wc_init < MIN_SCANNED_PAGE_OCR_WORDS and high_ocr_dpi > base_ocr_dpi:
            retry_scanned_nums.append(pnum)
        else:
            if note_init:
                enriched_notes[pnum] = note_init
            ocr_telemetry[str(pnum)] = {
                "page_num": pnum,
                "dpi_used": base_ocr_dpi,
                "retried_high_dpi": False,
                "extracted_words": wc_init,
            }

    if retry_scanned_nums:
        high_dpi_images = _render_pages_at_dpi(
            source,
            title=pdf_data.get("title", "lecture.pdf"),
            page_dpi_map={pnum: high_ocr_dpi for pnum in retry_scanned_nums},
        )
        retry_notes: dict[int, str] = {}
        for i in range(0, len(retry_scanned_nums), 2):
            batch_nums = retry_scanned_nums[i : i + 2]
            retry_notes.update(_run_vision_batch(batch_nums, _build_ocr_prompt(batch_nums), high_dpi_images))

        for pnum in retry_scanned_nums:
            note_init = initial_scanned_notes.get(pnum, "")
            wc_init = len(note_init.split())
            note_high = retry_notes.get(pnum, "")
            wc_high = len(note_high.split())
            if wc_high >= wc_init and wc_high > 0:
                enriched_notes[pnum] = note_high
                chosen_dpi = high_ocr_dpi
                chosen_words = wc_high
            else:
                if note_init:
                    enriched_notes[pnum] = note_init
                chosen_dpi = base_ocr_dpi if wc_init > 0 else high_ocr_dpi
                chosen_words = max(wc_init, wc_high)
            ocr_telemetry[str(pnum)] = {
                "page_num": pnum,
                "dpi_used": chosen_dpi,
                "retried_high_dpi": True,
                "initial_dpi": base_ocr_dpi,
                "initial_words": wc_init,
                "extracted_words": chosen_words,
            }

    for i in range(0, len(diagram_nums), 4):
        batch_nums = diagram_nums[i : i + 4]
        diag_prompt = (
            "هذه صفحات من محاضرة طبية تحتوي على مخططات بصرية أو رسومات أو جداول تدفق. "
            f"أرقام الصفحات بالترتيب: {batch_nums}.\n"
            "استخرج لكل صفحة **فقط** المعلومات البصرية المهمة التي قد لا تظهر بوضوح في النص العادي "
            "(مثل اتجاهات الأسهم، العلاقات في المخططات Flowcharts، تسميات الأجزاء التشريحية، أعمدة المقارنات، أو منحنيات).\n"
            "أعد JSON فقط بصيغة: "
            '{"page_notes": {"<page_num>": "وصف بصري علمي مركز بالعربية مع المصطلحات الإنجليزية في سطرين أو 3"}}'
        )
        enriched_notes.update(_run_vision_batch(batch_nums, diag_prompt, page_images))

    if enriched_notes:
        pages_by_num = {p["page_num"]: p for p in pdf_data.get("pages", [])}
        for pnum, note in enriched_notes.items():
            if pnum in pages_by_num:
                p = pages_by_num[pnum]
                p["visual_notes"] = note
                if pnum in scanned_set:
                    marker = f"[تفريغ بصري كامل لصفحة مصوَّرة {pnum}]:\n{note}"
                else:
                    marker = f"[محتوى بصري/مخطط في صفحة {pnum}]: {note}"
                if marker not in p["text"]:
                    p["text"] = f"{p['text']}\n{marker}".strip()
                    p["words"] = len(p["text"].split())
        pdf_data["full_text"] = _rebuild_full_text(pdf_data["pages"])
        pdf_data["total_words"] = sum(p["words"] for p in pdf_data["pages"])
        pdf_data["non_empty_pages"] = sum(1 for p in pdf_data["pages"] if p.get("text"))

    pdf_data["ocr_telemetry"] = ocr_telemetry
    pdf_data["visuals_enriched"] = True
    pdf_data["enriched_page_nums"] = sorted(enriched_notes.keys())
    return pdf_data
