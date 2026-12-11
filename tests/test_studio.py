from __future__ import annotations

import subprocess
from pathlib import Path

import pymupdf

from src.studio.lecture_engine import (
    DEFAULT_EPISTEMIC_MODE,
    EPISTEMIC_MODES,
    _build_segment_cognitive_brief,
    _build_thinking_instruction,
    _clamp_asymmetric_target_words,
    audit_grounding_and_abbreviations,
    import_demo_alpha_blockers_lecture,
    init_concept_ledger,
    load_lecture_bundle,
    load_pedagogy_knowledge,
    normalize_epistemic_mode,
    sanitize_and_complete_lecture,
    select_archetype_exemplars,
    update_concept_ledger,
)
from src.studio.pdf_parser import extract_pdf_pages
from src.studio.tts_engine import (
    _encode_wav_to_mp3,
    chunk_text_for_tts,
    extract_spoken_lecture,
    merge_audio_segments,
    parse_api_keys,
    prepare_for_tts,
)


def test_pdf_parser_chapter_02():
    pdf_path = Path("data/pilot_ch02/book/02_Chapter_02_Autonomic_Pharmacology.pdf")
    res = extract_pdf_pages(pdf_path)
    assert res["total_pages"] >= 40
    assert res["total_words"] > 5000
    assert "Autonomic" in res["full_text"] or "autonomic" in res["full_text"].lower()


def test_visual_page_detection_ignores_repeated_logos(tmp_path: Path):
    doc = pymupdf.open()
    # Create a tiny logo pixmap repeated across 4 pages + 1 large diagram page
    logo_pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 80, 80), False)
    logo_pix.set_rect(logo_pix.irect, (200, 100, 50))
    logo_bytes = logo_pix.tobytes("png")

    diag_pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 320, 240), False)
    diag_pix.set_rect(diag_pix.irect, (30, 120, 210))
    diag_bytes = diag_pix.tobytes("png")

    for i in range(4):
        p = doc.new_page()
        p.insert_text((72, 72), f"Medical slide text page {i + 1} with plenty of clinical words " * 6)
        p.insert_image(pymupdf.Rect(10, 10, 90, 90), stream=logo_bytes)
        if i == 2:
            p.insert_image(pymupdf.Rect(100, 200, 420, 440), stream=diag_bytes)

    pdf_file = tmp_path / "sample_med.pdf"
    doc.save(str(pdf_file))
    doc.close()

    res = extract_pdf_pages(pdf_file)
    assert res["total_pages"] == 4
    assert res["visual_pages"] == [3]


def test_tts_extraction_and_preprocessing():
    raw = (
        "<pedagogical_thinking>\nخطة داخلية لا تُقرأ\n</pedagogical_thinking>\n"
        "<fouda_lecture>\n### مقدمة\nلما نقفل **α1** و **β2** ← يحصل vasodilation.\n</fouda_lecture>"
    )
    thinking, lecture = extract_spoken_lecture(raw)
    assert "خطة داخلية" in thinking
    assert "خطة داخلية" not in lecture

    clean = prepare_for_tts(lecture)
    assert "#" not in clean and "**" not in clean
    assert "alpha 1" in clean and "beta 2" in clean
    assert "يؤدي إلى" in clean


def test_extract_spoken_lecture_immune_to_nested_tag_mentions():
    raw = (
        "<pedagogical_thinking>\n"
        "خطتي المنهجية تشمل عدم وضع رموز داخل النص (<fouda_lecture>) وكتابة سرد متصل.\n"
        "</pedagogical_thinking>\n\n"
        "<pedagogical_thinking>\n"
        "خطة ثانية فرعية.\n"
        "</pedagogical_thinking>\n\n"
        "<fouda_lecture>\n"
        "بسم الله الرحمن الرحيم، ده الشرح الصافي الحقيقي للمحاضرة.\n"
        "</fouda_lecture>\n"
        '<segment_ledger>{"covered_concepts": ["Type 1 vs Type 2"], "used_analogies": []}</segment_ledger>'
    )
    thinking, lecture = extract_spoken_lecture(raw)
    assert "خطتي المنهجية" in thinking
    assert lecture == "بسم الله الرحمن الرحيم، ده الشرح الصافي الحقيقي للمحاضرة."
    assert "</pedagogical_thinking>" not in prepare_for_tts(raw)
    assert "segment_ledger" not in prepare_for_tts(raw)


def test_medical_tts_symbol_normalization_all_subjects():
    txt = "الضغط 140/90 mmHg و نسبة الهيموجلوبين 12.5 g/dL و الصوديوم 135 mEq/L ± 2 في 75% مقارنة Type 1 vs. Type 2 عند 37 °C مثلاً e.g. جرعة 50 µg."
    clean = prepare_for_tts(txt)
    assert "millimeter mercury" in clean
    assert "gram per deciliter" in clean
    assert "milli-equivalent per liter" in clean
    assert "موجب أو سالب" in clean
    assert "75 في المية" in clean
    assert "مقابل" in clean
    assert "درجة مئوية" in clean
    assert "microgram" in clean


def test_domain_agnostic_constitution_and_ledger():
    ped = load_pedagogy_knowledge()
    const = ped["constitution"]
    archs = ped["archetypes"]
    assert len(const) > 1000
    assert len(archs) == 7

    forbidden = ("يا بطل", "بيلطش", "تلطش", "في منتهى الندالة", "مادة ملعونة", "الممتحن اللئيم", "في الشفوي", "لو شفوي")
    combined_bank = const + " " + select_archetype_exemplars([a["id"] for a in archs], max_k=7)
    for bad in forbidden:
        assert bad not in combined_bank

    scrubbed = sanitize_and_complete_lecture(
        "خد بالك يا بطل لو شفوي وحد يصطادك من السلايد ده.",
        api_key=None,
        complete_if_truncated=False,
    )
    assert "يا بطل" not in scrubbed
    assert "شفوي" not in scrubbed
    assert "السلايد" not in scrubbed

    ledger = init_concept_ledger()
    ledger = update_concept_ledger(
        ledger,
        {
            "title": "Dual-Process Theory",
            "ledger_delta": {"covered_concepts": ["Type 1 vs Type 2"], "used_analogies": ["مثال الاستقبال"]},
        },
    )
    assert "Type 1 vs Type 2" in ledger["covered_concepts"]
    assert "مثال الاستقبال" in ledger["used_analogies"]
    assert parse_api_keys("keyA, keyB; keyC\nkeyA") == ["keyA", "keyB", "keyC"]


def test_tts_chunking_and_loudnorm_merge(tmp_path: Path):
    long_text = ("بسم الله الرحمن الرحيم، النهارده هنتكلم عن المنهجية الاستنباطية في الطب البشري. " * 120).strip()
    assert len(long_text) > 8500
    chunks_default = chunk_text_for_tts(long_text)
    assert len(chunks_default) >= 5
    assert all(len(c) <= 1800 for c in chunks_default)

    chunks_2400 = chunk_text_for_tts(long_text, max_chars=2400)
    assert all(len(c) <= 2400 for c in chunks_2400)

    wav_1 = tmp_path / "seg_01.wav"
    mp3_1 = tmp_path / "seg_01.mp3"
    mp3_2 = tmp_path / "seg_02.mp3"
    merged = tmp_path / "full.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=24000:duration=1.2", "-ac", "1", str(wav_1)],
        check=True,
        capture_output=True,
    )
    _encode_wav_to_mp3(wav_1, mp3_1)
    _encode_wav_to_mp3(wav_1, mp3_2)
    merge_audio_segments([mp3_1, mp3_2], merged, pause_ms=400)
    assert merged.exists() and merged.stat().st_size > mp3_1.stat().st_size


def test_demo_alpha_blockers_import():
    lecture_id = import_demo_alpha_blockers_lecture()
    bundle = load_lecture_bundle(lecture_id)
    assert len(bundle["segments"]) == 6
    assert all(s["word_count"] > 100 for s in bundle["segments"])


def test_phase2_v2_archetype_bank_and_subpattern_routing():
    import json

    arch_path = Path("data/pedagogy/archetype_exemplars.json")
    data = json.loads(arch_path.read_text(encoding="utf-8"))
    assert data.get("version") == "2.0"
    assert len(data["archetypes"]) == 7

    subpatterns = [sp for a in data["archetypes"] for sp in a.get("subpatterns", [])]
    assert len(subpatterns) >= 21
    assert all(sp.get("source_video_id") and sp.get("pacing_guide") for sp in subpatterns)

    quant_block = select_archetype_exemplars(
        ["quantitative_cutoff"],
        max_k=2,
        context_text="Linear vs saturation curve, half-life t1/2=4h, pKa=7.4 equation and steady state ratio",
    )
    case_block = select_archetype_exemplars(
        ["clinical_reasoning_case"],
        max_k=2,
        context_text="Patient arrived to emergency department with atypical chest pain and false negative test",
    )
    assert "دليل الإيقاع والتوسع" in quant_block
    assert "دليل الإيقاع والتوسع" in case_block
    assert quant_block != case_block

    forbidden = ("يا بطل", "بيلطش", "تلطش", "في منتهى الندالة", "الممتحن", "في الشفوي", "لو شفوي")
    for bad in forbidden:
        assert bad not in quant_block
        assert bad not in case_block

    restored_path = Path("data/phase2_multichapter/restored_windows.json")
    assert restored_path.exists()
    rw = json.loads(restored_path.read_text(encoding="utf-8"))
    assert len(rw) >= 35
    assert all(item["verbatim_ratio"] >= 0.90 for item in rw)
    assert all("H8rE8wl2Ybw" not in item["video_id"] for item in rw)


def test_v3_cognitive_engines_and_asymmetric_helpers():
    ped = load_pedagogy_knowledge()
    const = ped["constitution"]
    assert "v3.0" in const
    for marker in (
        "Asymmetric Expansion",
        "Misconception-First",
        "Delayed Jargon Reveal",
        "Clinical Safety Gates",
    ):
        assert marker in const

    forbidden = ("يا بطل", "بيلطش", "تلطش", "في منتهى الندالة", "مادة ملعونة", "الممتحن اللئيم", "في الشفوي", "لو شفوي")
    for bad in forbidden:
        assert bad not in const

    base = 900
    b_found = _clamp_asymmetric_target_words(None, base, "bottleneck_foundation")
    b_deduct = _clamp_asymmetric_target_words(None, base, "core_deduction")
    b_triv = _clamp_asymmetric_target_words(None, base, "compressed_trivia")
    assert b_found > b_deduct > b_triv
    assert _clamp_asymmetric_target_words(99999, base, "bottleneck_foundation") == int(round(base * 1.65))
    assert _clamp_asymmetric_target_words(10, base, "compressed_trivia") == max(300, int(round(base * 0.5)))

    assert _build_segment_cognitive_brief({"title": "Legacy seg"}) == ""
    brief = _build_segment_cognitive_brief(
        {
            "cognitive_role": "bottleneck_foundation",
            "misconception_to_destroy": "pH=7 is not universal neutrality",
            "generative_law": "pKa 1:1 Henderson-Hasselbalch shift",
            "paradox_or_safety_gate": "Two-compartment ion trapping",
        }
    )
    assert "المخطط المعرفي" in brief
    assert "pH=7 is not universal neutrality" in brief
    assert "Henderson-Hasselbalch" in brief
    assert "Two-compartment ion trapping" in brief


def test_v31_epistemic_mode_normalization_and_adaptive_brief():
    assert set(EPISTEMIC_MODES.keys()) == {
        "mechanistic_deductive",
        "spatial_morphological",
        "clinical_algorithmic",
        "taxonomic_contrastive",
    }
    for mode in EPISTEMIC_MODES:
        assert normalize_epistemic_mode(mode) == mode
    assert normalize_epistemic_mode(None) == DEFAULT_EPISTEMIC_MODE
    assert normalize_epistemic_mode("") == DEFAULT_EPISTEMIC_MODE
    assert normalize_epistemic_mode("unknown_mode") == DEFAULT_EPISTEMIC_MODE

    spatial_brief = _build_segment_cognitive_brief(
        {
            "epistemic_mode": "spatial_morphological",
            "cognitive_role": "core_deduction",
            "misconception_to_destroy": "",
            "generative_law": "",
            "paradox_or_safety_gate": "",
        }
    )
    assert "spatial_morphological" in spatial_brief
    assert "قوانين فيزيائية وهمية" in spatial_brief
    assert "التصور المغلوط" not in spatial_brief
    assert "القانون المولّد" not in spatial_brief
    assert "المفارقة" not in spatial_brief

    spatial_think = _build_thinking_instruction("spatial_morphological")
    clinical_think = _build_thinking_instruction("clinical_algorithmic")
    taxo_think = _build_thinking_instruction("taxonomic_contrastive")
    mech_think = _build_thinking_instruction("mechanistic_deductive")
    assert "Macro-to-Micro" in spatial_think and "قوانين فيزيائية وهمية" in spatial_think
    assert "Red Flags" in clinical_think and "Gold Standard" in clinical_think
    assert "Contrastive Anchoring" in taxo_think
    assert "السداسية" in mech_think

    capped = select_archetype_exemplars(["pathway_cascade"], max_k=2, max_chars=4800)
    assert 100 < len(capped) <= 4800


def test_v31_audit_grounding_and_abbreviations_failsafe(monkeypatch):
    import src.studio.lecture_engine as le

    original = (
        "خلينا نفهم الحالة السريرية دي بهدوء من أول خطوة عشان نربط الأعراض بالتدبير الصح. "
        "العيان عنده MS مع أعراض PE خطيرة وظهرت عليه علامات احتقان حادة في الرئة وضيق نفس واضح، "
        "وعشان كده في البروتوكول الإكلينيكي لازم نبدأ بجرعة IV 50 mg كل q8h مع متابعة قراءة ECG بانتظام "
        "وتقييم استجابة الضغط والتنفس قبل أي خطوة تالية."
    )
    source = "Patient has Mitral Stenosis with Pulmonary Embolism; give 40 mg intravenous q8h and monitor ECG."

    # (a) Successful grounding correction + spoken abbreviation expansion
    def fake_call_ok(**kwargs):
        assert kwargs.get("temperature") == 0.1
        return (
            "<fouda_lecture>\n"
            "خلينا نفهم الحالة السريرية دي بهدوء من أول خطوة عشان نربط الأعراض بالتدبير الصح. "
            "العيان عنده Mitral Stenosis مع أعراض Pulmonary Embolism خطيرة وظهرت عليه علامات احتقان حادة في الرئة وضيق نفس واضح، "
            "وعشان كده في البروتوكول الإكلينيكي لازم نبدأ بجرعة intravenous 40 mg كل every 8 hours مع متابعة قراءة ECG بانتظام "
            "وتقييم استجابة الضغط والتنفس قبل أي خطوة تالية.\n"
            "</fouda_lecture>",
            "gemini-3-flash-preview",
        )

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_call_ok)
    audited, meta = audit_grounding_and_abbreviations(original, source, ["k1"])
    assert meta["ran"] is True
    assert meta["status"] == "ok"
    assert meta["changed"] is True
    assert "Mitral Stenosis" in audited and "40 mg" in audited and "ECG" in audited

    # (b) Fail-safe fallback on API exception
    def fake_call_err(**kwargs):
        raise RuntimeError("503 service unavailable")

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_call_err)
    audited_err, meta_err = audit_grounding_and_abbreviations(original, source, "k1")
    assert meta_err["ran"] is True
    assert meta_err["status"] == "fallback_on_error"
    assert meta_err["changed"] is False
    assert audited_err == original

    # (c) Reject abnormally truncated (< 75%) or bloated (> 125%) outputs
    def fake_call_trunc(**kwargs):
        return "<fouda_lecture>نص مقصوص قصير جداً.</fouda_lecture>", "gemini-3-flash-preview"

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_call_trunc)
    audited_trunc, meta_trunc = audit_grounding_and_abbreviations(original, source, "k1")
    assert meta_trunc["ran"] is True
    assert meta_trunc["status"] == "fallback_truncated"
    assert meta_trunc["changed"] is False
    assert audited_trunc == original

    def fake_call_bloated(**kwargs):
        return f"<fouda_lecture>{original * 2}</fouda_lecture>", "gemini-3-flash-preview"

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_call_bloated)
    audited_bloat, meta_bloat = audit_grounding_and_abbreviations(original, source, "k1")
    assert meta_bloat["status"] == "fallback_truncated"
    assert audited_bloat == original
