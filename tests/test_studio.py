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
    compute_dynamic_segment_bounds,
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
    TTS_MODELS,
    _encode_wav_to_mp3,
    chunk_text_for_tts,
    extract_spoken_lecture,
    merge_audio_segments,
    parse_api_keys,
    prepare_for_tts,
    synthesize_gemini_tts,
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
    import json
    import src.studio.lecture_engine as le

    original = (
        "خلينا نفهم الحالة السريرية دي بهدوء من أول خطوة عشان نربط الأعراض بالتدبير الصح، "
        "لأن العيان عنده MS مع أعراض PE خطيرة والـ الإنذار مهم جداً، ولازم نبدأ بجرعة IV 50 mg كل q8h "
        "مع متابعة قراءة ECG بانتظام وتقييم استجابة الضغط والتنفس قبل أي خطوة تالية."
    )
    source = "Patient has Mitral Stenosis with Pulmonary Embolism; give 40 mg intravenous q8h and monitor ECG. Prognosis is good."

    # (a) Surgical JSON patches keep surrounding Egyptian prose 100% verbatim
    def fake_call_ok(**kwargs):
        assert kwargs.get("temperature") == 0.05
        assert kwargs.get("json_mode") is True
        return (
            json.dumps(
                {
                    "patches": [
                        {"find": "MS", "replace": "Mitral Stenosis", "reason": "abbrev"},
                        {"find": "PE", "replace": "Pulmonary Embolism", "reason": "abbrev"},
                        {"find": "الـ الإنذار", "replace": "Prognosis", "reason": "calque"},
                        {"find": "50 mg", "replace": "40 mg", "reason": "factual"},
                    ]
                },
                ensure_ascii=False,
            ),
            "gemini-3-flash-preview",
        )

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_call_ok)
    audited, meta = audit_grounding_and_abbreviations(original, source, ["k1"])
    assert meta["ran"] is True
    assert meta["status"] == "ok"
    assert meta["changed"] is True
    assert meta["patches_applied"] == 4
    assert "خلينا نفهم الحالة السريرية دي بهدوء" in audited
    assert "Mitral Stenosis" in audited and "Prognosis" in audited and "40 mg" in audited and "ECG" in audited

    # (b) Empty patches array preserves text 100% verbatim
    monkeypatch.setattr(
        le,
        "_call_gemini_with_model_info",
        lambda **kwargs: ('{"patches": []}', "gemini-3-flash-preview"),
    )
    audited_noop, meta_noop = audit_grounding_and_abbreviations(original, source, "k1")
    assert meta_noop["status"] == "ok"
    assert meta_noop["changed"] is False
    assert meta_noop["patches_applied"] == 0
    assert audited_noop == original

    # (c) Fail-safe fallback on API exception
    def fake_call_err(**kwargs):
        raise RuntimeError("503 service unavailable")

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_call_err)
    audited_err, meta_err = audit_grounding_and_abbreviations(original, source, "k1")
    assert meta_err["ran"] is True
    assert meta_err["status"] == "fallback_on_error"
    assert meta_err["changed"] is False
    assert meta_err["patches_applied"] == 0
    assert audited_err == original

    # (d) Reject destructive patch that drops length < 85%
    def fake_call_trunc(**kwargs):
        return (
            json.dumps(
                {
                    "patches": [
                        {
                            "find": "لأن العيان عنده MS مع أعراض PE خطيرة والـ الإنذار مهم جداً، ولازم نبدأ بجرعة IV 50 mg كل q8h مع متابعة قراءة ECG بانتظام وتقييم استجابة الضغط والتنفس قبل أي خطوة تالية.",
                            "replace": "ملخص.",
                            "reason": "factual",
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            "gemini-3-flash-preview",
        )

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_call_trunc)
    audited_trunc, meta_trunc = audit_grounding_and_abbreviations(original, source, "k1")
    assert meta_trunc["ran"] is True
    assert meta_trunc["status"] == "fallback_truncated"
    assert meta_trunc["changed"] is False
    assert meta_trunc["patches_applied"] == 0
    assert audited_trunc == original


def test_v31_tts_checkpoint_and_resume(tmp_path: Path, monkeypatch):
    import pytest
    import src.studio.tts_engine as te

    chunk_1_txt = "الفقرة الأولى تشرح القاعدة الفسيولوجية للمستقبلات بوضوح شديد. " * 29
    chunk_2_txt = "الفقرة الثانية تستكمل الاستنتاج السريري وتفصيل الدواء بدقة تامة. " * 8
    text = f"{chunk_1_txt.strip()}\n{chunk_2_txt.strip()}"
    chunks_dbg = chunk_text_for_tts(prepare_for_tts(text), max_chars=1800)
    assert len(chunks_dbg) == 2 and "الفقرة الثانية" not in chunks_dbg[0]

    out_mp3 = tmp_path / "seg_01.mp3"
    api_calls: list[tuple[str, str]] = []
    fail_second = {"active": True}

    def fake_encode(wav_path: Path, mp3_path: Path) -> None:
        mp3_path.write_bytes(b"ID3" + b"\xff" * 2048)

    def fake_merge(mp3_paths: list[Path], target_mp3: Path, pause_ms: int = 350) -> Path:
        target_mp3.write_bytes(b"".join(p.read_bytes() for p in mp3_paths))
        return target_mp3

    def fake_request(api_key: str, tts_model: str, text_chunk: str, voice_name: str):
        api_calls.append((tts_model, text_chunk[:20]))
        if fail_second["active"] and "الفقرة الثانية" in text_chunk:
            raise RuntimeError("429 quota exceeded")
        return b"\x01\x00" * 1600

    monkeypatch.setattr(te, "_encode_wav_to_mp3", fake_encode)
    monkeypatch.setattr(te, "merge_audio_segments", fake_merge)
    monkeypatch.setattr(te, "_request_tts_chunk_raw", fake_request)

    with pytest.raises(RuntimeError):
        synthesize_gemini_tts(text, out_mp3, api_key="k1")

    ckpt_dirs = list(tmp_path.glob(".tts_ckpt_seg_01_*"))
    assert len(ckpt_dirs) == 1
    assert (ckpt_dirs[0] / "chunk_000.mp3").exists()
    assert (ckpt_dirs[0] / "chunk_000.mp3").stat().st_size > 0
    assert not out_mp3.exists()

    # Second run resumes from chunk_000.mp3 without re-calling API for chunk 1
    api_calls.clear()
    fail_second["active"] = False
    meta: dict = {}
    res_path, status_msg = synthesize_gemini_tts(text, out_mp3, api_key="k1", meta_out=meta)
    assert res_path == out_mp3
    assert out_mp3.exists() and out_mp3.stat().st_size > 0
    assert meta["resumed_chunks"] == 1
    assert meta["total_chunks"] == 2
    assert len(api_calls) == 1 and "الفقرة الثانية" in api_calls[0][1]
    assert "resumed 1" in status_msg
    assert list(tmp_path.glob(".tts_ckpt_seg_01_*")) == []


def test_v31_tts_sticky_model_lock(tmp_path: Path, monkeypatch):
    import src.studio.tts_engine as te

    c1 = "الجزء الأول من المحاضرة يبني الفكرة من الأساس العلمي بهدوء. " * 25
    c2 = "الجزء الثاني يكمل الشرح التطبيقي والاستنتاج السريري بوضوح. " * 25
    text = f"{c1.strip()}\n{c2.strip()}"
    assert len(chunk_text_for_tts(prepare_for_tts(text), max_chars=1800)) >= 2

    calls_by_chunk: list[list[str]] = []
    cur_calls: list[str] = []

    def fake_encode(wav_path: Path, mp3_path: Path) -> None:
        mp3_path.write_bytes(b"ID3" + b"\xaa" * 2048)

    def fake_merge(mp3_paths: list[Path], target_mp3: Path, pause_ms: int = 350) -> Path:
        target_mp3.write_bytes(b"".join(p.read_bytes() for p in mp3_paths))
        return target_mp3

    seen_chunks: set[str] = set()

    def fake_request(api_key: str, tts_model: str, text_chunk: str, voice_name: str):
        nonlocal cur_calls
        key_id = text_chunk[:25]
        if key_id not in seen_chunks:
            if cur_calls:
                calls_by_chunk.append(cur_calls)
            cur_calls = []
            seen_chunks.add(key_id)
        cur_calls.append(tts_model)
        if tts_model == TTS_MODELS[0]:
            raise RuntimeError("429 resource_exhausted")
        return b"\x02\x00" * 1600

    monkeypatch.setattr(te, "_encode_wav_to_mp3", fake_encode)
    monkeypatch.setattr(te, "merge_audio_segments", fake_merge)
    monkeypatch.setattr(te, "_request_tts_chunk_raw", fake_request)

    out_mp3 = tmp_path / "sticky.mp3"
    meta: dict = {}
    synthesize_gemini_tts(text, out_mp3, api_key="k1", meta_out=meta)
    if cur_calls:
        calls_by_chunk.append(cur_calls)

    assert len(calls_by_chunk) >= 2
    assert calls_by_chunk[0] == [TTS_MODELS[0], TTS_MODELS[1]]
    assert calls_by_chunk[1][0] == TTS_MODELS[1]
    assert TTS_MODELS[0] not in calls_by_chunk[1]
    assert meta["active_model"] == TTS_MODELS[1]


def test_v31_tts_dosing_and_clinical_units_normalization():
    txt = (
        "Give 10 mg/kg/day or 5 mg/kg IV q8h (also q4h, q6h, q12h, q24h), BID, TID, QID, PRN. "
        "Rate 50 mL/hr, flow 4 L/min, ESR 20 mm/hr, ALT 45 U/L, hCG 100 IU/L, HR 80 bpm or 72 beats/min. "
        "Keep rapid bid valid and keep ambiguous MS, PE, OD, IM, MI untouched here."
    )
    clean = prepare_for_tts(txt)
    assert "milligram per kilogram per day" in clean
    assert "milligram per kilogram" in clean
    assert "every 8 hours" in clean
    assert "every 4 hours" in clean and "every 6 hours" in clean
    assert "every 12 hours" in clean and "every 24 hours" in clean
    assert "twice daily" in clean and "three times daily" in clean
    assert "four times daily" in clean and "as needed" in clean
    assert "milliliter per hour" in clean and "liter per minute" in clean
    assert "millimeter per hour" in clean
    assert "international units per liter" in clean and "units per liter" in clean
    assert clean.count("beats per minute") == 2
    assert "rapid bid valid" in clean
    for ambig in ("MS", "PE", "OD", "IM", "MI"):
        assert ambig in clean


def test_v31_telemetry_inspector_and_tts_meta_persistence(tmp_path: Path):
    import json
    from scripts.inspect_v31_run import find_ambiguous_abbreviations, inspect_lecture_dir

    ldir = tmp_path / "sample_lecture"
    sdir = ldir / "segments"
    sdir.mkdir(parents=True)

    plan = {
        "lecture_title": "Cardiology Emergency Flow",
        "segments": [
            {"segment_id": "seg_01", "target_words": 800},
            {"segment_id": "seg_02", "cognitive_role": "core_deduction", "target_words": 900},
        ],
    }
    (ldir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")

    # Legacy segment without epistemic_mode / grounding_audit / tts_meta
    (sdir / "seg_01.json").write_text(
        json.dumps(
            {
                "segment_id": "seg_01",
                "title": "Legacy Intro",
                "lecture": "مقدمة طبيعية خالية من الاختصارات المربكة.",
                "word_count": 7,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Full v3.1 segment with tts_meta and grounding_audit + remaining abbreviations
    (sdir / "seg_02.json").write_text(
        json.dumps(
            {
                "segment_id": "seg_02",
                "title": "Mitral Workup",
                "epistemic_mode": "clinical_algorithmic",
                "grounding_audit": {"ran": True, "status": "ok", "changed": True, "model": "gemini-3-flash-preview"},
                "tts_meta": {"models_used": ["gemini-3.8-flash-tts"], "model_switched": False},
                "lecture": "لو المريض عنده MS وبياخد جرعة q8h أو IV نتابع الحالة.",
                "word_count": 11,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report = inspect_lecture_dir(ldir)
    assert "Cardiology Emergency Flow" in report
    assert "clinical_algorithmic" in report
    assert "ok (changed)" in report
    assert "gemini-3.8-flash-tts (switched=False)" in report
    assert "`MS`" in report and "`q8h`" in report and "`IV`" in report
    assert find_ambiguous_abbreviations("No abbrevs here, only ECG.") == []


def test_v311_dynamic_segment_bounds():
    # 1-page PDF or <550 effective words -> ALWAYS (1, 1) across all depths
    assert compute_dynamic_segment_bounds(1, 327, "quick", visual_pages_count=1) == (1, 1)
    assert compute_dynamic_segment_bounds(1, 327, "standard", visual_pages_count=1) == (1, 1)
    assert compute_dynamic_segment_bounds(1, 327, "deep", visual_pages_count=1) == (1, 1)
    assert compute_dynamic_segment_bounds(2, 0, "standard", visual_pages_count=2) == (1, 1)
    assert compute_dynamic_segment_bounds(2, 600, "standard", visual_pages_count=2) == (1, 2)

    # Medium 3-6 page PDF
    assert compute_dynamic_segment_bounds(4, 1500, "quick") == (1, 3)
    assert compute_dynamic_segment_bounds(4, 1500, "standard") == (2, 4)
    assert compute_dynamic_segment_bounds(5, 2500, "deep") == (3, 5)

    # Large PDF
    lo, hi = compute_dynamic_segment_bounds(24, 9000, "standard")
    assert 5 <= lo <= hi <= 8


def test_v311_scanned_pdf_detection(tmp_path: Path):
    doc = pymupdf.open()
    scan_pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 400, 500), False)
    scan_pix.set_rect(scan_pix.irect, (240, 240, 240))
    scan_bytes = scan_pix.tobytes("png")

    for _ in range(2):
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(20, 20, 560, 760), stream=scan_bytes)

    pdf_file = tmp_path / "scanned_2pages.pdf"
    doc.save(str(pdf_file))
    doc.close()

    res = extract_pdf_pages(pdf_file)
    assert res["total_pages"] == 2
    assert res["total_words"] == 0
    assert res["visual_pages"] == [1, 2]
    assert all(p["is_scanned_page"] is True for p in res["pages"])


def test_v311_job_cancel_and_latest_mtime_sort(tmp_path: Path, monkeypatch):
    import json
    import os
    import scripts.inspect_v31_run as insp
    import app.ui.jobs as jobs

    # 1. Test mtime sort & skipping demo_* when real lectures exist
    demo_dir = tmp_path / "demo_alpha_blockers"
    old_dir = tmp_path / "20261201_old"
    new_dir = tmp_path / "20261211_new"
    for d in (demo_dir, old_dir, new_dir):
        d.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps({"lecture_title": d.name, "segments": []}), encoding="utf-8")

    os.utime(old_dir, (1000, 1000))
    os.utime(new_dir, (2000, 2000))
    os.utime(demo_dir, (9999, 9999))  # even if demo has highest name/mtime, non-demo takes priority

    monkeypatch.setattr(insp, "LECTURES_DIR", tmp_path)
    targets = insp._resolve_target_dirs(None, 2)
    assert [t.name for t in targets] == ["20261211_new", "20261201_old"]

    # 2. Test request_cancel stops _run cleanly with status == "cancelled"
    job = jobs.Job(id="test_cancel_1", kind="resume", lecture_id="20261211_new", with_audio=False)
    reg = jobs._registry()
    with reg["lock"]:
        reg["jobs"][job.id] = job
    try:
        assert jobs.request_cancel(job.id) is True
        assert job.cancel_event.is_set() is True
        import src.studio.lecture_engine as le
        monkeypatch.setattr(jobs, "LECTURES_DIR", tmp_path)
        monkeypatch.setattr(le, "LECTURES_DIR", tmp_path)
        (new_dir / "plan.json").write_text(
            json.dumps({"lecture_title": "Test", "segments": [{"segment_id": "seg_01"}]}),
            encoding="utf-8",
        )
        jobs._run(job, api_key="k1", model="gemini-3-flash-preview", voice="Charon", with_audio=False)
        assert job.status == "cancelled"
    finally:
        with reg["lock"]:
            reg["jobs"].pop(job.id, None)


def test_v32_heading_fidelity_shorthand_and_continuity(monkeypatch):
    import json
    import src.studio.lecture_engine as le

    # 1. Single-page / short files always return (1, 1)
    assert le.compute_dynamic_segment_bounds(1, 327, "standard") == (1, 1)
    assert le.compute_dynamic_segment_bounds(1, 327, "deep") == (1, 1)

    # 2. Scrubbing forbidden persona & meta-segment phrases
    dirty = (
        "أهلاً يا دكاترة في الشرح، وزي ما قلنا في المقطع اللي فات، "
        "هنستكمل تفاصيل العلاج في المقطع الجاي وفي الجزء القادم، "
        "ولا ننسى ما سبق في المقطع السابق أو في الجزء اللي فات."
    )
    cleaned = le.sanitize_and_complete_lecture(dirty, api_key=None, complete_if_truncated=False)
    for bad in ("يا دكاترة", "في المقطع الجاي", "في المقطع اللي فات", "في المقطع السابق", "في الجزء القادم", "في الجزء اللي فات"):
        assert bad not in cleaned

    # 3. assigned_headings persisted by plan_lecture and injected into generate_segment prompt
    captured_prompts: list[str] = []

    def fake_call(**kwargs):
        captured_prompts.append(kwargs["prompt"])
        if kwargs.get("json_mode"):
            return (
                json.dumps(
                    {
                        "lecture_title": "Comitant Squint",
                        "medical_subject": "Ophthalmology",
                        "overview": "Sequential overview",
                        "segments": [
                            {
                                "segment_id": "seg_01",
                                "title": "Classification and Treatment",
                                "archetypes": ["clinical_reasoning_case"],
                                "epistemic_mode": "clinical_algorithmic",
                                "cognitive_role": "bottleneck_foundation",
                                "assigned_headings": ["Other Classification", "Orthoptic Treatment"],
                                "prerequisite_note": "Start from alignment basics",
                                "page_start": 1,
                                "page_end": 1,
                                "focus_points": "Comitant squint management",
                                "target_words": 900,
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                "gemini-3-flash-preview",
            )
        return (
            "<pedagogical_thinking>خطوة 1</pedagogical_thinking>\n"
            "<fouda_lecture>نبدأ مع Other Classification ثم Orthoptic Treatment بشرح واضح.</fouda_lecture>\n"
            '<segment_ledger>{"covered_concepts": ["Other Classification"], "used_analogies": []}</segment_ledger>',
            "gemini-3-flash-preview",
        )

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_call)
    pdf_data = {
        "title": "Squint_Page1",
        "total_pages": 1,
        "total_words": 327,
        "pages": [{"page_num": 1, "text": "Other Classification ... Orthoptic Treatment: one week / year", "words": 10}],
        "visual_pages": [],
        "full_text": "Other Classification ... Orthoptic Treatment: one week / year",
    }
    plan = le.plan_lecture(pdf_data, "standard", api_key="k1")
    assert plan["segments"][0]["assigned_headings"] == ["Other Classification", "Orthoptic Treatment"]

    seg_res = le.generate_segment(plan, 0, previous_tail="", api_key="k1", enable_grounding_audit=False)
    assert seg_res["assigned_headings"] == ["Other Classification", "Orthoptic Treatment"]
    assert "Other Classification ← Orthoptic Treatment" in captured_prompts[-1]


def test_v32_english_medical_terminology_enforcement(monkeypatch):
    import src.studio.lecture_engine as le

    ped = load_pedagogy_knowledge()
    const = ped["constitution"]
    assert "Strict English Medical & Anatomical Terminology" in const
    assert "Anterior / Posterior / Superior / Inferior" in const
    assert "Zero Orphan Terms" in const
    assert "Structural Rationale, Not Slide-Reading" in const

    captured: list[dict] = []

    def fake_call(**kwargs):
        captured.append(kwargs)
        if kwargs.get("temperature") == 0.05:
            return ('{"patches": []}', "gemini-3-flash-preview")
        if kwargs.get("json_mode"):
            return (
                json.dumps(
                    {
                        "opening_hook_idea": "توازن حركات العين",
                        "misconception_to_clear": "",
                        "classification_rationales": [
                            {"heading": "Classification", "why_classified_this_way": "حسب اتجاه الانحراف"}
                        ],
                        "ordered_sections": [
                            {
                                "heading": "Classification",
                                "pathophysiology_mechanism": "Imbalance of extraocular muscle alignment vectors while preserving comitant deviation angle.",
                                "core_explanation_points": ["Esotropia vs Exotropia"],
                                "unpacked_shorthand": [],
                                "orphan_term_hints": [],
                                "clinical_safety_gate": "",
                            },
                            {
                                "heading": "Orthoptic Treatment",
                                "pathophysiology_mechanism": "Cortical stimulation of the suppressed eye to prevent sensory amblyopia and restore binocular fusion.",
                                "core_explanation_points": ["Visual training and binocular alignment"],
                                "unpacked_shorthand": [],
                                "orphan_term_hints": [],
                                "clinical_safety_gate": "",
                            },
                        ],
                        "english_terms_to_keep": ["Comitant Squint", "Esotropia", "Exotropia", "Prognosis"],
                        "key_concepts_covered": ["Comitant Squint", "Orthoptic Treatment"],
                    },
                    ensure_ascii=False,
                ),
                "gemini-3-flash-preview",
            )
        return (
            "<fouda_lecture>\n"
            + (
                "نبدأ في فهم Esotropia وComitant Squint وعلاقة Medial rectus مقابل Lateral rectus "
                "مع وضوح الـ Prognosis وخطة Orthoptic Treatment بشكل عملي متصل ومباشر." * 3
            )
            + "\n</fouda_lecture>",
            "gemini-3-flash-preview",
        )

    import json
    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_call)
    plan = {
        "lecture_title": "Comitant Squint",
        "medical_subject": "Ophthalmology",
        "segments": [
            {
                "segment_id": "seg_01",
                "title": "Comitant Squint & Classification",
                "archetypes": ["clinical_reasoning_case"],
                "epistemic_mode": "clinical_algorithmic",
                "assigned_headings": ["Classification", "Orthoptic Treatment"],
                "prerequisite_note": "Start from ocular alignment",
                "source_excerpt": "Comitant Squint: Esotropia vs Exotropia, Medial vs Lateral rectus, Prognosis.",
                "target_words": 700,
            }
        ],
    }
    res = le.generate_segment(
        plan,
        0,
        previous_tail="",
        api_key="k1",
        enable_grounding_audit=True,
        pipeline_mode="v4_decoupled",
    )
    assert len(captured) == 3
    assert "Strict English Medical & Anatomical Terminology" in captured[1]["prompt"]
    assert "No Cliffhangers" in captured[1]["prompt"]
    assert '"patches"' in captured[2]["prompt"]
    assert res["grounding_audit"]["status"] == "ok"
    assert res["grounding_audit"]["patches_applied"] == 0

    scrubbed = le.sanitize_and_complete_lecture(
        "أول عنوان معانا في الماتيريال هو الأسباب، والجدول اللي قدامنا في الماتيريال يوضح الفروق.",
        api_key=None,
        complete_if_truncated=False,
    )
    assert "أول عنوان معانا في الماتيريال هو" not in scrubbed
    assert "الجدول اللي قدامنا في الماتيريال" not in scrubbed
    assert "الحول إنسي" in prepare_for_tts("الحول إنسي")


def test_v32_tts_keys_rotate_within_model_before_fallback(tmp_path: Path, monkeypatch):
    import src.studio.tts_engine as te

    call_log: list[tuple[str, str]] = []

    def fake_encode(wav_path: Path, mp3_path: Path) -> None:
        mp3_path.write_bytes(b"ID3" + b"\xaa" * 2048)

    def fake_merge(mp3_paths: list[Path], target_mp3: Path, pause_ms: int = 350) -> Path:
        target_mp3.write_bytes(mp3_paths[0].read_bytes())
        return target_mp3

    def fake_request(api_key: str, tts_model: str, text_chunk: str, voice_name: str):
        call_log.append((tts_model, api_key))
        if tts_model == TTS_MODELS[0] and api_key == "k1":
            raise RuntimeError("429 quota exceeded")
        return b"\x03\x00" * 1600

    monkeypatch.setattr(te, "_encode_wav_to_mp3", fake_encode)
    monkeypatch.setattr(te, "merge_audio_segments", fake_merge)
    monkeypatch.setattr(te, "_request_tts_chunk_raw", fake_request)

    meta: dict = {}
    out_mp3 = tmp_path / "key_rotate.mp3"
    synthesize_gemini_tts("شرح Esotropia بشكل واضح ومباشر.", out_mp3, api_key="k1,k2", meta_out=meta)
    assert call_log == [(TTS_MODELS[0], "k1"), (TTS_MODELS[0], "k2")]
    assert meta["models_used"] == [TTS_MODELS[0]]
    assert meta["model_switched"] is False


def test_v32_unified_merge_loudnorm_and_single_file(tmp_path: Path, monkeypatch):
    import src.studio.tts_engine as te

    wav = tmp_path / "tone.wav"
    mp3_1 = tmp_path / "p1.mp3"
    mp3_2 = tmp_path / "p2.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=24000:duration=0.6", "-ac", "1", str(wav)],
        check=True,
        capture_output=True,
    )
    _encode_wav_to_mp3(wav, mp3_1)
    _encode_wav_to_mp3(wav, mp3_2)
    assert mp3_1.exists() and mp3_1.stat().st_size > 1000
    assert mp3_2.exists() and mp3_2.stat().st_size > 1000

    # Real ffmpeg unified mastering for both 1-file and 2-file merges
    out_single = tmp_path / "single_master.mp3"
    out_dual = tmp_path / "dual_master.mp3"
    merge_audio_segments([mp3_1], out_single, pause_ms=350)
    merge_audio_segments([mp3_1, mp3_2], out_dual, pause_ms=350)
    assert out_single.exists() and out_single.stat().st_size > 1000
    assert out_dual.exists() and out_dual.stat().st_size > out_single.stat().st_size

    # Verify command args include loudnorm and never use raw -c copy
    recorded_cmds: list[list[str]] = []
    real_run = subprocess.run

    def spy_run(cmd, *args, **kwargs):
        recorded_cmds.append([str(x) for x in cmd])
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(te.subprocess, "run", spy_run)
    merge_audio_segments([mp3_1], tmp_path / "spy1.mp3", pause_ms=350)
    merge_audio_segments([mp3_1, mp3_2], tmp_path / "spy2.mp3", pause_ms=350)
    assert len(recorded_cmds) == 2
    assert any("loudnorm=I=-16:TP=-1.5:LRA=11" in tok for tok in recorded_cmds[0])
    assert any("loudnorm=I=-16:TP=-1.5:LRA=11" in tok for tok in recorded_cmds[1])
    assert any("concat=n=3:v=0:a=1" in tok for tok in recorded_cmds[1])
    assert "copy" not in recorded_cmds[0] and "copy" not in recorded_cmds[1]


def test_v40_golden_voice_snippets_clean_and_valid():
    import json
    from src.studio.lecture_engine import V4_PEDAGOGY_DIR

    path = V4_PEDAGOGY_DIR / "golden_voice_snippets.json"
    assert path.exists()
    raw_text = path.read_text(encoding="utf-8")
    assert "H8rE8wl2Ybw" not in raw_text

    data = json.loads(raw_text)
    assert isinstance(data, list) and len(data) == 12

    asr_artifacts = ("فيها فيها", "يعني يعني", "مخد دواطية", "بني يبقى", "بستشفيات", "يقول لو", "تتتكعبل")
    forbidden_persona = (
        "يا دكاترة",
        "يا بطل",
        "يا حبيبي",
        "شفوي",
        "بيلطش",
        "ممتحن",
        "حكاية",
        "قصة",
        "سيارة",
        "دواسة",
        "محرك",
        "موتور",
        "مصنع",
    )
    for item in data:
        txt = item["snippet_text"]
        assert item["word_count"] == len(txt.split())
        assert 90 <= item["word_count"] <= 190
        for bad in asr_artifacts:
            assert bad not in txt, f"ASR artifact {bad!r} still present in {item['id']}"
        for forb in forbidden_persona:
            assert forb not in txt, f"Forbidden phrase {forb!r} present in {item['id']}"


def test_v40_orator_system_instruction_lean_and_decoupled():
    import src.studio.lecture_engine as le

    for mode in le.EPISTEMIC_MODES:
        for role in ("bottleneck_foundation", "core_deduction"):
            sys_inst = le._build_orator_system_instruction(mode, cognitive_role=role)
            assert 2000 < len(sys_inst) < 5500, f"Unexpected orator system size {len(sys_inst)} for {mode}/{role}"
            assert "الدستور المنهجي العام" not in sys_inst
            assert "عينات صوتية حقيقية للإيقاع والدفء المصري" in sys_inst


def test_v40_decoupled_pipeline_and_blueprint_failsafe(tmp_path: Path, monkeypatch):
    import json
    import src.studio.lecture_engine as le
    from scripts.inspect_v31_run import inspect_lecture_dir

    # (a) Full 3-stage decoupled pipeline: Architect -> Orator -> Surgical Patcher
    calls: list[dict] = []

    def fake_decoupled(**kwargs):
        calls.append(kwargs)
        if kwargs.get("temperature") == le.STAGE_MODEL_CONFIG["architect"]["temperature"]:
            assert kwargs.get("json_mode") is True
            assert "Medical Architect" in kwargs.get("system_instruction", "")
            return (
                json.dumps(
                    {
                        "opening_hook_idea": "آلية التآزر العصبي العضلي لحركة العينين للحفاظ على Binocular Single Vision",
                        "misconception_to_clear": "Comitant Squint ليس مجرد انحراف شكلي بل تهديد وظيفي مباشر للـ Binocular Vision",
                        "classification_rationales": [
                            {"heading": "Other Classification", "why_classified_this_way": "تقسيم حسب ثبات الانحراف في عين واحدة أو تبادله بين العينين"}
                        ],
                        "ordered_sections": [
                            {
                                "heading": "Other Classification",
                                "pathophysiology_mechanism": "في Unilateral squint يحدث كبت قشري مستمر لعين واحدة فيؤدي إلى Amblyopia، بينما في Alternating squint تتناوب العينان التثبيت فتبقى حدة الإبصار محفوظة.",
                                "core_explanation_points": ["Unilateral vs Alternating squint"],
                                "unpacked_shorthand": [],
                                "orphan_term_hints": [
                                    {"term": "Unilateral", "quick_hint": "نفس العين دايماً هي اللي بتنحرف"}
                                ],
                                "clinical_safety_gate": "",
                            },
                            {
                                "heading": "Orthoptic Treatment",
                                "pathophysiology_mechanism": "تغطية العين السليمة تجبر القشرة البصرية على استقبال الإشارة من العين المكبوتة لاستعادة المسارات العصبية ومنع Amblyopia.",
                                "core_explanation_points": ["Occlusion therapy one week per year of age"],
                                "unpacked_shorthand": [
                                    {
                                        "raw_item": "one week / year",
                                        "plain_explanation": "نغطي العين السليمة أسبوع لكل سنة من عمر الطفل عشان ننشط العين الكسولة بدون ما نضر السليمة.",
                                    }
                                ],
                                "orphan_term_hints": [],
                                "clinical_safety_gate": "تجنب التغطية الطويلة المستمرة لعدم حدوث Occlusion Amblyopia",
                            },
                        ],
                        "english_terms_to_keep": ["Squint", "Unilateral", "Alternating", "Orthoptic Treatment", "Amblyopia"],
                        "key_concepts_covered": ["Other Classification", "Orthoptic Treatment", "Occlusion Amblyopia"],
                    },
                    ensure_ascii=False,
                ),
                "gemini-3-flash-preview",
            )
        if kwargs.get("temperature") == le.STAGE_MODEL_CONFIG["orator"]["temperature"]:
            assert kwargs.get("json_mode") is False
            assert len(kwargs.get("system_instruction", "")) < 5500
            assert "الدستور المنهجي العام" not in kwargs.get("system_instruction", "")
            return (
                "<fouda_lecture>"
                "خلينا نفهم بهدوء فكرة Other Classification في حالات Squint، لأن الفرق بين Unilateral وAlternating مهم جداً، "
                "وبعدها في خطة Orthoptic Treatment بنمشي بقاعدة one week per year of age عشان نمنع Amblyopia "
                "ونحمي الـ الإنذار البصري للطفل."
                "</fouda_lecture>",
                "gemini-3-flash-preview",
            )
        assert kwargs.get("temperature") == le.STAGE_MODEL_CONFIG["auditor"]["temperature"]
        return (
            json.dumps(
                {"patches": [{"find": "الـ الإنذار البصري", "replace": "Visual Prognosis", "reason": "calque"}]},
                ensure_ascii=False,
            ),
            "gemini-3-flash-preview",
        )

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_decoupled)
    plan = {
        "lecture_title": "Comitant Squint",
        "medical_subject": "Ophthalmology",
        "segments": [
            {
                "segment_id": "seg_01",
                "title": "Classification & Orthoptic Treatment",
                "archetypes": ["clinical_reasoning_case"],
                "epistemic_mode": "clinical_algorithmic",
                "cognitive_role": "bottleneck_foundation",
                "assigned_headings": ["Other Classification", "Orthoptic Treatment"],
                "prerequisite_note": "Start from ocular alignment",
                "source_excerpt": "Other Classification: Unilateral vs Alternating. Orthoptic Treatment: one week / year. Visual Prognosis.",
                "target_words": 700,
            }
        ],
    }
    ledger = le.init_concept_ledger()
    res = le.generate_segment(
        plan,
        0,
        previous_tail="",
        api_key="k1",
        ledger=ledger,
        enable_grounding_audit=True,
        pipeline_mode="v4_decoupled",
    )
    assert len(calls) == 3
    assert res["pipeline_version"] == "v4.0"
    assert res["architect_model_used"] == "gemini-3-flash-preview"
    assert res["orator_model_used"] == "gemini-3-flash-preview"
    assert 2000 < res["orator_system_chars"] < 5500
    assert len(res["architect_blueprint"]["ordered_sections"]) == 2
    assert res["grounding_audit"]["patches_applied"] == 1
    assert "Visual Prognosis" in res["lecture"]

    ledger = le.update_concept_ledger(ledger, res)
    assert "Occlusion Amblyopia" in ledger["covered_concepts"]

    # Verify v4 telemetry inspector displays pipeline_version, blueprint sections, orator_system_chars, patches_applied
    ldir = tmp_path / "v4_lecture"
    (ldir / "segments").mkdir(parents=True)
    (ldir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    (ldir / "segments" / "seg_01.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    report = inspect_lecture_dir(ldir)
    assert "`v4.0`" in report
    assert f"`{res['orator_system_chars']}`" in report
    assert "[patches=1]" in report

    # (b) Fail-safe fallback when Architect returns corrupt JSON twice
    monkeypatch.setattr(le, "_call_gemini_with_model_info", lambda **kwargs: ("NOT JSON {{", "gemini-3-flash-preview"))
    fb_bp, fb_model = le.build_medical_blueprint(
        seg=plan["segments"][0],
        plan=plan,
        epistemic_mode="clinical_algorithmic",
        ledger=None,
        api_key="k1",
    )
    assert fb_model == "gemini-3-flash-preview"
    assert [s["heading"] for s in fb_bp["ordered_sections"]] == ["Other Classification", "Orthoptic Treatment"]
    assert all("pathophysiology_mechanism" in s and "analogy_or_mental_image" not in s for s in fb_bp["ordered_sections"])


def test_v401_no_contrived_analogies_deep_pathophysiology_and_english_titles(monkeypatch):
    import json
    import re
    import src.studio.lecture_engine as le

    assets = le.load_v4_pedagogy_assets()
    card = assets["orator_style_card"]
    assert len(card) <= 2600
    assert "يحكي قصة" not in card
    assert "تفتكر ليه الحكاية" not in card
    assert "Pathophysiology" in card
    assert "Comitant Squint" in card and "Esotropia" in card and "Exotropia" in card

    banned_re = re.compile(r"حكاية|قصة|سيارة|دواسة|محرك|موتور|مصنع")
    for sn in assets["golden_voice_snippets"]:
        assert not banned_re.search(sn["snippet_text"]), f"Banned cliché found in {sn['id']}"

    for mode in le.EPISTEMIC_MODES:
        sys_inst = le._build_orator_system_instruction(mode, "bottleneck_foundation")
        assert len(sys_inst) < 5500
        assert "vivid_analogy" not in sys_inst

    captured_calls: list[dict] = []

    def spy_call(**kwargs):
        captured_calls.append(kwargs)
        if "lecture_title" in kwargs.get("prompt", ""):
            return (
                json.dumps(
                    {
                        "lecture_title": "Comitant Squint (Non-Paralytic Strabismus)",
                        "medical_subject": "Ophthalmology",
                        "overview": "Pathophysiology and management of Comitant Squint",
                        "segments": [
                            {
                                "segment_id": "seg_01",
                                "title": "Comitant Squint — Types and Management",
                                "epistemic_mode": "mechanistic_deductive",
                                "cognitive_role": "bottleneck_foundation",
                                "assigned_headings": ["COMITANT SQUINT", "TREATMENT"],
                                "page_start": 1,
                                "page_end": 1,
                                "target_words": 900,
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                "gemini-3-flash-preview",
            )
        if kwargs.get("temperature") == le.STAGE_MODEL_CONFIG["architect"]["temperature"]:
            return (
                json.dumps(
                    {
                        "opening_hook_idea": "Physiological alignment of visual axes for binocular fusion",
                        "misconception_to_clear": "",
                        "classification_rationales": [],
                        "ordered_sections": [
                            {
                                "heading": "COMITANT SQUINT",
                                "pathophysiology_mechanism": "Extraocular muscle imbalance with preserved constant angle across gaze directions.",
                                "core_explanation_points": ["Esotropia and Exotropia mechanics"],
                                "unpacked_shorthand": [],
                                "orphan_term_hints": [],
                                "clinical_safety_gate": "",
                            }
                        ],
                        "english_terms_to_keep": ["Comitant Squint", "Esotropia", "Exotropia"],
                        "key_concepts_covered": ["Comitant Squint"],
                    },
                    ensure_ascii=False,
                ),
                "gemini-3-flash-preview",
            )
        if kwargs.get("temperature") == le.STAGE_MODEL_CONFIG["orator"]["temperature"]:
            return (
                "<fouda_lecture>خلينا نبدأ بتوضيح آلية Comitant Squint وعلاقة الحول الإنسي بخلل التوازن البصري.</fouda_lecture>",
                "gemini-3-flash-preview",
            )
        return (
            json.dumps(
                {"patches": [{"find": "الحول الإنسي", "replace": "Esotropia", "reason": "calque"}]},
                ensure_ascii=False,
            ),
            "gemini-3-flash-preview",
        )

    monkeypatch.setattr(le, "_call_gemini_with_model_info", spy_call)
    pdf_data = {
        "title": "Comitant_Squint_1p",
        "total_pages": 1,
        "total_words": 280,
        "pages": [{"page_num": 1, "text": "COMITANT SQUINT: Esotropia, Exotropia, TREATMENT", "words": 10}],
        "visual_pages": [],
        "full_text": "COMITANT SQUINT: Esotropia, Exotropia, TREATMENT",
    }
    plan = le.plan_lecture(pdf_data, "standard", api_key="k1")
    planner_prompt = captured_calls[0]["prompt"]
    assert "Strict English Medical Titles — Zero Arabic Calques" in planner_prompt

    res = le.generate_segment(
        plan,
        0,
        previous_tail="",
        api_key="k1",
        enable_grounding_audit=True,
        pipeline_mode="v4_decoupled",
    )
    architect_prompt = captured_calls[1]["prompt"]
    orator_prompt = captured_calls[2]["prompt"]
    auditor_prompt = captured_calls[3]["prompt"]

    assert "analogy_or_mental_image" not in architect_prompt
    assert "pathophysiology_mechanism" in architect_prompt
    assert "pathophysiology_mechanism" in orator_prompt
    assert "analogy_or_mental_image" not in orator_prompt
    assert "Prognosis" in auditor_prompt and "calque" in auditor_prompt
    assert "Esotropia" in res["lecture"] and "الحول الإنسي" not in res["lecture"]


def test_v41_five_stage_validators_pass_warn_fail(tmp_path: Path, monkeypatch):
    import src.studio.stage_validators as sv

    # 1. Ingestion validator: pass / warn / fail
    ing_ok = sv.validate_ingestion_stage(
        {
            "total_pages": 2,
            "total_words": 420,
            "pages": [
                {"page_num": 1, "words": 210, "digital_words": 210},
                {"page_num": 2, "words": 210, "digital_words": 5, "visual_notes": "Full OCR extracted text"},
            ],
            "enriched_page_nums": [2],
        }
    )
    assert ing_ok["status"] == "pass" and ing_ok["issues"] == []

    ing_warn = sv.validate_ingestion_stage(
        {
            "total_pages": 2,
            "total_words": 215,
            "pages": [
                {"page_num": 1, "words": 205, "digital_words": 205},
                {"page_num": 2, "words": 10, "digital_words": 10},
            ],
            "enriched_page_nums": [],
        }
    )
    assert ing_warn["status"] == "warn"
    assert ing_warn["metrics"]["empty_pages"] == 1
    assert ing_warn["metrics"]["unenriched_scanned_pages"] == 1

    ing_fail = sv.validate_ingestion_stage({"total_pages": 1, "total_words": 0, "pages": [{"page_num": 1, "words": 0}]})
    assert ing_fail["status"] == "fail"

    # 2. Plan validator: pass / warn (dup headings, <100% coverage, title calques) / fail
    plan_ok = sv.validate_plan_stage(
        {
            "lecture_title": "Comitant Squint (Non-Paralytic Strabismus)",
            "segments": [
                {"segment_id": "seg_01", "title": "Types & Etiology", "assigned_headings": ["TYPES"], "page_start": 1, "page_end": 1},
                {"segment_id": "seg_02", "title": "Management", "assigned_headings": ["TREATMENT"], "page_start": 2, "page_end": 2},
            ],
        },
        {"total_pages": 2},
    )
    assert plan_ok["status"] == "pass"

    plan_warn = sv.validate_plan_stage(
        {
            "lecture_title": "الحول المتزامن: التدبير السريري",
            "segments": [
                {"segment_id": "seg_01", "title": "Types", "assigned_headings": ["TYPES"], "page_start": 1, "page_end": 1},
                {"segment_id": "seg_02", "title": "Types Repeat", "assigned_headings": ["types"], "page_start": 1, "page_end": 1},
            ],
        },
        {"total_pages": 3},
    )
    assert plan_warn["status"] == "warn"
    assert plan_warn["metrics"]["duplicate_headings_count"] == 1
    assert plan_warn["metrics"]["page_coverage_ratio"] < 1.0
    assert len(plan_warn["metrics"]["title_arabic_calque_hits"]) >= 1

    assert sv.validate_plan_stage({"segments": []}, {"total_pages": 2})["status"] == "fail"

    # 3. Blueprint validator: pass / warn / fail
    bp_ok = sv.validate_blueprint_stage(
        {
            "ordered_sections": [
                {
                    "heading": "COMITANT SQUINT",
                    "pathophysiology_mechanism": "Extraocular muscle vector imbalance with constant angle across all gaze positions.",
                },
                {
                    "heading": "TREATMENT",
                    "pathophysiology_mechanism": "Optical correction of accommodative convergence followed by occlusion therapy to prevent amblyopia.",
                },
            ],
            "english_terms_to_keep": ["Comitant Squint", "Esotropia"],
        },
        ["Comitant Squint", "Treatment"],
    )
    assert bp_ok["status"] == "pass"
    assert bp_ok["metrics"]["heading_coverage_ratio"] == 1.0
    assert bp_ok["metrics"]["pathophysiology_populated_ratio"] == 1.0

    bp_warn = sv.validate_blueprint_stage(
        {"ordered_sections": [{"heading": "COMITANT SQUINT", "pathophysiology_mechanism": "short"}]},
        ["Comitant Squint", "Orthoptic Treatment"],
    )
    assert bp_warn["status"] == "warn"
    assert bp_warn["metrics"]["heading_coverage_ratio"] == 0.5
    assert bp_warn["metrics"]["pathophysiology_populated_ratio"] == 0.0

    assert sv.validate_blueprint_stage({"ordered_sections": []}, ["Treatment"])["status"] == "fail"

    # 4. Orator validator: pass / warn (cliché, calque, markdown, abbrev, length) / fail
    clean_spoken = " ".join(["نشرح آلية Comitant Squint وتأثير Esotropia على Binocular Vision بهدوء وترابط علمي واضح."] * 10)
    or_ok = sv.validate_orator_stage(clean_spoken, {}, target_words=len(clean_spoken.split()))
    assert or_ok["status"] == "pass"

    dirty_spoken = (
        "# عنوان\n"
        + " ".join(
            [
                "خلينا نشوف الحكاية دي كأن العين موتور، وفي حالات حول إنسي والـ الإنذار مع جرعة IV كل q8h **مهم**."
            ]
            * 6
        )
    )
    or_warn = sv.validate_orator_stage(dirty_spoken, {}, target_words=200)
    assert or_warn["status"] == "warn"
    assert len(or_warn["metrics"]["banned_cliche_hits"]) >= 2
    assert len(or_warn["metrics"]["arabic_calque_hits"]) >= 2
    assert or_warn["metrics"]["markdown_leak_count"] >= 2
    assert "IV" in or_warn["metrics"]["remaining_ambiguous_abbrevs"]

    assert sv.validate_orator_stage("كلام قصير جداً لا يكفي.", {}, target_words=500)["status"] == "fail"

    # 5. Audio validator: pass / warn (WPM > 220 truncation, WPM < 75 silence, switched) / fail
    mp3_file = tmp_path / "seg_01.mp3"
    mp3_file.write_bytes(b"ID3" + b"\xff" * 4096)
    monkeypatch.setattr(sv, "_probe_audio_duration_seconds", lambda _p: 60.0)

    aud_ok = sv.validate_audio_stage(mp3_file, " ".join(["كلمة"] * 140), {"total_chunks": 3, "model_switched": False})
    assert aud_ok["status"] == "pass"
    assert aud_ok["metrics"]["effective_wpm"] == 140.0

    aud_trunc = sv.validate_audio_stage(mp3_file, " ".join(["كلمة"] * 280), {"total_chunks": 3, "model_switched": False})
    assert aud_trunc["status"] == "warn"
    assert aud_trunc["metrics"]["effective_wpm"] == 280.0
    assert any("220" in iss for iss in aud_trunc["issues"])

    aud_slow = sv.validate_audio_stage(mp3_file, " ".join(["كلمة"] * 45), {"total_chunks": 2, "model_switched": False})
    assert aud_slow["status"] == "warn"
    assert aud_slow["metrics"]["effective_wpm"] == 45.0

    assert sv.validate_audio_stage(tmp_path / "missing.mp3", "نص", {})["status"] == "fail"


def test_v41_adaptive_ocr_dpi_retry_on_sparse_scan(tmp_path: Path, monkeypatch):
    import json
    import src.studio.pdf_parser as pp

    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 420, 520), False)
    pix.set_rect(pix.irect, (235, 235, 235))
    img_bytes = pix.tobytes("png")
    for _ in range(2):
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(20, 20, 560, 760), stream=img_bytes)
    pdf_path = tmp_path / "adaptive_scan.pdf"
    doc.save(str(pdf_path))
    doc.close()

    pdf_data = pp.extract_pdf_pages(pdf_path)
    assert pdf_data["visual_pages"] == [1, 2]

    rendered_dpi_calls: list[dict[int, int]] = []
    real_render = pp._render_pages_at_dpi

    def spy_render(source, title, page_dpi_map):
        rendered_dpi_calls.append(dict(page_dpi_map))
        return real_render(source, title, page_dpi_map)

    call_idx = {"n": 0}

    def fake_vision_json(keys, models_order, parts):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            # 180 DPI pass: page 1 returns suspiciously sparse text (<80 words), page 2 returns rich text (>=80 words)
            return json.dumps(
                {
                    "page_notes": {
                        "1": "Blurry header only with very few words",
                        "2": " ".join(["Dense medical OCR paragraph term"] * 22),
                    }
                }
            )
        # 280 DPI retry pass for page 1 only: returns rich 120-word full medical OCR
        return json.dumps({"page_notes": {"1": " ".join(["High_DPI_recovered_clinical_text"] * 120)}})

    monkeypatch.setattr(pp, "_render_pages_at_dpi", spy_render)
    monkeypatch.setattr(pp, "_request_vision_json", fake_vision_json)

    enriched = pp.enrich_pdf_visuals_with_vision(pdf_data, pdf_path, api_key="k1")
    assert rendered_dpi_calls == [{1: 180, 2: 180}, {1: 280}]
    tel = enriched["ocr_telemetry"]
    assert tel["1"]["retried_high_dpi"] is True
    assert tel["1"]["dpi_used"] == 280
    assert tel["1"]["extracted_words"] == 120
    assert tel["2"]["retried_high_dpi"] is False
    assert tel["2"]["dpi_used"] == 180
    assert "High_DPI_recovered_clinical_text" in enriched["pages"][0]["text"]


def test_v41_scorecard_and_root_cause_suspects_in_inspector(tmp_path: Path, monkeypatch):
    import json
    import src.studio.stage_validators as sv
    from scripts.inspect_v31_run import inspect_lecture_dir

    ldir = tmp_path / "lecture_scorecard_test"
    (ldir / "segments").mkdir(parents=True)
    (ldir / "audio").mkdir(parents=True)

    plan = {
        "lecture_title": "الحول المتزامن: الميكانيكا",
        "segments": [
            {
                "segment_id": "seg_01",
                "title": "Comitant Squint",
                "epistemic_mode": "mechanistic_deductive",
                "cognitive_role": "bottleneck_foundation",
                "assigned_headings": ["COMITANT SQUINT", "TREATMENT"],
                "page_start": 1,
                "page_end": 1,
                "target_words": 400,
            }
        ],
    }
    (ldir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")

    spoken = " ".join(["نشرح آلية Comitant Squint وتفاصيل الحكاية مع جرعة IV."] * 32)
    seg_json = {
        "segment_id": "seg_01",
        "pipeline_version": "v4.0",
        "epistemic_mode": "mechanistic_deductive",
        "assigned_headings": ["COMITANT SQUINT", "TREATMENT"],
        "architect_blueprint": {
            "ordered_sections": [
                {"heading": "COMITANT SQUINT", "pathophysiology_mechanism": "short"}
            ]
        },
        "orator_system_chars": 3853,
        "grounding_audit": {"ran": True, "status": "ok", "changed": False, "patches_applied": 0},
        "tts_meta": {"models_used": ["gemini-3.8-flash-tts"], "total_chunks": 4, "model_switched": False},
        "lecture": spoken,
        "word_count": len(spoken.split()),
    }
    (ldir / "segments" / "seg_01.json").write_text(json.dumps(seg_json, ensure_ascii=False), encoding="utf-8")
    (ldir / "audio" / "seg_01.mp3").write_bytes(b"ID3" + b"\xff" * 2048)

    # Simulate 30s audio for ~320 words => ~640 WPM (>220 WPM audio truncation suspect!)
    monkeypatch.setattr(sv, "_probe_audio_duration_seconds", lambda _p: 30.0)

    report = inspect_lecture_dir(ldir)
    assert "### Multi-Metric Stage Scorecard" in report
    assert "Root-Cause Suspects:" in report
    assert "`Plan` [WARN]" in report
    assert "`Architect (seg_01)` [WARN]" in report
    assert "`Orator (seg_01)` [WARN]" in report
    assert "`Audio (seg_01)` [WARN]" in report
    assert "220 WPM" in report


def test_v50_concept_density_and_depth_aware_bounds():
    import src.studio.lecture_engine as le

    dense_sheet = """
#### SECTION ONE
1. Item A
2. Item B
3. Item C
#### SECTION TWO
| Feature | Type A | Type B |
| :--- | :--- | :--- |
| Age | > 2y | Birth |
| Cause | Mechanism 1 | Mechanism 2 |
| Finding | Mild | Severe |
| Therapy | Optical | Surgery |
#### SECTION THREE
#### SECTION FOUR
#### SECTION FIVE
1. Modality 1
2. Modality 2
3. Modality 3
4. Modality 4
#### SECTION SIX
"""
    density = le.estimate_concept_density(dense_sheet)
    assert density["headings"] >= 5
    assert density["table_rows"] >= 5
    assert density["concept_units"] >= 9

    # Standard mode stays tight (1, 1) on 1-page sheet; deep mode unlocks breathing room (2, 3)
    assert le.compute_dynamic_segment_bounds(1, 350, "standard", concept_density=density["concept_units"]) == (1, 1)
    assert le.compute_dynamic_segment_bounds(1, 350, "quick", concept_density=density["concept_units"]) == (1, 1)
    assert le.compute_dynamic_segment_bounds(1, 350, "deep", concept_density=density["concept_units"]) == (2, 3)
    assert le.compute_dynamic_segment_bounds(1, 350, "deep", concept_density=6) == (2, 2)
    # Without high density, 1-page stays (1, 1) even in deep
    assert le.compute_dynamic_segment_bounds(1, 350, "deep", concept_density=2) == (1, 1)


def test_v50_unified_educator_standard_vs_deep_two_layer_grounding(tmp_path: Path, monkeypatch):
    import json
    import src.studio.lecture_engine as le
    from scripts.inspect_v31_run import inspect_lecture_dir

    # Verify v5 assets are clean and free of specialty overfitting
    v5_assets = le.load_v5_pedagogy_assets()
    assert len(v5_assets["core_prompt"]) > 800
    assert len(v5_assets["positive_transformations"]) == 2
    for forbidden_overfit in ("Comitant Squint", "الحول الإنسي", "1 week / year"):
        assert forbidden_overfit not in v5_assets["core_prompt"]
        assert forbidden_overfit not in json.dumps(v5_assets["positive_transformations"], ensure_ascii=False)

    sys_std = le._build_v5_educator_system_instruction("standard", "clinical_algorithmic")
    sys_deep = le._build_v5_educator_system_instruction("deep", "mechanistic_deductive")
    assert "### مثال 1" in sys_std and "### مثال 2" not in sys_std
    assert "### مثال 1" in sys_deep and "### مثال 2" in sys_deep

    calls: list[dict] = []

    def fake_v5_call(**kwargs):
        calls.append(kwargs)
        if kwargs.get("json_mode"):
            return ('{"patches": []}', "gemini-3-flash-preview")
        return (
            "<pedagogical_thinking>1. تأسيس الفسيولوجيا المرجعية أولاً.\n2. ربط الأعراض والعلاج بالآلية.</pedagogical_thinking>\n"
            "<fouda_lecture>"
            + " ".join(["نشرح الفسيولوجيا المرجعية لـ Heart Failure وكيف يؤدي هبوط Cardiac Output إلى تفعيل RAAS والـ Sympathetic system."] * 10)
            + "</fouda_lecture>\n"
            '<segment_ledger>{"covered_concepts": ["Heart Failure Hemodynamics"], "used_analogies": []}</segment_ledger>',
            kwargs.get("model_name", "gemini-3-flash-preview"),
        )

    monkeypatch.setattr(le, "_call_gemini_with_model_info", fake_v5_call)

    base_seg = {
        "segment_id": "seg_01",
        "title": "Heart Failure: Hemodynamics & Management",
        "epistemic_mode": "mechanistic_deductive",
        "assigned_headings": ["PATHOPHYSIOLOGY", "MANAGEMENT"],
        "prerequisite_note": "Build Starling mechanism and neurohormonal compensation first",
        "source_excerpt": "Heart Failure: Decreased Cardiac Output -> RAAS -> Diuretics, ACE inhibitors.",
        "target_words": 150,
    }

    # (a) Standard mode: exam_anchored, MEDIUM thinking, Flash model
    plan_std = {
        "lecture_title": "Heart Failure Management",
        "medical_subject": "Cardiology",
        "depth_key": "standard",
        "grounding_mode": "exam_anchored",
        "segments": [dict(base_seg)],
    }
    res_std = le.generate_segment(plan_std, 0, previous_tail="", api_key="k1", enable_grounding_audit=True)
    assert len(calls) == 2  # Unified Educator + Surgical Auditor (no Stage 1 JSON telephone game!)
    assert calls[0]["model_name"] == le.FULL_FLASH_MODELS[0]
    assert calls[0]["thinking_level"] == "MEDIUM"
    assert "Exam-Anchored Clarity" in calls[0]["prompt"]
    assert res_std["pipeline_version"] == "v5.0"
    assert res_std["grounding_mode"] == "exam_anchored"

    # (b) Deep mode: two_layer_reference, HIGH thinking, prefers Gemini Pro, auditor preserves reference physiology
    calls.clear()
    plan_deep = {
        "lecture_title": "Heart Failure Management",
        "medical_subject": "Cardiology",
        "depth_key": "deep",
        "grounding_mode": "two_layer_reference",
        "segments": [dict(base_seg)],
    }
    res_deep = le.generate_segment(plan_deep, 0, previous_tail="", api_key="k1", enable_grounding_audit=True)
    assert len(calls) == 2
    assert calls[0]["model_name"] == le.PRO_MODELS[0]
    assert calls[0]["thinking_level"] == "HIGH"
    assert "Two-Layer Reference Mastery" in calls[0]["prompt"]
    assert "two_layer_reference" in calls[1]["prompt"]
    assert res_deep["pipeline_version"] == "v5.0"
    assert res_deep["depth_key"] == "deep"
    assert res_deep["grounding_mode"] == "two_layer_reference"

    # (c) Verify telemetry inspector formats v5.0 cleanly
    ldir = tmp_path / "v5_lecture"
    (ldir / "segments").mkdir(parents=True)
    (ldir / "plan.json").write_text(json.dumps(plan_deep, ensure_ascii=False), encoding="utf-8")
    (ldir / "segments" / "seg_01.json").write_text(json.dumps(res_deep, ensure_ascii=False), encoding="utf-8")
    report = inspect_lecture_dir(ldir)
    assert "`v5.0`" in report
    assert "Unified v5.0" in report
    assert "two_layer_reference" in report


def test_v501_shared_page_heading_slicing_and_patcher_dedup_guard(monkeypatch):
    import json
    import src.studio.lecture_engine as le

    shared_page = (
        "[Page 1]\n"
        "#### SECTION ALPHA\n"
        "Alpha pathophysiology and table details.\n\n"
        "#### SECTION BETA\n"
        "Beta clinical details.\n\n"
        "#### SECTION GAMMA\n"
        "Gamma management protocol.\n"
    )
    seg1_slice = le._slice_excerpt_by_headings(
        shared_page,
        own_headings=["SECTION ALPHA"],
        next_headings=["SECTION BETA (Subdetails)", "SECTION GAMMA"],
        trim_before_own=False,
        trim_before_next=True,
    )
    seg2_slice = le._slice_excerpt_by_headings(
        shared_page,
        own_headings=["SECTION BETA (Subdetails)", "SECTION GAMMA"],
        next_headings=[],
        trim_before_own=True,
        trim_before_next=False,
    )
    assert "SECTION ALPHA" in seg1_slice
    assert "SECTION BETA" not in seg1_slice
    assert "SECTION GAMMA" not in seg1_slice
    assert "SECTION BETA" in seg2_slice and "SECTION GAMMA" in seg2_slice
    assert "SECTION ALPHA" not in seg2_slice

    # Verify surgical patcher never produces duplicate adjacent terms like 'Cataract (Cataract)'
    orig = (
        "المريض عنده Amblyopia أو كسل العين مع Cataract (مياه بيضاء خلقية) "
        "وكمان لازم نتابع الـ الإنذار بدقة شديدة طول فترة العلاج عشان نحمي الوظيفة البصرية."
    )
    monkeypatch.setattr(
        le,
        "_call_gemini_with_model_info",
        lambda **kwargs: (
            json.dumps(
                {
                    "patches": [
                        {"find": "كسل العين", "replace": "Amblyopia", "reason": "calque"},
                        {"find": "مياه بيضاء خلقية", "replace": "Cataract", "reason": "calque"},
                        {"find": "الـ الإنذار", "replace": "Prognosis", "reason": "calque"},
                    ]
                },
                ensure_ascii=False,
            ),
            "gemini-3-flash-preview",
        ),
    )
    audited, meta = le.audit_grounding_and_abbreviations(orig, "Amblyopia, Cataract, Prognosis", "k1")
    assert "Amblyopia أو Amblyopia" not in audited
    assert "Cataract (Cataract)" not in audited
    assert "Prognosis" in audited
    assert meta["patches_applied"] == 1


def test_v502_eval_lab_fixes(monkeypatch):
    import json
    import src.studio.lecture_engine as le
    import src.studio.pdf_parser as pp

    # 1. PDF fragmented boxed-column detector
    shattered = "\n".join(
        [
            "Pharm", " On m", "- C", "p", "- P", "m", "- F", "f",
            "On w", "rete", "", "Anti-", "infl", "m", "e", "x",
        ]
    )
    normal_prose = "\n".join(
        [
            "Pharmacological effects of glucocorticoids on metabolism and electrolyte balance.",
            "Carbohydrate metabolism shows hyperglycemia due to decreased peripheral glucose utilization.",
            "Protein metabolism displays a catabolic effect reducing skeletal muscle mass and causing thin limbs.",
        ]
        * 5
    )
    assert pp._looks_fragmented_layout(shattered) is True
    assert pp._looks_fragmented_layout(normal_prose) is False

    # 2. Plain-text textbook concept density detection (non-Markdown headings, bullets, pipe rows)
    textbook_slice = (
        "--- Page 1 ---\n"
        "Part 4: Adrenocortical Steroids\n"
        "Classification:\n"
        " Glucocorticoids: anti-inflammatory action.\n"
        " Mineralocorticoids: Na & water retention.\n"
        "Short-acting glucocorticoids:\n"
        "Hydrocortisone (cortisol) | 1 | 1 | 8-12 h\n"
        "Prednisone and Prednisolone | 4 | 0.5\n"
        "Methylprednisolone | 5 | 0.1\n"
        "Pharmacokinetics\n"
        " All glucocorticoids are rapidly absorbed.\n"
        "Mechanism of action\n"
        "Pharmacological effects:\n"
    )
    dens = le.estimate_concept_density(textbook_slice)
    assert dens["headings"] >= 5
    assert dens["table_rows"] >= 2
    assert dens["numbered_items"] >= 3
    assert dens["concept_units"] >= 6

    # 3. Surgical patcher blocks lay-English downgrades & biochemical acronym expansions
    orig = (
        "الكورتيزون بيعمل Induction لإنزيم PEPCK وبيسبب Striae في الجلد "
        "وممكن يتاخد IV في الطوارئ مع متابعة الـ الإنذار العام للحالة."
    )
    monkeypatch.setattr(
        le,
        "_call_gemini_with_model_info",
        lambda **kwargs: (
            json.dumps(
                {
                    "patches": [
                        {"find": "PEPCK", "replace": "Phosphoenolpyruvate Carboxykinase", "reason": "abbrev"},
                        {"find": "Striae", "replace": "Stretch marks", "reason": "calque"},
                        {"find": "IV", "replace": "Intravenous", "reason": "abbrev"},
                        {"find": "الـ الإنذار", "replace": "Prognosis", "reason": "calque"},
                    ]
                },
                ensure_ascii=False,
            ),
            "gemini-3-flash-preview",
        ),
    )
    audited, meta = le.audit_grounding_and_abbreviations(orig, "PEPCK, Striae, IV, Prognosis", "k1")
    assert "PEPCK" in audited and "Phosphoenolpyruvate Carboxykinase" not in audited
    assert "Striae" in audited and "Stretch marks" not in audited
    assert "Intravenous" in audited and "Prognosis" in audited
    assert meta["patches_applied"] == 2


def test_v60_course_factory_fact_checker_and_packager(tmp_path: Path, monkeypatch):
    import json
    import src.studio.course_packager as cp
    import src.studio.lecture_engine as le

    # 1. Model-tier resolution: experimental_free vs production_frontier (Gemini Pro & OpenAI-compat)
    monkeypatch.delenv("MEDPROFF_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("MEDPROFF_LLM_API_KEY", raising=False)
    monkeypatch.delenv("MEDPROFF_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEDPROFF_PRO_MODEL", raising=False)
    assert le.resolve_quality_tier(None) == "experimental_free"
    assert le.resolve_production_model("educator_deep", "gemini-3-flash-preview", "experimental_free") == "gemini-3-flash-preview"
    assert le.resolve_production_model("educator_deep", "gemini-3-flash-preview", "production_frontier") == le.PRO_MODELS[0]

    monkeypatch.setenv("MEDPROFF_LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("MEDPROFF_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("MEDPROFF_LLM_MODEL", "anthropic/claude-sonnet-4-5")
    assert (
        le.resolve_production_model("educator_deep", "gemini-3-flash-preview", "production_frontier")
        == "openai:anthropic/claude-sonnet-4-5"
    )
    monkeypatch.delenv("MEDPROFF_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("MEDPROFF_LLM_API_KEY", raising=False)
    monkeypatch.delenv("MEDPROFF_LLM_MODEL", raising=False)

    # 2. Independent Medical Fact-Checker catches Layer-2 biochemical mislocalization
    draft = (
        "السبب في طول مدة الـ Intermediate-acting هو إن الـ Enzymes اللي في الكبد المسؤولة عن تكسير الستيرويد، "
        "وتحديداً الـ 11β-HSD2، بتاخد وقت أطول عشان تتعامل مع الدواء."
    )
    monkeypatch.setattr(
        le,
        "_call_gemini_with_model_info",
        lambda **kwargs: (
            json.dumps(
                {
                    "patches": [
                        {
                            "find": "وتحديداً الـ 11β-HSD2",
                            "replace": "زي الـ A-ring reductases والـ CYP3A4",
                            "severity": "critical",
                            "rationale": "11β-HSD2 is renal, not hepatic catabolism.",
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            "gemini-3-flash-preview",
        ),
    )
    fixed, fc_meta = le.verify_medical_accuracy(draft, "Triamcinolone 12-36h", "k1")
    assert "A-ring reductases" in fixed and "11β-HSD2" not in fixed
    assert fc_meta["status"] == "ok" and fc_meta["patches_applied"] == 1
    assert fc_meta["issues_found"][0]["severity"] == "critical"

    # 3. Commercial Course Production Package Exporter (Voiceover + Storyboard + Exam Pack)
    def fake_packager_llm(**kwargs):
        if "slides" in kwargs.get("prompt", ""):
            return (
                json.dumps(
                    {
                        "slides": [
                            {
                                "slide_num": 1,
                                "beat_id": "seg_01_b01",
                                "spoken_cue_start": "نبدأ بشرح طبقات الـ Adrenal cortex",
                                "slide_title": "Adrenal Cortex Zones (GFR)",
                                "on_screen_bullets": [
                                    "Zona Glomerulosa -> Aldosterone",
                                    "Zona Fasciculata -> Cortisol",
                                    "Zona Reticularis -> Androgens",
                                ],
                                "visual_type": "anatomy_layers",
                                "mermaid_diagram": "flowchart TD\n  G[Zona Glomerulosa] --> F[Zona Fasciculata] --> R[Zona Reticularis]",
                                "animator_cue": "Highlight outer-to-inner concentric rings sequentially.",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                "gemini-3-flash-preview",
            )
        return (
            json.dumps(
                {
                    "mcqs": [
                        {
                            "q_num": 1,
                            "stem": "A patient with septic shock requires rapid steroid support with maximal salt retention. Which agent is most appropriate?",
                            "options": {"A": "Hydrocortisone", "B": "Dexamethasone", "C": "Betamethasone", "D": "Triamcinolone"},
                            "correct_option": "A",
                            "explanation": "Hydrocortisone has 1:1 Na+ retention potency and rapid action.",
                        }
                    ],
                    "short_written_cases": [
                        {"q_num": 1, "question": "Differentiate plasma t1/2 from biological duration of glucocorticoids.", "model_answer": "Genomic transcription persists hours after plasma clearance."}
                    ],
                    "one_page_cheat_sheet": ["GFR = Glomerulosa / Fasciculata / Reticularis", "20 mg Hydrocortisone = 5 mg Prednisolone"],
                },
                ensure_ascii=False,
            ),
            "gemini-3-flash-preview",
        )

    monkeypatch.setattr(cp, "_call_gemini_with_model_info", fake_packager_llm)
    plan = {
        "lecture_title": "Adrenocortical Steroids: Glucocorticoids",
        "medical_subject": "Pharmacology",
        "segments": [{"segment_id": "seg_01", "title": "Zones & Potency", "source_excerpt": "Hydrocortisone 20mg = Prednisolone 5mg."}],
    }
    segs = [
        {
            "segment_id": "seg_01",
            "title": "Zones & Potency",
            "lecture": "نبدأ بشرح طبقات الـ Adrenal cortex وازاي بنعطي الدواء PO أو IV في الطوارئ.\n\nالفقرة التانية بتوضح إن الـ IM والـ SC لهم امتصاص سريع.",
        }
    ]
    out_dir = tmp_path / "course_pkg"
    manifest = cp.export_course_production_package(
        plan, segs, out_dir, api_key="k1", university_name="Mansoura Faculty of Medicine"
    )
    vo_txt = (out_dir / "voiceover_script.txt").read_text(encoding="utf-8")
    assert "Oral" in vo_txt and "Intravenous" in vo_txt and "Intramuscular" in vo_txt and "Subcutaneous" in vo_txt
    assert "[PAUSE 0.6s]" in vo_txt
    assert (out_dir / "visual_storyboard.md").exists()
    assert (out_dir / "university_exam_pack.md").exists()
    assert manifest["ip_audit"]["original_content"] is True
    assert manifest["ip_audit"]["third_party_snippets_injected"] is False
    assert manifest["deliverables"]["storyboard_slides"] == 1
    assert manifest["deliverables"]["exam_mcqs"] == 1


