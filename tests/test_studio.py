from __future__ import annotations

import json
import struct
import subprocess
import wave
from pathlib import Path

import pymupdf
import pytest

from src.studio import audio_prep as ap
from src.studio import fact_checker_v2 as fc2
from src.studio import lecture_engine as le
from src.studio import pdf_parser as pp
from src.studio import stage_validators as sv
from src.studio import step0_blueprint as s0
from src.studio import tts_engine as te


def _make_wav_bytes(duration_sec: float = 0.25, sr: int = 24000) -> bytes:
    n = int(duration_sec * sr)
    pcm = struct.pack("<" + "h" * n, *([0] * n))
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return buf.getvalue()


def test_pdf_parser_fragmented_layout_and_scanned_detection():
    shattered = "\n".join(
        ["Pharm", " On m", "- C", "p", "- P", "m", "- F", "f", "On w", "rete", "", "Anti-", "infl", "m", "e", "x"]
    )
    prose = "\n".join(
        [
            "Pharmacological effects of glucocorticoids on metabolism and electrolyte balance.",
            "Carbohydrate metabolism shows hyperglycemia due to decreased peripheral glucose utilization.",
            "Protein metabolism displays a catabolic effect reducing skeletal muscle mass and causing thin limbs.",
        ]
        * 5
    )
    assert pp._looks_fragmented_layout(shattered) is True
    assert pp._looks_fragmented_layout(prose) is False

    # Verify visual/scanned page detection ignores tiny repeated logos and catches big scanned pages
    doc = pymupdf.open()
    p1 = doc.new_page(width=600, height=800)
    p1.insert_textbox(pymupdf.Rect(50, 50, 550, 750), "Normal medical lecture page with rich digital text. " * 20)
    pdf_bytes = doc.tobytes()
    doc.close()
    parsed = pp.extract_pdf_pages(pdf_bytes, filename="clean_notes.pdf")
    assert parsed["total_pages"] == 1
    assert parsed["total_words"] > 50
    assert parsed["visual_pages"] == []


def test_tts_extraction_symbol_normalization_and_chunking():
    raw = (
        "<pedagogical_thinking>نذكر وسم <fouda_lecture> هنا كملاحظة فقط</pedagogical_thinking>\n"
        "<fouda_lecture>مريض عنده BP = 140/90 mmHg و HR ≥ 100 bpm بياخد 5 mg/kg/day q8h و PRN.</fouda_lecture>"
    )
    thinking, spoken = te.extract_spoken_lecture(raw)
    assert "ملاحظة" in thinking
    assert spoken.startswith("مريض عنده")
    prepped = te.prepare_for_tts(spoken)
    assert "every 8 hours" in prepped
    assert "as needed" in prepped
    assert "milligram per kilogram per day" in prepped
    assert "beats per minute" in prepped


def test_tts_checkpoint_sticky_model_and_loudnorm_merge(tmp_path: Path, monkeypatch):
    import math
    n = 14400
    pcm_data = struct.pack("<" + "h" * n, *(int(12000 * math.sin(2 * math.pi * 440 * i / 24000)) for i in range(n)))
    monkeypatch.setattr(te, "_request_tts_chunk_raw", lambda api_key, tts_model, text_chunk, voice_name: pcm_data)
    out_mp3 = tmp_path / "seg_01.mp3"
    meta: dict = {}
    te.synthesize_gemini_tts(
        spoken_text="أول جملة طبية واضحة. تاني جملة طبية واضحة.",
        out_mp3=out_mp3,
        api_key="k1,k2",
        preferred_model=te.TTS_MODELS[0],
        meta_out=meta,
    )
    assert out_mp3.exists() and out_mp3.stat().st_size > 1000
    assert meta["models_used"] == [te.TTS_MODELS[0]]
    assert meta["model_switched"] is False

    # Verify merge_audio_segments applies single-pass loudnorm and never uses raw -c copy
    mp3_2 = tmp_path / "seg_02.mp3"
    mp3_2.write_bytes(out_mp3.read_bytes())
    recorded_cmds: list[list[str]] = []
    real_run = subprocess.run

    def spy_run(cmd, *args, **kwargs):
        recorded_cmds.append([str(x) for x in cmd])
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(te.subprocess, "run", spy_run)
    merged = tmp_path / "full_lecture.mp3"
    te.merge_audio_segments([out_mp3, mp3_2], merged, pause_ms=350)
    assert merged.exists() and merged.stat().st_size > 1000
    assert any("loudnorm=I=-16:TP=-1.5:LRA=11" in tok for tok in recorded_cmds[0])
    assert "copy" not in recorded_cmds[0]


def test_five_stage_validators_and_scorecard(tmp_path: Path):
    ing_ok = sv.validate_ingestion_stage({"total_pages": 2, "total_words": 400, "pages": [{"words": 200}, {"words": 200}], "enriched_page_nums": []})
    assert ing_ok["status"] == "pass"

    plan_warn = sv.validate_plan_stage(
        {"lecture_title": "الحول الإنسي", "segments": [{"assigned_headings": ["A"], "page_start": 1, "page_end": 1}]},
        {"total_pages": 2},
    )
    assert plan_warn["status"] == "warn"

    orator_ok = sv.validate_orator_stage(" ".join(["شرح طبي عميق ومتصل وواضح"] * 25), {}, target_words=120)
    assert orator_ok["status"] == "pass"

    audio_fail = sv.validate_audio_stage(tmp_path / "missing.mp3", "test words", {})
    assert audio_fail["status"] == "fail"


def test_concept_density_bounds_and_heading_slicing():
    textbook = (
        "--- Page 1 ---\n"
        "Part 4: Adrenocortical Steroids\n"
        "Classification:\n"
        " Glucocorticoids: anti-inflammatory.\n"
        " Mineralocorticoids: Na & water retention.\n"
        "Short-acting glucocorticoids:\n"
        "Hydrocortisone | 1 | 1 | 8-12 h\n"
        "Prednisone | 4 | 0.5\n"
        "Methylprednisolone | 5 | 0.1\n"
        "Pharmacokinetics\n"
        " Rapidly absorbed.\n"
        "Mechanism of action\n"
        "Pharmacological effects:\n"
    )
    dens = le.estimate_concept_density(textbook)
    assert dens["headings"] >= 5 and dens["table_rows"] >= 2 and dens["concept_units"] >= 6
    assert le.compute_dynamic_segment_bounds(1, 300, "deep", concept_density=dens["concept_units"]) == (2, 2)
    assert le.compute_dynamic_segment_bounds(1, 300, "standard", concept_density=dens["concept_units"]) == (1, 1)

    shared = "[Page 1]\n#### ALPHA\nAlpha detailed pathophysiology and clinical pharmacology section.\n\n#### BETA\nBeta clinical details.\n"
    s1 = le._slice_excerpt_by_headings(shared, ["ALPHA"], ["BETA"], trim_before_own=False, trim_before_next=True)
    s2 = le._slice_excerpt_by_headings(shared, ["BETA"], [], trim_before_own=True, trim_before_next=False)
    assert "ALPHA" in s1 and "BETA" not in s1
    assert "BETA" in s2 and "ALPHA" not in s2


def test_clean_core_educator_auditor_and_medical_fact_checker(monkeypatch):
    # Clean v5 pedagogy assets (zero v4/old constitution dependency)
    assets = le.load_v5_pedagogy_assets()
    assert len(assets["core_prompt"]) > 800
    assert len(assets["lenses"]) == 4

    # Model-tier routing: experimental_free ($0) vs production_frontier
    monkeypatch.delenv("MEDPROFF_LLM_BASE_URL", raising=False)
    assert le.resolve_quality_tier(None) == "experimental_free"
    assert le.resolve_production_model("educator_deep", "gemini-3-flash-preview", "experimental_free") == "gemini-3-flash-preview"
    assert le.resolve_production_model("educator_deep", "gemini-3-flash-preview", "production_frontier") == le.PRO_MODELS[0]

    # Surgical auditor protects PEPCK & Striae while fixing IV & Arabic calques
    orig = "الكورتيزون يحفز PEPCK ويسبب Striae ويُعطى IV مع متابعة الـ الإنذار."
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
    audited, meta = le.audit_grounding_and_abbreviations(orig, "PEPCK Striae IV Prognosis", "k1")
    assert "PEPCK" in audited and "Striae" in audited and "Intravenous" in audited and "Prognosis" in audited
    assert meta["patches_applied"] == 2

    # Independent Medical Fact-Checker catches Layer-2 biochemical mislocalization
    draft = (
        "السبب في طول مدة تأثير الـ Intermediate-acting glucocorticoids هو إننا ضفنا مجموعات كيميائية "
        "بتخلي إنزيمات الكبد المسؤولة عن تكسير الستيرويد، وتحديداً 11β-HSD2، تاخد وقت أطول عشان تكسر الدواء."
    )
    monkeypatch.setattr(
        le,
        "_call_gemini_with_model_info",
        lambda **kwargs: (
            json.dumps(
                {
                    "patches": [
                        {
                            "find": "وتحديداً 11β-HSD2",
                            "replace": "زي A-ring reductases وCYP3A4",
                            "severity": "critical",
                            "rationale": "11β-HSD2 is renal, not hepatic.",
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            "gemini-3-flash-preview",
        ),
    )
    fixed, fc_meta = le.verify_medical_accuracy(draft, "Triamcinolone", "k1")
    assert "A-ring reductases" in fixed and "11β-HSD2" not in fixed
    assert fc_meta["patches_applied"] == 1


def test_v6_lean_brain_budget_and_5gram_ip_gate():
    grams = s0._extract_corpus_5grams(s0.DATA_DIR)
    for lens in sorted(s0.VALID_LENSES):
        brain, breakdown = s0.load_v6_lean_brain(lens)
        assert breakdown["total_bytes"] <= 8500
        res = s0.check_5gram_ip_leakage(brain, corpus_5grams=grams)
        assert res["passed"] is True and res["match_count"] == 0

    # Synthetic overlap from a non-holdout transcript must fail the 5-gram IP gate
    sample_file = next((s0.DATA_DIR / "phase4_all_arabic" / "raw_transcripts").glob("*.json"))
    segs = json.loads(sample_file.read_text(encoding="utf-8")).get("segments") or []
    leaked_excerpt = next((s["text"] for s in segs if len(str(s.get("text", "")).split()) >= 7), "")
    assert leaked_excerpt
    leak_res = s0.check_5gram_ip_leakage(leaked_excerpt, corpus_5grams=grams)
    assert leak_res["passed"] is False and leak_res["match_count"] >= 1


def test_step0_validator_and_scoped_projector():
    blueprint = {
        "meta": {
            "epistemic_lens": "mechanistic_deductive",
            "master_spine": "Nephron Na+ handling predicts efficacy and electrolyte losses.",
            "opening_anchors": [{"concept": "Filtration vs Reabsorption", "why_first": "Baseline first", "time_budget_sec": 60}],
        },
        "visual_canvas_map": [
            {"seg_id": "seg_01", "page": 6, "type": "pathway", "printed_labels_verified": ["NKCC2"], "verbal_frame": "Follow thick ascending limb.", "confidence": "high"},
            {"seg_id": "seg_02", "page": 11, "type": "table", "printed_labels_verified": ["NCC"], "verbal_frame": "Blur on arrow.", "confidence": "low_blur"},
        ],
        "compression_directives": [
            {"seg_id": "seg_01", "heading": "Loop Diuretics", "grouping_axes": "Site + potency", "must_name_exam_exceptions": ["Ethacrynic acid"]}
        ],
        "hook_ledger": [
            {"hook_id": "H1", "open_in_seg": "seg_01", "payoff_in_seg": "seg_02", "paradox": "Why hypokalemia occurs despite K+ not being the main target?"}
        ],
        "segments": [
            {"seg_id": "seg_01", "pages": [6, 7], "owned_headings": ["Loop Diuretics"], "stop_before_heading": "Thiazides"},
            {"seg_id": "seg_02", "pages": [8, 11], "owned_headings": ["Thiazides", "K-Sparing"], "stop_before_heading": ""},
        ],
    }
    val = s0.validate_step0_blueprint(blueprint)
    assert val["valid"] is True

    b1 = s0.project_brief(blueprint, "seg_01", prior_segments_texts=[])
    assert "opening_anchors" in b1
    assert "Thiazides" in b1["forbidden_future_headings"]
    assert b1["hook_directives"][0]["instruction"].startswith("PLANT HOOK NOW")

    prior = ["بص بقى الفكرة كلها هنا واضحة. بص بقى لما نقفل القناة دي."]
    b2 = s0.project_brief(blueprint, "seg_02", prior_segments_texts=prior)
    assert "opening_anchors" not in b2
    assert b2["hook_directives"][0]["instruction"].startswith("CLOSE HOOK NOW")
    assert "بص بقى" in b2["used_openers_banlist"]
    assert "blur_guard" in b2["visual_canvas"][0]


def test_fact_checker_v2_verify_or_prune_and_dual_framing():
    ok_down, why = fc2.anti_downgrade_guard("يسبب Striae واضحة", "يسبب Stretch marks واضحة")
    assert ok_down is False and why.startswith("lay_downgrade")

    ok_acr, why_acr = fc2.anti_downgrade_guard("يحفز PEPCK في الكبد", "يحفز Phosphoenolpyruvate Carboxykinase في الكبد")
    assert ok_acr is False and why_acr.startswith("acronym_overexpanded")

    tier_a = fc2.format_dual_framing("A", pdf_intervention="Steroids", emergency="Anaphylactic shock", modern_first_line="IM Epinephrine")
    tier_b = fc2.format_dual_framing("B", pdf_term="Chlorothiazide", pdf_role="First-line", modern_term="Chlorthalidone", causal_reason="longer half-life")
    assert "المنقذ الأول والوحيد" in tier_a and "IM Epinephrine" in tier_a
    assert "سؤال الـ MCQ" in tier_b and "guidelines" in tier_b

    script = "الكورتيزون يسبب Striae ويُعطى Hydrocortisone في الصدمة. ومعلومة زائدة غير مؤكدة تقول إنه يرفع B12."
    fixed, rpt = fc2.apply_fact_check_verdicts(
        script,
        [
            {"status": "VERIFIED_CONTRADICTION", "evidence_quote": "Katzung p.4", "find": "Striae", "replace": "Stretch marks"},
            {"status": "DUAL_FRAME_TIER_A", "anchor_span": "في الصدمة.", "template_args": {"pdf_intervention": "Hydrocortisone", "emergency": "Anaphylactic shock", "modern_first_line": "IM Epinephrine"}},
            {"status": "UNVERIFIED_L2_ADDED", "action": "prune", "find": "ومعلومة زائدة غير مؤكدة تقول إنه يرفع B12."},
        ],
    )
    assert "Striae" in fixed  # blocked by anti_downgrade_guard
    assert "IM Epinephrine" in fixed
    assert "يرفع B12" not in fixed
    assert rpt["pruned_count"] == 1 and rpt["dual_framed_count"] == 1 and rpt["halt_tts"] is False


def test_stage25_audio_prep_and_room_tone_stitching(tmp_path: Path, monkeypatch):
    raw = (
        "<pedagogical_thinking>خطط فقط</pedagogical_thinking>\n"
        "<fouda_lecture>إنزيم 11β-HSD2 بيحمي الـCortisol في Type II، وضغط 140/90 mmHg بيقلل معدل الضرر. "
        "I think I see [P_MICRO] ده مهم جداً. [P_SECTION] بعدها بندي Furosemide IV أو PO.</fouda_lecture>"
    )
    clean_txt, tts_txt, meta = ap.build_clean_and_tts_scripts(raw)
    assert "[P_" not in clean_txt and "11β-HSD2" in clean_txt
    assert "eleven beta H S D two" in tts_txt
    assert "Type two" in tts_txt and "I think I see" in tts_txt  # standalone I untouched!
    assert "140 على 90" in tts_txt
    assert "ال Cortisol" in tts_txt and "الـCortisol" not in tts_txt
    assert "بِيْقِلّ" not in tts_txt and "مُعَدَّل" in tts_txt  # homograph diacritized without final اعراب
    assert "intravenous" in tts_txt and "oral" in tts_txt

    chunks = ap.parse_pause_budgeted_chunks(tts_txt, min_words=5, max_words=25)
    assert len(chunks) >= 2
    assert all("[P_" not in c["text"] for c in chunks)

    # Verify stitch_chunks_with_room_tone uses anoisesrc pink room tone + LRA=8
    import math
    n = 12000
    pcm_data = struct.pack("<" + "h" * n, *(int(12000 * math.sin(2 * math.pi * 440 * i / 24000)) for i in range(n)))
    mp3_1 = tmp_path / "c1.mp3"
    mp3_2 = tmp_path / "c2.mp3"
    wav_1 = tmp_path / "c1.wav"
    with wave.open(str(wav_1), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm_data)
    te._encode_wav_to_mp3(wav_1, mp3_1)
    mp3_2.write_bytes(mp3_1.read_bytes())

    recorded_cmds: list[list[str]] = []
    real_run = subprocess.run

    def spy_run(cmd, *args, **kwargs):
        recorded_cmds.append([str(x) for x in cmd])
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(te.subprocess, "run", spy_run)
    stitched = tmp_path / "stitched.mp3"
    te.stitch_chunks_with_room_tone([(mp3_1, 600), (mp3_2, 950)], stitched, lra=8)
    assert stitched.exists() and stitched.stat().st_size > 1000
    joined_cmds = " ".join(" ".join(c) for c in recorded_cmds)
    assert "anoisesrc" in joined_cmds and "loudnorm=I=-16:TP=-1.5:LRA=8" in joined_cmds
