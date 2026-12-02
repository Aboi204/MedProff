from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.factory.check_leakage import check_leakage
from src.factory.chunk_transcripts import chunk_transcripts
from src.factory.common import (
    PILOT_DIR,
    est_tokens,
    load_json,
    verbatim_ratio,
)
from src.factory.vtt_to_raw import parse_vtt_to_raw

MANIFEST_PATH = PILOT_DIR / "pilot_manifest.json"
BOOK_SECTIONS = PILOT_DIR / "book_sections.json"
GLOSSARY_PATH = PILOT_DIR / "ans_medical_glossary.json"


def test_manifest_structure_and_holdout():
    assert MANIFEST_PATH.exists(), "pilot_manifest.json missing"
    m = load_json(MANIFEST_PATH)
    videos = m["videos"]
    train = [v for v in videos if v["split"] == "train"]
    holdout = [v for v in videos if v["split"] == "holdout"]
    assert len(train) == 5
    assert len(holdout) == 1
    assert holdout[0]["video_id"] == "H8rE8wl2Ybw"

    vid_ids = {v["video_id"] for v in videos}
    assert len(vid_ids) == 6
    excl_ids = {e["video_id"] for e in m.get("excluded_duplicates", [])}
    assert vid_ids.isdisjoint(excl_ids)


def test_book_and_glossary():
    assert BOOK_SECTIONS.exists(), "book_sections.json missing"
    sections = load_json(BOOK_SECTIONS)
    assert len(sections) >= 20
    total_chars = sum(len(s["text"]) for s in sections)
    assert total_chars > 20_000

    assert GLOSSARY_PATH.exists(), "ans_medical_glossary.json missing"
    glossary = load_json(GLOSSARY_PATH)
    assert len(glossary["terms"]) >= 50

    m = load_json(MANIFEST_PATH)
    prompt = m.get("whisper_initial_prompt", "")
    assert 50 < len(prompt) <= 800


def test_verbatim_ratio_gates():
    s = "طيب بداية كده انت عارف من سنة اولى ان النورإبينفرين بيشتغل على الالفا ريسبتورز"
    assert verbatim_ratio(s, s, []) == 1.0

    raw = "طيب هنا بندي البيتا بلوكرز عشان نقفل الريسبتور ده"
    restored = "طيب هنا بندي beta blockers عشان نقفل الريسبتور ده"
    fixes = [{"from": "البيتا بلوكرز", "to": "beta blockers"}]
    assert verbatim_ratio(raw, restored, fixes) >= 0.90

    msa_paraphrase = "في هذه الحالة نقوم بإعطاء حاصرات مستقبلات بيتا لغلق هذا المستقبل الدوائي"
    assert verbatim_ratio(raw, msa_paraphrase, fixes) < 0.90


def test_vtt_to_raw_smoke():
    vtt = PILOT_DIR / "yt_captions" / "2rsFkNBmkfw.ar-orig.vtt"
    if not vtt.exists():
        pytest.skip("Smoke VTT not downloaded yet")
    raw = parse_vtt_to_raw(vtt, "2rsFkNBmkfw")
    assert raw["model"] == "yt-ar-orig"
    assert len(raw["segments"]) > 10
    # Ensure consecutive segments aren't exact duplicates
    texts = [s["text"] for s in raw["segments"]]
    assert sum(1 for i in range(1, len(texts)) if texts[i] == texts[i - 1]) == 0


def test_chunker_refuses_holdout(tmp_path: Path):
    fake_holdout = tmp_path / "H8rE8wl2Ybw.json"
    fake_holdout.write_text(
        json.dumps({"video_id": "H8rE8wl2Ybw", "segments": [{"id": 1, "start": 0, "end": 5, "text": "test"}]}),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        chunk_transcripts(tmp_path)


@pytest.mark.parametrize(
    "ds_dir",
    [
        PILOT_DIR / "smoke_out" / "dataset",
        PILOT_DIR / "dataset",
    ],
)
def test_exported_datasets_integrity(ds_dir: Path):
    train_p = ds_dir / "fouda_sft_train.jsonl"
    if not train_p.exists():
        pytest.skip(f"Dataset not built yet at {ds_dir}")

    errors = check_leakage(ds_dir)
    assert not errors, f"Leakage detected: {errors}"

    stats = load_json(ds_dir / "export_stats.json")
    for fname in ("fouda_sft_train.jsonl", "fouda_sft_val.jsonl"):
        fp = ds_dir / fname
        assert fp.exists()
        lines = [ln for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if fname == "fouda_sft_val.jsonl" and stats.get("kept_units", 0) < 2:
            assert len(lines) == 0
        else:
            assert len(lines) > 0, f"{fp} is empty"
        for ln in lines:
            rec = json.loads(ln)
            assert "messages" in rec and len(rec["messages"]) == 3
            assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant"]
            tok = sum(est_tokens(m["content"]) for m in rec["messages"])
            assert tok <= 3800
            if rec.get("meta", {}).get("variant") != "macro":
                asst = rec["messages"][2]["content"]
                assert "<pedagogical_thinking>" in asst and "<fouda_lecture>" in asst

    dpo_p = ds_dir / "fouda_dpo_pairs.jsonl"
    assert dpo_p.exists()
    dpo_lines = [ln for ln in dpo_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(dpo_lines) > 0
    for ln in dpo_lines:
        rec = json.loads(ln)
        assert set(rec.keys()) >= {"prompt", "chosen", "rejected", "meta"}
        p_tok = sum(est_tokens(m["content"]) for m in rec["prompt"])
        c_tok = sum(est_tokens(m["content"]) for m in rec["chosen"])
        r_tok = sum(est_tokens(m["content"]) for m in rec["rejected"])
        assert (p_tok + max(c_tok, r_tok)) <= 3800
