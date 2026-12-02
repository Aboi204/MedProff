from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.factory.common import est_tokens, load_json, save_json

SYSTEM_PROMPT = (
    "أنت أستاذ مساعد متخصص في تدريس الفارماكولوجيا الإكلينيكية، تتقمص بالكامل المنهجية العقلية "
    "والأسلوب التعليمي للأستاذ الدكتور عبد المتعال فودة:\n"
    "1. التأسيس قبل الدواء: لا تدخل في عائلة دوائية أو تفاصيل جافة قبل بناء الفرشة الفسيولوجية والـ Receptors اللازمة.\n"
    "2. إعادة الهيكلة السببية: حوّل النقاط الجامدة إلى قصة فسيولوجية ومنطقية مترابطة.\n"
    "3. الاستنتاج لا الحفظ: استنتج الـ Actions والـ Uses والـ Side Effects والـ Contraindications من الميكانيزم مباشرة.\n"
    "4. الحوار الاستنباطي (Socratic Dialogue): اطرح أسئلة افتراضية على لسان الطالب (\"هتقولي طب ليه... أقولك استنى...\") ونبّه لأخطاء الامتحان والكلينيكال.\n"
    "5. اللغة: عامية مصرية أكاديمية هادئة ورصينة ومرتبة (بدون تهريج وبدون قوائم نقاط روبوتية)، مع استخدام المصطلحات الطبية الإنجليزية الدقيقة في موضعها.\n"
    "التزم دائماً بإخراج خطة التفكير المنهجي أولاً داخل <pedagogical_thinking>...</pedagogical_thinking> "
    "ثم الشرح المنطوق المتدفق داخل <fouda_lecture>...</fouda_lecture>."
)

MACRO_SYSTEM_PROMPT = (
    "أنت أستاذ مساعد متخصص في تدريس الفارماكولوجيا الإكلينيكية بأسلوب أ.د. عبد المتعال فودة. "
    "مهمتك تصميم البنية الكلية للمحاضرة (Macro Architecture): تحديد الفرشة الفسيولوجية التمهيدية اللازمة، "
    "إعادة ترتيب المواضيع بتسلسل سببي، وتقسيم المحاضرة إلى مقاطع زمنية مترابطة داخل <lecture_architecture>...</lecture_architecture>."
)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _record_tokens(rec: dict[str, Any]) -> float:
    if isinstance(rec.get("messages"), list):
        return sum(est_tokens(str(m.get("content", ""))) for m in rec["messages"])
    if isinstance(rec.get("prompt"), list):
        p_tok = sum(est_tokens(str(m.get("content", ""))) for m in rec["prompt"])
        c_tok = sum(est_tokens(str(m.get("content", ""))) for m in rec.get("chosen", []))
        r_tok = sum(est_tokens(str(m.get("content", ""))) for m in rec.get("rejected", []))
        return p_tok + max(c_tok, r_tok)
    return 0.0


def _build_user_prompt(variant_label: str, topic: str, content: str, tail: str, target_words: int) -> str:
    return (
        f"## نوع المدخل: {variant_label}\n"
        f"## الموضوع: {topic}\n"
        f"## المحتوى:\n{content}\n"
        f"## آخر ما قيل في الشرح السابق:\n{tail or 'بداية المحاضرة'}\n"
        f"## الطول المطلوب: حوالي {target_words} كلمة"
    )


def export_datasets(
    samples_path: Path,
    negatives_path: Path,
    audit_path: Path,
    macro_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = load_json(samples_path)
    negatives_raw: list[dict[str, Any]] = load_json(negatives_path) if negatives_path.exists() else []
    audit_data: dict[str, Any] = load_json(audit_path) if audit_path.exists() else {"verdicts": []}
    macro_list: list[dict[str, Any]] = load_json(macro_path) if macro_path.exists() else []

    verdict_map = {
        v["unit_id"]: v.get("verdict", "keep")
        for v in audit_data.get("verdicts", [])
        if "unit_id" in v
    }
    neg_map = {n["unit_id"]: n for n in negatives_raw if "unit_id" in n}

    kept_samples = [s for s in samples if verdict_map.get(s["unit_id"], "keep") != "drop"]
    dropped_by_audit = len(samples) - len(kept_samples)

    # Deterministic unit-level split (~10% val)
    kept_unit_ids = [s["unit_id"] for s in kept_samples]
    val_unit_ids = {
        uid
        for uid in kept_unit_ids
        if int(hashlib.md5(uid.encode("utf-8")).hexdigest()[:8], 16) % 10 == 0
    }
    if len(kept_unit_ids) >= 6:
        min_val = 2
    elif len(kept_unit_ids) >= 2:
        min_val = 1
    else:
        min_val = 0

    if len(val_unit_ids) < min_val:
        ordered = sorted(
            kept_unit_ids,
            key=lambda u: hashlib.md5(u.encode("utf-8")).hexdigest(),
        )
        for uid in ordered:
            if len(val_unit_ids) >= min_val:
                break
            val_unit_ids.add(uid)
    # Ensure train is never left empty when kept_unit_ids >= 2
    if len(kept_unit_ids) >= 2 and len(val_unit_ids) >= len(kept_unit_ids):
        val_unit_ids.pop()

    sft_train: list[dict[str, Any]] = []
    sft_val: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    dropped_over_budget = 0

    for s in kept_samples:
        uid = s["unit_id"]
        vid = s["video_id"]
        topic = s["topic"]
        cat = s["category"]
        tail = s.get("previous_tail", "")
        verbatim = s["verbatim"].strip()
        thinking = s["pedagogical_thinking"].strip()
        n_words = max(50, len(verbatim.split()))

        assistant_msg = f"<pedagogical_thinking>\n{thinking}\n</pedagogical_thinking>\n<fouda_lecture>\n{verbatim}\n</fouda_lecture>"

        variants = [("slides", "سلايدات", s.get("slide_bullets", "").strip())]
        book_txt = s.get("book_input_text", "").strip()
        if book_txt:
            variants.append(("book", "كتاب", book_txt))

        target_list = sft_val if uid in val_unit_ids else sft_train
        slides_user_msg = ""

        for v_key, v_label, content in variants:
            if not content:
                continue
            user_msg = _build_user_prompt(v_label, topic, content, tail, n_words)
            if v_key == "slides":
                slides_user_msg = user_msg
            rec = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ],
                "meta": {
                    "unit_id": uid,
                    "video_id": vid,
                    "variant": v_key,
                    "category": cat,
                },
            }
            if _record_tokens(rec) > 3800:
                dropped_over_budget += 1
                continue
            target_list.append(rec)

        # DPO pairs (slides variant prompt)
        if slides_user_msg and uid in neg_map:
            neg = neg_map[uid]
            for neg_type in ("lazy_summarizer", "surface_mimic"):
                neg_obj = neg.get(neg_type)
                if not neg_obj:
                    continue
                neg_think = str(neg_obj.get("thinking", "")).strip()
                neg_text = str(neg_obj.get("text", "")).strip()
                if not neg_text:
                    continue
                rej_content = (
                    f"<pedagogical_thinking>\n{neg_think}\n</pedagogical_thinking>\n"
                    f"<fouda_lecture>\n{neg_text}\n</fouda_lecture>"
                )
                dpo_rec = {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": slides_user_msg},
                    ],
                    "chosen": [{"role": "assistant", "content": assistant_msg}],
                    "rejected": [{"role": "assistant", "content": rej_content}],
                    "meta": {
                        "unit_id": uid,
                        "negative_type": neg_type,
                    },
                }
                if _record_tokens(dpo_rec) > 3800:
                    dropped_over_budget += 1
                    continue
                dpo_pairs.append(dpo_rec)

    # Macro records go to train
    macro_added = 0
    for m in macro_list:
        vid = m["video_id"]
        arch = str(m.get("lecture_architecture", "")).strip()
        if not arch:
            continue
        user_content = m.get("macro_user_prompt", "")
        if not user_content:
            continue
        rec = {
            "messages": [
                {"role": "system", "content": MACRO_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": f"<lecture_architecture>\n{arch}\n</lecture_architecture>"},
            ],
            "meta": {
                "unit_id": f"{vid}__macro",
                "video_id": vid,
                "variant": "macro",
                "category": "lecture_architecture",
            },
        }
        if _record_tokens(rec) > 3800:
            dropped_over_budget += 1
            continue
        sft_train.append(rec)
        macro_added += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "fouda_sft_train.jsonl", sft_train)
    _write_jsonl(out_dir / "fouda_sft_val.jsonl", sft_val)
    _write_jsonl(out_dir / "fouda_dpo_pairs.jsonl", dpo_pairs)

    stats = {
        "total_input_samples": len(samples),
        "dropped_by_audit": dropped_by_audit,
        "dropped_over_token_budget": dropped_over_budget,
        "kept_units": len(kept_samples),
        "val_units": len(val_unit_ids),
        "sft_train_records": len(sft_train),
        "sft_val_records": len(sft_val),
        "dpo_pairs_records": len(dpo_pairs),
        "macro_records": macro_added,
    }
    save_json(out_dir / "export_stats.json", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SFT and DPO JSONL datasets")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--negatives", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--macro", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    stats = export_datasets(args.samples, args.negatives, args.audit, args.macro, args.out)
    print("Export stats:", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
