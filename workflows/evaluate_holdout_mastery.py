import json
import sys
from pathlib import Path

HOLD_INPUTS_PATH = Path("data/pilot_ch02/dataset/holdout_inputs.json")
CANDIDATES_DIR = Path("data/pilot_ch02/candidates")
HOLDOUT_TRANSCRIPT_PATH = Path("data/holdout/raw_transcripts/H8rE8wl2Ybw.json")
EVAL_DIR = Path("data/pilot_ch02/eval")


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


if not HOLD_INPUTS_PATH.exists():
    raise FileNotFoundError(f"Missing {HOLD_INPUTS_PATH}. Run build_pilot_dataset.py first.")

qlora_files = sorted((CANDIDATES_DIR / "qlora").glob("*.md"))
gem_files = sorted((CANDIDATES_DIR / "gem").glob("*.md"))
if not qlora_files and not gem_files:
    raise RuntimeError(
        "No candidate explanations found in `data/pilot_ch02/candidates/qlora/*.md` or `candidates/gem/*.md`. "
        "Run NB02 on Colab and pull outputs, or add Gemini Gem outputs first."
    )

holdout_inputs = load_json(HOLD_INPUTS_PATH).get("inputs", [])

# ==============================================================================
# PHASE 1: Generic Baseline Generation (BEFORE touching holdout transcript)
# ==============================================================================
phase("1. Generate Generic Egyptian Arabic Baseline (Pre-Holdout)")
baseline_dir = CANDIDATES_DIR / "baseline"
baseline_dir.mkdir(parents=True, exist_ok=True)


async def gen_baseline(item: dict):
    iid = item["input_id"]
    out_path = baseline_dir / f"baseline_{iid}_slides.md"
    if out_path.exists():
        return str(out_path)
    prompt = (
        f"اشرح النقاط الطبية التالية لطالب طب باللهجة المصرية بأسلوب واضح ومنظم:\n"
        f"الموضوع: {item['topic']}\n"
        f"المحتوى:\n{item['slide_bullets']}"
    )
    txt = await agent(prompt, schema={"type": "string"}, role=f"Baseline [{iid}]", model="flash")
    out_path.write_text(txt, encoding="utf-8")
    return str(out_path)


baseline_paths = await parallel(holdout_inputs, gen_baseline)
log(f"Baseline ready: {len(baseline_paths)} file(s).")


# ==============================================================================
# PHASE 2: Blind Judge Evaluation against Real Fouda Holdout Lecture
# ==============================================================================
phase("2. Blind Evaluation vs Dr. Fouda Holdout Transcript")
if not HOLDOUT_TRANSCRIPT_PATH.exists():
    raise FileNotFoundError(f"Missing holdout reference transcript: {HOLDOUT_TRANSCRIPT_PATH}")

holdout_ref = load_json(HOLDOUT_TRANSCRIPT_PATH)
ref_text = "\n".join(
    f"[{s['start']:.0f}s-{s['end']:.0f}s] {s['text']}"
    for s in holdout_ref.get("segments", [])
)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "system_name": {"type": "string"},
        "structural_fidelity": {"type": "integer", "minimum": 1, "maximum": 5},
        "mechanistic_deduction": {"type": "integer", "minimum": 1, "maximum": 5},
        "socratic_engagement": {"type": "integer", "minimum": 1, "maximum": 5},
        "code_switching": {"type": "integer", "minimum": 1, "maximum": 5},
        "medical_accuracy": {"type": "integer", "minimum": 1, "maximum": 5},
        "overall_score": {"type": "number"},
        "evidence_quotes": {"type": "array", "items": {"type": "string"}},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "gaps": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "system_name",
        "structural_fidelity",
        "mechanistic_deduction",
        "socratic_engagement",
        "code_switching",
        "medical_accuracy",
        "overall_score",
        "evidence_quotes",
        "strengths",
        "gaps",
    ],
}

systems = {}
if qlora_files:
    systems["qlora_sft_dpo"] = "\n\n---\n\n".join(
        f"### {p.name}\n{p.read_text(encoding='utf-8')}" for p in qlora_files
    )
if gem_files:
    systems["gemini_pro_gem"] = "\n\n---\n\n".join(
        f"### {p.name}\n{p.read_text(encoding='utf-8')}" for p in gem_files
    )
systems["generic_baseline"] = "\n\n---\n\n".join(
    f"### {p.name}\n{p.read_text(encoding='utf-8')}" for p in sorted(baseline_dir.glob("*.md"))
)


async def judge_system(item: tuple[str, str]):
    sys_name, cand_blob = item
    prompt = (
        f"You are an expert medical pedagogy evaluator comparing candidate system `{sys_name}` against Dr. Abdel-Motaal Fouda's REAL held-out lecture on Alpha Adrenergic Blockers (`H8rE8wl2Ybw`).\n"
        "Note: the reference transcript is raw Whisper ASR output, so ignore minor ASR typos in English terms and judge the professor's true structure, reasoning, Socratic style, and code-switching.\n\n"
        "Score 1 to 5 on each criterion with quoted evidence:\n"
        "1. `structural_fidelity`: Prerequisite foundation before drugs, causal flow matching Fouda.\n"
        "2. `mechanistic_deduction`: Deducing actions, uses, adverse effects, contraindications from receptor mechanism instead of rote bullet listing.\n"
        "3. `socratic_engagement`: Student-voice questions, exam/clinical warnings, active thinking.\n"
        "4. `code_switching`: Calm academic Egyptian Arabic + precise English medical terms.\n"
        "5. `medical_accuracy`: Zero hallucinated pharmacology.\n\n"
        f"Dr. Fouda Reference Transcript:\n{ref_text[:28000]}\n\n"
        f"Candidate System ({sys_name}) Outputs:\n{cand_blob[:24000]}"
    )
    return await agent(prompt, schema=JUDGE_SCHEMA, role=f"Blind Judge [{sys_name}]", model="pro")


eval_results = await parallel(list(systems.items()), judge_system)
EVAL_DIR.mkdir(parents=True, exist_ok=True)
save_json(EVAL_DIR / "holdout_report.json", {"results": eval_results})

md_lines = ["# تقييم الاختبار الأعمى على المحاضرة المحجوبة (Holdout Evaluation Report)\n"]
for r in eval_results:
    md_lines.append(
        f"## System: `{r['system_name']}` — Overall: **{r['overall_score']}/5**\n"
        f"- Structural Fidelity: {r['structural_fidelity']}/5\n"
        f"- Mechanistic Deduction: {r['mechanistic_deduction']}/5\n"
        f"- Socratic Engagement: {r['socratic_engagement']}/5\n"
        f"- Code-Switching: {r['code_switching']}/5\n"
        f"- Medical Accuracy: {r['medical_accuracy']}/5\n\n"
        f"**Strengths:**\n" + "\n".join(f"- {s}" for s in r["strengths"]) + "\n\n"
        f"**Gaps:**\n" + "\n".join(f"- {g}" for g in r["gaps"]) + "\n\n"
        f"**Evidence Quotes:**\n" + "\n".join(f"> {q}" for q in r["evidence_quotes"]) + "\n"
    )
(EVAL_DIR / "holdout_report.md").write_text("\n---\n\n".join(md_lines), encoding="utf-8")
log(f"Saved holdout evaluation report to {EVAL_DIR / 'holdout_report.md'}")
