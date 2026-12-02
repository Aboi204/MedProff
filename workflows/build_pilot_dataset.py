import asyncio
import json
import re
import subprocess
import sys
import difflib
from pathlib import Path

# Note: run_workflow scripts execute in their own Python process and cannot import local packages directly.
# Deterministic helpers are kept self-contained here or invoked via src/factory/*.py subprocesses.

args = globals().get("args", {}) or {}
SMOKE = bool(args.get("smoke", False))
RAW_DIR = Path(args.get("raw_dir") or ("data/pilot_ch02/smoke/raw_transcripts" if SMOKE else "data/pilot_ch02/raw_transcripts"))
OUT_DIR = Path(args.get("out_dir") or ("data/pilot_ch02/smoke_out" if SMOKE else "data/pilot_ch02"))
LIMIT_VIDEOS = args.get("limit_videos")
LIMIT_CHUNKS = args.get("limit_chunks")
LIMIT_UNITS = args.get("limit_units")

BOOK_SECTIONS_PATH = Path("data/pilot_ch02/book_sections.json")
BOOK_INDEX_PATH = Path("data/pilot_ch02/book_index.json")
GLOSSARY_PATH = Path("data/pilot_ch02/ans_medical_glossary.json")
HOLDOUT_INPUTS_PATH = Path("data/pilot_ch02/dataset/holdout_inputs.json")

VERBATIM_GATE = 0.90
_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_BRACKET_NOISE_RE = re.compile(r"\[(?:موسيقى|Music|تصفيق|Applause|ضحك|Laughter|__+)\]", re.IGNORECASE)
_ANY_BRACKET_RE = re.compile(r"\[[^\]]{1,40}\]")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def normalize_ar(token: str) -> str:
    t = _TASHKEEL_RE.sub("", token)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[^\u0600-\u06FF0-9]", "", t)


def arabic_tokens(text: str) -> list[str]:
    stripped = _ANY_BRACKET_RE.sub(" ", text)
    out = []
    for tok in stripped.split():
        if _ARABIC_CHAR_RE.search(tok):
            n = normalize_ar(tok)
            if n:
                out.append(n)
    return out


def clean_noise(text: str) -> str:
    t = _BRACKET_NOISE_RE.sub(" ", text)
    t = re.sub(r"\s+", " ", t).strip()
    words = t.split()
    if len(words) >= 6:
        out = []
        i = 0
        while i < len(words):
            collapsed = False
            max_n = min(12, (len(words) - i) // 2)
            for n in range(max_n, 2, -1):
                if words[i : i + n] == words[i + n : i + 2 * n]:
                    out.extend(words[i : i + n])
                    i += 2 * n
                    while i + n <= len(words) and words[i : i + n] == out[-n:]:
                        i += n
                    collapsed = True
                    break
            if not collapsed:
                out.append(words[i])
                i += 1
        t = " ".join(out)
    return t.strip()


def compute_verbatim_ratio(raw: str, restored: str, term_fixes: list[dict]) -> float:
    raw_toks = arabic_tokens(raw)
    res_toks = arabic_tokens(restored)
    if term_fixes:
        from_toks = {tok for fx in term_fixes for tok in arabic_tokens(fx.get("from", ""))}
        to_toks = {tok for fx in term_fixes for tok in arabic_tokens(fx.get("to", ""))}
        if from_toks:
            raw_toks = [t for t in raw_toks if t not in from_toks]
        if to_toks:
            res_toks = [t for t in res_toks if t not in to_toks]
    if not raw_toks and not res_toks:
        return 1.0
    if not raw_toks or not res_toks:
        return 0.0
    return difflib.SequenceMatcher(None, raw_toks, res_toks).ratio()


async def batched(items, fn, size=8):
    results = []
    for i in range(0, len(items), size):
        batch = items[i : i + size]
        res = await parallel(batch, fn)
        results.extend(res)
    return results


# Guard against touching data/holdout
assert "holdout" not in str(RAW_DIR).lower(), "Refusing holdout RAW_DIR"


# ==============================================================================
# PHASE 0: Holdout Input Builder (Book-Only)
# ==============================================================================
phase("0. Holdout Input Builder (Book-Only)")
if HOLDOUT_INPUTS_PATH.exists():
    log(f"Checkpoint hit: {HOLDOUT_INPUTS_PATH} already exists.")
else:
    holdout_schema = {
        "type": "object",
        "properties": {
            "inputs": {
                "type": "array",
                "minItems": 4,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "input_id": {"type": "string"},
                        "topic": {"type": "string"},
                        "book_input_text": {"type": "string"},
                        "slide_bullets": {"type": "string"},
                    },
                    "required": ["input_id", "topic", "book_input_text", "slide_bullets"],
                },
            }
        },
        "required": ["inputs"],
    }
    holdout_prompt = (
        "You are building blind evaluation inputs strictly from the pharmacology textbook.\n"
        "STRICT RULE: NEVER read, list, or open anything under `data/holdout/`.\n"
        "1. Read `data/pilot_ch02/book_index.json` to locate all sections covering Alpha-adrenergic blockers "
        "(e.g., non-selective alpha blockers like phenoxybenzamine/phentolamine, selective alpha-1 blockers like prazosin, alpha-2 blockers like yohimbine, clinical uses, adverse effects, first-dose phenomenon, epinephrine reversal).\n"
        "2. Read the exact text of those sections from `data/pilot_ch02/book_sections.json`.\n"
        "3. Produce 4 to 8 coherent study inputs (`inputs`). For each:\n"
        "   - `input_id`: e.g. `holdout_alpha_01`, `holdout_alpha_02`, ...\n"
        "   - `topic`: clear English topic name.\n"
        "   - `book_input_text`: verbatim excerpt copied directly from `book_sections.json` (do NOT paraphrase).\n"
        "   - `slide_bullets`: concise dense student-slide bullet points derived ONLY from `book_input_text`.\n"
    )
    h_res = await agent(holdout_prompt, schema=holdout_schema, role="Holdout Input Builder", model="pro")
    save_json(HOLDOUT_INPUTS_PATH, h_res)
    log(f"Generated {len(h_res['inputs'])} holdout inputs -> {HOLDOUT_INPUTS_PATH}")


# ==============================================================================
# PHASE 1: Parallel Bilingual Transcript Restoration
# ==============================================================================
phase("1. Parallel Bilingual Transcript Restoration")
restored_dir = OUT_DIR / "restored"
chunks_dir = restored_dir / "chunks"
chunks_input_path = restored_dir / "chunks_input.json"

chunk_cmd = [sys.executable, "src/factory/chunk_transcripts.py", str(RAW_DIR), str(chunks_input_path)]
if LIMIT_VIDEOS is not None:
    chunk_cmd += ["--limit-videos", str(LIMIT_VIDEOS)]
if LIMIT_CHUNKS is not None:
    chunk_cmd += ["--limit-chunks", str(LIMIT_CHUNKS)]
subprocess.run(chunk_cmd, check=True)

chunks = load_json(chunks_input_path)
glossary_terms = [t["term"] for t in load_json(GLOSSARY_PATH).get("terms", [])[:300]]
book_titles = [f"{s['section_id']}: {s['title']}" for s in load_json(BOOK_INDEX_PATH)]

RESTORED_CHUNK_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["id", "text"],
            },
        },
        "term_fixes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "from": {"type": "string"},
                    "to": {"type": "string"},
                },
                "required": ["from", "to"],
            },
        },
    },
    "required": ["segments", "term_fixes"],
}


def chunk_ckpt_path(chunk_id: str) -> Path:
    safe_name = chunk_id.replace("#", "__")
    return chunks_dir / f"{safe_name}.json"


async def restore_one_chunk(chunk: dict):
    cid = chunk["chunk_id"]
    ckpt = chunk_ckpt_path(cid)
    if ckpt.exists():
        return load_json(ckpt)

    raw_segs = chunk["segments"]
    raw_ids = [s["id"] for s in raw_segs]
    raw_concat = " ".join(s["text"] for s in raw_segs)

    base_prompt = (
        f"You are restoring ASR transcript chunk `{cid}` of Dr. Abdel-Motaal Fouda's lecture `{chunk.get('title','')}`.\n"
        "RULES FROM GEMINI.md (MANDATORY):\n"
        "1. NEVER rewrite, modernize into MSA/فصحى, summarize, or paraphrase Dr. Fouda's spoken Egyptian Arabic phrasing.\n"
        "2. ONLY fix phonetically garbled or missing English medical/pharmacological terms (using the glossary & book titles below) and remove ASR noise like `[موسيقى]` or repeated stutters.\n"
        "3. Return the EXACT same segment `id` integers in the same order.\n"
        "4. Record every English term replacement in `term_fixes` (`from` -> `to`) so our automated verbatim gate excludes repaired terms when computing Arabic overlap.\n\n"
        f"Top 300 ANS Glossary Terms:\n{', '.join(glossary_terms)}\n\n"
        f"Book Section Titles:\n" + "\n".join(book_titles[:80]) + "\n\n"
        f"Input Segments JSON:\n{json.dumps(raw_segs, ensure_ascii=False)}"
    )

    try:
        res = await agent(base_prompt, schema=RESTORED_CHUNK_SCHEMA, role=f"Restorer [{cid}]", model="flash")
        got_ids = [s["id"] for s in res.get("segments", [])]
        res_concat = " ".join(s["text"] for s in res.get("segments", []))
        ratio = compute_verbatim_ratio(raw_concat, res_concat, res.get("term_fixes", []))

        if got_ids != raw_ids or ratio < VERBATIM_GATE:
            retry_prompt = (
                base_prompt
                + f"\n\nPREVIOUS ATTEMPT FAILED GATE: id_match={got_ids == raw_ids}, verbatim_ratio={ratio:.3f} (must be >= {VERBATIM_GATE}). "
                "Keep EVERY Arabic word verbatim and ensure exact segment IDs match."
            )
            res = await agent(retry_prompt, schema=RESTORED_CHUNK_SCHEMA, role=f"Restorer Retry [{cid}]", model="flash")
            got_ids = [s["id"] for s in res.get("segments", [])]
            res_concat = " ".join(s["text"] for s in res.get("segments", []))
            ratio = compute_verbatim_ratio(raw_concat, res_concat, res.get("term_fixes", []))

        if got_ids != raw_ids or ratio < VERBATIM_GATE:
            fallback_segs = [{"id": s["id"], "start": s["start"], "end": s["end"], "text": clean_noise(s["text"])} for s in raw_segs]
            out = {"chunk_id": cid, "video_id": chunk["video_id"], "status": "raw_fallback", "verbatim_ratio": round(ratio, 4), "segments": fallback_segs, "term_fixes": []}
        else:
            id_to_meta = {s["id"]: (s["start"], s["end"]) for s in raw_segs}
            merged_segs = [
                {
                    "id": s["id"],
                    "start": id_to_meta[s["id"]][0],
                    "end": id_to_meta[s["id"]][1],
                    "text": clean_noise(s["text"]),
                }
                for s in res["segments"]
            ]
            out = {"chunk_id": cid, "video_id": chunk["video_id"], "status": "passed", "verbatim_ratio": round(ratio, 4), "segments": merged_segs, "term_fixes": res.get("term_fixes", [])}
        save_json(ckpt, out)
        return out
    except Exception as exc:
        return {"_error": f"{cid}: {exc}", "chunk_id": cid, "video_id": chunk["video_id"]}


restored_chunk_results = await batched(chunks, restore_one_chunk, size=8)
for r in restored_chunk_results:
    if "_error" in r:
        log(f"[ERROR] Phase 1: {r['_error']}")

valid_chunks = [r for r in restored_chunk_results if "_error" not in r]
by_vid: dict[str, list[dict]] = {}
for c in valid_chunks:
    by_vid.setdefault(c["video_id"], []).append(c)

restored_video_paths: dict[str, Path] = {}
pass_cnt = sum(1 for c in valid_chunks if c["status"] == "passed")
fb_cnt = sum(1 for c in valid_chunks if c["status"] == "raw_fallback")
log(f"Phase 1 stats: passed={pass_cnt}, raw_fallback={fb_cnt}, errors={len(restored_chunk_results) - len(valid_chunks)}")

for vid, vchunks in by_vid.items():
    raw_meta = load_json(RAW_DIR / f"{vid}.json")
    all_segs = []
    chunk_stats = []
    for c in sorted(vchunks, key=lambda x: int(x["chunk_id"].split("#")[1])):
        all_segs.extend(c["segments"])
        chunk_stats.append({"chunk_id": c["chunk_id"], "status": c["status"], "verbatim_ratio": c["verbatim_ratio"], "fixes": len(c.get("term_fixes", []))})
    out_path = restored_dir / f"{vid}.json"
    save_json(
        out_path,
        {
            "video_id": vid,
            "title": raw_meta.get("title", vid),
            "duration": raw_meta.get("duration", 0),
            "segments": all_segs,
            "chunk_stats": chunk_stats,
        },
    )
    restored_video_paths[vid] = out_path


# ==============================================================================
# PHASE 2: Semantic Book-to-Lecture Alignment
# ==============================================================================
phase("2. Semantic Book-to-Lecture Alignment")
units_dir = OUT_DIR / "units"
aligned_units_path = units_dir / "aligned_units.json"

ALIGN_CATEGORIES = [
    "physiology_foundation",
    "prerequisite_expansion",
    "receptor_mechanism",
    "drug_class_master",
    "comparison_table",
    "clinical_management",
    "adverse_effects_pearls",
    "lecture_opening_or_recap",
]

ALIGNED_UNITS_SCHEMA = {
    "type": "object",
    "properties": {
        "units": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "unit_id": {"type": "string"},
                    "seg_start": {"type": "integer"},
                    "seg_end": {"type": "integer"},
                    "topic": {"type": "string"},
                    "category": {"type": "string", "enum": ALIGN_CATEGORIES},
                    "book_section_ids": {"type": "array", "items": {"type": "string"}},
                    "off_book_notes": {"type": "string"},
                },
                "required": ["unit_id", "seg_start", "seg_end", "topic", "category", "book_section_ids", "off_book_notes"],
            },
        }
    },
    "required": ["units"],
}


def validate_contiguous(units: list[dict], seg_ids: list[int]) -> tuple[bool, str]:
    if not units:
        return False, "No units returned."
    first_id, last_id = seg_ids[0], seg_ids[-1]
    if units[0]["seg_start"] != first_id:
        return False, f"First unit starts at {units[0]['seg_start']}, expected {first_id}."
    if units[-1]["seg_end"] != last_id:
        return False, f"Last unit ends at {units[-1]['seg_end']}, expected {last_id}."
    for idx, u in enumerate(units):
        if u["seg_start"] > u["seg_end"]:
            return False, f"Unit {u['unit_id']} has seg_start > seg_end."
        if idx > 0 and u["seg_start"] != units[idx - 1]["seg_end"] + 1:
            return False, f"Gap/overlap between {units[idx-1]['seg_end']} and {u['seg_start']}."
    return True, "OK"


async def align_one_video(item: tuple[str, Path]):
    vid, rpath = item
    ckpt = units_dir / "per_video" / f"{vid}.json"
    if ckpt.exists():
        return load_json(ckpt)

    rdata = load_json(rpath)
    segs = rdata["segments"]
    seg_ids = [s["id"] for s in segs]
    total_dur = segs[-1]["end"] - segs[0]["start"] if segs else 0

    prompt = (
        f"You are aligning Dr. Fouda's restored lecture `{rdata['title']}` (video_id `{vid}`, {len(segs)} segments, ids {seg_ids[0]}..{seg_ids[-1]}, ~{total_dur/60:.1f} min) with the textbook.\n"
        f"Read `{rpath.as_posix()}`, `data/pilot_ch02/book_index.json`, and relevant entries in `data/pilot_ch02/book_sections.json`.\n"
        "Group ALL segments into contiguous pedagogical units (target 3 to 7 minutes per unit; or if the transcript is short e.g. in a smoke test, 1 to 3 coherent units covering EVERY segment from first to last).\n"
        "Requirements:\n"
        f"- `unit_id`: `{vid}_u01`, `{vid}_u02`, ...\n"
        f"- Strictly contiguous: first `seg_start` MUST equal {seg_ids[0]}, last `seg_end` MUST equal {seg_ids[-1]}, and each next `seg_start == prev seg_end + 1`.\n"
        "- `book_section_ids`: list of matching `ch02_sXXX` IDs (may be `[]` if `off_book_notes` explains prerequisite physiology or lecture opening).\n"
    )
    try:
        res = await agent(prompt, schema=ALIGNED_UNITS_SCHEMA, role=f"Book Aligner [{vid}]", model="pro")
        ok, msg = validate_contiguous(res["units"], seg_ids)
        if not ok:
            retry_p = prompt + f"\n\nPREVIOUS CONTIGUITY ERROR: {msg}. Fix `seg_start` and `seg_end` so every segment {seg_ids[0]}..{seg_ids[-1]} is covered once without gaps."
            res = await agent(retry_p, schema=ALIGNED_UNITS_SCHEMA, role=f"Book Aligner Retry [{vid}]", model="pro")
            ok, msg = validate_contiguous(res["units"], seg_ids)
        if not ok:
            # Deterministic boundary snap if minor off-by-one remains
            u_list = res["units"]
            u_list[0]["seg_start"] = seg_ids[0]
            for i in range(1, len(u_list)):
                u_list[i]["seg_start"] = u_list[i - 1]["seg_end"] + 1
            u_list[-1]["seg_end"] = seg_ids[-1]

        seg_map = {s["id"]: s for s in segs}
        assembled = []
        prev_tail = ""
        for u in res["units"]:
            u_segs = [seg_map[i] for i in range(u["seg_start"], u["seg_end"] + 1) if i in seg_map]
            verbatim = clean_noise(" ".join(s["text"] for s in u_segs))
            dur_sec = round((u_segs[-1]["end"] - u_segs[0]["start"]) if u_segs else 0.0, 1)
            assembled.append(
                {
                    **u,
                    "video_id": vid,
                    "duration_sec": dur_sec,
                    "verbatim": verbatim,
                    "previous_tail": prev_tail,
                }
            )
            words = verbatim.split()
            prev_tail = " ".join(words[-60:]) if words else ""
        out = {"video_id": vid, "title": rdata["title"], "units": assembled}
        save_json(ckpt, out)
        return out
    except Exception as exc:
        return {"_error": f"{vid}: {exc}", "video_id": vid}


aligned_vid_results = await batched(list(restored_video_paths.items()), align_one_video, size=5)
for r in aligned_vid_results:
    if "_error" in r:
        log(f"[ERROR] Phase 2: {r['_error']}")

all_units = []
video_unit_groups = {}
for vr in aligned_vid_results:
    if "_error" in vr:
        continue
    v_units = vr["units"]
    if LIMIT_UNITS is not None and len(all_units) + len(v_units) > LIMIT_UNITS:
        v_units = v_units[: max(0, LIMIT_UNITS - len(all_units))]
    all_units.extend(v_units)
    if v_units:
        video_unit_groups[vr["video_id"]] = {"title": vr["title"], "units": v_units}

save_json(aligned_units_path, all_units)
log(f"Phase 2 complete: {len(all_units)} aligned units across {len(video_unit_groups)} video(s).")


# ==============================================================================
# PHASE 3: Chain-of-Pedagogy & Slide-Bullet Extraction (Micro + Macro)
# ==============================================================================
phase("3. Chain-of-Pedagogy & Slide-Bullet Extraction")
samples_dir = OUT_DIR / "samples"
book_sections_map = {s["section_id"]: s for s in load_json(BOOK_SECTIONS_PATH)}

PEDAGOGY_SAMPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "book_input_text": {"type": "string"},
        "slide_bullets": {"type": "string"},
        "pedagogical_thinking": {"type": "string"},
        "approach_chain": {
            "type": "object",
            "properties": {
                "prerequisite_bridge": {"type": "string"},
                "structural_reordering": {"type": "array", "items": {"type": "string"}},
                "deduction_over_rote": {"type": "string"},
                "analogies_and_cases": {"type": "array", "items": {"type": "string"}},
                "socratic_questions": {"type": "array", "items": {"type": "string"}},
                "exam_and_clinical_traps": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "prerequisite_bridge",
                "structural_reordering",
                "deduction_over_rote",
                "analogies_and_cases",
                "socratic_questions",
                "exam_and_clinical_traps",
            ],
        },
        "signature_transitions": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "book_input_text",
        "slide_bullets",
        "pedagogical_thinking",
        "approach_chain",
        "signature_transitions",
    ],
}


def build_analyst_prompt(unit: dict, fix_reason: str | None = None) -> str:
    sec_texts = [
        f"[{sid}] {book_sections_map[sid]['title']}\n{book_sections_map[sid]['text']}"
        for sid in unit.get("book_section_ids", [])
        if sid in book_sections_map
    ]
    book_ctx = "\n\n---\n\n".join(sec_texts) if sec_texts else "(No direct book section — off-book prerequisite / lecture framing)"
    fix_note = f"\n\nAUDITOR FIX REQUEST (MUST ADDRESS): {fix_reason}\n" if fix_reason else ""
    return (
        f"Analyze how Dr. Abdel-Motaal Fouda teaches unit `{unit['unit_id']}` (topic: `{unit['topic']}`, category: `{unit['category']}`).\n"
        "Return a Chain-of-Pedagogy deconstruction:\n"
        "1. `book_input_text`: verbatim excerpt from the textbook sections below covering this unit (use `""` ONLY if purely off-book).\n"
        "2. `slide_bullets`: dense student-slide bullets derived STRICTLY from the textbook/medical core concepts ONLY — MUST NOT leak Dr. Fouda's lecture-only analogies, jokes, or off-book teaching script!\n"
        "3. `pedagogical_thinking`: concise first-person pedagogical plan (mix of Arabic + English medical terms) explaining the exact teaching moves Dr. Fouda executes here (what prerequisite to lay first, how to reorder facts causally, how to deduce effects instead of listing, Socratic questions, exam traps).\n"
        "4. `approach_chain`: structured fields capturing his exact reasoning.\n"
        "5. `signature_transitions`: exact Egyptian Arabic transition phrases Dr. Fouda used in this unit.\n"
        f"{fix_note}\n"
        f"Previous segment tail:\n{unit.get('previous_tail') or '(Start of lecture)'}\n\n"
        f"Aligned Textbook Sections:\n{book_ctx}\n\n"
        f"Dr. Fouda Spoken Verbatim:\n{unit['verbatim']}"
    )


async def extract_pedagogy_for_unit(unit: dict):
    uid = unit["unit_id"]
    ckpt = samples_dir / "per_unit" / f"{uid}.json"
    if ckpt.exists():
        return load_json(ckpt)
    try:
        res = await agent(
            build_analyst_prompt(unit),
            schema=PEDAGOGY_SAMPLE_SCHEMA,
            role=f"Pedagogy Analyst [{uid}]",
            model="pro",
        )
        merged = {
            "unit_id": uid,
            "video_id": unit["video_id"],
            "topic": unit["topic"],
            "category": unit["category"],
            "duration_sec": unit["duration_sec"],
            "previous_tail": unit.get("previous_tail", ""),
            "verbatim": unit["verbatim"],
            **res,
        }
        save_json(ckpt, merged)
        return merged
    except Exception as exc:
        return {"_error": f"{uid}: {exc}", "unit_id": uid}


sft_results = await batched(all_units, extract_pedagogy_for_unit, size=6)
for r in sft_results:
    if "_error" in r:
        log(f"[ERROR] Phase 3 micro: {r['_error']}")
sft_samples = [r for r in sft_results if "_error" not in r]
save_json(samples_dir / "sft_samples.json", sft_samples)

# Macro Lecture Architect per video
MACRO_SCHEMA = {
    "type": "object",
    "properties": {"lecture_architecture": {"type": "string"}},
    "required": ["lecture_architecture"],
}


async def extract_macro_for_video(item: tuple[str, dict]):
    vid, vinfo = item
    ckpt = samples_dir / "macro_per_video" / f"{vid}.json"
    if ckpt.exists():
        return load_json(ckpt)
    vid_samples = [s for s in sft_samples if s["video_id"] == vid]
    if not vid_samples:
        return {"_error": f"{vid}: no micro samples"}
    total_min = round(sum(s["duration_sec"] for s in vid_samples) / 60.0, 1)
    bullet_blocks = "\n\n".join(
        f"### Unit {i+1}: {s['topic']} ({s['category']}, ~{s['duration_sec']/60:.1f} min)\n{s['slide_bullets'][:500]}"
        for i, s in enumerate(vid_samples)
    )
    macro_user_prompt = (
        f"## عنوان المحاضرة: {vinfo['title']}\n"
        f"## المدة المستهدفة: حوالي {total_min} دقيقة\n"
        f"## محتوى السلايدات المطلوب تغطيتها:\n{bullet_blocks}\n"
        "صمّم الخطة المعمارية الكلية للمحاضرة (Macro Architecture) بأسلوب أ.د. عبد المتعال فودة."
    )
    prompt = (
        "You are analyzing Dr. Fouda's macro lecture planning.\n"
        "Given the ordered topics, categories, durations, and slide bullets of this lecture, write `lecture_architecture` (400 to 650 words) in Arabic (with English medical terms) explaining:\n"
        "1. Why he started with these prerequisite foundations before any drugs.\n"
        "2. How he ordered and segmented the lecture for causal flow and time budgeting.\n"
        "3. The transition thread linking each segment to the next.\n\n"
        f"{macro_user_prompt}"
    )
    try:
        res = await agent(prompt, schema=MACRO_SCHEMA, role=f"Lecture Architect [{vid}]", model="pro")
        out = {
            "video_id": vid,
            "macro_user_prompt": macro_user_prompt,
            "lecture_architecture": res["lecture_architecture"],
        }
        save_json(ckpt, out)
        return out
    except Exception as exc:
        return {"_error": f"macro {vid}: {exc}"}


macro_results = await batched(list(video_unit_groups.items()), extract_macro_for_video, size=4)
macro_list = [r for r in macro_results if "_error" not in r]
save_json(samples_dir / "macro.json", macro_list)
log(f"Phase 3 complete: {len(sft_samples)} micro samples, {len(macro_list)} macro plans.")


# ==============================================================================
# PHASE 4: Contrastive Hard-Negative DPO Generation
# ==============================================================================
phase("4. Contrastive Hard-Negative DPO Generation")

DPO_PAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "lazy_summarizer": {
            "type": "object",
            "properties": {"thinking": {"type": "string"}, "text": {"type": "string"}},
            "required": ["thinking", "text"],
        },
        "surface_mimic": {
            "type": "object",
            "properties": {"thinking": {"type": "string"}, "text": {"type": "string"}},
            "required": ["thinking", "text"],
        },
    },
    "required": ["lazy_summarizer", "surface_mimic"],
}


async def gen_dpo_negatives(sample: dict):
    uid = sample["unit_id"]
    ckpt = samples_dir / "neg_per_unit" / f"{uid}.json"
    if ckpt.exists():
        return load_json(ckpt)

    chosen_words = max(80, len(sample["verbatim"].split()))
    lazy_target = max(40, int(chosen_words * 0.30))
    mimic_target = max(70, int(chosen_words * 0.85))
    prompt = (
        f"Generate TWO realistic DPO hard-negative (rejected) explanations for unit `{uid}` (`{sample['topic']}`).\n"
        "Both negatives MUST be scientifically accurate and written in Egyptian Arabic + English medical terms, so DPO teaches the model subtle pedagogical contrast rather than grammar:\n"
        f"1. `lazy_summarizer` (~{lazy_target} words, 25-35% of chosen length): Acts like a typical helpful AI chatbot — summarizes concisely using numbered/bullet lists, gives quick takeaways, NO causal deduction or Socratic buildup.\n"
        f"2. `surface_mimic` (~{mimic_target} words, 70-100% of chosen length): Uses Fouda-like catchphrases ('يا دكاترة', 'بص يا سيدي'), BUT translates the slide bullets linearly in their exact original order without prerequisite bridging, causal deduction, or student dialogue.\n\n"
        f"Topic: {sample['topic']}\n"
        f"Previous Tail: {sample.get('previous_tail') or '(Start of lecture)'}\n"
        f"Slide Bullets:\n{sample['slide_bullets']}"
    )
    try:
        res = await agent(prompt, schema=DPO_PAIR_SCHEMA, role=f"DPO Contrastive Gen [{uid}]", model="flash")
        out = {"unit_id": uid, **res}
        save_json(ckpt, out)
        return out
    except Exception as exc:
        return {"_error": f"dpo {uid}: {exc}", "unit_id": uid}


dpo_results = await batched(sft_samples, gen_dpo_negatives, size=8)
for r in dpo_results:
    if "_error" in r:
        log(f"[ERROR] Phase 4: {r['_error']}")
dpo_negatives = [r for r in dpo_results if "_error" not in r]
save_json(samples_dir / "dpo_negatives.json", dpo_negatives)
log(f"Phase 4 complete: {len(dpo_negatives)} DPO negative pairs.")


# ==============================================================================
# PHASE 5: Stateful Quality Audit & Playbook Synthesis
# ==============================================================================
phase("5. Stateful Quality Audit & Playbook Synthesis")

AUDITOR_SYSTEM_PROMPT = (
    "You are the Chief Pedagogical Auditor for the MedProff Dr. Abdel-Motaal Fouda training corpus. "
    "Evaluate each training sample rigorously for:\n"
    "1. Zero slide-bullet leakage of lecture-only jokes/analogies (slide_bullets must only reflect textbook facts).\n"
    "2. Verbatim Egyptian Arabic integrity in `verbatim` (no MSA rewriting, no [موسيقى] noise).\n"
    "3. Depth and specificity of `pedagogical_thinking` (must capture causal deduction, prerequisite bridging, Socratic moves).\n"
    "4. Sharp pedagogical contrast against DPO negatives."
)

AUDIT_BATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "unit_id": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["keep", "fix", "drop"]},
                    "reason": {"type": "string"},
                },
                "required": ["unit_id", "verdict", "reason"],
            },
        }
    },
    "required": ["verdicts"],
}

PLAYBOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "playbook_md": {"type": "string"},
        "golden_unit_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["playbook_md", "golden_unit_ids"],
}

auditor = agent(AUDITOR_SYSTEM_PROMPT, role="Chief Pedagogical Auditor", model="pro")
neg_lookup = {n["unit_id"]: n for n in dpo_negatives}
all_verdicts = []

for i in range(0, len(sft_samples), 10):
    batch = sft_samples[i : i + 10]
    summaries = [
        {
            "unit_id": s["unit_id"],
            "topic": s["topic"],
            "category": s["category"],
            "slide_bullets": s["slide_bullets"][:600],
            "pedagogical_thinking": s["pedagogical_thinking"][:600],
            "verbatim_preview": s["verbatim"][:500],
            "verbatim_words": len(s["verbatim"].split()),
            "has_dpo_neg": s["unit_id"] in neg_lookup,
        }
        for s in batch
    ]
    b_res = await auditor(
        f"Audit these {len(summaries)} training samples and return `verdicts` (`keep`, `fix`, or `drop` with `reason`):\n"
        + json.dumps(summaries, ensure_ascii=False),
        schema=AUDIT_BATCH_SCHEMA,
    )
    all_verdicts.extend(b_res.get("verdicts", []))

# Rerun Pedagogy Analyst once for any "fix" verdicts
unit_lookup = {u["unit_id"]: u for u in all_units}
sample_idx_lookup = {s["unit_id"]: idx for idx, s in enumerate(sft_samples)}
for v in all_verdicts:
    if v.get("verdict") == "fix" and v["unit_id"] in unit_lookup:
        uid = v["unit_id"]
        log(f"Re-running Pedagogy Analyst for fix verdict on {uid}: {v.get('reason')}")
        try:
            fixed = await agent(
                build_analyst_prompt(unit_lookup[uid], fix_reason=v.get("reason")),
                schema=PEDAGOGY_SAMPLE_SCHEMA,
                role=f"Pedagogy Fix [{uid}]",
                model="pro",
            )
            idx = sample_idx_lookup[uid]
            sft_samples[idx].update(fixed)
            save_json(samples_dir / "per_unit" / f"{uid}.json", sft_samples[idx])
            v["verdict"] = "keep"
            v["reason"] = f"Fixed: {v.get('reason', '')}"
        except Exception as exc:
            log(f"[WARN] Fix failed for {uid}: {exc}")

save_json(samples_dir / "sft_samples.json", sft_samples)

golden_target = "1 to 2" if SMOKE else "8 to 12"
pb_res = await auditor(
    f"Based on all audited units, synthesize:\n"
    "1. `playbook_md`: A comprehensive, actionable Arabic+English `Fouda Pedagogical Constitution` documenting his exact macro structuring rules, prerequisite bridging patterns, causal deduction habits, Socratic questions, exam traps, and code-switching style.\n"
    f"2. `golden_unit_ids`: {golden_target} strongest unit_ids from the audited set as golden exemplars.",
    schema=PLAYBOOK_SCHEMA,
)
del auditor

audit_out = {
    "verdicts": all_verdicts,
    "golden_unit_ids": pb_res.get("golden_unit_ids", []),
}
save_json(samples_dir / "audit.json", audit_out)

gem_dir = OUT_DIR / "gemini_gem_pack"
gem_dir.mkdir(parents=True, exist_ok=True)
(gem_dir / "fouda_master_playbook.md").write_text(pb_res["playbook_md"], encoding="utf-8")

if not SMOKE:
    # Build golden_transformations.md, gem_instructions.md, HOW_TO_CREATE_GEM.md
    s_map = {s["unit_id"]: s for s in sft_samples}
    golden_blocks = ["# أمثلة التحويل الذهبية (Golden Transformations — أ.د. عبد المتعال فودة)\n"]
    for gid in pb_res.get("golden_unit_ids", []):
        if gid not in s_map:
            continue
        gs = s_map[gid]
        neg_lazy = neg_lookup.get(gid, {}).get("lazy_summarizer", {}).get("text", "")
        golden_blocks.append(
            f"## {gid}: {gs['topic']} ({gs['category']})\n"
            f"### مدخل السلايد الخام:\n{gs['slide_bullets']}\n\n"
            f"### التفكير المنهجي (<pedagogical_thinking>):\n{gs['pedagogical_thinking']}\n\n"
            f"### الشرح الأصلي لدكتور فودة (<fouda_lecture>):\n{gs['verbatim']}\n\n"
            f"### لماذا النسخة الملخصة الروبوتية مرفوضة:\n"
            f"النسخة المرفوضة اختصرت الموضوع وسردت نقاطاً جاهزة بدون فرشة تأسيسية أو استنتاج سببي:\n> {neg_lazy[:500]}\n"
        )
    (gem_dir / "golden_transformations.md").write_text("\n---\n\n".join(golden_blocks), encoding="utf-8")

    gem_instructions = (
        "أنت المساعد الأكاديمي المتخصص في تدريس الفارماكولوجيا الإكلينيكية، متقمصاً بالكامل المنهجية العقلية "
        "والأسلوب التعليمي للأستاذ الدكتور عبد المتعال فودة.\n\n"
        "قواعدك الصارمة عند استلام أي ملف PDF أو سلايدات أو نص كتاب:\n"
        "1. لا تلخّص في نقاط جاهزة (1، 2، 3) أبداً. حوّل المحتوى إلى محاضرة منطوقة متصلة.\n"
        "2. قاعدة التأسيس قبل الدواء: قبل شرح أي دواء أو عائلة دوائية، ابنِ أولاً 'فرشة الفسيولوجي والريسبتورز' اللازمة.\n"
        "3. قاعدة الاستنتاج لا الحفظ: استنتج الـ Actions والـ Uses والـ Side Effects والـ Contraindications كقصة سببية من الميكانيزم.\n"
        "4. الحوار الاستنباطي: حاور الطالب ('هتقولي طب ليه... أقولك استنى...') ونبّهه لأخطاء الامتحان والكلينيكال.\n"
        "5. اللغة: عامية مصرية أكاديمية هادئة ومرتبة وواضحة، مع المصطلحات الطبية الإنجليزية الدقيقة في موضعها.\n"
        "6. ارجع دائماً للملفين المرفقين (`fouda_master_playbook.md` و`golden_transformations.md`) لتطبيق نفس البصمة والتوسع الزمني المطلوب.\n"
        "7. في كل مقطع شرح، التزم بالتفكير المنهجي أولاً داخل <pedagogical_thinking> ثم الشرح المتصل داخل <fouda_lecture>."
    )
    (gem_dir / "gem_instructions.md").write_text(gem_instructions[:4000], encoding="utf-8")

    how_to = (
        "# خطوات إنشاء Gemini Pro Custom Gem بأسلوب أ.د. عبد المتعال فودة\n\n"
        "1. افتح موقع [gemini.google.com](https://gemini.google.com) بحسابك المشترك في **Gemini Pro**.\n"
        "2. من القائمة الجانبية اختر **Explore Gems** (استكشاف الـ Gems) ثم اضغط **New Gem**.\n"
        "3. في خانة الاسم اكتب: `Prof. Fouda Clinical Pharmacology Tutor`.\n"
        "4. انسخ محتوى ملف `gem_instructions.md` بالكامل والصقه في خانة **Instructions (التعليمات)**.\n"
        "5. من قسم **Knowledge (المعرفة / الملفات)** ارفع الملفين التاليين:\n"
        "   - `fouda_master_playbook.md`\n"
        "   - `golden_transformations.md`\n"
        "6. اضغط **Save**، ثم اختبر الـ Gem برفع أو لصق مدخلات الاختبار من `data/pilot_ch02/dataset/holdout_inputs.json`!\n"
    )
    (gem_dir / "HOW_TO_CREATE_GEM.md").write_text(how_to, encoding="utf-8")


# ==============================================================================
# PHASE 6: Export JSONL & Verify Zero Holdout Leakage
# ==============================================================================
phase("6. Export JSONL & Verify Zero Holdout Leakage")
dataset_dir = OUT_DIR / "dataset"
subprocess.run(
    [
        sys.executable,
        "src/factory/export_datasets.py",
        "--samples", str(samples_dir / "sft_samples.json"),
        "--negatives", str(samples_dir / "dpo_negatives.json"),
        "--audit", str(samples_dir / "audit.json"),
        "--macro", str(samples_dir / "macro.json"),
        "--out", str(dataset_dir),
    ],
    check=True,
)
subprocess.run([sys.executable, "src/factory/check_leakage.py", str(dataset_dir)], check=True)
stats = load_json(dataset_dir / "export_stats.json")
log("Export completed: " + json.dumps(stats, ensure_ascii=False))
