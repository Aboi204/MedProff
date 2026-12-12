from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PHASE4_DIR = ROOT / "data" / "phase4_all_arabic"
AUDIO_DIR = PHASE4_DIR / "audio"
MANIFEST_PATH = PHASE4_DIR / "phase4_manifest.json"
CHANNEL_CACHE = Path(
    r"C:\Users\ISLAM\.gemini\antigravity\brain\aef67b96-9b02-4d05-91a8-656274ab5686\scratch\am_fouda_channel_videos.json"
)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CHAPTER_PROMPTS: dict[str, str] = {
    "ch01_general": "محاضرة فارماكولوجي بالعربية والإنجليزية حول General Principles: Pharmacokinetics, Absorption, pKa, Bioavailability, Volume of distribution, Metabolism, CYP450, Half-life, Agonist, Antagonist, Potency, Efficacy.",
    "ch02_ans": "محاضرة فارماكولوجي بالعربية والإنجليزية حول Autonomic Nervous System: Cholinergic, Muscarinic, Nicotinic, Atropine, Adrenergic, Alpha, Beta, Norepinephrine, Epinephrine, Prazosin, Propranolol.",
    "ch03_diuretics": "محاضرة فارماكولوجي بالعربية والإنجليزية حول Diuretics & Renal Pharmacology: Carbonic anhydrase, Loop diuretics, Furosemide, Thiazides, Hydrochlorothiazide, Potassium-sparing, Spironolactone, Mannitol, Nephron.",
    "ch04_autacoids": "محاضرة فارماكولوجي بالعربية والإنجليزية حول Autacoids & Anti-inflammatory: Histamine, Antihistamines, Serotonin, Prostaglandins, Leukotrienes, NSAIDs, Aspirin, COX-1, COX-2, Gout, Colchicine, Allopurinol.",
    "ch05_cardio": "محاضرة فارماكولوجي بالعربية والإنجليزية حول Cardiovascular Pharmacology: Hypertension, ACE inhibitors, ARBs, Calcium channel blockers, Heart failure, Digoxin, Antiarrhythmics, Angina, Nitrates.",
    "ch06_blood": "محاضرة فارماكولوجي بالعربية والإنجليزية حول Blood & Hematology Pharmacology: Anticoagulants, Heparin, Warfarin, Antiplatelets, Aspirin, Clopidogrel, Fibrinolytics, Anemia, Hyperlipidemia, Statins.",
    "ch07_respiratory": "محاضرة فارماكولوجي بالعربية والإنجليزية حول Respiratory Pharmacology: Bronchial asthma, Beta-2 agonists, Salbutamol, Inhaled corticosteroids, Theophylline, Leukotriene modifiers, Cough.",
    "ch08_git": "محاضرة فارماكولوجي بالعربية والإنجليزية حول GIT Pharmacology: Peptic ulcer, Proton pump inhibitors, Omeprazole, H2 blockers, Antacids, Antiemetics, Ondansetron, Motility, Laxatives, Antidiarrheals.",
    "ch09_endocrine": "محاضرة فارماكولوجي بالعربية والإنجليزية حول Endocrine Pharmacology: Diabetes, Insulin, Metformin, Sulfonylureas, Thyroid, Glucocorticoids, Cortisol, Estrogen, Progestins, Androgens, Osteoporosis.",
    "ch10_cns": "محاضرة فارماكولوجي بالعربية والإنجليزية حول CNS Pharmacology: Sedative-hypnotics, Benzodiazepines, Antiepileptics, Antidepressants, SSRIs, Antipsychotics, Parkinson, Opioids, General anesthetics, Local anesthetics, Alzheimer.",
    "ch11_antimicrobial": "محاضرة فارماكولوجي بالعربية والإنجليزية حول Antimicrobial & Antiviral Chemotherapy: Penicillins, Cephalosporins, Beta-lactamase, Macrolides, Aminoglycosides, Fluoroquinolones, Tetracyclines, Antituberculosis, Antivirals, HIV, HCV, Antifungals.",
    "ch12_cancer": "محاضرة فارماكولوجي بالعربية والإنجليزية حول Cancer Chemotherapy: Cell cycle, Alkylating agents, Antimetabolites, Cytotoxic antibiotics, Monoclonal antibodies, Tyrosine kinase inhibitors, Checkpoint inhibitors, Hormonal antagonists.",
}


def infer_chapter(title: str) -> str:
    t = title.lower()
    if "cancer" in t or "anticancer" in t or "oncogenes" in t or "telomeres" in t or "cell cycle" in t:
        return "ch12_cancer"
    if "antiviral" in t or "antimicrobial" in t or "antibiotic" in t or "chemotherapy" in t or "tuberculosis" in t or "antifungal" in t or "malaria" in t:
        return "ch11_antimicrobial"
    if "cns" in t or "anesthetic" in t or "alzheimer" in t or "parkinson" in t or "epilep" in t or "depress" in t or "psych" in t or "opioid" in t or "hypnotic" in t:
        return "ch10_cns"
    if "endocrine" in t or "glucocorticoid" in t or "thyroid" in t or "diabetes" in t or "insulin" in t or "sex hormones" in t or "calcium" in t or "osteoporosis" in t:
        return "ch09_endocrine"
    if "git " in t or "antiemetic" in t or "peptic" in t or "motility" in t:
        return "ch08_git"
    if "respiratory" in t or "asthma" in t or "cough" in t:
        return "ch07_respiratory"
    if "blood" in t or "hyperlipidemia" in t or "anticoag" in t or "anemia" in t or "coagul" in t:
        return "ch06_blood"
    if "cardio" in t or "hypertension" in t or "heart failure" in t or "arrhythm" in t or "angina" in t:
        return "ch05_cardio"
    if "autacoid" in t or "histamine" in t or "nsaid" in t or "gout" in t:
        return "ch04_autacoids"
    if "diuretic" in t or "renal" in t:
        return "ch03_diuretics"
    if "autonomic" in t or "cholinergic" in t or "adrenergic" in t:
        return "ch02_ans"
    if "general principles" in t or "introduction" in t:
        return "ch01_general"
    return "ch01_general"


def build_manifest() -> dict[str, Any]:
    already = {p.stem for p in (ROOT / "data").rglob("raw_transcripts/*.json")}
    assert "H8rE8wl2Ybw" in already, "Holdout video must stay excluded"

    if CHANNEL_CACHE.exists():
        entries = json.loads(CHANNEL_CACHE.read_text(encoding="utf-8"))
    else:
        raw = subprocess.check_output(
            ["yt-dlp", "--flat-playlist", "--dump-single-json", "https://www.youtube.com/@AM_Fouda/videos"],
            text=True,
            encoding="utf-8",
        )
        entries = json.loads(raw).get("entries") or []

    videos: list[dict[str, Any]] = []
    for idx, e in enumerate(entries, 1):
        vid = str(e.get("id") or "").strip()
        title = str(e.get("title") or "").strip()
        if not vid or vid in already:
            continue
        if "english version" in title.lower():
            continue
        ch = infer_chapter(title)
        videos.append(
            {
                "video_id": vid,
                "duration": int(e.get("duration") or 0),
                "chapter_key": ch,
                "title": title,
                "order": len(videos) + 1,
                "split": "train",
                "audio_drive_name": f"{vid}.opus",
                "whisper_prompt": CHAPTER_PROMPTS.get(ch, CHAPTER_PROMPTS["ch01_general"]),
            }
        )

    # Sort shortest-to-longest? Or chapter order! Chapter order + order keeps chapters cleanly grouped.
    videos.sort(key=lambda v: (v["chapter_key"], v["title"]))
    for i, v in enumerate(videos, 1):
        v["order"] = i

    manifest = {
        "phase": "phase4_all_arabic",
        "excluded_already_transcribed_count": len(already),
        "total_videos": len(videos),
        "total_hours": round(sum(v["duration"] for v in videos) / 3600.0, 2),
        "videos": videos,
    }
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _download_one(vid: dict[str, Any]) -> tuple[str, str]:
    vid_id = vid["video_id"]
    out_opus = AUDIO_DIR / vid["audio_drive_name"]
    if out_opus.exists() and out_opus.stat().st_size > 40_000:
        return vid_id, "skipped"

    tmpl = str(AUDIO_DIR / f"{vid_id}.%(ext)s")
    cmd = [
        "yt-dlp",
        "-f",
        "bestaudio/best",
        "--retries",
        "5",
        "--extract-audio",
        "--audio-format",
        "opus",
        "--audio-quality",
        "48K",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "-o",
        tmpl,
        f"https://www.youtube.com/watch?v={vid_id}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not out_opus.exists() or out_opus.stat().st_size < 10_000:
        return vid_id, f"failed: {res.stderr.strip()[:120]}"
    return vid_id, "downloaded"


def download_all(manifest: dict[str, Any], workers: int = 6) -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    videos = manifest["videos"]
    done = 0
    failed: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_download_one, v): v for v in videos}
        for fut in as_completed(futs):
            vid_id, status = fut.result()
            done += 1
            if status.startswith("failed"):
                failed.append((vid_id, status))
                print(f"[{done}/{len(videos)}] FAIL {vid_id}: {status}", flush=True)
            elif done % 10 == 0 or done == len(videos):
                print(f"[{done}/{len(videos)}] Progress: latest {vid_id} -> {status}", flush=True)
    print(f"Download finished: {len(videos) - len(failed)}/{len(videos)} ready, {len(failed)} failed.")
    if failed:
        for fid, msg in failed:
            print(f"  FAILED {fid}: {msg}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    manifest = build_manifest()
    print(f"Built {MANIFEST_PATH}: {manifest['total_videos']} Arabic videos ({manifest['total_hours']} hours)")
    if not args.manifest_only:
        download_all(manifest, workers=args.workers)


if __name__ == "__main__":
    main()
