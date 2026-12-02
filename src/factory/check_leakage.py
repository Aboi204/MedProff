from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.factory.common import HOLDOUT_DIR, get_holdout_ids, load_json


def check_leakage(dataset_dir: Path) -> list[str]:
    errors: list[str] = []
    holdout_ids = get_holdout_ids()

    holdout_ngrams: set[str] = set()
    for hid in holdout_ids:
        ht_path = HOLDOUT_DIR / "raw_transcripts" / f"{hid}.json"
        if ht_path.exists():
            data = load_json(ht_path)
            full_text = " ".join(seg.get("text", "") for seg in data.get("segments", []))
            words = full_text.split()
            for i in range(0, max(0, len(words) - 11)):
                holdout_ngrams.add(" ".join(words[i : i + 12]))

    for fname in ("fouda_sft_train.jsonl", "fouda_sft_val.jsonl", "fouda_dpo_pairs.jsonl"):
        fpath = dataset_dir / fname
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                raw_blob = json.dumps(rec, ensure_ascii=False)
                meta_vid = rec.get("meta", {}).get("video_id", "")
                if meta_vid in holdout_ids:
                    errors.append(f"{fname}:{lineno} references holdout video_id {meta_vid}")
                for hid in holdout_ids:
                    if hid in raw_blob:
                        errors.append(f"{fname}:{lineno} contains holdout id string {hid}")
                if holdout_ngrams:
                    words = raw_blob.split()
                    for i in range(0, max(0, len(words) - 11)):
                        ng = " ".join(words[i : i + 12])
                        if ng in holdout_ngrams:
                            errors.append(f"{fname}:{lineno} matches 12-word n-gram from holdout transcript")
                            break
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify zero holdout leakage in exported datasets")
    parser.add_argument("dataset_dir", type=Path)
    args = parser.parse_args()

    errors = check_leakage(args.dataset_dir)
    if errors:
        for e in errors:
            print(f"[LEAKAGE ERROR] {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Leakage check PASSED for {args.dataset_dir}")


if __name__ == "__main__":
    main()
