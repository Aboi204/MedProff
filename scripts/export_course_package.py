from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.studio.course_packager import export_course_production_package


def _load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="Export v6.0 Commercial Course Production Package")
    ap.add_argument("--plan", required=True, help="Path to plan.json")
    ap.add_argument("--segments", required=True, help="Path to segments JSON list or folder of seg_*.json")
    ap.add_argument("--out", required=True, help="Output directory for production package")
    ap.add_argument("--university", default="", help="Target university / curriculum name")
    ap.add_argument("--tier", default="experimental_free", choices=["experimental_free", "production_frontier"])
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    seg_path = Path(args.segments)
    if seg_path.is_dir():
        segments = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(seg_path.glob("seg_*.json"))]
    else:
        segments = json.loads(seg_path.read_text(encoding="utf-8"))

    manifest = export_course_production_package(
        plan=plan,
        segments=segments,
        output_dir=args.out,
        api_key=_load_api_key(),
        university_name=args.university,
        quality_tier=args.tier,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
