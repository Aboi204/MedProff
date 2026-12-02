from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.factory.common import MANIFEST_PATH, get_holdout_ids, load_json, save_json


def chunk_transcripts(
    raw_dir: Path,
    limit_videos: int | None = None,
    limit_chunks: int | None = None,
    video_ids: list[str] | None = None,
) -> list[dict]:
    holdout_ids = get_holdout_ids()
    raw_files = sorted(raw_dir.glob("*.json"))

    # Order according to manifest if available
    order_map: dict[str, int] = {}
    if MANIFEST_PATH.exists():
        manifest = load_json(MANIFEST_PATH)
        for v in manifest.get("videos", []):
            order_map[v["video_id"]] = int(v.get("order", 999))

    loaded: list[dict] = []
    for rf in raw_files:
        data = load_json(rf)
        vid = data.get("video_id") or rf.stem
        if vid in holdout_ids:
            raise PermissionError(f"Holdout video '{vid}' cannot be chunked for training data!")
        if video_ids and vid not in video_ids:
            continue
        loaded.append(data)

    loaded.sort(key=lambda d: (order_map.get(d.get("video_id", ""), 999), d.get("video_id", "")))
    if limit_videos is not None and limit_videos > 0:
        loaded = loaded[:limit_videos]

    chunks: list[dict] = []
    for data in loaded:
        vid = data["video_id"]
        segs = data.get("segments", [])
        cur_segs: list[dict] = []
        cur_words = 0
        chunk_idx = 1

        for seg in segs:
            seg_text = seg.get("text", "").strip()
            seg_words = len(seg_text.split())
            if not cur_segs:
                cur_segs = [{"id": seg["id"], "start": seg["start"], "end": seg["end"], "text": seg_text}]
                cur_words = seg_words
                continue

            dur = float(seg["end"]) - float(cur_segs[0]["start"])
            if dur <= 240.0 and (cur_words + seg_words) <= 600:
                cur_segs.append({"id": seg["id"], "start": seg["start"], "end": seg["end"], "text": seg_text})
                cur_words += seg_words
            else:
                chunks.append(
                    {
                        "chunk_id": f"{vid}#{chunk_idx}",
                        "video_id": vid,
                        "title": data.get("title", vid),
                        "segments": cur_segs,
                    }
                )
                chunk_idx += 1
                cur_segs = [{"id": seg["id"], "start": seg["start"], "end": seg["end"], "text": seg_text}]
                cur_words = seg_words

        if cur_segs:
            chunks.append(
                {
                    "chunk_id": f"{vid}#{chunk_idx}",
                    "video_id": vid,
                    "title": data.get("title", vid),
                    "segments": cur_segs,
                }
            )

    if limit_chunks is not None and limit_chunks > 0:
        chunks = chunks[:limit_chunks]
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk raw transcripts for parallel restoration")
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("out_file", type=Path)
    parser.add_argument("--limit-videos", type=int, default=None)
    parser.add_argument("--limit-chunks", type=int, default=None)
    parser.add_argument("--videos", nargs="*", default=None)
    args = parser.parse_args()

    chunks = chunk_transcripts(
        args.raw_dir,
        limit_videos=args.limit_videos,
        limit_chunks=args.limit_chunks,
        video_ids=args.videos,
    )
    save_json(args.out_file, chunks)
    print(f"Wrote {len(chunks)} chunks to {args.out_file}")


if __name__ == "__main__":
    main()
