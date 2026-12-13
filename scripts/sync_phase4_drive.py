from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.prep.drive_sync import (  # noqa: E402
    COLAB_MIME,
    ROOT_FOLDER_NAME,
    _ensure_folder,
    _extract_id,
    _run_gdrive,
)

PHASE4_DIR = REPO_ROOT / "data" / "phase4_all_arabic"
AUDIO_DIR = PHASE4_DIR / "audio"
AUDIO_16K_DIR = PHASE4_DIR / "audio_16k"
RAW_DIR = PHASE4_DIR / "raw_transcripts"
MANIFEST_PATH = PHASE4_DIR / "phase4_manifest.json"
PARTS_DIR = PHASE4_DIR / "tar_parts"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "05_Colab_Phase4_All_Arabic_Batched_ASR.ipynb"
DRIVE_IDS_PATH = PHASE4_DIR / "drive_ids.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _gdrive_retry(args: list[str], expect_json: bool = False, retries: int = 5) -> Any:
    for attempt in range(retries):
        try:
            return _run_gdrive(args, expect_json=expect_json)
        except RuntimeError as exc:
            msg = str(exc)
            if any(tok in msg for tok in ("RATE_LIMIT_EXCEEDED", "rateLimitExceeded", "403", "500", "502", "503")):
                wait_s = min(60, 15 * (attempt + 1))
                print(f"⏳ Drive transient error; waiting {wait_s}s before retry ({attempt + 1}/{retries})...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    return _run_gdrive(args, expect_json=expect_json)


def _list_folder(folder_id: str) -> dict[str, dict[str, Any]]:
    items = _gdrive_retry(["readonly", "search", "--parent-id", folder_id, "--max", "500"], expect_json=True)
    if isinstance(items, dict):
        items = items.get("files", [items]) if "id" not in items else [items]
    return {str(it["name"]): it for it in items if isinstance(it, dict) and it.get("name")}


def _upsert_file(
    local_path: Path,
    parent_id: str,
    existing_map: dict[str, dict[str, Any]],
    mime_type: str | None = None,
    skip_if_exists: bool = False,
) -> str:
    name = local_path.name
    if name in existing_map:
        fid = str(existing_map[name]["id"])
        if skip_if_exists:
            return fid
        args = ["mutate", "update", fid, str(local_path)]
        if mime_type:
            args += ["--mime-type", mime_type]
        _gdrive_retry(args, expect_json=False)
        return fid
    args = ["mutate", "upload", str(local_path), "--parent", parent_id]
    if mime_type:
        args += ["--mime-type", mime_type]
    out = _gdrive_retry(args, expect_json=False)
    try:
        parsed = json.loads(out) if out.startswith(("{", "[")) else None
        if parsed:
            return _extract_id(parsed, out)
    except Exception:
        pass
    refreshed = _list_folder(parent_id)
    return str(refreshed[name]["id"])


def _shrink_one_opus(src: Path) -> Path:
    dst = AUDIO_16K_DIR / src.name
    if dst.exists() and dst.stat().st_size > 10_000:
        return dst
    tmp = AUDIO_16K_DIR / f"{src.stem}.tmp.opus"
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-threads", "1", "-i", str(src),
        "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "24k",
        str(tmp),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    tmp.replace(dst)
    return dst


def _build_audio_tar_parts(chunk_size: int = 51) -> list[Path]:
    opus_files = sorted(AUDIO_DIR.glob("*.opus"))
    assert opus_files, f"No .opus files found in {AUDIO_DIR}"
    AUDIO_16K_DIR.mkdir(parents=True, exist_ok=True)
    print(f"🎚️ Downsampling {len(opus_files)} audio files to 16kHz mono 24kbps opus (Whisper native rate)...", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_shrink_one_opus, op) for op in opus_files]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 25 == 0 or done == len(opus_files):
                print(f"  [{done}/{len(opus_files)}] 16kHz opus ready", flush=True)

    shrunk_files = sorted(AUDIO_16K_DIR.glob("*.opus"))
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    old_giant = PHASE4_DIR / "phase4_audio_pack.tar"
    if old_giant.exists():
        old_giant.unlink()
    for old_p in PARTS_DIR.glob("phase4_audio_part*.tar"):
        pass

    parts: list[Path] = []
    batches = [shrunk_files[i : i + chunk_size] for i in range(0, len(shrunk_files), chunk_size)]
    for idx, batch in enumerate(batches, 1):
        part_path = PARTS_DIR / f"phase4_audio_part{idx:02d}.tar"
        parts.append(part_path)
        if part_path.exists() and part_path.stat().st_size > 100_000_000:
            mb = part_path.stat().st_size / (1024 * 1024)
            print(f"📦 Reusing {part_path.name} ({mb:.1f} MB, {len(batch)} files)", flush=True)
            continue
        with tarfile.open(part_path, "w") as tf:
            for op in batch:
                tf.add(op, arcname=op.name)
        mb = part_path.stat().st_size / (1024 * 1024)
        print(f"📦 Built {part_path.name} ({mb:.1f} MB, {len(batch)} files)", flush=True)
    return parts


def _ensure_folder_retry(name: str, parent_id: str | None = None) -> str:
    for attempt in range(5):
        try:
            return _ensure_folder(name, parent_id=parent_id)
        except RuntimeError as exc:
            msg = str(exc)
            if any(tok in msg for tok in ("RATE_LIMIT_EXCEEDED", "rateLimitExceeded", "403", "500", "502", "503", "timeout")):
                wait_s = min(60, 15 * (attempt + 1))
                print(f"⏳ Drive folder lookup transient error; waiting {wait_s}s ({attempt + 1}/5)...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    return _ensure_folder(name, parent_id=parent_id)


def push() -> None:
    parts = _build_audio_tar_parts(chunk_size=51)

    saved_ids = json.loads(DRIVE_IDS_PATH.read_text(encoding="utf-8")) if DRIVE_IDS_PATH.exists() else {}
    root_id = saved_ids.get("root_id") or _ensure_folder_retry(ROOT_FOLDER_NAME)
    p4_id = saved_ids.get("phase4_id") or _ensure_folder_retry("phase4_all_arabic", parent_id=root_id)
    inputs_id = saved_ids.get("inputs_id") or _ensure_folder_retry("inputs", parent_id=p4_id)
    raw_id = saved_ids.get("raw_transcripts_id") or _ensure_folder_retry("raw_transcripts", parent_id=p4_id)

    p4_map = _list_folder(p4_id)
    nb_id = _upsert_file(NOTEBOOK_PATH, p4_id, p4_map, mime_type=COLAB_MIME)
    inputs_map = _list_folder(inputs_id)
    _upsert_file(MANIFEST_PATH, inputs_id, inputs_map)

    for idx, part in enumerate(parts, 1):
        if part.name in inputs_map:
            print(f"☁️ [{idx}/{len(parts)}] Skipping already-uploaded {part.name}", flush=True)
            continue
        print(f"☁️ [{idx}/{len(parts)}] Uploading {part.name} ...", flush=True)
        _upsert_file(part, inputs_id, inputs_map, skip_if_exists=True)

    colab_url = f"https://colab.research.google.com/drive/{nb_id}"
    ids_payload = {
        "root_id": root_id,
        "phase4_id": p4_id,
        "inputs_id": inputs_id,
        "raw_transcripts_id": raw_id,
        "notebook_id": nb_id,
        "colab_url": colab_url,
    }
    DRIVE_IDS_PATH.write_text(json.dumps(ids_payload, indent=2), encoding="utf-8")
    print(f"\n✅ Drive sync complete!")
    print(f"🚀 Colab Direct Link: {colab_url}")


def pull() -> None:
    ids = json.loads(DRIVE_IDS_PATH.read_text(encoding="utf-8"))
    raw_id = ids["raw_transcripts_id"]
    raw_map = _list_folder(raw_id)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pulled = 0
    for name, meta in sorted(raw_map.items()):
        if not name.endswith(".json"):
            continue
        dest = RAW_DIR / name
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        _gdrive_retry(["readonly", "download", str(meta["id"]), "--out", str(dest)], expect_json=False)
        pulled += 1
    total_local = len(list(RAW_DIR.glob("*.json")))
    print(f"✅ Pulled {pulled} new transcripts. Total in {RAW_DIR}: {total_local}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull"])
    args = ap.parse_args()
    if args.action == "push":
        push()
    else:
        pull()


if __name__ == "__main__":
    main()
