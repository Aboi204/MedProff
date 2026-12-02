from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "data" / "pilot_ch02"
HOLDOUT_DIR = REPO_ROOT / "data" / "holdout"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
DRIVE_IDS_PATH = PILOT_DIR / "drive_ids.json"
MANIFEST_PATH = PILOT_DIR / "pilot_manifest.json"
GLOSSARY_PATH = PILOT_DIR / "ans_medical_glossary.json"

GDRIVE_FALLBACK = r"C:\Users\ISLAM\.gemini\config\plugins\gdrive\skills\gdrive\scripts\gdrive.cmd"
ROOT_FOLDER_NAME = "MedProff_Colab_Pilot"
COLAB_MIME = "application/vnd.google.colaboratory"


def get_gdrive_cmd() -> str:
    found = shutil.which("gdrive")
    if found:
        return found
    if os.path.exists(GDRIVE_FALLBACK):
        return GDRIVE_FALLBACK
    raise FileNotFoundError("gdrive CLI not found.")


def _run_gdrive(args: list[str], expect_json: bool = False) -> Any:
    cmd = [get_gdrive_cmd()] + args
    if expect_json and "--json" not in cmd:
        cmd.append("--json")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"gdrive command failed: {' '.join(cmd)}\nSTDERR: {res.stderr}\nSTDOUT: {res.stdout}")
    out = res.stdout.strip()
    if not expect_json:
        return out
    if not out:
        return []
    return json.loads(out)


def _extract_id(obj: Any, fallback_text: str = "") -> str:
    if isinstance(obj, dict) and obj.get("id"):
        return str(obj["id"])
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and obj[0].get("id"):
        return str(obj[0]["id"])
    m = re.search(r'"id"\s*:\s*"([^"]+)"', fallback_text)
    if m:
        return m.group(1)
    raise ValueError(f"Could not extract Drive file ID from response: {obj}")


def _load_ids() -> dict[str, Any]:
    if DRIVE_IDS_PATH.exists():
        return json.loads(DRIVE_IDS_PATH.read_text(encoding="utf-8"))
    return {}


def _save_ids(data: dict[str, Any]) -> None:
    DRIVE_IDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRIVE_IDS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _find_in_parent(name: str, parent_id: str | None = None, is_folder: bool = False) -> str | None:
    args = ["readonly", "search", "--name-exact", name]
    if parent_id:
        args += ["--parent-id", parent_id]
    if is_folder:
        args += ["--type", "folder"]
    items = _run_gdrive(args, expect_json=True)
    if isinstance(items, dict):
        items = items.get("files", [items]) if "id" not in items else [items]
    for it in items:
        if it.get("name") == name:
            return str(it["id"])
    return None


def _ensure_folder(name: str, parent_id: str | None = None) -> str:
    existing = _find_in_parent(name, parent_id=parent_id, is_folder=True)
    if existing:
        return existing
    args = ["mutate", "mkdir", name]
    if parent_id:
        args += ["--parent", parent_id]
    raw_out = _run_gdrive(args, expect_json=False)
    try:
        parsed = json.loads(raw_out) if raw_out.startswith(("{", "[")) else None
        if parsed:
            return _extract_id(parsed, raw_out)
    except Exception:
        pass
    # Fallback: query Drive for the newly created folder
    found = _find_in_parent(name, parent_id=parent_id, is_folder=True)
    if found:
        return found
    raise RuntimeError(f"Created folder '{name}' but could not resolve its Drive ID (output={raw_out!r})")


def cmd_init() -> dict[str, Any]:
    root_id = _ensure_folder(ROOT_FOLDER_NAME)
    notebooks_id = _ensure_folder("notebooks", parent_id=root_id)
    inputs_id = _ensure_folder("inputs", parent_id=root_id)
    audio_id = _ensure_folder("audio", parent_id=inputs_id)
    holdout_audio_id = _ensure_folder("holdout_audio", parent_id=inputs_id)
    raw_tx_id = _ensure_folder("raw_transcripts", parent_id=root_id)
    holdout_tx_id = _ensure_folder("holdout_transcripts", parent_id=root_id)
    dataset_id = _ensure_folder("dataset", parent_id=root_id)
    trained_id = _ensure_folder("trained_outputs", parent_id=root_id)

    ids = _load_ids()
    ids["root"] = root_id
    ids["folders"] = {
        "notebooks": notebooks_id,
        "inputs": inputs_id,
        "inputs/audio": audio_id,
        "inputs/holdout_audio": holdout_audio_id,
        "raw_transcripts": raw_tx_id,
        "holdout_transcripts": holdout_tx_id,
        "dataset": dataset_id,
        "trained_outputs": trained_id,
    }
    ids.setdefault("files", {})
    _save_ids(ids)
    print(f"Initialized Drive folder '{ROOT_FOLDER_NAME}' (root={root_id}) -> {DRIVE_IDS_PATH}")
    return ids


def _upload_or_update(local_path: Path, parent_id: str, mime_type: str | None = None) -> str:
    if not local_path.exists():
        raise FileNotFoundError(local_path)
    name = local_path.name
    existing_id = _find_in_parent(name, parent_id=parent_id, is_folder=False)
    if existing_id:
        args = ["mutate", "update", existing_id, str(local_path)]
        if mime_type:
            args += ["--mime-type", mime_type]
        _run_gdrive(args, expect_json=False)
        print(f"[UPDATED] {name} -> {existing_id}")
        return existing_id
    args = ["mutate", "upload", str(local_path), "--parent", parent_id]
    if mime_type:
        args += ["--mime-type", mime_type]
    raw_out = _run_gdrive(args, expect_json=False)
    fid = None
    try:
        parsed = json.loads(raw_out) if raw_out.startswith(("{", "[")) else None
        if parsed:
            fid = _extract_id(parsed, raw_out)
    except Exception:
        fid = None
    if not fid:
        fid = _find_in_parent(name, parent_id=parent_id, is_folder=False)
    if not fid:
        raise RuntimeError(f"Uploaded '{name}' but could not resolve its Drive ID (output={raw_out!r})")
    print(f"[UPLOADED] {name} -> {fid}")
    return fid


def cmd_push() -> dict[str, Any]:
    ids = _load_ids()
    if "folders" not in ids:
        ids = cmd_init()
    folders = ids["folders"]
    files_map = ids.setdefault("files", {})

    # Notebooks as native Colab
    for nb in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
        fid = _upload_or_update(nb, folders["notebooks"], mime_type=COLAB_MIME)
        files_map[f"notebooks/{nb.name}"] = fid

    # Pilot manifest & glossary
    for p in (MANIFEST_PATH, GLOSSARY_PATH):
        if p.exists():
            fid = _upload_or_update(p, folders["inputs"])
            files_map[f"inputs/{p.name}"] = fid

    # Train audio
    for op in sorted((PILOT_DIR / "audio").glob("*.opus")):
        fid = _upload_or_update(op, folders["inputs/audio"])
        files_map[f"inputs/audio/{op.name}"] = fid

    # Holdout audio
    for op in sorted((HOLDOUT_DIR / "audio").glob("*.opus")):
        fid = _upload_or_update(op, folders["inputs/holdout_audio"])
        files_map[f"inputs/holdout_audio/{op.name}"] = fid

    # Datasets if present
    ds_dir = PILOT_DIR / "dataset"
    if ds_dir.exists():
        for jf in sorted(ds_dir.glob("*.jsonl")):
            fid = _upload_or_update(jf, folders["dataset"])
            files_map[f"dataset/{jf.name}"] = fid
        hi = ds_dir / "holdout_inputs.json"
        if hi.exists():
            fid = _upload_or_update(hi, folders["dataset"])
            files_map[f"dataset/{hi.name}"] = fid

    _save_ids(ids)
    return ids


def _list_folder(folder_id: str) -> list[dict[str, Any]]:
    res = _run_gdrive(["readonly", "ls", folder_id, "--max", "200"], expect_json=True)
    return res if isinstance(res, list) else []


def cmd_status() -> None:
    ids = _load_ids()
    if "folders" not in ids:
        print("Drive not initialized yet. Run `python src/prep/drive_sync.py init` first.")
        return
    folders = ids["folders"]
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"videos": []}

    raw_remote = {it["name"]: it["id"] for it in _list_folder(folders["raw_transcripts"])}
    holdout_remote = {it["name"]: it["id"] for it in _list_folder(folders["holdout_transcripts"])}
    trained_remote = {it["name"]: it["id"] for it in _list_folder(folders["trained_outputs"])}

    print("=== MedProff Drive Status ===")
    for v in manifest.get("videos", []):
        vid = v["video_id"]
        split = v["split"]
        fname = f"{vid}.json"
        done = fname in (holdout_remote if split == "holdout" else raw_remote)
        print(f"  [{split.upper():7s}] {vid} ({v['title'][:45]}): {'READY on Drive' if done else 'PENDING'}")

    print(f"  Trained outputs folder items: {len(trained_remote)} -> {list(trained_remote.keys())}")


def cmd_pull() -> None:
    ids = _load_ids()
    if "folders" not in ids:
        raise RuntimeError("Drive not initialized yet.")
    folders = ids["folders"]

    # 1. raw_transcripts
    raw_local_dir = PILOT_DIR / "raw_transcripts"
    raw_local_dir.mkdir(parents=True, exist_ok=True)
    for it in _list_folder(folders["raw_transcripts"]):
        if it["name"].endswith(".json"):
            dest = raw_local_dir / it["name"]
            _run_gdrive(["readonly", "download", it["id"], "--out", str(dest)])
            print(f"[PULLED] {dest}")

    # 2. holdout_transcripts
    h_local_dir = HOLDOUT_DIR / "raw_transcripts"
    h_local_dir.mkdir(parents=True, exist_ok=True)
    for it in _list_folder(folders["holdout_transcripts"]):
        if it["name"].endswith(".json"):
            dest = h_local_dir / it["name"]
            _run_gdrive(["readonly", "download", it["id"], "--out", str(dest)])
            print(f"[PULLED HOLDOUT] {dest}")

    # 3. trained_outputs/holdout_candidates/*
    cand_remote_id = _find_in_parent("holdout_candidates", parent_id=folders["trained_outputs"], is_folder=True)
    if cand_remote_id:
        qlora_dir = PILOT_DIR / "candidates" / "qlora"
        qlora_dir.mkdir(parents=True, exist_ok=True)
        for it in _list_folder(cand_remote_id):
            dest = qlora_dir / it["name"]
            _run_gdrive(["readonly", "download", it["id"], "--out", str(dest)])
            print(f"[PULLED CANDIDATE] {dest}")


def cmd_links() -> None:
    ids = _load_ids()
    files_map = ids.get("files", {})
    print("=== Google Colab Direct Links ===")
    found = False
    for key, fid in sorted(files_map.items()):
        if key.startswith("notebooks/") and key.endswith(".ipynb"):
            found = True
            print(f"  {key}: https://colab.research.google.com/drive/{fid}")
    if not found:
        print("  No notebooks pushed yet. Run `python src/prep/drive_sync.py push` first.")


def main() -> None:
    parser = argparse.ArgumentParser(description="MedProff Google Drive & Colab Sync")
    parser.add_argument("command", choices=["init", "push", "status", "pull", "links"])
    args = parser.parse_args()

    if args.command == "init":
        cmd_init()
    elif args.command == "push":
        cmd_push()
    elif args.command == "status":
        cmd_status()
    elif args.command == "pull":
        cmd_pull()
    elif args.command == "links":
        cmd_links()


if __name__ == "__main__":
    main()
