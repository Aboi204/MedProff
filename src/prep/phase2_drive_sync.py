from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE2_DIR = REPO_ROOT / "data" / "phase2_multichapter"
PILOT_DRIVE_IDS = REPO_ROOT / "data" / "pilot_ch02" / "drive_ids.json"
PHASE2_DRIVE_IDS = PHASE2_DIR / "drive_ids_phase2.json"
MANIFEST_PATH = PHASE2_DIR / "phase2_manifest.json"
GLOSSARY_PATH = PHASE2_DIR / "phase2_glossary.json"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
NB03_PATH = NOTEBOOKS_DIR / "03_Colab_Phase2_MultiChapter_ASR.ipynb"

GDRIVE_FALLBACK = r"C:\Users\ISLAM\.gemini\config\plugins\gdrive\skills\gdrive\scripts\gdrive.cmd"
COLAB_MIME = "application/vnd.google.colaboratory"


def _get_gdrive_cmd() -> str:
    found = shutil.which("gdrive")
    if found:
        return found
    if os.path.exists(GDRIVE_FALLBACK):
        return GDRIVE_FALLBACK
    raise FileNotFoundError("gdrive CLI not found.")


def _run_gdrive(args: list[str], expect_json: bool = False) -> Any:
    import time
    cmd = [_get_gdrive_cmd()] + args
    if expect_json and "--json" not in cmd:
        cmd.append("--json")
    for attempt in range(4):
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0:
            out = res.stdout.strip()
            if not expect_json:
                return out
            return json.loads(out) if out else []
        msg = (res.stderr + "\n" + res.stdout).lower()
        if ("ratelimitexceeded" in msg or "quota exceeded" in msg) and attempt < 3:
            wait_s = 15 * (attempt + 1)
            print(f"[Drive rate limit] sleeping {wait_s}s before retrying {' '.join(args[:3])}...")
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"gdrive command failed: {' '.join(cmd)}\nSTDERR: {res.stderr}\nSTDOUT: {res.stdout}")
    raise RuntimeError(f"gdrive command exhausted retries: {' '.join(cmd)}")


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
    m = re.search(r'"id"\s*:\s*"([^"]+)"', raw_out)
    if m:
        return m.group(1)
    found = _find_in_parent(name, parent_id=parent_id, is_folder=True)
    if found:
        return found
    raise RuntimeError(f"Created folder '{name}' but failed to resolve ID (output={raw_out!r})")


def _list_folder(folder_id: str) -> list[dict[str, Any]]:
    res = _run_gdrive(["readonly", "ls", folder_id, "--max", "200"], expect_json=True)
    return res if isinstance(res, list) else []


def _upload_or_update(local_path: Path, parent_id: str, mime_type: str | None = None, skip_if_present: bool = False) -> str:
    if not local_path.exists():
        raise FileNotFoundError(local_path)
    name = local_path.name
    existing_id = _find_in_parent(name, parent_id=parent_id, is_folder=False)
    if existing_id and skip_if_present:
        print(f"[SKIP] Remote exists: {name} -> {existing_id}")
        return existing_id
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
    m = re.search(r'"id"\s*:\s*"([^"]+)"', raw_out)
    fid = m.group(1) if m else _find_in_parent(name, parent_id=parent_id, is_folder=False)
    if not fid:
        raise RuntimeError(f"Uploaded '{name}' but could not resolve Drive ID (output={raw_out!r})")
    print(f"[UPLOADED] {name} -> {fid}")
    return fid


def build_nb03() -> Path:
    def _md(src: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in src.splitlines()]}

    def _code(src: str) -> dict[str, Any]:
        lines = src.splitlines()
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + ("\n" if i < len(lines) - 1 else "") for i, ln in enumerate(lines)],
        }

    cells = [
        _md(
            "# MedProff Phase 2 (Multi-Chapter) — Bilingual Whisper ASR on Colab `L4/T4 High-RAM`\n\n"
            "تفريغ 11 محاضرة منتقاة عبر 7 شباتر طبية متنوعة بدقة ثنائية اللغة مع حقن قاموس كل شابتر في `initial_prompt`."
        ),
        _code(
            "import os, shutil, subprocess, torch\n"
            "HAS_GPU = bool(shutil.which('nvidia-smi') and torch.cuda.is_available())\n"
            "if HAS_GPU:\n"
            "    subprocess.run(['nvidia-smi'], check=False)\n"
            "    print('✅ GPU:', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), 'GB')\n"
            "else:\n"
            "    print('⚠️ CPU fallback mode, CPUs =', os.cpu_count())"
        ),
        _code('!pip install -q "faster-whisper>=1.1.0" nvidia-cudnn-cu12 nvidia-cublas-cu12'),
        _code(
            "import glob, json\n"
            "from pathlib import Path\n"
            "from google.colab import drive\n\n"
            "drive.mount('/content/drive')\n"
            "candidates = [Path('/content/drive/MyDrive/MedProff_Colab_Pilot/phase2_multichapter')] + [\n"
            "    Path(p) for p in sorted(glob.glob('/content/drive/MyDrive/MedProff_Colab_Pilot*/phase2_multichapter'))\n"
            "]\n"
            "BASE = next((p for p in candidates if (p / 'inputs' / 'phase2_manifest.json').exists()), None)\n"
            "assert BASE is not None, f'Missing phase2_manifest.json under {candidates}'\n"
            "manifest = json.loads((BASE / 'inputs' / 'phase2_manifest.json').read_text(encoding='utf-8'))\n"
            "print(f'✅ BASE={BASE} | videos={len(manifest[\"videos\"])}')"
        ),
        _code(
            "import ctypes, glob, pathlib, shutil, subprocess, time\n"
            "import numpy as np\n"
            "import torch\n"
            "from faster_whisper import WhisperModel\n\n"
            "ASR_BACKEND = None\n"
            "fw_model = None\n"
            "hf_pipe = None\n\n"
            "if HAS_GPU:\n"
            "    try:\n"
            "        import nvidia.cudnn, nvidia.cublas\n"
            "        lib_dirs = []\n"
            "        for mod in (nvidia.cudnn, nvidia.cublas):\n"
            "            for root in getattr(mod, '__path__', []):\n"
            "                lib_dir = pathlib.Path(root) / 'lib'\n"
            "                if lib_dir.exists():\n"
            "                    lib_dirs.append(lib_dir)\n"
            "                    for so_file in glob.glob(str(lib_dir / '*.so*')):\n"
            "                        shutil.copy2(so_file, '/usr/lib/x86_64-linux-gnu/')\n"
            "        subprocess.run(['ldconfig'], check=False)\n"
            "        for lib_dir in lib_dirs:\n"
            "            for so_file in sorted(glob.glob(str(lib_dir / 'lib*.so*'))):\n"
            "                try:\n"
            "                    ctypes.CDLL(so_file, mode=ctypes.RTLD_GLOBAL)\n"
            "                except OSError:\n"
            "                    pass\n"
            "    except Exception as e:\n"
            "        print('cuDNN setup note:', e)\n\n"
            "    for ctype in ('float16', 'int8_float16'):\n"
            "        try:\n"
            "            cand = WhisperModel('large-v3-turbo', device='cuda', compute_type=ctype)\n"
            "            smoke_segs, _ = cand.transcribe(np.zeros(16000, dtype=np.float32), language='ar', task='transcribe')\n"
            "            list(smoke_segs)\n"
            "            fw_model = cand\n"
            "            ASR_BACKEND = 'faster-whisper'\n"
            "            print(f'✅ Loaded faster-whisper large-v3-turbo (compute_type={ctype})')\n"
            "            break\n"
            "        except Exception as exc:\n"
            "            print(f'⚠️ compute_type={ctype} failed: {exc}')\n\n"
            "    if ASR_BACKEND is None:\n"
            "        from transformers import pipeline\n"
            "        hf_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16\n"
            "        hf_pipe = pipeline('automatic-speech-recognition', model='openai/whisper-large-v3-turbo', torch_dtype=hf_dtype, device='cuda:0', chunk_length_s=30)\n"
            "        ASR_BACKEND = 'transformers'\n"
            "        print('✅ Loaded transformers Whisper pipeline')\n"
            "else:\n"
            "    threads = max(4, os.cpu_count() or 4)\n"
            "    fw_model = WhisperModel('large-v3-turbo', device='cpu', compute_type='int8', cpu_threads=threads, num_workers=2)\n"
            "    ASR_BACKEND = 'faster-whisper'\n"
            "    print('✅ Loaded CPU int8 faster-whisper')"
        ),
        _code(
            "def decode_audio_ffmpeg(path: Path, sr: int = 16000) -> np.ndarray:\n"
            "    cmd = ['ffmpeg', '-nostdin', '-threads', '0', '-i', str(path), '-f', 'f32le', '-ac', '1', '-acodec', 'pcm_f32le', '-ar', str(sr), '-']\n"
            "    res = subprocess.run(cmd, capture_output=True, check=True)\n"
            "    return np.frombuffer(res.stdout, np.float32).copy()\n\n"
            "raw_dir = BASE / 'raw_transcripts'\n"
            "raw_dir.mkdir(parents=True, exist_ok=True)\n"
            "total_v = len(manifest['videos'])\n\n"
            "for idx, vid in enumerate(manifest['videos'], 1):\n"
            "    video_id = vid['video_id']\n"
            "    out_path = raw_dir / f'{video_id}.json'\n"
            "    if out_path.exists() and out_path.stat().st_size > 1000:\n"
            "        print(f'[{idx}/{total_v}] SKIP (exists): {video_id}')\n"
            "        continue\n"
            "    audio_path = BASE / 'inputs' / 'audio' / vid['audio_drive_name']\n"
            "    assert audio_path.exists(), f'Missing audio: {audio_path}'\n"
            "    print(f'[{idx}/{total_v}] Transcribing ({vid[\"chapter_key\"]}): {vid[\"title\"]} ...')\n"
            "    t0 = time.time()\n"
            "    audio_np = decode_audio_ffmpeg(audio_path, sr=16000)\n"
            "    segments = []\n"
            "    if ASR_BACKEND == 'faster-whisper':\n"
            "        segs_iter, _ = fw_model.transcribe(\n"
            "            audio_np,\n"
            "            language='ar',\n"
            "            task='transcribe',\n"
            "            beam_size=5,\n"
            "            vad_filter=True,\n"
            "            vad_parameters=dict(min_silence_duration_ms=500),\n"
            "            condition_on_previous_text=False,\n"
            "            initial_prompt=vid.get('whisper_prompt', ''),\n"
            "        )\n"
            "        for s_i, seg in enumerate(segs_iter, 1):\n"
            "            txt = seg.text.strip()\n"
            "            if txt:\n"
            "                segments.append({'id': s_i, 'start': round(float(seg.start), 2), 'end': round(float(seg.end), 2), 'text': txt})\n"
            "    else:\n"
            "        out_hf = hf_pipe({'raw': audio_np, 'sampling_rate': 16000}, return_timestamps=True, batch_size=16, generate_kwargs={'language': 'arabic', 'task': 'transcribe'})\n"
            "        for s_i, ch in enumerate(out_hf.get('chunks', []), 1):\n"
            "            txt = ch.get('text', '').strip()\n"
            "            ts = ch.get('timestamp') or (0.0, 0.0)\n"
            "            st = float(ts[0]) if ts[0] is not None else 0.0\n"
            "            en = float(ts[1]) if ts[1] is not None else st + 5.0\n"
            "            if txt:\n"
            "                segments.append({'id': s_i, 'start': round(st, 2), 'end': round(en, 2), 'text': txt})\n\n"
            "    payload = {\n"
            "        'video_id': video_id,\n"
            "        'chapter_key': vid['chapter_key'],\n"
            "        'target_archetype': vid['target_archetype'],\n"
            "        'title': vid['title'],\n"
            "        'duration': vid['duration'],\n"
            "        'model': 'faster-whisper-large-v3-turbo' if ASR_BACKEND == 'faster-whisper' else 'transformers-whisper-large-v3-turbo',\n"
            "        'language': 'ar',\n"
            "        'segments': segments,\n"
            "    }\n"
            "    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')\n"
            "    print(f'[{idx}/{total_v}] DONE {video_id}: {len(segments)} segments in {time.time()-t0:.1f}s')\n\n"
            "ready = [f for f in os.listdir(raw_dir) if f.endswith('.json')]\n"
            "print(f'✅ ALL COMPLETE! Total transcript files on Drive: {len(ready)}/{total_v}')"
        ),
        _code(
            "expected = {f\"{v['video_id']}.json\" for v in manifest['videos']}\n"
            "present = {p.name for p in (BASE / 'raw_transcripts').glob('*.json') if p.stat().st_size > 1000}\n"
            "missing = sorted(expected - present)\n"
            "if not missing:\n"
            "    print('🎉 All 11 Phase 2 transcripts verified on Drive! Releasing Colab GPU runtime...')\n"
            "    from google.colab import runtime\n"
            "    runtime.unassign()\n"
            "else:\n"
            "    print('⚠️ Incomplete transcripts, keeping runtime alive. Missing:', missing)"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "L4", "machine_shape": "hm"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    NB03_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Generated {NB03_PATH}")
    return NB03_PATH


def cmd_init() -> dict[str, Any]:
    subprocess.run([_get_gdrive_cmd(), "--version"], check=True, capture_output=True)
    pilot_ids = json.loads(PILOT_DRIVE_IDS.read_text(encoding="utf-8"))
    root_id = pilot_ids["root"]
    notebooks_id = pilot_ids["folders"]["notebooks"]

    p2_root = _ensure_folder("phase2_multichapter", parent_id=root_id)
    p2_inputs = _ensure_folder("inputs", parent_id=p2_root)
    p2_audio = _ensure_folder("audio", parent_id=p2_inputs)
    p2_raw = _ensure_folder("raw_transcripts", parent_id=p2_root)

    ids = {
        "root": p2_root,
        "folders": {
            "notebooks": notebooks_id,
            "inputs": p2_inputs,
            "inputs/audio": p2_audio,
            "raw_transcripts": p2_raw,
        },
        "files": {},
    }
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_DRIVE_IDS.write_text(json.dumps(ids, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Initialized Phase 2 Drive folders (root={p2_root}) -> {PHASE2_DRIVE_IDS}")
    return ids


def cmd_push() -> dict[str, Any]:
    subprocess.run([_get_gdrive_cmd(), "--version"], check=True, capture_output=True)
    build_nb03()
    ids = json.loads(PHASE2_DRIVE_IDS.read_text(encoding="utf-8")) if PHASE2_DRIVE_IDS.exists() else cmd_init()
    folders = ids["folders"]
    files = ids.setdefault("files", {})

    nb_fid = _upload_or_update(NB03_PATH, folders["notebooks"], mime_type=COLAB_MIME, skip_if_present=False)
    files[f"notebooks/{NB03_PATH.name}"] = nb_fid

    for p in (MANIFEST_PATH, GLOSSARY_PATH):
        if p.exists():
            files[f"inputs/{p.name}"] = _upload_or_update(p, folders["inputs"])

    for op in sorted((PHASE2_DIR / "audio").glob("*.opus")):
        files[f"inputs/audio/{op.name}"] = _upload_or_update(op, folders["inputs/audio"], skip_if_present=True)

    PHASE2_DRIVE_IDS.write_text(json.dumps(ids, ensure_ascii=False, indent=1), encoding="utf-8")
    colab_url = f"https://colab.research.google.com/drive/{nb_fid}"
    print(f"\nCOLAB_URL: {colab_url}")
    return ids


def cmd_status() -> None:
    subprocess.run([_get_gdrive_cmd(), "--version"], check=True, capture_output=True)
    ids = json.loads(PHASE2_DRIVE_IDS.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    remote = {it["name"]: it["id"] for it in _list_folder(ids["folders"]["raw_transcripts"])}
    ready = 0
    for v in manifest["videos"]:
        fn = f"{v['video_id']}.json"
        ok = fn in remote
        if ok:
            ready += 1
        print(f"  {v['video_id']} ({v['chapter_key']}): {'READY' if ok else 'PENDING'}")
    print(f"Total ready on Drive: {ready}/{len(manifest['videos'])}")


def cmd_pull() -> None:
    subprocess.run([_get_gdrive_cmd(), "--version"], check=True, capture_output=True)
    ids = json.loads(PHASE2_DRIVE_IDS.read_text(encoding="utf-8"))
    gdrive = _get_gdrive_cmd()
    raw_dir = PHASE2_DIR / "raw_transcripts"
    raw_dir.mkdir(parents=True, exist_ok=True)
    items = _list_folder(ids["folders"]["raw_transcripts"])
    for it in items:
        if it["name"].endswith(".json"):
            dest = raw_dir / it["name"]
            if dest.exists() and dest.stat().st_size > 1000:
                print(f"[SKIP] Local exists: {dest.name}")
                continue
            subprocess.run([gdrive, "readonly", "download", it["id"], "--out", str(dest)], check=True)
            print(f"[PULLED] {dest.name} ({dest.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="MedProff Phase 2 Google Drive & Colab Sync")
    parser.add_argument("command", choices=["init", "notebook", "push", "status", "pull"])
    args = parser.parse_args()
    if args.command == "init":
        cmd_init()
    elif args.command == "notebook":
        build_nb03()
    elif args.command == "push":
        cmd_push()
    elif args.command == "status":
        cmd_status()
    elif args.command == "pull":
        cmd_pull()


if __name__ == "__main__":
    main()
