---
name: medproff-colab-asr
description: >-
  Use this skill when managing Phase 4 full-channel Arabic Whisper ASR on Google
  Colab Free T4, syncing audio packs or notebooks to Google Drive, pulling
  completed raw transcripts (`raw_transcripts/*.json`), or verifying transcript
  completeness across the 126 Arabic lectures.
---

# MedProff Colab Batched ASR Bridge (Stage 1)

Manages zero-cost (`$0`) batched transcription (`faster-whisper large-v3-turbo`, `BatchedInferencePipeline`, `batch_size=16`) via Google Drive and Google Colab Free T4.

## Prerequisites
- Verify `gdrive` CLI is active (`gdrive --version`). If unavailable in a fresh shell, initialize via `& "C:\Users\ISLAM\.gemini\config\plugins\gdrive\skills\gdrive\scripts\gdrive.cmd" --version`.
- Never run destructive `gdrive mutate` commands (`trash`, `empty-trash`) unless explicitly asked.

## Standard Procedures

### 1. Pull Completed Transcripts from Google Drive
```powershell
python scripts/sync_phase4_drive.py pull
```
Downloads all new `<video_id>.json` files from `MedProff_Colab_Pilot/phase4_all_arabic/raw_transcripts/` into `data/phase4_all_arabic/raw_transcripts/`.

### 2. Verify Completeness & Holdout Integrity
After pulling transcripts, run a deterministic check confirming:
1. Total unique transcripts across `data/**/raw_transcripts/*.json` matches expected progress (target: `126` Arabic videos = `25` prior + `101` Phase 4).
2. Every JSON has non-empty `segments` and `full_text` spanning `0s` to near `duration_sec` (no truncated files).
3. Holdout video `H8rE8wl2Ybw` remains strictly isolated in `data/holdout/raw_transcripts/`.

### 3. Re-Push Notebook or Missing Audio (If Needed)
```powershell
python scripts/sync_phase4_drive.py push
```
Updates `notebooks/05_Colab_Phase4_All_Arabic_Batched_ASR.ipynb` with `--mime-type "application/vnd.google.colaboratory"` and prints the direct Colab URL (`data/phase4_all_arabic/drive_ids.json`).
