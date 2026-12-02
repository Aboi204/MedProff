---
name: fouda-colab-bridge
description: >-
  Use this skill when syncing MedProff pilot manifests, medical glossaries, or
  Google Colab notebooks (.ipynb) to Google Drive, generating direct Colab links,
  or checking/downloading completed Whisper ASR transcripts and QLoRA+DPO outputs
  from Google Drive.
---

# Fouda Google Drive & Colab Automation Bridge

This skill automates zero-touch handoffs between the local `MedProff` workspace and Google Colab Free T4 GPUs using the authenticated `gdrive` CLI.

## Prerequisites
- Ensure `gdrive` is registered in the session (`gdrive --version`). If not found, initialize once via `& "C:\Users\ISLAM\.gemini\config\plugins\gdrive\skills\gdrive\scripts\gdrive.cmd" --version`, then invoke bare `gdrive`.
- Never run destructive `gdrive mutate` commands (`trash`, `empty-trash`) unless explicitly requested by the user.

## Standard Procedures

### 1. Deploy / Update Pilot Assets & Notebooks to Google Drive
Run the workspace sync utility:
```powershell
python src/prep/drive_sync.py push
```
Under the hood, every `.ipynb` file MUST be uploaded or updated with `--mime-type "application/vnd.google.colaboratory"` so Google Drive opens it directly inside Google Colab in a single click.

### 2. Check Colab Job Progress & Pull Completed Artifacts
To check whether Colab finished writing Whisper transcripts (`raw_transcripts/*.json`) or trained model outputs (`trained_outputs/*`) and pull new files into `data/pilot_ch02/`:
```powershell
python src/prep/drive_sync.py status
python src/prep/drive_sync.py pull
```

### 3. Validation After Pull
After pulling Whisper transcripts from Drive, verify JSON completeness before triggering the multi-agent dataset factory:
```powershell
pytest tests/test_pilot_pipeline.py -k "manifest or holdout"
```
