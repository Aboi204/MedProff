from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.factory.export_datasets import SYSTEM_PROMPT

NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def _md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def _code_cell(source: str) -> dict:
    lines = source.splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)],
    }


def _notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "gpuType": "L4",
                "machine_shape": "hm",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }


def build_nb01() -> dict:
    intro_md = (
        "# MedProff Pilot (Chapter 02) — Bilingual Whisper ASR on Colab `L4 High-RAM`\n\n"
        "### خطوات التشغيل السريعة:\n"
        "1. تم ضبط الدفتر على فئة **`L4 GPU + High-RAM`** (أو يتحول تلقائياً لمحرك متعدد النواة إذا لم يتوفر GPU).\n"
        "2. اضغط **`Runtime ← Run all`** ووافق على ربط **Google Drive**.\n"
        "3. الدفتر محصّن تماماً (`ffmpeg` PCM بدلاً من `PyAV`) ويفصل الجلسة تلقائياً بعد حفظ التفريغات الـ 6 على Drive.\n"
    )

    cell_gpu = (
        "import os, shutil, subprocess, torch\n"
        "HAS_GPU = bool(shutil.which('nvidia-smi') and torch.cuda.is_available())\n"
        "if HAS_GPU:\n"
        "    subprocess.run(['nvidia-smi'], check=False)\n"
        "    gpu_name = torch.cuda.get_device_name(0)\n"
        "    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9\n"
        "    print(f'✅ Connected GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)')\n"
        "else:\n"
        "    print(f'⚠️ No GPU attached — running in High-RAM Multi-Core CPU mode (CPUs={os.cpu_count()}).')"
    )

    cell_pip = '!pip install -q "faster-whisper>=1.1.0" nvidia-cudnn-cu12 nvidia-cublas-cu12'

    cell_mount = (
        "import glob, json, os, time\n"
        "from pathlib import Path\n"
        "from google.colab import drive\n\n"
        "drive.mount('/content/drive')\n"
        "candidates = [Path('/content/drive/MyDrive/MedProff_Colab_Pilot')] + [\n"
        "    Path(p) for p in sorted(glob.glob('/content/drive/MyDrive/MedProff_Colab_Pilot*'))\n"
        "]\n"
        "BASE = next((p for p in candidates if (p / 'inputs' / 'pilot_manifest.json').exists()), None)\n"
        "assert BASE is not None, f'Missing pilot_manifest.json under MyDrive/MedProff_Colab_Pilot* (checked {candidates})'\n"
        "MANIFEST_PATH = BASE / 'inputs' / 'pilot_manifest.json'\n"
        "manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))\n"
        "print(f\"✅ BASE={BASE} | chapter={manifest['chapter']} | videos={len(manifest['videos'])}\")\n"
        "print('Initial prompt preview:', manifest.get('whisper_initial_prompt', '')[:120], '...')"
    )

    cell_model = (
        "import ctypes, glob, os, pathlib, shutil, subprocess\n"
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
        "        print('cuDNN/cuBLAS setup note:', e)\n\n"
        "    for ctype in ('float16', 'int8_float16'):\n"
        "        try:\n"
        "            cand = WhisperModel('large-v3-turbo', device='cuda', compute_type=ctype)\n"
        "            smoke_segs, _ = cand.transcribe(np.zeros(16000, dtype=np.float32), language='ar', task='transcribe')\n"
        "            list(smoke_segs)\n"
        "            fw_model = cand\n"
        "            ASR_BACKEND = 'faster-whisper'\n"
        "            print(f'✅ Loaded faster-whisper large-v3-turbo on CUDA (compute_type={ctype}) & passed 1s smoke test!')\n"
        "            break\n"
        "        except Exception as exc:\n"
        "            print(f'⚠️ faster-whisper compute_type={ctype} failed: {exc}')\n\n"
        "    if ASR_BACKEND is None:\n"
        "        print('🔄 Falling back to native PyTorch transformers Whisper pipeline...')\n"
        "        from transformers import pipeline\n"
        "        hf_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16\n"
        "        hf_pipe = pipeline(\n"
        "            'automatic-speech-recognition',\n"
        "            model='openai/whisper-large-v3-turbo',\n"
        "            torch_dtype=hf_dtype,\n"
        "            device='cuda:0',\n"
        "            chunk_length_s=30,\n"
        "        )\n"
        "        ASR_BACKEND = 'transformers'\n"
        "        print(f'✅ Loaded transformers openai/whisper-large-v3-turbo on CUDA ({hf_dtype})!')\n"
        "else:\n"
        "    threads = max(4, os.cpu_count() or 4)\n"
        "    fw_model = WhisperModel('large-v3-turbo', device='cpu', compute_type='int8', cpu_threads=threads, num_workers=2)\n"
        "    ASR_BACKEND = 'faster-whisper'\n"
        "    print(f'✅ Loaded faster-whisper large-v3-turbo on CPU (int8, cpu_threads={threads})!')"
    )

    cell_transcribe = (
        "def decode_audio_ffmpeg(path: Path, sr: int = 16000) -> np.ndarray:\n"
        "    \"\"\"Decode any audio via ffmpeg directly to float32 PCM, bypassing PyAV/av.open.\"\"\"\n"
        "    cmd = [\n"
        "        'ffmpeg', '-nostdin', '-threads', '0', '-i', str(path),\n"
        "        '-f', 'f32le', '-ac', '1', '-acodec', 'pcm_f32le', '-ar', str(sr), '-',\n"
        "    ]\n"
        "    res = subprocess.run(cmd, capture_output=True, check=True)\n"
        "    return np.frombuffer(res.stdout, np.float32).copy()\n\n"
        "raw_dir = BASE / 'raw_transcripts'\n"
        "holdout_dir = BASE / 'holdout_transcripts'\n"
        "raw_dir.mkdir(parents=True, exist_ok=True)\n"
        "holdout_dir.mkdir(parents=True, exist_ok=True)\n\n"
        "initial_prompt = manifest.get('whisper_initial_prompt', '')\n\n"
        "for idx, vid in enumerate(manifest['videos'], 1):\n"
        "    video_id = vid['video_id']\n"
        "    split = vid['split']\n"
        "    audio_sub = 'holdout_audio' if split == 'holdout' else 'audio'\n"
        "    audio_path = BASE / 'inputs' / audio_sub / vid['audio_drive_name']\n"
        "    out_dir = holdout_dir if split == 'holdout' else raw_dir\n"
        "    out_path = out_dir / f'{video_id}.json'\n\n"
        "    if out_path.exists() and out_path.stat().st_size > 500:\n"
        "        print(f'[{idx}/{len(manifest[\"videos\"])}] SKIP (already exists): {video_id}')\n"
        "        continue\n\n"
        "    assert audio_path.exists(), f'Missing audio file: {audio_path}'\n"
        "    print(f'[{idx}/{len(manifest[\"videos\"])}] Decoding & Transcribing ({split}): {vid[\"title\"]} ...')\n"
        "    t0 = time.time()\n"
        "    audio_np = decode_audio_ffmpeg(audio_path, sr=16000)\n\n"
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
        "            initial_prompt=initial_prompt,\n"
        "        )\n"
        "        for s_i, seg in enumerate(segs_iter, 1):\n"
        "            txt = seg.text.strip()\n"
        "            if txt:\n"
        "                segments.append({\n"
        "                    'id': s_i,\n"
        "                    'start': round(float(seg.start), 2),\n"
        "                    'end': round(float(seg.end), 2),\n"
        "                    'text': txt,\n"
        "                })\n"
        "        model_tag = 'faster-whisper-large-v3-turbo'\n"
        "    else:\n"
        "        out_hf = hf_pipe(\n"
        "            {'raw': audio_np, 'sampling_rate': 16000},\n"
        "            return_timestamps=True,\n"
        "            batch_size=16,\n"
        "            generate_kwargs={'language': 'arabic', 'task': 'transcribe'},\n"
        "        )\n"
        "        for s_i, ch in enumerate(out_hf.get('chunks', []), 1):\n"
        "            txt = ch.get('text', '').strip()\n"
        "            ts = ch.get('timestamp') or (0.0, 0.0)\n"
        "            st = float(ts[0]) if ts[0] is not None else 0.0\n"
        "            en = float(ts[1]) if ts[1] is not None else st + 5.0\n"
        "            if txt:\n"
        "                segments.append({'id': s_i, 'start': round(st, 2), 'end': round(en, 2), 'text': txt})\n"
        "        model_tag = 'transformers-whisper-large-v3-turbo'\n\n"
        "    payload = {\n"
        "        'video_id': video_id,\n"
        "        'title': vid['title'],\n"
        "        'duration': vid['duration'],\n"
        "        'model': model_tag,\n"
        "        'language': 'ar',\n"
        "        'segments': segments,\n"
        "    }\n"
        "    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')\n"
        "    os.sync()\n"
        "    elapsed = time.time() - t0\n"
        "    print(f'   -> Done in {elapsed/60:.2f} min | segments={len(segments)} | saved={out_path.name}')"
    )

    cell_summary = (
        "print('=== Transcription Summary ===')\n"
        "total_ready = 0\n"
        "for folder in (raw_dir, holdout_dir):\n"
        "    files = sorted(folder.glob('*.json'))\n"
        "    print(folder.name, ':', len(files), 'files')\n"
        "    for f in files:\n"
        "        d = json.loads(f.read_text(encoding='utf-8'))\n"
        "        n_segs = len(d.get('segments', []))\n"
        "        assert n_segs > 0, f'Empty segments in {f}'\n"
        "        total_ready += 1\n"
        "        print(f'  - {f.name}: {n_segs} segments ({d.get(\"model\")})')\n\n"
        "assert total_ready == len(manifest['videos']), f'Expected {len(manifest[\"videos\"])} transcripts, got {total_ready}'\n"
        "drive.flush_and_unmount()\n"
        "print('✅ ALL 6 TRANSCRIPTS COMPLETED & SYNCED TO GOOGLE DRIVE! Disconnecting runtime...')\n"
        "from google.colab import runtime\n"
        "runtime.unassign()"
    )

    return _notebook(
        [
            _md_cell(intro_md),
            _code_cell(cell_gpu),
            _code_cell(cell_pip),
            _code_cell(cell_mount),
            _code_cell(cell_model),
            _code_cell(cell_transcribe),
            _code_cell(cell_summary),
        ]
    )


def build_nb02() -> dict:
    intro_md = (
        "# MedProff Pilot — QLoRA (CoP-SFT + Contrastive DPO) on Colab GPU\n\n"
        "### خطوات التشغيل:\n"
        "1. اختر GPU (`L4` / `T4` / `A100`) ثم **`Runtime ← Run all`** ووافق على ربط **Google Drive**.\n"
        "2. إذا كان `sft_adapter` محفوظاً على Drive يتخطى الدفتر SFT ويكمل DPO مباشرة، ثم يولد إجابات الاختبار الأعمى ويفصل الجلسة.\n"
    )
    cell_gpu = (
        "import shutil, subprocess, torch\n"
        "if not shutil.which('nvidia-smi') or not torch.cuda.is_available():\n"
        "    raise RuntimeError('No GPU attached! Change runtime type to L4/T4/A100.')\n"
        "subprocess.run(['nvidia-smi'], check=False)\n"
        "print(f'✅ Connected GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB VRAM)')"
    )
    cell_pip = "!pip install -q -U trl datasets accelerate bitsandbytes peft transformers"
    cell_mount = (
        "import glob, json, os\n"
        "from pathlib import Path\n"
        "from google.colab import drive\n\n"
        "drive.mount('/content/drive')\n"
        "candidates = [Path('/content/drive/MyDrive/MedProff_Colab_Pilot')] + [\n"
        "    Path(p) for p in sorted(glob.glob('/content/drive/MyDrive/MedProff_Colab_Pilot*'))\n"
        "]\n"
        "BASE = next((p for p in candidates if (p / 'dataset' / 'fouda_sft_train.jsonl').exists()), None)\n"
        "assert BASE is not None, f'Missing dataset/fouda_sft_train.jsonl under {candidates}'\n"
        "DS_DIR = BASE / 'dataset'\n"
        "OUT_DIR = BASE / 'trained_outputs'\n"
        "OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
        "for req in ('fouda_sft_train.jsonl', 'fouda_sft_val.jsonl', 'fouda_dpo_pairs.jsonl', 'holdout_inputs.json'):\n"
        "    assert (DS_DIR / req).exists(), f'Missing {DS_DIR / req}'\n"
        "print('✅ Dataset verified at', DS_DIR)"
    )
    cell_cfg = (
        "import gc, torch\n"
        "MODEL_NAME = 'unsloth/Qwen2.5-7B-Instruct-bnb-4bit'\n"
        "MAX_SEQ = 4096\n"
        "LORA_R = 16\n"
        "LORA_ALPHA = 16\n"
        "SFT_EPOCHS = 3\n"
        "SFT_LR = 2e-4\n"
        "DPO_EPOCHS = 1\n"
        "DPO_LR = 5e-6\n"
        "DPO_BETA = 0.1\n"
        "vram_bytes = torch.cuda.get_device_properties(0).total_memory\n"
        "DPO_MAX_LEN = 2816 if vram_bytes > 20e9 else 2048\n"
        "BATCH_SIZE, GRAD_ACCUM = 1, 4\n"
        "print(f'DPO_MAX_LEN={DPO_MAX_LEN}')\n"
        f"SYSTEM_PROMPT = {repr(SYSTEM_PROMPT)}"
    )
    cell_load_model = (
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
        "from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training\n"
        "sft_save = OUT_DIR / 'sft_adapter'\n"
        "SFT_ALREADY_DONE = (sft_save / 'adapter_config.json').exists() and (sft_save / 'adapter_model.safetensors').exists()\n"
        "USE_BF16 = torch.cuda.is_bf16_supported()\n"
        "tokenizer = AutoTokenizer.from_pretrained(str(sft_save) if SFT_ALREADY_DONE else MODEL_NAME)\n"
        "if tokenizer.pad_token is None:\n"
        "    tokenizer.pad_token = tokenizer.eos_token\n"
        "model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map='auto', attn_implementation='sdpa')\n"
        "model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)\n"
        "if SFT_ALREADY_DONE:\n"
        "    print('✅ Found completed sft_adapter on Drive — loading trainable PEFT adapter directly for DPO!')\n"
        "    model = PeftModel.from_pretrained(model, str(sft_save), is_trainable=True)\n"
        "else:\n"
        "    lora_cfg = LoraConfig(\n"
        "        r=LORA_R, lora_alpha=LORA_ALPHA,\n"
        "        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],\n"
        "        lora_dropout=0.0, bias='none', task_type='CAUSAL_LM',\n"
        "    )\n"
        "    model = get_peft_model(model, lora_cfg)\n"
        "model.print_trainable_parameters()"
    )
    cell_sft = (
        "import inspect\n"
        "from datasets import load_dataset\n"
        "from trl import SFTTrainer, SFTConfig\n\n"
        "if SFT_ALREADY_DONE:\n"
        "    print('⏭️ SKIPPING SFT — sft_adapter already loaded from Drive!')\n"
        "else:\n"
        "    def format_sft(batch):\n"
        "        return {'text': [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in batch['messages']]}\n"
        "    sft_ds = load_dataset('json', data_files={'train': str(DS_DIR / 'fouda_sft_train.jsonl'), 'validation': str(DS_DIR / 'fouda_sft_val.jsonl')})\n"
        "    sft_ds = sft_ds.map(format_sft, batched=True)\n"
        "    sft_sig = inspect.signature(SFTConfig.__init__).parameters\n"
        "    sft_kwargs = dict(output_dir='/content/sft_ckpt', per_device_train_batch_size=BATCH_SIZE, gradient_accumulation_steps=GRAD_ACCUM,\n"
        "        num_train_epochs=SFT_EPOCHS, learning_rate=SFT_LR, logging_steps=5, save_strategy='no', fp16=not USE_BF16, bf16=USE_BF16,\n"
        "        optim='adamw_8bit', gradient_checkpointing=True, report_to='none')\n"
        "    if 'dataset_text_field' in sft_sig:\n"
        "        sft_kwargs['dataset_text_field'] = 'text'\n"
        "    if 'max_seq_length' in sft_sig:\n"
        "        sft_kwargs['max_seq_length'] = MAX_SEQ\n"
        "    elif 'max_length' in sft_sig:\n"
        "        sft_kwargs['max_length'] = MAX_SEQ\n"
        "    sft_args = SFTConfig(**sft_kwargs)\n"
        "    try:\n"
        "        sft_trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=sft_ds['train'], eval_dataset=sft_ds['validation'], args=sft_args)\n"
        "    except TypeError:\n"
        "        sft_trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=sft_ds['train'], eval_dataset=sft_ds['validation'], args=sft_args)\n"
        "    sft_trainer.train()\n"
        "    model.save_pretrained(str(sft_save))\n"
        "    tokenizer.save_pretrained(str(sft_save))\n"
        "    del sft_trainer, sft_ds\n"
        "    gc.collect(); torch.cuda.empty_cache(); os.sync()\n"
        "    print('✅ Saved SFT adapter to', sft_save)"
    )
    cell_dpo = (
        "import inspect\n"
        "from datasets import load_dataset\n"
        "from trl import DPOTrainer, DPOConfig\n\n"
        "dpo_save = OUT_DIR / 'sft_dpo_adapter'\n"
        "if (dpo_save / 'adapter_model.safetensors').exists():\n"
        "    print('⏭️ SKIPPING DPO — loading existing sft_dpo_adapter')\n"
        "    from peft import set_peft_model_state_dict\n"
        "    from safetensors.torch import load_file\n"
        "    set_peft_model_state_dict(model, load_file(str(dpo_save / 'adapter_model.safetensors')))\n"
        "else:\n"
        "    gc.collect(); torch.cuda.empty_cache()\n"
        "    def format_dpo(ex):\n"
        "        return {\n"
        "            'prompt': tokenizer.apply_chat_template(ex['prompt'], tokenize=False, add_generation_prompt=True),\n"
        "            'chosen': ex['chosen'][0]['content'],\n"
        "            'rejected': ex['rejected'][0]['content'],\n"
        "        }\n"
        "    dpo_ds = load_dataset('json', data_files={'train': str(DS_DIR / 'fouda_dpo_pairs.jsonl')})['train']\n"
        "    dpo_ds = dpo_ds.map(format_dpo, remove_columns=dpo_ds.column_names)\n"
        "    dpo_sig = inspect.signature(DPOConfig.__init__).parameters\n"
        "    dpo_kwargs = dict(output_dir='/content/dpo_ckpt', per_device_train_batch_size=1, gradient_accumulation_steps=4,\n"
        "        num_train_epochs=DPO_EPOCHS, learning_rate=DPO_LR, beta=DPO_BETA, max_length=DPO_MAX_LEN, logging_steps=2,\n"
        "        save_strategy='no', fp16=not USE_BF16, bf16=USE_BF16, optim='adamw_8bit', gradient_checkpointing=True, report_to='none')\n"
        "    if 'precompute_ref_log_probs' in dpo_sig:\n"
        "        dpo_kwargs['precompute_ref_log_probs'] = True\n"
        "    if 'max_prompt_length' in dpo_sig:\n"
        "        dpo_kwargs['max_prompt_length'] = min(1024, DPO_MAX_LEN // 2)\n"
        "    dpo_args = DPOConfig(**dpo_kwargs)\n"
        "    try:\n"
        "        dpo_trainer = DPOTrainer(model=model, ref_model=None, processing_class=tokenizer, train_dataset=dpo_ds, args=dpo_args)\n"
        "    except TypeError:\n"
        "        dpo_trainer = DPOTrainer(model=model, ref_model=None, tokenizer=tokenizer, train_dataset=dpo_ds, args=dpo_args)\n"
        "    dpo_trainer.train()\n"
        "    model.save_pretrained(str(dpo_save))\n"
        "    tokenizer.save_pretrained(str(dpo_save))\n"
        "    del dpo_trainer, dpo_ds\n"
        "    gc.collect(); torch.cuda.empty_cache(); os.sync()\n"
        "    print('✅ Saved SFT+DPO adapter to', dpo_save)"
    )
    cell_infer = (
        "gc.collect(); torch.cuda.empty_cache()\n"
        "model.eval()\n"
        "if hasattr(model, 'gradient_checkpointing_disable'):\n"
        "    model.gradient_checkpointing_disable()\n"
        "model.config.use_cache = True\n\n"
        "holdout_data = json.loads((DS_DIR / 'holdout_inputs.json').read_text(encoding='utf-8'))\n"
        "cand_dir = OUT_DIR / 'holdout_candidates'\n"
        "cand_dir.mkdir(parents=True, exist_ok=True)\n\n"
        "def build_user_prompt(variant_label, topic, content, tail='', target_words=700):\n"
        "    return (\n"
        "        f'## نوع المدخل: {variant_label}\\n'\n"
        "        f'## الموضوع: {topic}\\n'\n"
        "        f'## المحتوى:\\n{content}\\n'\n"
        "        f\"## آخر ما قيل في الشرح السابق:\\n{tail or 'بداية المحاضرة'}\\n\"\n"
        "        f'## الطول المطلوب: حوالي {target_words} كلمة'\n"
        "    )\n\n"
        "prev_tail = ''\n"
        "generated_files = []\n"
        "for item in holdout_data.get('inputs', []):\n"
        "    iid = item['input_id']\n"
        "    for v_key, v_label, field in [('book', 'كتاب', 'book_input_text'), ('slides', 'سلايدات', 'slide_bullets')]:\n"
        "        content = item.get(field, '').strip()\n"
        "        if not content:\n"
        "            continue\n"
        "        out_file = cand_dir / f'qlora_{iid}_{v_key}.md'\n"
        "        if out_file.exists() and out_file.stat().st_size > 100:\n"
        "            gen_txt = out_file.read_text(encoding='utf-8')\n"
        "        else:\n"
        "            messages = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': build_user_prompt(v_label, item['topic'], content, tail=prev_tail)}]\n"
        "            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)\n"
        "            model_inputs = tokenizer([prompt_text], return_tensors='pt').to('cuda')\n"
        "            with torch.no_grad():\n"
        "                out_ids = model.generate(**model_inputs, max_new_tokens=1500, temperature=0.7, top_p=0.9, repetition_penalty=1.05, do_sample=True, use_cache=True)\n"
        "            gen_txt = tokenizer.decode(out_ids[0][model_inputs['input_ids'].shape[1]:], skip_special_tokens=True)\n"
        "            out_file.write_text(gen_txt, encoding='utf-8')\n"
        "            os.sync()\n"
        "            print(f'Generated {out_file.name} ({len(gen_txt.split())} words)')\n"
        "        generated_files.append(out_file.name)\n"
        "        if v_key == 'slides':\n"
        "            prev_tail = ' '.join(gen_txt.split()[-60:])\n\n"
        "assert generated_files, 'No holdout candidates generated!'\n"
        "drive.flush_and_unmount()\n"
        "print(f'✅ Generated {len(generated_files)} holdout candidates & synced to Drive! Disconnecting runtime...')\n"
        "from google.colab import runtime\n"
        "runtime.unassign()"
    )
    return _notebook([
        _md_cell(intro_md), _code_cell(cell_gpu), _code_cell(cell_pip), _code_cell(cell_mount),
        _code_cell(cell_cfg), _code_cell(cell_load_model), _code_cell(cell_sft), _code_cell(cell_dpo), _code_cell(cell_infer),
    ])


def validate_notebook(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = [
            ln for ln in cell["source"]
            if not ln.lstrip().startswith(("!", "%"))
        ]
        code = "".join(lines)
        compile(code, f"{path.name}:cell_{idx}", "exec")


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    nb1_path = NOTEBOOKS_DIR / "01_Colab_Fouda_Whisper_ASR.ipynb"
    nb2_path = NOTEBOOKS_DIR / "02_Colab_Fouda_SFT_and_DPO_Train.ipynb"

    nb1_path.write_text(json.dumps(build_nb01(), ensure_ascii=False, indent=1), encoding="utf-8")
    nb2_path.write_text(json.dumps(build_nb02(), ensure_ascii=False, indent=1), encoding="utf-8")

    validate_notebook(nb1_path)
    validate_notebook(nb2_path)
    print(f"Generated and validated:\n  - {nb1_path}\n  - {nb2_path}")


if __name__ == "__main__":
    main()
