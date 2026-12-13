from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

_THINKING_RE = re.compile(r"<pedagogical_thinking\b[^>]*>(.*?)</pedagogical_thinking>", re.DOTALL | re.IGNORECASE)
_LEDGER_RE = re.compile(r"<segment_ledger\b[^>]*>(.*?)</segment_ledger>", re.DOTALL | re.IGNORECASE)
_ANY_TAG_RE = re.compile(
    r"</?(?:pedagogical_thinking|fouda_lecture|lecture_architecture|segment_ledger)\b[^>]*>",
    re.IGNORECASE,
)

TTS_MODELS = ("gemini-3.8-flash-tts", "gemini-3.1-flash-tts-preview", "gemini-2.5-flash-preview-tts")


def parse_api_keys(api_key_str: str) -> list[str]:
    """Split comma/semicolon/whitespace-separated API keys into ordered unique non-empty keys."""
    if not api_key_str:
        return []
    raw_parts = re.split(r"[,;\s]+", api_key_str.strip())
    seen: set[str] = set()
    keys: list[str] = []
    for k in raw_parts:
        clean = k.strip().strip("\"' ")
        if clean and clean not in seen:
            seen.add(clean)
            keys.append(clean)
    return keys


def _strip_thinking_and_isolate_lecture(text: str) -> str:
    """Remove any closed or stray thinking/ledger blocks and isolate the spoken lecture body."""
    cleaned = _THINKING_RE.sub("", text)
    cleaned = _LEDGER_RE.sub("", cleaned)

    # Guard against malformed/nested thinking blocks where closing tag leaked into body
    close_matches = list(re.finditer(r"</pedagogical_thinking\s*>", cleaned, flags=re.IGNORECASE))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end() :]

    open_matches = list(re.finditer(r"<fouda_lecture\b[^>]*>", cleaned, flags=re.IGNORECASE))
    if open_matches:
        cleaned = cleaned[open_matches[-1].end() :]

    close_lec = re.search(r"</fouda_lecture\s*>", cleaned, flags=re.IGNORECASE)
    if close_lec:
        cleaned = cleaned[: close_lec.start()]

    cleaned = _ANY_TAG_RE.sub("", cleaned)
    return cleaned.strip()


def extract_spoken_lecture(raw_output: str) -> tuple[str, str]:
    """Return (pedagogical_thinking, fouda_lecture) cleanly even if tags were nested or malformed."""
    thinking_parts = [m.strip() for m in _THINKING_RE.findall(raw_output) if m.strip()]
    thinking = "\n\n".join(thinking_parts)
    lecture = _strip_thinking_and_isolate_lecture(raw_output)
    return thinking, lecture


def prepare_for_tts(spoken_text: str) -> str:
    """Clean tags/markdown and normalize medical symbols & units across all specialties for natural speech."""
    t = _strip_thinking_and_isolate_lecture(spoken_text)

    # Strip markdown formatting
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"^\s*#{1,6}\s*", "", t, flags=re.MULTILINE)
    t = re.sub(r"^\s*[-*_]{3,}\s*$", "", t, flags=re.MULTILINE)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = t.replace("`", "")
    t = re.sub(r"^\s*[-•▪●]\s+", "", t, flags=re.MULTILINE)

    # Normalize percentages attached to numbers (e.g., 75% -> 75 في المية)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 في المية ", t)

    # Normalize common medical abbreviations & comparisons
    t = re.sub(r"\bvs\.?\b", " مقابل ", t, flags=re.IGNORECASE)
    t = re.sub(r"\be\.g\.,?", " مثلاً ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bi\.e\.,?", " يعني ", t, flags=re.IGNORECASE)

    # Unambiguous clinical dosing schedules & rates (strict word boundaries; skip ambiguous MS/PE/OD/IM/MI)
    t = re.sub(r"\bq(4|6|8|12|24)h\b", r" every \1 hours ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bBID\b", " twice daily ", t)
    t = re.sub(r"\bTID\b", " three times daily ", t)
    t = re.sub(r"\bQID\b", " four times daily ", t)
    t = re.sub(r"\bPRN\b", " as needed ", t)
    t = re.sub(r"\bmg/kg/day\b", " milligram per kilogram per day ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bmg/kg\b", " milligram per kilogram ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bmL/hr\b", " milliliter per hour ", t)
    t = re.sub(r"\bL/min\b", " liter per minute ", t)
    t = re.sub(r"\bmm/hr\b", " millimeter per hour ", t)
    t = re.sub(r"\bIU/L\b", " international units per liter ", t)
    t = re.sub(r"\bU/L\b", " units per liter ", t)
    t = re.sub(r"\bbeats/min\b", " beats per minute ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bbpm\b", " beats per minute ", t, flags=re.IGNORECASE)

    replacements = [
        ("α1A", "alpha 1 A"),
        ("α1D", "alpha 1 D"),
        ("α1", "alpha 1"),
        ("α2", "alpha 2"),
        ("β1", "beta 1"),
        ("β2", "beta 2"),
        ("β3", "beta 3"),
        ("α-", "alpha "),
        ("β-", "beta "),
        ("α", "alpha"),
        ("β", "beta"),
        ("γ", "gamma"),
        ("δ", "delta"),
        ("Δ", "delta "),
        ("µg", " microgram "),
        ("μg", " microgram "),
        ("µmol", " micromole "),
        ("μmol", " micromole "),
        ("mmHg", " millimeter mercury "),
        ("mg/dL", " milligram per deciliter "),
        ("g/dL", " gram per deciliter "),
        ("mEq/L", " milli-equivalent per liter "),
        ("mmol/L", " millimole per liter "),
        ("mL/min", " milliliter per minute "),
        ("°C", " درجة مئوية "),
        ("±", " موجب أو سالب "),
        ("≥", " أكبر من أو يساوي "),
        (">=", " أكبر من أو يساوي "),
        ("≤", " أقل من أو يساوي "),
        ("<=", " أقل من أو يساوي "),
        ("→", " يؤدي إلى "),
        ("->", " يؤدي إلى "),
        ("←", " يؤدي إلى "),
        ("↑", " زيادة "),
        ("↓", " نقص "),
    ]
    for src, dst in replacements:
        t = t.replace(src, dst)

    t = re.sub(r"\n{2,}", "\n", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def chunk_text_for_tts(text: str, max_chars: int = 1800) -> list[str]:
    """Split text cleanly along sentence/paragraph boundaries without cutting words mid-sentence."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = re.split(r"(?<=[.؟!\n])\s+", cleaned)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        if len(s) > max_chars:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
            words = s.split()
            wbuf: list[str] = []
            wlen = 0
            for w in words:
                add = len(w) + (1 if wbuf else 0)
                if wlen + add > max_chars and wbuf:
                    chunks.append(" ".join(wbuf))
                    wbuf, wlen = [w], len(w)
                else:
                    wbuf.append(w)
                    wlen += add
            if wbuf:
                chunks.append(" ".join(wbuf))
            continue

        add = len(s) + (1 if cur else 0)
        if cur_len + add > max_chars and cur:
            chunks.append(" ".join(cur))
            cur, cur_len = [s], len(s)
        else:
            cur.append(s)
            cur_len += add

    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _encode_wav_to_mp3(wav_path: Path, mp3_path: Path) -> None:
    """Encode 24kHz mono WAV with edge-hiss trimming and micro-fades (no per-chunk loudnorm)."""
    edge_filter = (
        "highpass=f=75,lowpass=f=11000,"
        "silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.04,"
        "areverse,silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.06,"
        "afade=t=in:st=0:d=0.03,areverse,afade=t=in:st=0:d=0.025"
    )
    base_args = ["-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "128k", str(mp3_path)]
    res = subprocess.run(["ffmpeg", "-y", "-i", str(wav_path), "-af", edge_filter, *base_args], capture_output=True)
    if res.returncode != 0 or not mp3_path.exists() or mp3_path.stat().st_size == 0:
        res_fb = subprocess.run(
            ["ffmpeg", "-y", "-i", str(wav_path), "-af", "highpass=f=75,afade=t=in:st=0:d=0.025", *base_args],
            capture_output=True,
        )
        if res_fb.returncode != 0 or not mp3_path.exists() or mp3_path.stat().st_size == 0:
            subprocess.run(["ffmpeg", "-y", "-i", str(wav_path), *base_args], check=True, capture_output=True)


def _atomic_encode_wav_to_mp3(wav_path: Path, target_mp3: Path) -> None:
    """Encode WAV to a staging MP3 and atomically replace target_mp3 only when non-empty."""
    tmp_mp3 = target_mp3.with_name(f"{target_mp3.stem}.tmp.mp3")
    try:
        _encode_wav_to_mp3(wav_path, tmp_mp3)
        if not tmp_mp3.exists() or tmp_mp3.stat().st_size <= 0:
            raise RuntimeError(f"Empty encoded MP3 produced for {target_mp3.name}")
        os.replace(tmp_mp3, target_mp3)
    finally:
        if tmp_mp3.exists():
            tmp_mp3.unlink(missing_ok=True)
        if wav_path.exists():
            wav_path.unlink(missing_ok=True)


def _build_tts_model_order(preferred_model: str | None, active_model: str | None) -> list[str]:
    """Order TTS models so a sticky working model stays pinned ahead of fallback models."""
    order: list[str] = []
    for candidate in (active_model, preferred_model, *TTS_MODELS):
        m = str(candidate or "").strip()
        if m and m not in order:
            order.append(m)
    return order


def _request_tts_chunk_raw(api_key: str, tts_model: str, text_chunk: str, voice_name: str) -> bytes | None:
    """Call Gemini Native TTS once for a single text chunk and extract PCM bytes."""
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=60000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    resp = client.models.generate_content(
        model=tts_model,
        contents=text_chunk,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
        ),
    )
    for cand in getattr(resp, "candidates", []) or []:
        content = getattr(cand, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                return inline.data
    return None


def synthesize_gemini_tts(
    spoken_text: str,
    out_mp3: Path,
    api_key: str,
    voice_name: str = "Charon",
    preferred_model: str | None = None,
    meta_out: dict[str, Any] | None = None,
) -> tuple[Path, str]:
    """Synthesize Egyptian Arabic + English medical speech with disk checkpointing and sticky model lock."""
    keys = parse_api_keys(api_key)
    if not keys:
        raise ValueError("أدخل مفتاح GEMINI_API_KEY المجاني أولاً لتشغيل محرك الصوت العصبي الحديث (Gemini Native TTS).")

    clean = prepare_for_tts(spoken_text)
    chunks = chunk_text_for_tts(clean, max_chars=1800)
    if not chunks:
        raise ValueError("النص فارغ بعد التنظيف ولا يمكن تحويله لصوت.")

    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    text_hash = hashlib.sha256(f"{voice_name}|max1800|{clean}".encode("utf-8")).hexdigest()[:10]
    ckpt_dir = out_mp3.parent / f".tts_ckpt_{out_mp3.stem}_{text_hash}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    active_model: str | None = str(preferred_model).strip() if preferred_model and str(preferred_model).strip() else None
    used_model_final = active_model or TTS_MODELS[0]
    models_used: list[str] = []
    resumed_chunks = 0
    exhausted_pairs: set[tuple[str, str]] = set()

    def _request_audio_bytes(text_chunk: str) -> tuple[bytes | None, str | None, Exception | None]:
        nonlocal active_model
        last_exc: Exception | None = None
        for tts_model in _build_tts_model_order(preferred_model, active_model):
            for key_idx, key in enumerate(keys):
                if (tts_model, key) in exhausted_pairs:
                    continue
                for attempt in range(2):
                    try:
                        found_bytes = _request_tts_chunk_raw(
                            api_key=key,
                            tts_model=tts_model,
                            text_chunk=text_chunk,
                            voice_name=voice_name,
                        )
                        if found_bytes:
                            active_model = tts_model
                            if tts_model not in models_used:
                                models_used.append(tts_model)
                            return found_bytes, f"{tts_model} (key #{key_idx + 1})", None
                        last_exc = RuntimeError("Empty audio candidate from Gemini Native TTS.")
                        break
                    except Exception as exc:
                        last_exc = exc
                        msg = str(exc).lower()
                        if any(k in msg for k in ("perday", "429", "resource_exhausted", "quota", "404", "not_found")):
                            exhausted_pairs.add((tts_model, key))
                            break
                        if any(k in msg for k in ("503", "unavailable", "rate", "deadline", "timed out")):
                            time.sleep(3 * (attempt + 1))
                            continue
                        raise
        return None, None, last_exc

    def _write_wav_and_encode(audio_bytes: bytes, wav_path: Path, target_mp3: Path) -> None:
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(audio_bytes)
        _atomic_encode_wav_to_mp3(wav_path, target_mp3)

    def _synthesize_piece_to_path(piece: str, target_mp3: Path, stem_prefix: str, depth: int = 0) -> None:
        nonlocal used_model_final, resumed_chunks
        if target_mp3.exists() and target_mp3.stat().st_size > 0:
            resumed_chunks += 1
            return

        audio_bytes, used_label, last_exc = _request_audio_bytes(piece)
        if audio_bytes:
            if used_label:
                used_model_final = used_label
            _write_wav_and_encode(audio_bytes, ckpt_dir / f"{stem_prefix}.wav", target_mp3)
            return

        if depth == 0 and len(piece) > 950:
            sub_pieces = chunk_text_for_tts(piece, max_chars=950)
            if len(sub_pieces) > 1:
                sub_mp3s: list[Path] = []
                for sub_idx, sp in enumerate(sub_pieces):
                    sub_mp3 = ckpt_dir / f"{stem_prefix}_part_{sub_idx:02d}.mp3"
                    _synthesize_piece_to_path(sp, sub_mp3, f"{stem_prefix}_part_{sub_idx:02d}", depth=1)
                    sub_mp3s.append(sub_mp3)
                tmp_merged = target_mp3.with_name(f"{target_mp3.stem}.tmp.mp3")
                try:
                    merge_audio_segments(sub_mp3s, tmp_merged, pause_ms=200)
                    if not tmp_merged.exists() or tmp_merged.stat().st_size <= 0:
                        raise RuntimeError(f"Empty merged sub-chunks for {target_mp3.name}")
                    os.replace(tmp_merged, target_mp3)
                finally:
                    if tmp_merged.exists():
                        tmp_merged.unlink(missing_ok=True)
                return

        raise RuntimeError(f"فشل توليد الصوت للجزء {stem_prefix}: {last_exc}")

    chunk_mp3s: list[Path] = []
    for idx, chunk in enumerate(chunks):
        chunk_mp3 = ckpt_dir / f"chunk_{idx:03d}.mp3"
        _synthesize_piece_to_path(chunk, chunk_mp3, f"chunk_{idx:03d}", depth=0)
        chunk_mp3s.append(chunk_mp3)

    tmp_final = out_mp3.with_name(f"{out_mp3.stem}.tmp.mp3")
    try:
        merge_audio_segments(chunk_mp3s, tmp_final, pause_ms=350)
        if not tmp_final.exists() or tmp_final.stat().st_size <= 0:
            raise RuntimeError(f"Empty final MP3 output for {out_mp3.name}")
        os.replace(tmp_final, out_mp3)
    finally:
        if tmp_final.exists():
            tmp_final.unlink(missing_ok=True)

    shutil.rmtree(ckpt_dir, ignore_errors=True)

    model_switched = len(models_used) > 1
    if meta_out is not None:
        meta_out.update(
            {
                "models_used": list(models_used),
                "active_model": active_model or "",
                "resumed_chunks": resumed_chunks,
                "total_chunks": len(chunk_mp3s),
                "model_switched": model_switched,
                "checkpoint_dir": str(ckpt_dir),
            }
        )

    extras: list[str] = []
    if resumed_chunks:
        extras.append(f"resumed {resumed_chunks}")
    if model_switched:
        extras.append("model switched")
    extra_txt = f" ({', '.join(extras)})" if extras else ""
    return out_mp3, f"{used_model_final} / {voice_name} — {len(chunk_mp3s)} chunk(s){extra_txt}"


def _measure_mean_volume_db(audio_path: Path) -> float | None:
    try:
        res = subprocess.run(
            ["ffmpeg", "-i", str(audio_path), "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        m = re.search(r"mean_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", res.stderr or "")
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return None


def stitch_chunks_with_room_tone(
    chunk_specs: list[tuple[Path, int]],
    out_mp3: Path,
    lra: int = 8,
) -> Path:
    """Concatenate chunks separated by -65 dBFS faded pink room tone and single-pass loudnorm."""
    valid = [(p, max(0, int(ms))) for p, ms in chunk_specs if p.exists() and p.stat().st_size > 1000]
    if not valid:
        raise ValueError("No valid MP3 chunk files to stitch.")
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tail_args = ["-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "128k", str(out_mp3)]
    loudnorm_filter = f"loudnorm=I=-16:TP=-1.5:LRA={int(lra)}"

    if len(valid) == 1:
        res = subprocess.run(
            ["ffmpeg", "-y", "-i", str(valid[0][0]), "-af", loudnorm_filter, *tail_args],
            capture_output=True,
        )
        if res.returncode != 0:
            subprocess.run(["ffmpeg", "-y", "-i", str(valid[0][0]), *tail_args], check=True, capture_output=True)
        return out_mp3

    def _stitch_batch_to_wav(batch: list[tuple[Path, int]], dst_wav: Path, include_trailing_pause: bool) -> None:
        cmd_inputs: list[str] = ["ffmpeg", "-y"]
        for vp, _ in batch:
            cmd_inputs.extend(["-i", str(vp)])
        filter_parts: list[str] = []
        concat_labels: list[str] = []
        for idx, (_, pause_ms) in enumerate(batch):
            concat_labels.append(f"[{idx}:a]")
            need_pause = pause_ms > 0 and (idx < len(batch) - 1 or include_trailing_pause)
            if need_pause:
                p_sec = max(0.05, float(pause_ms) / 1000.0)
                fade_d = min(0.015, p_sec * 0.35)
                fade_out_st = max(0.0, p_sec - fade_d)
                lbl = f"rt{idx}"
                filter_parts.append(
                    f"anoisesrc=r=24000:c=pink:a=0.00056:d={p_sec:.3f},"
                    f"afade=t=in:st=0:d={fade_d:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}[{lbl}]"
                )
                concat_labels.append(f"[{lbl}]")
        fc = ";".join(filter_parts) + (";" if filter_parts else "") + f"{''.join(concat_labels)}concat=n={len(concat_labels)}:v=0:a=1[out]"
        subprocess.run(
            [*cmd_inputs, "-filter_complex", fc, "-map", "[out]", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(dst_wav)],
            check=True,
            capture_output=True,
        )

    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_dir = Path(tmp_d)
        batch_size = 10
        batch_wavs: list[Path] = []
        for b_idx in range(0, len(valid), batch_size):
            batch = valid[b_idx : b_idx + batch_size]
            is_last_batch = b_idx + batch_size >= len(valid)
            bw = tmp_dir / f"batch_{b_idx // batch_size:02d}.wav"
            _stitch_batch_to_wav(batch, bw, include_trailing_pause=not is_last_batch)
            batch_wavs.append(bw)

        if len(batch_wavs) == 1:
            combined_wav = batch_wavs[0]
        else:
            combined_wav = tmp_dir / "combined_full.wav"
            cmd_cat = ["ffmpeg", "-y"]
            for bw in batch_wavs:
                cmd_cat.extend(["-i", str(bw)])
            labels = "".join(f"[{i}:a]" for i in range(len(batch_wavs)))
            subprocess.run(
                [*cmd_cat, "-filter_complex", f"{labels}concat=n={len(batch_wavs)}:v=0:a=1[out]", "-map", "[out]", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(combined_wav)],
                check=True,
                capture_output=True,
            )

        res = subprocess.run(
            ["ffmpeg", "-y", "-i", str(combined_wav), "-af", loudnorm_filter, *tail_args],
            capture_output=True,
        )
        if res.returncode != 0:
            subprocess.run(["ffmpeg", "-y", "-i", str(combined_wav), *tail_args], check=True, capture_output=True)
    return out_mp3


def synthesize_stage25_tts(
    tts_render_script: str,
    out_mp3: Path,
    api_key: str,
    voice_name: str = "Charon",
    preferred_model: str | None = None,
    meta_out: dict[str, Any] | None = None,
) -> tuple[Path, str]:
    """Synthesize Stage 2.5 pause-budgeted script with room-tone pauses and LRA=8 mastering."""
    from src.studio.audio_prep import parse_pause_budgeted_chunks

    keys = parse_api_keys(api_key)
    if not keys:
        raise ValueError("أدخل مفتاح GEMINI_API_KEY المجاني أولاً لتشغيل محرك الصوت العصبي الحديث (Gemini Native TTS).")

    chunk_objs = parse_pause_budgeted_chunks(tts_render_script)
    if not chunk_objs:
        raise ValueError("النص فارغ بعد التحضير الصوتي ولا يمكن تحويله لصوت.")

    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    text_hash = hashlib.sha256(
        f"s25|{voice_name}|{json.dumps(chunk_objs, ensure_ascii=False)}".encode("utf-8")
    ).hexdigest()[:10]
    ckpt_dir = out_mp3.parent / f".tts_ckpt_{out_mp3.stem}_{text_hash}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    active_model: str | None = str(preferred_model).strip() if preferred_model and str(preferred_model).strip() else None
    used_model_final = active_model or TTS_MODELS[0]
    models_used: list[str] = []
    resumed_chunks = 0
    exhausted_pairs: set[tuple[str, str]] = set()

    def _request_audio_bytes(text_chunk: str) -> tuple[bytes | None, str | None, Exception | None]:
        nonlocal active_model
        last_exc: Exception | None = None
        for tts_model in _build_tts_model_order(preferred_model, active_model):
            for key_idx, key in enumerate(keys):
                if (tts_model, key) in exhausted_pairs:
                    continue
                for attempt in range(2):
                    try:
                        found_bytes = _request_tts_chunk_raw(
                            api_key=key,
                            tts_model=tts_model,
                            text_chunk=text_chunk,
                            voice_name=voice_name,
                        )
                        if found_bytes:
                            active_model = tts_model
                            if tts_model not in models_used:
                                models_used.append(tts_model)
                            return found_bytes, f"{tts_model} (key #{key_idx + 1})", None
                        last_exc = RuntimeError("Empty audio candidate from Gemini Native TTS.")
                        break
                    except Exception as exc:
                        last_exc = exc
                        msg = str(exc).lower()
                        if any(k in msg for k in ("perday", "429", "resource_exhausted", "quota", "404", "not_found")):
                            exhausted_pairs.add((tts_model, key))
                            break
                        if any(k in msg for k in ("503", "unavailable", "rate", "deadline", "timed out")):
                            time.sleep(3 * (attempt + 1))
                            continue
                        raise
        return None, None, last_exc

    def _synthesize_piece(piece: str, target_mp3: Path, stem_prefix: str, depth: int = 0) -> None:
        nonlocal used_model_final, resumed_chunks
        if target_mp3.exists() and target_mp3.stat().st_size > 0:
            resumed_chunks += 1
            return
        audio_bytes, used_label, last_exc = _request_audio_bytes(piece)
        if audio_bytes:
            if used_label:
                used_model_final = used_label
            wav_path = ckpt_dir / f"{stem_prefix}.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(audio_bytes)
            _atomic_encode_wav_to_mp3(wav_path, target_mp3)
            return
        if depth == 0 and len(piece) > 950:
            sub_pieces = chunk_text_for_tts(piece, max_chars=950)
            if len(sub_pieces) > 1:
                sub_specs: list[tuple[Path, int]] = []
                for sub_idx, sp in enumerate(sub_pieces):
                    sub_mp3 = ckpt_dir / f"{stem_prefix}_part_{sub_idx:02d}.mp3"
                    _synthesize_piece(sp, sub_mp3, f"{stem_prefix}_part_{sub_idx:02d}", depth=1)
                    sub_specs.append((sub_mp3, 250))
                tmp_m = target_mp3.with_name(f"{target_mp3.stem}.tmp.mp3")
                try:
                    stitch_chunks_with_room_tone(sub_specs, tmp_m, lra=8)
                    os.replace(tmp_m, target_mp3)
                finally:
                    if tmp_m.exists():
                        tmp_m.unlink(missing_ok=True)
                return
        raise RuntimeError(f"فشل توليد الصوت للجزء {stem_prefix}: {last_exc}")

    chunk_specs: list[tuple[Path, int]] = []
    chunk_vols: list[float | None] = []
    for cobj in chunk_objs:
        idx = int(cobj["index"])
        c_mp3 = ckpt_dir / f"chunk_{idx:03d}.mp3"
        _synthesize_piece(str(cobj["text"]), c_mp3, f"chunk_{idx:03d}", depth=0)
        chunk_specs.append((c_mp3, int(cobj.get("pause_after_ms") or 350)))
        chunk_vols.append(_measure_mean_volume_db(c_mp3))

    boundary_rms_diffs_db: list[float] = []
    for i in range(len(chunk_vols) - 1):
        if chunk_vols[i] is not None and chunk_vols[i + 1] is not None:
            boundary_rms_diffs_db.append(round(abs(chunk_vols[i + 1] - chunk_vols[i]), 2))  # type: ignore[operator]

    tmp_final = out_mp3.with_name(f"{out_mp3.stem}.tmp.mp3")
    try:
        stitch_chunks_with_room_tone(chunk_specs, tmp_final, lra=8)
        if not tmp_final.exists() or tmp_final.stat().st_size <= 0:
            raise RuntimeError(f"Empty final MP3 output for {out_mp3.name}")
        os.replace(tmp_final, out_mp3)
    finally:
        if tmp_final.exists():
            tmp_final.unlink(missing_ok=True)

    shutil.rmtree(ckpt_dir, ignore_errors=True)
    model_switched = len(models_used) > 1
    if meta_out is not None:
        meta_out.update(
            {
                "models_used": list(models_used),
                "active_model": active_model or "",
                "resumed_chunks": resumed_chunks,
                "total_chunks": len(chunk_specs),
                "model_switched": model_switched,
                "boundary_rms_diffs_db": boundary_rms_diffs_db,
                "pause_schedule_ms": [p for _, p in chunk_specs],
            }
        )
    return out_mp3, f"{used_model_final} / {voice_name} — {len(chunk_specs)} chunk(s)"


def merge_audio_segments(mp3_paths: list[Path], out_mp3: Path, pause_ms: int = 350) -> Path:
    """Concatenate segment MP3s seamlessly via filter_complex and apply unified EBU R128 loudnorm once."""
    valid = [p for p in mp3_paths if p.exists() and p.stat().st_size > 1000]
    if not valid:
        raise ValueError("No valid MP3 segment files to merge.")
    out_mp3.parent.mkdir(parents=True, exist_ok=True)

    tail_args = ["-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "128k", str(out_mp3)]
    loudnorm_filter = "loudnorm=I=-16:TP=-1.5:LRA=11"

    if len(valid) == 1:
        cmd = ["ffmpeg", "-y", "-i", str(valid[0]), "-af", loudnorm_filter, *tail_args]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0:
            subprocess.run(["ffmpeg", "-y", "-i", str(valid[0]), *tail_args], check=True, capture_output=True)
        return out_mp3

    pause_sec = max(0.05, float(pause_ms) / 1000.0)
    cmd_inputs: list[str] = ["ffmpeg", "-y"]
    for vp in valid:
        cmd_inputs.extend(["-i", str(vp)])

    filter_parts: list[str] = []
    concat_labels: list[str] = []
    for idx in range(len(valid)):
        concat_labels.append(f"[{idx}:a]")
        if idx < len(valid) - 1:
            sil_lbl = f"s{idx}"
            filter_parts.append(f"anullsrc=r=24000:cl=mono,atrim=0:{pause_sec:.3f}[{sil_lbl}]")
            concat_labels.append(f"[{sil_lbl}]")

    n_streams = len(concat_labels)
    fc_norm = (
        ";".join(filter_parts)
        + f";{''.join(concat_labels)}concat=n={n_streams}:v=0:a=1[cat];[cat]{loudnorm_filter}[out]"
    )
    res = subprocess.run(
        [*cmd_inputs, "-filter_complex", fc_norm, "-map", "[out]", *tail_args],
        capture_output=True,
    )
    if res.returncode != 0:
        fc_plain = ";".join(filter_parts) + f";{''.join(concat_labels)}concat=n={n_streams}:v=0:a=1[out]"
        subprocess.run(
            [*cmd_inputs, "-filter_complex", fc_plain, "-map", "[out]", *tail_args],
            check=True,
            capture_output=True,
        )
    return out_mp3
