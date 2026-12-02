from __future__ import annotations

import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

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
        clean = k.strip()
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
    """Encode 24kHz mono WAV to normalized MP3 using EBU R128 loudnorm for uniform voice volume."""
    norm_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(wav_path),
        "-af",
        "highpass=f=65,loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar",
        "24000",
        "-ac",
        "1",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        str(mp3_path),
    ]
    res = subprocess.run(norm_cmd, capture_output=True)
    if res.returncode != 0:
        fallback_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(wav_path),
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            str(mp3_path),
        ]
        subprocess.run(fallback_cmd, check=True, capture_output=True)


def synthesize_gemini_tts(
    spoken_text: str,
    out_mp3: Path,
    api_key: str,
    voice_name: str = "Charon",
) -> tuple[Path, str]:
    """Synthesize steady modern Egyptian Arabic + English medical speech via Gemini Native TTS."""
    keys = parse_api_keys(api_key)
    if not keys:
        raise ValueError("أدخل مفتاح GEMINI_API_KEY المجاني أولاً لتشغيل محرك الصوت العصبي الحديث (Gemini Native TTS).")

    clean = prepare_for_tts(spoken_text)
    chunks = chunk_text_for_tts(clean, max_chars=1800)
    if not chunks:
        raise ValueError("النص فارغ بعد التنظيف ولا يمكن تحويله لصوت.")

    from google import genai
    from google.genai import types

    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    used_model_final = TTS_MODELS[0]
    exhausted_pairs: set[tuple[str, str]] = set()
    chunk_counter = 0

    def _request_audio_bytes(text_chunk: str) -> tuple[bytes | None, str | None, Exception | None]:
        last_exc: Exception | None = None
        for tts_model in TTS_MODELS:
            for key_idx, key in enumerate(keys):
                if (tts_model, key) in exhausted_pairs:
                    continue
                client = genai.Client(
                    api_key=key,
                    http_options=types.HttpOptions(
                        timeout=60000,
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )
                for attempt in range(2):
                    try:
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
                        found_bytes: bytes | None = None
                        for cand in getattr(resp, "candidates", []) or []:
                            content = getattr(cand, "content", None)
                            if not content:
                                continue
                            for part in getattr(content, "parts", []) or []:
                                inline = getattr(part, "inline_data", None)
                                if inline and getattr(inline, "data", None):
                                    found_bytes = inline.data
                                    break
                            if found_bytes:
                                break
                        if found_bytes:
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

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        chunk_mp3s: list[Path] = []

        def _synth_and_append(piece: str) -> None:
            nonlocal chunk_counter, used_model_final
            audio_bytes, used_label, last_exc = _request_audio_bytes(piece)
            if not audio_bytes and len(piece) > 950:
                sub_pieces = chunk_text_for_tts(piece, max_chars=950)
                if len(sub_pieces) > 1:
                    for sp in sub_pieces:
                        _synth_and_append(sp)
                    return
            if not audio_bytes:
                raise RuntimeError(f"فشل توليد الصوت للجزء {chunk_counter + 1}: {last_exc}")
            if used_label:
                used_model_final = used_label
            idx_cur = chunk_counter
            chunk_counter += 1
            wav_path = tmp / f"chunk_{idx_cur:03d}.wav"
            mp3_path = tmp / f"chunk_{idx_cur:03d}.mp3"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(audio_bytes)
            _encode_wav_to_mp3(wav_path, mp3_path)
            chunk_mp3s.append(mp3_path)

        for chunk in chunks:
            _synth_and_append(chunk)

        if len(chunk_mp3s) == 1:
            out_mp3.write_bytes(chunk_mp3s[0].read_bytes())
        else:
            merge_audio_segments(chunk_mp3s, out_mp3, pause_ms=350)

    return out_mp3, f"{used_model_final} / {voice_name} — {len(chunk_mp3s)} chunk(s)"


def merge_audio_segments(mp3_paths: list[Path], out_mp3: Path, pause_ms: int = 600) -> Path:
    """Concatenate segment MP3s with a clean breathing pause between segments via ffmpeg."""
    valid = [p for p in mp3_paths if p.exists() and p.stat().st_size > 1000]
    if not valid:
        raise ValueError("No valid MP3 segment files to merge.")
    out_mp3.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        silence_mp3 = tmp / "pause.mp3"
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", "anullsrc=r=24000:cl=mono",
                "-t", f"{pause_ms / 1000.0:.3f}",
                "-c:a", "libmp3lame", "-b:a", "128k",
                str(silence_mp3),
            ],
            check=True,
            capture_output=True,
        )

        norm_files: list[Path] = []
        for idx, src in enumerate(valid):
            dst = tmp / f"seg_{idx:03d}.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(src), "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "128k", str(dst)],
                check=True,
                capture_output=True,
            )
            norm_files.append(dst)

        concat_txt = tmp / "concat.txt"
        lines: list[str] = []
        for idx, nf in enumerate(norm_files):
            escaped = str(nf).replace("\\", "/").replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
            if idx < len(norm_files) - 1:
                esc_sil = str(silence_mp3).replace("\\", "/").replace("'", "'\\''")
                lines.append(f"file '{esc_sil}'")
        concat_txt.write_text("\n".join(lines), encoding="utf-8")

        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(out_mp3)],
            check=True,
            capture_output=True,
        )
    return out_mp3
