from __future__ import annotations

import copy
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import streamlit as st

from app.ui.i18n import t
from src.studio.lecture_engine import (
    DEPTH_PRESETS,
    LECTURES_DIR,
    compute_dynamic_segment_bounds,
    estimate_concept_density,
    generate_segment,
    init_concept_ledger,
    load_lecture_bundle,
    make_lecture_id,
    plan_lecture,
    save_lecture_plan,
    save_segment_result,
    update_concept_ledger,
)
from src.studio.stage_validators import validate_audio_stage
from src.studio.tts_engine import merge_audio_segments, synthesize_gemini_tts

TEXT_SEC_PER_SEG = 35.0
AUDIO_SEC_PER_WORD = 0.15
MERGE_SEC_PER_SEG = 3.0
SPOKEN_WPM = 140


def plan_seconds(visual_pages: int) -> float:
    return 40.0 + 25.0 * math.ceil(min(max(0, visual_pages), 8) / 4)


def estimate_range(
    depth_key: str,
    visual_pages: int,
    with_audio: bool,
    num_pages: int = 10,
    total_words: int = 2500,
    concept_density: int = 0,
) -> dict[str, int]:
    preset = DEPTH_PRESETS[depth_key]
    words = preset["words_per_seg"]
    lo, hi = compute_dynamic_segment_bounds(
        num_pages,
        total_words,
        depth_key,
        visual_pages,
        concept_density=concept_density,
    )

    def _total(n_segs: int) -> float:
        secs = plan_seconds(visual_pages) + n_segs * TEXT_SEC_PER_SEG
        if with_audio:
            secs += n_segs * (words * AUDIO_SEC_PER_WORD + MERGE_SEC_PER_SEG)
        return secs

    return {
        "seg_lo": lo,
        "seg_hi": hi,
        "gen_min_lo": max(1, round(_total(lo) / 60)),
        "gen_min_hi": max(1, round(_total(hi) / 60)),
        "audio_min_lo": max(1, round(lo * words / SPOKEN_WPM)),
        "audio_min_hi": max(1, round(hi * words / SPOKEN_WPM)),
    }


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


@dataclass
class Job:
    id: str
    kind: str  # "generate" | "resume" | "audio"
    status: str = "running"  # running | done | error | cancelled
    stage: str = "planning"  # planning | writing | audio | merging | done
    seg_idx: int = 0
    seg_total: int = 0
    lecture_id: str | None = None
    with_audio: bool = True
    started_at: float = field(default_factory=time.time)
    total_cost: float = 1.0
    done_cost: float = 0.0
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)

    @property
    def progress(self) -> float:
        return max(0.0, min(1.0, self.done_cost / max(self.total_cost, 1.0)))

    @property
    def elapsed(self) -> float:
        return max(0.0, time.time() - self.started_at)

    @property
    def eta_seconds(self) -> float:
        remaining = max(0.0, self.total_cost - self.done_cost)
        ratio = 1.0
        if self.done_cost >= 60:
            ratio = min(3.0, max(0.5, self.elapsed / self.done_cost))
        return remaining * ratio


@st.cache_resource
def _registry() -> dict[str, Any]:
    return {"jobs": {}, "lock": threading.Lock()}


def get_job(job_id: str | None) -> Job | None:
    if not job_id:
        return None
    reg = _registry()
    with reg["lock"]:
        return reg["jobs"].get(job_id)


def running_job() -> Job | None:
    reg = _registry()
    with reg["lock"]:
        for job in reg["jobs"].values():
            if job.status == "running":
                return job
    return None


def request_cancel(job_id: str | None) -> bool:
    """Signal a running background job to stop cleanly at the next safe checkpoint."""
    job = get_job(job_id)
    if job is None or job.status != "running":
        return False
    job.cancel_event.set()
    return True


def _run(
    job: Job,
    *,
    pdf_data: dict[str, Any] | None = None,
    pdf_bytes: bytes | None = None,
    depth_key: str = "standard",
    api_key: str,
    model: str,
    voice: str,
    with_audio: bool,
    regenerate_audio: bool = False,
) -> None:
    try:
        clean_key = api_key.strip()
        vis_pages = len((pdf_data or {}).get("visual_pages", []))
        plan_cost = plan_seconds(vis_pages) if job.kind == "generate" else 0.0

        if job.kind == "generate":
            if job.cancel_event.is_set():
                job.status = "cancelled"
                return
            preset = DEPTH_PRESETS[depth_key]
            c_units = estimate_concept_density((pdf_data or {}).get("full_text", ""))["concept_units"]
            dyn_lo, dyn_hi = compute_dynamic_segment_bounds(
                int((pdf_data or {}).get("total_pages", 1)),
                int((pdf_data or {}).get("total_words", 0)),
                depth_key,
                vis_pages,
                concept_density=c_units,
            )
            mid_segs = (dyn_lo + dyn_hi) / 2.0
            est = plan_cost + mid_segs * TEXT_SEC_PER_SEG
            if with_audio:
                est += mid_segs * (preset["words_per_seg"] * AUDIO_SEC_PER_WORD + MERGE_SEC_PER_SEG)
            job.total_cost = max(1.0, est)
            job.stage = "planning"
            plan = plan_lecture(
                pdf_data,
                depth_key,
                api_key=clean_key,
                model_name=model,
                pdf_source=pdf_bytes,
            )
            lecture_id = make_lecture_id(plan.get("lecture_title", "lecture"))
            save_lecture_plan(lecture_id, plan)
            job.lecture_id = lecture_id
            job.done_cost += plan_cost
            if job.cancel_event.is_set():
                job.status = "cancelled"
                return
        else:
            if not job.lecture_id:
                raise ValueError("Missing lecture_id for background job.")
            bundle = load_lecture_bundle(job.lecture_id)
            plan = bundle["plan"]

        bundle = load_lecture_bundle(job.lecture_id)
        existing_segs = {s["segment_id"]: s for s in bundle["segments"]}
        planned_segs = plan.get("segments", [])
        job.seg_total = len(planned_segs)

        recomputed = plan_cost
        for seg_meta in planned_segs:
            sid = seg_meta["segment_id"]
            existing_s = existing_segs.get(sid)
            if job.kind in ("generate", "resume") and existing_s is None:
                recomputed += TEXT_SEC_PER_SEG
            if with_audio:
                if regenerate_audio or not (existing_s and existing_s.get("audio_path")):
                    w_est = (
                        existing_s.get("word_count")
                        if existing_s and existing_s.get("word_count")
                        else seg_meta.get("target_words", 900)
                    )
                    recomputed += max(1, w_est) * AUDIO_SEC_PER_WORD
        if with_audio and planned_segs:
            recomputed += MERGE_SEC_PER_SEG * len(planned_segs)
        job.total_cost = max(job.done_cost + 1.0, recomputed)

        if job.kind in ("generate", "resume"):
            ledger = init_concept_ledger()
            prev_tail = ""
            for idx, seg_meta in enumerate(planned_segs):
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    return
                sid = seg_meta["segment_id"]
                if sid in existing_segs:
                    s_done = existing_segs[sid]
                    ledger = update_concept_ledger(ledger, s_done)
                    words = (s_done.get("lecture") or "").split()
                    prev_tail = " ".join(words[-60:]) if words else ""
                    continue

                job.stage = "writing"
                job.seg_idx = idx + 1
                seg_res = generate_segment(
                    plan,
                    idx,
                    previous_tail=prev_tail,
                    api_key=clean_key,
                    model_name=model,
                    ledger=ledger,
                )
                save_segment_result(job.lecture_id, seg_res)
                ledger = update_concept_ledger(ledger, seg_res)
                words = (seg_res.get("lecture") or "").split()
                prev_tail = " ".join(words[-60:]) if words else ""
                job.done_cost += TEXT_SEC_PER_SEG
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    return

        if with_audio:
            refreshed = load_lecture_bundle(job.lecture_id)
            segs_list = refreshed["segments"]
            job.seg_total = len(segs_list)
            locked_tts_model: str | None = None
            for idx, seg in enumerate(segs_list):
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    return
                if not regenerate_audio and seg.get("audio_path"):
                    if locked_tts_model is None:
                        prev_models = (seg.get("tts_meta") or {}).get("models_used") or []
                        if prev_models:
                            locked_tts_model = prev_models[-1]
                    continue
                job.stage = "audio"
                job.seg_idx = idx + 1
                out_mp3 = LECTURES_DIR / job.lecture_id / "audio" / f"{seg['segment_id']}.mp3"
                tts_meta: dict[str, Any] = {}
                synthesize_gemini_tts(
                    seg["lecture"],
                    out_mp3,
                    api_key=clean_key,
                    voice_name=voice,
                    preferred_model=locked_tts_model,
                    meta_out=tts_meta,
                )
                used_models = tts_meta.get("models_used") or []
                if used_models:
                    locked_tts_model = used_models[-1]
                seg_payload = {k: v for k, v in seg.items() if k != "audio_path"}
                seg_payload["tts_meta"] = tts_meta
                stage_vals = dict(seg_payload.get("stage_validations") or {})
                stage_vals["audio"] = validate_audio_stage(
                    out_mp3,
                    seg.get("lecture") or seg.get("text") or "",
                    tts_meta,
                )
                seg_payload["stage_validations"] = stage_vals
                save_segment_result(job.lecture_id, seg_payload)
                job.done_cost += max(1, seg.get("word_count", 900)) * AUDIO_SEC_PER_WORD
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    return

            if job.cancel_event.is_set():
                job.status = "cancelled"
                return
            refreshed_after = load_lecture_bundle(job.lecture_id)
            all_mp3s = [
                Path(s["audio_path"])
                for s in refreshed_after["segments"]
                if s.get("audio_path")
            ]
            if len(all_mp3s) == len(refreshed_after["segments"]) and all_mp3s:
                job.stage = "merging"
                full_mp3 = LECTURES_DIR / job.lecture_id / "full_lecture.mp3"
                merge_audio_segments(all_mp3s, full_mp3)

        job.stage = "done"
        job.done_cost = job.total_cost
        job.status = "done"
    except Exception as exc:
        job.status = "error"
        job.error = str(exc)


def _start_job(
    kind: str,
    *,
    lecture_id: str | None = None,
    pdf_data: dict[str, Any] | None = None,
    pdf_bytes: bytes | None = None,
    depth_key: str = "standard",
    api_key: str,
    model: str,
    voice: str,
    with_audio: bool,
    regenerate_audio: bool = False,
) -> Job:
    reg = _registry()
    with reg["lock"]:
        for existing in reg["jobs"].values():
            if existing.status == "running":
                return existing
        job = Job(
            id=uuid.uuid4().hex[:12],
            kind=kind,
            stage="planning" if kind == "generate" else ("writing" if kind == "resume" else "audio"),
            lecture_id=lecture_id,
            with_audio=with_audio,
        )
        reg["jobs"][job.id] = job
        pdf_copy = copy.deepcopy(pdf_data) if pdf_data is not None else None
        t_worker = threading.Thread(
            target=_run,
            args=(job,),
            kwargs={
                "pdf_data": pdf_copy,
                "pdf_bytes": pdf_bytes,
                "depth_key": depth_key,
                "api_key": api_key.strip(),
                "model": model,
                "voice": voice,
                "with_audio": with_audio,
                "regenerate_audio": regenerate_audio,
            },
            daemon=True,
        )
        t_worker.start()
        return job


def start_generate(
    pdf_data: dict[str, Any],
    pdf_bytes: bytes | None,
    depth_key: str,
    *,
    api_key: str,
    model: str,
    voice: str,
    with_audio: bool,
) -> Job:
    return _start_job(
        "generate",
        pdf_data=pdf_data,
        pdf_bytes=pdf_bytes,
        depth_key=depth_key,
        api_key=api_key,
        model=model,
        voice=voice,
        with_audio=with_audio,
    )


def start_resume(
    lecture_id: str,
    *,
    api_key: str,
    model: str,
    voice: str,
    with_audio: bool,
) -> Job:
    return _start_job(
        "resume",
        lecture_id=lecture_id,
        api_key=api_key,
        model=model,
        voice=voice,
        with_audio=with_audio,
    )


def start_audio(
    lecture_id: str,
    *,
    api_key: str,
    voice: str,
    regenerate: bool,
) -> Job:
    return _start_job(
        "audio",
        lecture_id=lecture_id,
        api_key=api_key,
        model="",
        voice=voice,
        with_audio=True,
        regenerate_audio=regenerate,
    )


@st.fragment(run_every=2)
def render_job_progress(job_id: str) -> None:
    job = get_job(job_id)
    if job is None:
        return

    if job.stage == "planning":
        stage_text = t("stage_planning")
    elif job.stage == "writing":
        stage_text = t("stage_writing")
    elif job.stage == "audio":
        stage_text = t("stage_audio")
    else:
        stage_text = t("stage_merging")

    col_prog, col_stop = st.columns([4, 1.3], gap="medium")
    with col_prog:
        st.progress(job.progress, text=stage_text)
        st.caption(
            t(
                "elapsed_remaining",
                elapsed=_format_duration(job.elapsed),
                remaining=_format_duration(job.eta_seconds),
            )
        )
    with col_stop:
        if job.status == "running":
            if job.cancel_event.is_set():
                st.button(
                    t("stopping_msg"),
                    key=f"stop_btn_{job.id}",
                    icon=":material/hourglass_top:",
                    disabled=True,
                    use_container_width=True,
                )
            elif st.button(
                t("stop_generate_btn"),
                key=f"stop_btn_{job.id}",
                icon=":material/stop_circle:",
                type="secondary",
                use_container_width=True,
            ):
                request_cancel(job.id)
                st.rerun()

    st.caption(t("job_background_hint"))

    if job.status in ("done", "error", "cancelled"):
        seen_key = f"_job_seen_{job.id}_{job.status}"
        if not st.session_state.get(seen_key):
            st.session_state[seen_key] = True
            st.rerun(scope="app")
