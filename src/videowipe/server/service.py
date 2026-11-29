"""Coordinate cleanup jobs, review decisions, and worker lifecycles."""
from __future__ import annotations

import itertools
import json
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from videowipe._config import MAX_REVIEW_MARKS
from videowipe._infra import atomic_write_json, safe_child_path, sha256_file
from videowipe.api import CancellationToken, ProgressEvent, WipeRequest
from videowipe.engine import WipeEngine
from videowipe.errors import InvalidInputError, ProcessingCancelledError
from videowipe.plan import JSON_FILENAME, WipePlan, execution_masks, load_wipe_plan, save_wipe_plan
from videowipe.server.errors import RequestError
from videowipe.server.jobs import Job, JobStore, relative_path
from videowipe.server.media import (
    display_filename,
    extract_source_frame,
    job_file,
    job_path,
    owned_cache_path,
    probe_input_warnings,
    validate_trial_file,
)
from videowipe.server.review import compile_review, review_windows
from videowipe.server.schemas import (
    ConfirmRequest,
    PlaybackRequest,
    ResultMarkRequest,
    RetryRequest,
    ReviewRequest,
    TrialRequest,
)
from videowipe.server.trial_cache import cache_trial, cached_trial, recommended_trial, trial_key, trial_range

RECOVERY_ERRORS = (OSError, ValueError, KeyError, TypeError, InvalidInputError)


class CleanupService:
    def __init__(
        self, store: JobStore, *, jobs_dir: Callable[[], str | Path] | None = None,
        engine: WipeEngine | None = None, engine_factory: Callable[[], WipeEngine] | None = None,
    ) -> None:
        self.store = store
        self.jobs_dir = jobs_dir if jobs_dir is not None else store.jobs_dir
        self._engine = engine
        self._engine_factory = engine_factory or (lambda: WipeEngine(task="clean"))
        self._engine_lock = threading.Lock()

    def get_engine(self) -> WipeEngine:
        with self._engine_lock:
            if self._engine is None:
                self._engine = self._engine_factory()
            return self._engine

    def get_job(self, job_id: str) -> Job:
        job = self.store.get_job(job_id)
        if job is None:
            raise RequestError(404, "job not found")
        return job

    def job_file(self, job: Job, path: str | Path) -> Path:
        return job_file(job, path, self.jobs_dir())

    def _job_path(self, job: Job, path: str | Path) -> Path:
        return job_path(job, path, self.jobs_dir())

    async def create(
        self,
        read: Callable[[int], Awaitable[bytes]],
        filename: str | None,
        intent: str | None,
    ):
        job = self.store.create_job(output_base=self.jobs_dir())

        original_filename = display_filename(filename)
        suffix = Path(original_filename).suffix.lower()
        if not suffix[1:].isascii() or not suffix[1:].isalnum() or len(suffix) > 10:
            suffix = ".mp4"
        input_path = Path(job.output_dir) / f"input{suffix}"
        try:
            started = time.perf_counter()
            with input_path.open("wb") as fh:
                while True:
                    chunk = await read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            with job.runtime.lock:
                job.video_path = str(input_path)
                job.original_filename = original_filename
                job.phase = "plan"
                job.intent = intent
                job.source_sha256 = sha256_file(input_path)
                job.timings["upload_s"] = time.perf_counter() - started
            self.store.publish_last(job)
            threading.Thread(target=self.run_preview, args=(job, intent), daemon=True).start()
            return job.snapshot()
        except Exception as exc:
            self.set_error(job, exc)
            raise RequestError(500, str(exc)) from exc

    def current_job(self):
        job = self.store.get_current_job()
        if job is None:
            try:
                job = self.store.restore_last(self.jobs_dir())
            except RECOVERY_ERRORS as exc:
                return {"state": "idle", "recovery_error": str(exc)}
        if job is None:
            return {"state": "idle"}
        return job.snapshot()

    def cancel_current(self):
        job = self.store.cancel_current_job()
        pointer = Path(self.jobs_dir()) / "last_job.json"
        if pointer.exists():
            atomic_write_json(pointer, {"id": None})
        if job is None:
            return {"state": "idle"}
        return job.snapshot()

    def preview(self, job: Job):
        snapshot = job.snapshot()
        if snapshot["state"] == "error" and not (self._plan_directory(job) / JSON_FILENAME).exists():
            raise RequestError(409, snapshot["error"])
        if snapshot["state"] == "pending" and not snapshot["review_ready"]:
            raise RequestError(409, "preview is not ready")
        try:
            candidates = self._load_candidates(job)
        except FileNotFoundError as exc:
            raise RequestError(404, str(exc)) from exc
        plan = self._load_artifact_plan(self._plan_path(job))
        by_id = {candidate["id"]: candidate for candidate in candidates}
        tracks = []
        for track in plan.tracks:
            evidence = sorted(n for n in by_id.get(track.id, {}).get("presence_frames", [])
                              if type(n) is int and 0 <= n < plan.source.frame_count)
            row = track.to_dict()
            row["has_mask"] = bool(track.mask is not None and track.mask.any())
            row["evidence_frame"] = evidence[0] if evidence else 0
            row["evidence_kind"] = "observed" if evidence else "position_reference"
            row["evidence_url"] = f"/jobs/{job.id}/frame?frame_index={row['evidence_frame']}"
            tracks.append(row)
        return {
            "id": job.id,
            "state": snapshot["state"],
            "candidates": candidates,
            "tracks": tracks,
            "source": plan.source.to_dict(),
            "original_filename": snapshot["original_filename"],
            "source_url": f"/jobs/{job.id}/source-video",
            "recommended_trial": recommended_trial(plan),
            "confirmed_review": snapshot["confirmed_review"],
            "trial": snapshot["trial"],
            "preview_url": f"/jobs/{job.id}/preview-image",
            "editable_preview_url": f"/jobs/{job.id}/editable-preview-image",
            "default_selected_ids": snapshot["default_selected_ids"],
            "review_ready": snapshot["review_ready"],
            "final_plan_ready": snapshot["final_plan_ready"],
            "review_revision": snapshot["review_revision"],
            "overrides": snapshot["overrides"],
            "previous_review": snapshot["previous_review"],
            "conflicts": snapshot["conflicts"],
        }

    def preview_image(self, job: Job, *, editable: bool = False) -> Path:
        name = "clean_preview_source.jpg" if editable else "clean_preview.jpg"
        path = self._plan_directory(job) / name
        if not path.exists():
            detail = "editable preview image not found" if editable else "preview image not found"
            raise RequestError(404, detail)
        return self.job_file(job, path)

    def source_frame(self, job: Job, frame_index: int) -> Path | bytes:
        self.job_file(job, job.video_path)
        plan = self._load_artifact_plan(self._plan_path(job), load_masks=False)
        if frame_index >= plan.source.frame_count:
            raise InvalidInputError("frame is outside the video")
        return extract_source_frame(job, frame_index, plan, self._load_candidates(job), jobs_root=self.jobs_dir())

    def actual_mask(self, job: Job, frame_index: int, revision: int) -> tuple[bytes, bool]:
        with job.runtime.lock:
            if revision != job.review_revision or not job.final_plan_ready:
                raise RequestError(409, 'mask revision is not ready')
            if job.reviewed_plan_path and job.compiled_review_revision == revision:
                plan = self._load_artifact_plan(self.job_file(job, job.reviewed_plan_path))
            else:
                plan, _ = self.reviewed_plan(job, ConfirmRequest(**(job.overrides or {})), allow_empty=True)
                machine = self._load_artifact_plan(self._plan_path(job))
                if {t.id for t in plan.remove_tracks} - {t.id for t in machine.remove_tracks}:
                    raise RequestError(409, '新增目标需先试擦确认出现时间')
            if frame_index >= plan.source.frame_count:
                raise InvalidInputError('frame outside source')
            union, temporal = execution_masks(plan, self.get_engine().feather_radius)
            alpha = temporal(frame_index) if temporal else union[:, :, 0]
            ok, png = cv2.imencode('.png', np.rint(alpha * 255).astype(np.uint8))
            if not ok:
                raise RequestError(500, 'mask encoding failed')
            return png.tobytes(), bool(union.any())

    def result_review(self, job: Job, track_id: str | None = None):
        with job.runtime.lock:
            if not job.result_path:
                raise RequestError(409, 'no result to review')
            plan = self._load_artifact_plan(self.job_file(job, Path(job.result_path).parent / JSON_FILENAME))
            windows = review_windows(plan, job.review_marks, job.warnings, track_id)
            return {'result_revision': job.result_revision, 'marks': job.review_marks,
                    'windows': windows if track_id else windows[:12], 'total': len(windows)}

    def mark_result(self, job: Job, body: ResultMarkRequest):
        with job.runtime.lock:
            if not job.result_path or body.result_revision != job.result_revision or job.state != 'done':
                raise RequestError(409, 'result changed; refresh review')
            plan = self._load_artifact_plan(self.job_file(job, Path(job.result_path).parent / JSON_FILENAME))
            if body.frame_index >= plan.source.frame_count:
                raise InvalidInputError('frame outside result')
            marks = [m for m in job.review_marks if m['frame_index'] != body.frame_index]
            if len(marks) >= MAX_REVIEW_MARKS:
                raise InvalidInputError('too many review markers')
            marks.append({'frame_index': body.frame_index, 'status': body.status})
            job.commit(review_marks=marks)
        return self.result_review(job)

    def clear_prediction_cache(self, job: Job):
        with job.runtime.lock:
            if job.state in {'pending', 'running', 'trial_running', 'cancelling'}:
                raise RequestError(409, 'wait for processing to finish')
            directory = owned_cache_path(job, 'predictions')
            for path in directory.glob('*'):
                if re.fullmatch(r'(?:[0-9a-f]{64}\.npz|\.(?:[0-9a-f]{64}\.npz\.)?[0-9a-f]{32}\.tmp)', path.name):
                    owned_cache_path(job, f'predictions/{path.name}').unlink()
        return {'cleared': True}

    def review(self, job: Job, body: ReviewRequest):
        with job.runtime.lock:
            if not job.review_ready or job.state not in {"pending", "preview_ready", "done", "error", "interrupted"}:
                raise RequestError(409, "review is not editable")
            body.overrides.expected_revision = body.expected_revision
            before = job.review_revision
            self.save_review(job, body.overrides, allow_empty=True)
            if job.review_revision == before:
                job.commit(review_revision=job.review_revision + 1)
        return job.snapshot()

    def cancel(self, job: Job):
        with job.runtime.lock:
            if job.state in {"pending", "running", "trial_running", "cancelling"}:
                job.runtime.token.cancel()
                job.state = "cancelling"
                job.save()
            elif job.state == "preview_ready":
                job.state = "cancelled"
                job.save()
                self.store.release_job(job.id)
        return job.snapshot()

    def retry(self, job: Job, body: RetryRequest):
        with job.runtime.lock:
            if job.operation_id == body.operation_id:
                return job.snapshot()
            if job.state not in {"error", "interrupted", "cancelled"}:
                raise RequestError(409, "job is not retryable")
            if job.final_plan_ready and job.failed_stage != "detect":
                with self.worker_start(job):
                    job.state = "preview_ready"
                    if job.failed_stage == "trial":
                        request = job.trial_request or (job.trial or {}).get("request")
                        if not request:
                            raise RequestError(409, "trial interval missing; start a new trial")
                        return self.trial(job, TrialRequest(**(job.overrides or {}),
                                     start_seconds=request["start_seconds"], duration_seconds=request["duration_seconds"],
                                     expected_revision=job.review_revision, operation_id=body.operation_id))
                    return self.confirm(job, ConfirmRequest(**(job.overrides or {}),
                                   expected_revision=job.review_revision, operation_id=body.operation_id))
            with self.worker_start(job):
                self.reserve_execution(job, ConfirmRequest(operation_id=body.operation_id), "detect")
                # Old IDs must not silently acquire old boxes after another detection.
                job.previous_review = {"overrides": job.overrides,
                                       "candidates": (job.candidates_snapshot or {}).get("candidates", []),
                                       "revision": job.review_revision}
                job.overrides = None
                job.review_revision += 1
                job.plan_dir = None
                job.refinement_path = None
                job.final_plan_ready = False
                job.review_ready = False
                job.state = "pending"
                job.error = None
                job.save()
                threading.Thread(target=self.run_preview, args=(job, job.intent), daemon=True).start()
        return job.snapshot()

    def confirm(self, job: Job, body: ConfirmRequest):
        with job.runtime.lock:
            if body.operation_id and job.operation_id == body.operation_id:
                return job.snapshot()
            if job.state not in {"preview_ready", "done"}:
                raise RequestError(409, f"job is {job.state}")
            plan, selected_ids = self.save_review(job, body)
            with self.worker_start(job):
                self.reserve_execution(job, body.model_copy(update={"expected_revision": job.review_revision}), "full")
                run_dir = self._job_path(job, Path(job.output_dir) / "runs" / uuid.uuid4().hex)
                save_wipe_plan(plan, str(run_dir))
                job.selected_ids = selected_ids
                job.confirmed_review = dict(job.overrides)
                job.error = None
                job.progress = 0.0
                job.phase = "prepare"
                job.state = "running"
                job.save()
                threading.Thread(target=self.run_inpaint, args=(job, run_dir), daemon=True).start()
        return job.snapshot()

    def trial(self, job: Job, body: TrialRequest):
        with job.runtime.lock:
            if body.operation_id and job.operation_id == body.operation_id:
                return job.snapshot()
            if job.state not in {"preview_ready", "done"}:
                raise RequestError(409, f"job is {job.state}")
            plan, _selected_ids = self.save_review(job, body)
            fps = plan.source.fps
            first, last = trial_range(plan, body.start_seconds, body.duration_seconds)
            with self.worker_start(job):
                self.reserve_execution(job, body.model_copy(update={"expected_revision": job.review_revision}), "trial")
                trial_id = uuid.uuid4().hex
                trial_dir = self._job_path(job, Path(job.output_dir) / "trials" / trial_id)
                job.trial = {
                    "id": trial_id, "ready": False, "request": body.model_dump(),
                    "frame_range": [first, last], "start_seconds": first / fps,
                    "duration_seconds": (last - first) / fps,
                    "review_revision": job.review_revision,
                }
                job.trial_request = {"start_seconds": body.start_seconds, "duration_seconds": body.duration_seconds}
                job.trial_path = None
                job.error = None
                job.progress = 0.0
                job.phase = "trial"
                job.state = "trial_running"
                job.save()
                threading.Thread(
                    target=self.run_trial, args=(job, plan, (first, last), trial_dir), daemon=True,
                ).start()
        return job.snapshot()

    def trial_video(self, job: Job, trial_id: str) -> tuple[Path, Callable[[], None]]:
        with job.runtime.lock:
            if (not job.trial or not job.trial["ready"]
                    or job.trial["id"] != trial_id or not job.trial_path):
                raise RequestError(409, "trial is not available")
            path = job.trial_path
            relative = relative_path(job.output_dir, path)
            path = self.job_file(job, path)
            job.runtime.readers[relative] = job.runtime.readers.get(relative, 0) + 1

        def release_reader():
            with job.runtime.lock:
                job.runtime.readers[relative] = max(0, job.runtime.readers.get(relative, 0) - 1)

        return path, release_reader

    def playback(self, job: Job, body: PlaybackRequest):
        with job.runtime.lock:
            if body.trial_id is None:
                job.runtime.playback.pop(body.lease_id, None)
            elif job.trial and job.trial.get("ready") and job.trial["id"] == body.trial_id and job.trial_path:
                job.runtime.playback[body.lease_id] = relative_path(job.output_dir, job.trial_path)
            else:
                raise RequestError(409, "trial is not available")
        return {"ok": True}

    def result_file(self, job: Job) -> Path:
        snapshot = job.snapshot()
        if snapshot["state"] != "done" and not snapshot["result_path"]:
            raise RequestError(409, "job is not done")
        result_path = snapshot["result_path"]
        if not result_path:
            raise RequestError(404, "result video not found")
        return self.job_file(job, result_path)

    def run_preview(self, job: Job, intent: str | None) -> None:
        try:
            started = time.perf_counter()
            input_warnings = probe_input_warnings(job.video_path)
            with job.runtime.lock:
                job.runtime.input_warnings.extend(input_warnings)
                plan_dir = self._job_path(job, Path(job.output_dir) / "plans" / uuid.uuid4().hex)
                job.failed_stage = "detect"
                job.save()

            def candidates_ready(snapshot):
                with job.runtime.lock:
                    review = job.review
                    review.draft_dir = str(plan_dir)
                    snapshot["evidence"] = {name: relative_path(job.output_dir, path)
                                            for name, path in snapshot["evidence"].items()}
                    review.candidates_snapshot = snapshot
                    review.review_ready = True
                    review.default_selected_ids = snapshot["default_selected_ids"]
                    job.runtime.phase = "refine"
                    job.runtime.timings["candidates_s"] = time.perf_counter() - started
                    job.save()

            plan = self.get_engine().plan(
                WipeRequest(
                    video=job.video_path,
                    output_dir=str(plan_dir),
                    intent=intent or None,
                    preview=True,
                ),
                on_progress=lambda event: self.update_progress(job, event),
                cancellation=job.runtime.token, on_candidates=candidates_ready,
            )
            default_selected = [track.id for track in plan.remove_tracks]
            with job.runtime.lock:
                selected = list(default_selected) if job.overrides is None else job.overrides["selected_ids"]
                conflicts = sorted(set(selected) - {track.id for track in plan.tracks if track.segments})
                job.commit(default_selected_ids=default_selected, selected_ids=selected,
                           plan_dir=str(plan_dir), review_ready=True, final_plan_ready=True,
                           conflicts=conflicts, progress=0.0, phase="preview", state="preview_ready",
                           warnings=job.input_warnings + list(plan.warnings),
                           timings=dict(job.timings, plan_s=time.perf_counter() - started))
        except Exception as exc:
            self.set_error(job, exc)

    def run_inpaint(self, job: Job, run_dir: Path) -> None:
        try:
            plan_path = str(run_dir / JSON_FILENAME)
            started = time.perf_counter()
            plan = self.prepare_execution(job, load_wipe_plan(plan_path), run_dir)
            save_wipe_plan(plan, str(run_dir))
            self.update_progress(job, ProgressEvent("prepare", 0, 1))
            engine = self.get_engine()
            identity = engine.runtime_identity()
            with job.runtime.lock:
                job.runtime.device = identity
            result = engine.run(
                WipeRequest(
                    video=job.video_path,
                    output_dir=str(run_dir),
                    plan=plan_path,
                    prediction_cache_dir=self._prediction_directory(job),
                ),
                on_progress=lambda event: self.update_progress(job, event),
                cancellation=job.runtime.token,
            )
            self.job_file(job, result.output_path)
            with job.runtime.lock:
                job.runtime.token.raise_if_cancelled()
                retained = self.retained_marks(job, plan)
                job.commit(result_path=result.output_path, result_revision=run_dir.name,
                           result_review_revision=job.review_revision, result_identity=job.device, review_marks=retained, progress=1.0,
                           phase="complete", state="done",
                           warnings=job.input_warnings + list(result.warnings),
                           timings={**job.timings, **result.timings,
                                    "run_wall_s": time.perf_counter() - started})
        except Exception as exc:
            self.set_error(job, exc)
            return
        self.store.release_job(job.id)

    def run_trial(self, job: Job, plan: WipePlan, frame_range: tuple[int, int], trial_dir: Path) -> None:
        started = time.perf_counter()
        try:
            plan = self.prepare_execution(job, plan, trial_dir)
            try:
                trial_range(plan, frame_range[0] / plan.source.fps,
                            (frame_range[1] - frame_range[0]) / plan.source.fps)
            except InvalidInputError as exc:
                # The stored trial error includes the status prefix used before the split.
                raise RequestError(400, str(exc)) from exc
            self.update_progress(job, ProgressEvent("prepare", 0, 1))
            identity = self.get_engine().runtime_identity()
            job.runtime.token.raise_if_cancelled()
            with job.runtime.lock:
                job.device = identity
            key = trial_key(plan, frame_range, identity)
            cached = cached_trial(job, key, self.jobs_dir())
            if cached:
                try:
                    validate_trial_file(safe_child_path(job.output_dir, cached["path"]), plan, frame_range)
                except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
                    with job.runtime.lock:
                        job.trials.trial_cache.remove(cached)
                    cached = None
            warnings = list(job.warnings)
            if cached:
                output_path = str(safe_child_path(job.output_dir, cached["path"]))
                backend = identity["backend"]
            else:
                save_wipe_plan(plan, str(trial_dir))
                result = self.get_engine().run(
                    WipeRequest(video=job.video_path, output_dir=str(trial_dir),
                                plan=str(trial_dir / JSON_FILENAME), trial_range=frame_range,
                                prediction_cache_dir=self._prediction_directory(job)),
                    on_progress=lambda event: self.update_progress(job, event), cancellation=job.runtime.token,
                )
                self.job_file(job, result.output_path)
                validate_trial_file(result.output_path, plan, frame_range)
                output_path, backend = result.output_path, result.backend
                warnings = job.input_warnings + list(result.warnings)
            with job.runtime.lock:
                job.runtime.token.raise_if_cancelled()
                if not cached:
                    cache_trial(job, key, output_path)
                completed = dict(job.trial, ready=True, cache_hit=bool(cached),
                                 elapsed_s=round(time.perf_counter() - started, 3), backend=backend)
                job.commit(trial=completed, trial_path=output_path,
                           last_trial=completed, last_trial_path=output_path,
                           warnings=warnings, progress=1.0, state="preview_ready", phase="preview")
        except Exception as exc:
            with job.runtime.lock:
                try:
                    job.commit(error="已取消，已保存的审阅决定保留。" if isinstance(exc, ProcessingCancelledError) else str(exc),
                               trial=dict(job.last_trial) if job.last_trial else None,
                               trial_path=job.last_trial_path, state="preview_ready", phase="preview")
                except (OSError, ValueError) as save_error:
                    self.set_error(job, save_error)

    def prepare_execution(self, job: Job, plan: WipePlan, run_dir: Path) -> WipePlan:
        job.runtime.token.raise_if_cancelled()
        machine = load_wipe_plan(str(self._plan_path(job)))
        if sha256_file(job.video_path) != machine.source.sha256:
            raise InvalidInputError("source sha256 mismatch; input changed")
        edited_segments = {t.id: t.segments for t in plan.remove_tracks if ":segment-override" in t.decision_reason}
        new_ids = {track.id for track in plan.remove_tracks} - {
            track.id for track in machine.remove_tracks
        }
        if new_ids:
            plan = self.get_engine().refine_review(
                job.video_path, machine, plan,
                self.job_file(job, job.refinement_path or self._plan_directory(job) / "refinement_evidence.json"),
                on_progress=lambda event: self.update_progress(job, event), cancellation=job.runtime.token,
                output_dir=str(run_dir),
            )
            evidence_path = run_dir / "refinement_evidence.json"
            if evidence_path.is_file():
                with job.runtime.lock:
                    job.refinement_path = str(self.job_file(job, evidence_path))
                    job.save()
        for track in plan.remove_tracks:
            if track.id in edited_segments:
                track.segments = edited_segments[track.id]
        if not execution_masks(plan, self.get_engine().feather_radius)[0].any():
            raise InvalidInputError("没有需要处理的区域")
        if any(not track.segments for track in plan.remove_tracks):
            raise InvalidInputError("Selected target has no confirmed active frames; review required")
        save_wipe_plan(plan, str(run_dir))
        with job.runtime.lock:
            job.commit(reviewed_plan_path=str(run_dir / JSON_FILENAME), compiled_review_revision=job.review_revision)
        return plan

    def retained_marks(self, job: Job, plan: WipePlan) -> list[dict]:
        result = job.result
        if not result.result_path or not result.review_marks or result.result_identity != job.runtime.device:
            return []
        old = load_wipe_plan(str(self.job_file(job, Path(result.result_path).parent / JSON_FILENAME)))
        engine = self.get_engine()
        radius = engine.feather_radius
        old_union, old_frame = execution_masks(old, radius)
        new_union, new_frame = execution_masks(plan, radius)
        width, height = plan.source.width, plan.source.height
        if engine.inpaint_bands(width, height, old_union) != engine.inpaint_bands(width, height, new_union):
            return []
        return [mark for mark in result.review_marks if mark['status'] == 'issue' and np.array_equal(
            np.squeeze(old_frame(mark['frame_index']) if old_frame else old_union),
            np.squeeze(new_frame(mark['frame_index']) if new_frame else new_union))]

    def save_review(self, job: Job, body: ConfirmRequest, *, allow_empty: bool = False) -> tuple[WipePlan, list[str]]:
        self._check_revision(job, body)
        plan, selected = self.reviewed_plan(job, body, allow_empty=allow_empty)
        if not allow_empty and not execution_masks(plan, self.get_engine().feather_radius)[0].any():
            raise InvalidInputError("没有需要处理的区域")
        overrides = {"selected_ids": selected, "bbox_overrides": body.bbox_overrides or {}}
        if body.segment_overrides is not None:
            overrides["segment_overrides"] = {t.id: [s.to_dict() for s in t.segments]
                                              for t in plan.remove_tracks if t.id in body.segment_overrides}
        if body.protections is not None:
            overrides["protections"] = [{"id": t.id, "bbox": list(t.bbox), "segments": [s.to_dict() for s in t.segments]}
                                        for t in plan.tracks if t.action == "protect"]
        job.commit(overrides=overrides, selected_ids=selected,
                   review_revision=job.review_revision + int(job.overrides != overrides),
                   conflicts=[track.id for track in plan.remove_tracks if not track.segments])
        return plan, selected

    def reviewed_plan(self, job: Job, body: ConfirmRequest, *, allow_empty: bool = False) -> tuple[WipePlan, list[str]]:
        try:
            plan = load_wipe_plan(str(self._plan_path(job)))
        except (InvalidInputError, OSError, ValueError) as exc:
            raise RequestError(409, "job plan is invalid") from exc
        return compile_review(
            plan, body.selected_ids, body.bbox_overrides, body.segment_overrides,
            [region.model_dump() for region in body.protections or []], allow_empty=allow_empty,
        )

    def reserve_execution(self, job: Job, body: ConfirmRequest, stage: str) -> None:
        self._check_revision(job, body)
        if stage != "detect" and not job.final_plan_ready:
            raise RequestError(409, "temporal refinement is not complete")
        if job.conflicts:
            raise RequestError(409, "selected target evidence changed; review required")
        self.store.reserve_job(job)
        runtime = job.runtime
        runtime.token = CancellationToken()
        runtime.phase_counts = {}
        runtime.operation_id = body.operation_id
        runtime.failed_stage = stage

    @contextmanager
    def worker_start(self, job: Job) -> Iterator[None]:
        """Restore persisted state and slot ownership if the worker never starts."""
        with job.runtime.lock:
            previous = job.capture_rollback_state()
            previous_token = job.runtime.token
            already_reserved = self.store.get_current_job() is job
            try:
                yield
            except Exception as exc:
                job.restore_rollback_state(previous)
                job.runtime.token = previous_token
                try:
                    job.save()
                except (OSError, ValueError) as rollback_error:
                    raise exc from rollback_error
                finally:
                    if not already_reserved:
                        self.store.release_job(job.id)
                raise

    @staticmethod
    def update_progress(job: Job, event: ProgressEvent) -> None:
        runtime = job.runtime
        with runtime.lock:
            now = time.perf_counter()
            if runtime.phase != event.phase:
                if {runtime.phase, event.phase} != {"predict", "compose"}:
                    runtime.progress_samples = []
                runtime.remaining_seconds = None
            runtime.phase = event.phase
            runtime.phase_counts[event.phase] = [event.completed, event.total]
            runtime.completed, runtime.total = event.completed, event.total
            if event.fraction is not None:
                runtime.progress = event.fraction
            # Compose endpoints include the intervening prediction work, including
            # cache reads. Sampling both phases would count each batch twice.
            if event.phase in {"inpaint", "compose"} and event.completed > 0:
                samples = runtime.progress_samples
                if samples and (samples[-1][2] != event.message or samples[-1][1] >= event.completed):
                    samples = []
                    runtime.remaining_seconds = None
                samples.append((now, event.completed, event.message))
                samples = runtime.progress_samples = samples[-32:]
                if len(samples) >= 4:
                    steps = [n1 - n0 for (_, n0, _), (_, n1, _) in itertools.pairwise(samples) if n1 > n0]
                    comparable = max(set(steps), key=steps.count) if steps else 0
                    rates = [(t1 - t0) / (n1 - n0)
                             for (t0, n0, _), (t1, n1, message) in itertools.pairwise(samples)
                             if n1 > n0 and n1 - n0 == comparable
                             and message == event.message and message not in (None, "bands=0")]
                    runtime.remaining_seconds = None
                    if len(rates) >= 3:
                        remaining = max(0, event.total - event.completed)
                        runtime.remaining_seconds = [remaining * min(rates), remaining * max(rates)]

    def set_error(self, job: Job, exc: Exception) -> None:
        with job.runtime.lock:
            cancelled = isinstance(exc, ProcessingCancelledError)
            job.state = ("preview_ready" if job.final_plan_ready else "cancelled") if cancelled else "error"
            job.phase = "preview" if job.state == "preview_ready" else job.state
            job.error = "已取消，已保存的审阅决定保留。" if cancelled else str(exc)
            try:
                job.save()
            except (OSError, ValueError) as save_error:
                job.state = job.phase = "error"
                job.error += f"；任务状态未能保存：{save_error}"
        if job.state != "preview_ready":
            self.store.release_job(job.id)

    def _plan_directory(self, job: Job) -> Path:
        return self._job_path(job, job.plan_dir or job.draft_dir or job.output_dir)

    def _plan_path(self, job: Job) -> Path:
        directory = self._plan_directory(job)
        if job.draft_dir and not job.plan_dir:
            directory = directory / "coarse"
        path = self._job_path(job, directory / JSON_FILENAME)
        if not path.is_file():
            raise RequestError(409, "preview is not ready")
        return path

    def _load_candidates(self, job: Job) -> list[dict]:
        path = self._plan_directory(job) / "clean_candidates.json"
        if not path.exists():
            raise FileNotFoundError("preview candidates are not ready")
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh).get("candidates", [])

    @staticmethod
    def _load_artifact_plan(path: Path, *, load_masks: bool = True) -> WipePlan:
        try:
            return load_wipe_plan(str(path), load_masks=load_masks)
        except InvalidInputError as exc:
            # Invalid server artifacts retain the server-error response.
            raise ValueError(str(exc)) from exc

    @staticmethod
    def _check_revision(job: Job, body: ConfirmRequest) -> None:
        if body.expected_revision is not None and body.expected_revision != job.review_revision:
            raise RequestError(409, "review changed; refresh current decisions")

    def _prediction_directory(self, job: Job) -> str:
        return str(self._job_path(job, Path(job.output_dir) / "predictions"))
