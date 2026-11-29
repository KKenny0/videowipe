"""Job state, atomic source-bound manifests, and local execution slots."""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal

from videowipe import _config
from videowipe._config import MAX_REVIEW_MARKS, TRIAL_CACHE_MAX_BYTES, TRIAL_CACHE_MAX_ENTRIES
from videowipe._infra import atomic_write_json, safe_child_path, sha256_file
from videowipe.api import CancellationToken
from videowipe.plan import load_wipe_plan

JobState = Literal["pending", "preview_ready", "running", "trial_running", "done", "error", "cancelled", "cancelling", "interrupted"]


@dataclass
class ReviewState:
    selected_ids: list[str] = field(default_factory=list)
    default_selected_ids: list[str] = field(default_factory=list)
    confirmed_review: dict | None = None
    reviewed_plan_path: str | None = None
    compiled_review_revision: int | None = None
    plan_dir: str | None = None
    draft_dir: str | None = None
    refinement_path: str | None = None
    review_ready: bool = False
    final_plan_ready: bool = False
    candidates_snapshot: dict | None = None
    review_revision: int = 0
    overrides: dict | None = None
    previous_review: dict | None = None
    conflicts: list[str] = field(default_factory=list)


@dataclass
class TrialState:
    trial: dict | None = None
    trial_request: dict | None = None
    trial_path: str | None = None
    last_trial: dict | None = None
    last_trial_path: str | None = None
    trial_cache: list[dict] = field(default_factory=list)


@dataclass
class ResultState:
    result_path: str | None = None
    result_revision: str | None = None
    result_review_revision: int | None = None
    result_identity: dict | None = None
    review_marks: list[dict] = field(default_factory=list)


@dataclass
class JobRuntime:
    state: JobState = "pending"
    progress: float = 0.0
    phase: str = "upload"
    warnings: list[str] = field(default_factory=list)
    input_warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    intent: str | None = None
    failed_stage: str = "detect"
    operation_id: str | None = None
    phase_counts: dict = field(default_factory=dict)
    completed: int = 0
    total: int = 0
    remaining_seconds: list[float] | None = None
    device: dict | None = None
    progress_samples: list[tuple[float, int, str | None]] = field(default_factory=list, repr=False)
    token: CancellationToken = field(default_factory=CancellationToken, repr=False)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    media_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    readers: dict[str, int] = field(default_factory=dict, repr=False)
    playback: dict[str, str] = field(default_factory=dict, repr=False)


# Flat field access keeps existing callers and the v1 manifest vocabulary working.
_STATE_OWNERS = {
    member.name: owner
    for owner, state in (("review", ReviewState), ("trials", TrialState),
                         ("result", ResultState), ("runtime", JobRuntime))
    for member in fields(state)
}
_ROLLBACK_FIELDS = (
    "video_path", "original_filename", "source_sha256", "review", "trials", "result",
    "state", "progress", "phase", "warnings", "input_warnings", "timings", "error",
    "intent", "failed_stage", "operation_id", "phase_counts", "completed", "total",
    "remaining_seconds", "device", "progress_samples",
)


@dataclass(init=False)
class Job:
    id: str
    video_path: str
    output_dir: str
    original_filename: str
    source_sha256: str
    review: ReviewState
    trials: TrialState
    result: ResultState
    runtime: JobRuntime

    def __init__(
        self, id: str, video_path: str, output_dir: str, original_filename: str = "input.mp4",
        *, source_sha256: str = "", **state,
    ) -> None:
        self.id = id
        self.video_path = video_path
        self.output_dir = output_dir
        self.original_filename = original_filename
        self.source_sha256 = source_sha256
        self.review = ReviewState()
        self.trials = TrialState()
        self.result = ResultState()
        self.runtime = JobRuntime()
        for key, value in state.items():
            if key not in _STATE_OWNERS:
                raise TypeError(f"Job.__init__() got an unexpected keyword argument {key!r}")
            setattr(self, key, value)

    def __getattr__(self, name: str):
        owner = _STATE_OWNERS.get(name)
        if owner is None:
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, owner), name)

    def __setattr__(self, name: str, value) -> None:
        owner = _STATE_OWNERS.get(name)
        if owner is None:
            object.__setattr__(self, name, value)
        else:
            setattr(getattr(self, owner), name, value)

    def capture_rollback_state(self) -> dict:
        """Copy workflow state while holding the job lock."""
        with self.runtime.lock:
            return deepcopy({key: getattr(self, key) for key in _ROLLBACK_FIELDS})

    def restore_rollback_state(self, snapshot: dict) -> None:
        with self.runtime.lock:
            for key, value in deepcopy({key: snapshot[key] for key in _ROLLBACK_FIELDS}).items():
                setattr(self, key, value)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "id": self.id,
                "original_filename": self.original_filename,
                "confirmed_review": self.confirmed_review,
                "result_revision": self.result_revision,
                "result_review_revision": self.result_review_revision,
                "review_marks": self.review_marks,
                "state": self.state,
                "progress": self.progress,
                "phase": self.phase,
                "warnings": list(self.warnings),
                "timings": dict(self.timings),
                "error": self.error,
                "selected_ids": list(self.selected_ids),
                "default_selected_ids": list(self.default_selected_ids),
                "result_path": self.result_path,
                "trial": dict(self.trial) if self.trial else None,
                "review_ready": self.review_ready,
                "final_plan_ready": self.final_plan_ready,
                "review_revision": self.review_revision,
                "overrides": self.overrides,
                "previous_review": self.previous_review,
                "conflicts": list(self.conflicts),
                "phase_counts": dict(self.phase_counts),
                "completed": self.completed,
                "total": self.total,
                "remaining_seconds": self.remaining_seconds,
                "device": self.device,
            }

    def save(self) -> None:
        with self.lock:
            data = {key: getattr(self, key) for key in (
                "id", "original_filename", "source_sha256", "state", "phase",
                "review_revision", "overrides", "confirmed_review", "trial",
                "warnings", "input_warnings", "error", "intent", "failed_stage",
                "default_selected_ids", "selected_ids", "review_ready", "final_plan_ready",
                "candidates_snapshot", "conflicts", "operation_id", "timings", "trial_cache",
                "last_trial", "trial_request",
                "previous_review", "result_revision", "result_review_revision", "result_identity", "review_marks", "compiled_review_revision",
            )}
            for key in ("video_path", "plan_dir", "draft_dir", "refinement_path", "result_path", "trial_path", "last_trial_path", "reviewed_plan_path"):
                value = getattr(self, key)
                data[key] = relative_path(self.output_dir, value) if value else None
            data.update(schema_version=1, updated_at=time.time())
            atomic_write_json(Path(self.output_dir) / "job.json", data)

    def commit(self, **changes) -> None:
        """Publish state only if its durable manifest replacement succeeds."""
        with self.lock:
            previous = {key: getattr(self, key) for key in changes}
            try:
                for key, value in changes.items():
                    setattr(self, key, value)
                self.save()
            except Exception:
                for key, value in previous.items():
                    setattr(self, key, value)
                raise


def relative_path(root, value) -> str:
    return Path(value).resolve().relative_to(Path(root).resolve()).as_posix()


class JobBusy(Exception):
    """Raised when the local server is already processing a job."""


class JobNotCancellable(Exception):
    """Raised when the current job cannot be safely cancelled."""


class JobStore:
    """Owns the registry and the single execution slot for a local server."""

    def __init__(self, jobs_dir: Callable[[], str | Path] | None = None) -> None:
        self._jobs_dir = jobs_dir
        self._current_job: Job | None = None
        self._current_lock = threading.Lock()
        self.jobs: dict[str, Job] = {}

    def jobs_dir(self) -> str | Path:
        return self._jobs_dir() if self._jobs_dir is not None else _config.get_jobs_dir()

    def create_job(self, video_path: str = "", output_base: str | Path | None = None) -> Job:
        """Reserve the single local job slot and return the new job."""
        with self._current_lock:
            if self._current_job is not None:
                raise JobBusy()
            job_id = uuid.uuid4().hex
            output_dir = os.path.join(self.jobs_dir() if output_base is None else output_base, job_id)
            os.makedirs(output_dir, exist_ok=True)
            job = Job(id=job_id, video_path=video_path, output_dir=output_dir)
            self._current_job = job
            self.jobs[job_id] = job
            return job

    def release_job(self, job_id: str | None = None) -> None:
        """Clear the busy slot after a job reaches done/error."""
        with self._current_lock:
            if self._current_job is None:
                return
            if job_id is None or self._current_job.id == job_id:
                self._current_job = None

    def get_current_job(self) -> Job | None:
        with self._current_lock:
            return self._current_job

    def cancel_current_job(self) -> Job | None:
        """Release the current slot when a preview is waiting for user input."""
        job = self.get_current_job()
        if job is None:
            return None

        with job.lock:
            if job.state in {"pending", "running", "trial_running", "cancelling"}:
                raise JobNotCancellable(f"job is {job.state}")
            job.state = "cancelled"
            job.error = "cancelled"
            if job.source_sha256:
                job.save()

        self.release_job(job.id)
        return job

    def get_job(self, job_id: str) -> Job | None:
        with self._current_lock:
            return self.jobs.get(job_id)

    def reset(self) -> None:
        """Reset in-memory jobs for tests."""
        with self._current_lock:
            self._current_job = None
            self.jobs.clear()

    def reserve_job(self, job: Job) -> None:
        with self._current_lock:
            if self._current_job is not None and self._current_job is not job:
                raise JobBusy()
            self._current_job = job

    def restore_last(self, output_base: str | Path | None = None) -> Job | None:
        """Only import the explicit last manifest; corrupt or foreign data fails closed."""
        root = Path(self.jobs_dir() if output_base is None else output_base).resolve()
        if not (root / "last_job.json").exists():
            return None
        with self._current_lock:
            pointer = json.loads(safe_child_path(root, "last_job.json").read_text(encoding="utf-8"))
            job_id = pointer["id"]
            if job_id is None:
                return None
            if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
                raise ValueError("invalid last job id")
            if job_id in self.jobs:
                return self.jobs[job_id]
            directory = safe_child_path(root, job_id)
            data = json.loads(safe_child_path(directory, "job.json").read_text(encoding="utf-8"))
            if data.get("schema_version") != 1 or data.get("id") != job_id:
                raise ValueError("unsupported or mismatched job manifest")
            if data.get("state") not in {"pending", "preview_ready", "running", "trial_running", "done", "error", "cancelled", "cancelling", "interrupted"}:
                raise ValueError("invalid job state")
            if type(data.get("review_revision")) is not int or data["review_revision"] < 0:
                raise ValueError("invalid review revision")
            for key in ("review_ready", "final_plan_ready"):
                if type(data.get(key)) is not bool:
                    raise ValueError(f"invalid {key}")
            for key in ("warnings", "input_warnings", "selected_ids", "default_selected_ids", "conflicts"):
                if not isinstance(data.get(key), list) or any(not isinstance(value, str) for value in data[key]):
                    raise ValueError(f"invalid {key}")
            if not isinstance(data.get("source_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", data["source_sha256"]):
                raise ValueError("invalid source identity")
            if not isinstance(data.get("timings"), dict) or any(
                type(value) not in (int, float) or not math.isfinite(value) or value < 0
                for value in data["timings"].values()
            ):
                raise ValueError("invalid timings")
            overrides = data.get("overrides")
            if overrides is not None:
                if not isinstance(overrides, dict) or not isinstance(overrides.get("selected_ids"), list) or not isinstance(overrides.get("bbox_overrides"), dict):
                    raise ValueError("invalid review overrides")
                if any(not isinstance(value, str) for value in overrides["selected_ids"]):
                    raise ValueError("invalid review selection")
                for candidate_id, box in overrides["bbox_overrides"].items():
                    if candidate_id not in overrides["selected_ids"] or not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
                        raise ValueError("invalid review box")
            for key in ("video_path", "plan_dir", "draft_dir", "refinement_path", "result_path", "trial_path", "last_trial_path", "reviewed_plan_path"):
                if data.get(key) is not None:
                    data[key] = str(safe_child_path(directory, data[key]))
            if sha256_file(data["video_path"]) != data["source_sha256"]:
                raise ValueError("source sha256 mismatch; task input changed")
            review_dir = data.get("plan_dir") or (
                str(safe_child_path(data["draft_dir"], "coarse")) if data.get("draft_dir") else None
            )
            if data["final_plan_ready"] and not data.get("plan_dir"):
                raise ValueError("complete plan missing")
            if review_dir:
                plan = load_wipe_plan(str(safe_child_path(review_dir, "wipe_plan.json")))
                if plan.source.sha256 != data["source_sha256"]:
                    raise ValueError("plan source mismatch")
                if overrides:
                    from videowipe.server.review import compile_review
                    compile_review(deepcopy(plan), **overrides, allow_empty=True)
                    known = {track.id for track in plan.tracks}
                    if set(overrides["selected_ids"]) - known:
                        raise ValueError("unknown review target")
                    for x1, y1, x2, y2 in overrides["bbox_overrides"].values():
                        if not (0 <= x1 < x2 < plan.source.width and 0 <= y1 < y2 < plan.source.height):
                            raise ValueError("review box outside source")
            elif data.get("final_plan_ready"):
                raise ValueError("complete plan missing")
            for key in ("result_path", "trial_path", "last_trial_path"):
                if data.get(key) and not Path(data[key]).is_file():
                    raise ValueError("successful artifact missing")
            if data.get("result_path") and not data.get("result_revision"):
                data["result_revision"] = Path(data["result_path"]).parent.name
            if data.get("result_revision") is not None and not re.fullmatch(r"[0-9a-f]{32}", data["result_revision"]):
                raise ValueError("invalid result revision")
            for key in ("compiled_review_revision", "result_review_revision"):
                if data.get(key) is not None and (type(data[key]) is not int or data[key] < 0):
                    raise ValueError("invalid compiled revision")
            marks = data.get("review_marks", [])
            if (marks and not data.get("plan_dir")) or not isinstance(marks, list) or len(marks) > MAX_REVIEW_MARKS or any(
                not isinstance(m, dict) or type(m.get("frame_index")) is not int
                or not 0 <= m["frame_index"] < plan.source.frame_count
                or m.get("status") not in {"seen", "issue"} for m in marks
            ):
                raise ValueError("invalid review markers")
            if data.get("reviewed_plan_path"):
                compiled = load_wipe_plan(data["reviewed_plan_path"])
                if compiled.source.sha256 != data["source_sha256"]:
                    raise ValueError("compiled plan source mismatch")
            cache = data.get("trial_cache")
            if not isinstance(cache, list) or len(cache) > TRIAL_CACHE_MAX_ENTRIES:
                raise ValueError("invalid trial cache")
            for entry in cache:
                if not isinstance(entry, dict) or type(entry.get("size")) is not int or entry["size"] < 0:
                    raise ValueError("invalid cache entry")
                if isinstance(entry.get("path"), str):
                    entry["path"] = entry["path"].replace("\\", "/")
                if not isinstance(entry.get("path"), str) or not re.fullmatch(r"trials/[0-9a-f]{32}/[^/]+\.mp4", entry["path"]):
                    raise ValueError("invalid cache path")
                if any(not isinstance(entry.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", entry[key]) for key in ("key", "sha256")):
                    raise ValueError("invalid cache identity")
                safe_child_path(directory, entry["path"])
            if sum(entry["size"] for entry in cache) > TRIAL_CACHE_MAX_BYTES:
                raise ValueError("cache exceeds capacity")
            data.pop("schema_version")
            data.pop("updated_at")
            if data.get("trial_request") is None and data.get("failed_stage") == "trial":
                request = (data.get("trial") or {}).get("request")
                if request:
                    data["trial_request"] = {key: request[key] for key in ("start_seconds", "duration_seconds")}
            request = data.get("trial_request")
            if request is not None and (
                not isinstance(request, dict) or set(request) != {"start_seconds", "duration_seconds"}
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in request.values())
                or request["start_seconds"] < 0 or not 0 < request["duration_seconds"] <= 5
            ):
                raise ValueError("invalid saved trial request")
            job = Job(output_dir=str(directory), **data)
            if job.state in {"pending", "running", "trial_running", "cancelling"}:
                job.state = "interrupted"
                job.phase = "interrupted"
                job.error = ("处理已中断，可使用已保存的计划重试。" if job.final_plan_ready
                             else "检测已中断，审阅草稿已保留，请重新检测并核对目标。")
                if job.last_trial:
                    job.trial = dict(job.last_trial)
                    job.trial_path = job.last_trial_path
                job.save()
            self.jobs[job_id] = job
            if job.state == "preview_ready" and self._current_job is None:
                self._current_job = job
            return job

    def publish_last(self, job: Job) -> None:
        job.save()
        atomic_write_json(Path(job.output_dir).parent / "last_job.json", {"id": job.id})


_default_store = JobStore()
JOBS = _default_store.jobs
create_job = _default_store.create_job
get_job = _default_store.get_job
get_current_job = _default_store.get_current_job
reserve_job = _default_store.reserve_job
release_job = _default_store.release_job
cancel_current_job = _default_store.cancel_current_job
restore_last = _default_store.restore_last
publish_last = _default_store.publish_last
reset_jobs = _default_store.reset
