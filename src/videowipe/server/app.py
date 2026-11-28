"""FastAPI routes and assembly for the local VideoWipe UI."""
from __future__ import annotations

import json
import mimetypes
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from videowipe.engine import WipeEngine
from videowipe.errors import InvalidInputError
from videowipe.server.errors import RequestError
from videowipe.server.jobs import JobBusy, JobNotCancellable, JobStore, _default_store
from videowipe.server.schemas import (
    ConfirmRequest,
    PlaybackRequest,
    ResultMarkRequest,
    RetryRequest,
    ReviewRequest,
    TrialRequest,
)
from videowipe.server.service import RECOVERY_ERRORS, CleanupService

WEB_INDEX = Path(__file__).resolve().parents[1] / "web" / "index.html"


def create_app(
    *,
    jobs_dir: str | Path | None = None,
    engine: WipeEngine | None = None,
    store: JobStore | None = None,
) -> FastAPI:
    if jobs_dir is None:
        resolve_jobs_dir = None
    else:
        root = Path(jobs_dir).resolve()

        def resolve_jobs_dir() -> Path:
            return root

    service = CleanupService(
        store if store is not None else JobStore(resolve_jobs_dir),
        jobs_dir=resolve_jobs_dir, engine=engine,
    )

    @asynccontextmanager
    async def lifespan(_app):
        # /jobs/current returns the concrete recovery error to the UI.
        with suppress(*RECOVERY_ERRORS):
            service.store.restore_last(service.jobs_dir())
        yield

    app = FastAPI(title="videowipe", lifespan=lifespan)
    app.state.cleanup_service = service
    app.mount("/static", StaticFiles(directory=WEB_INDEX.parent / "static"), name="static")

    @app.exception_handler(RequestError)
    async def request_error(_request, exc: RequestError):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(InvalidInputError)
    async def invalid_input(_request, exc: InvalidInputError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(JobBusy)
    async def job_busy(_request, _exc: JobBusy):
        return JSONResponse({"detail": "server busy, wait for current job"}, status_code=409)

    @app.exception_handler(JobNotCancellable)
    async def job_not_cancellable(_request, exc: JobNotCancellable):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/jobs/{job_id}/mask")
    def actual_mask(job_id: str, frame_index: int = Query(ge=0), revision: int = Query(ge=0)):
        png, has_removal = service.actual_mask(service.get_job(job_id), frame_index, revision)
        return Response(
            png,
            media_type="image/png",
            headers={"Cache-Control": "no-store", "X-Has-Removal": str(has_removal).lower()},
        )

    @app.get("/jobs/{job_id}/result-review")
    def result_review(job_id: str, track_id: str | None = None):
        return service.result_review(service.get_job(job_id), track_id)

    @app.post("/jobs/{job_id}/result-review")
    def mark_result(job_id: str, body: ResultMarkRequest):
        return service.mark_result(service.get_job(job_id), body)

    @app.delete("/jobs/{job_id}/prediction-cache")
    def clear_prediction_cache(job_id: str):
        return service.clear_prediction_cache(service.get_job(job_id))

    @app.get("/")
    def index():
        return FileResponse(WEB_INDEX)

    @app.post("/jobs")
    async def create(
        video: UploadFile = File(...),
        intent: str | None = Form(None),
    ):
        return await service.create(video.read, video.filename, intent)

    @app.get("/jobs/current")
    def current_job():
        return service.current_job()

    @app.delete("/jobs/current")
    def cancel_current():
        return service.cancel_current()

    @app.get("/jobs/{job_id}")
    def status(job_id: str):
        return service.get_job(job_id).snapshot()

    @app.get("/jobs/{job_id}/preview")
    def preview(job_id: str):
        return service.preview(service.get_job(job_id))

    @app.get("/jobs/{job_id}/preview-image")
    def preview_image(job_id: str):
        return FileResponse(service.preview_image(service.get_job(job_id)), media_type="image/jpeg")

    @app.get("/jobs/{job_id}/editable-preview-image")
    def editable_preview_image(job_id: str):
        return FileResponse(service.preview_image(service.get_job(job_id), editable=True), media_type="image/jpeg")

    @app.patch("/jobs/{job_id}/review")
    def review(job_id: str, body: ReviewRequest):
        return service.review(service.get_job(job_id), body)

    @app.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        return service.cancel(service.get_job(job_id))

    @app.post("/jobs/{job_id}/retry")
    def retry(job_id: str, body: RetryRequest):
        return service.retry(service.get_job(job_id), body)

    @app.post("/jobs/{job_id}/confirm")
    def confirm(job_id: str, body: ConfirmRequest):
        return service.confirm(service.get_job(job_id), body)

    @app.post("/jobs/{job_id}/trial")
    def trial(job_id: str, body: TrialRequest):
        return service.trial(service.get_job(job_id), body)

    @app.get("/jobs/{job_id}/trial-video")
    def trial_video(job_id: str, trial_id: str):
        path, release_reader = service.trial_video(service.get_job(job_id), trial_id)
        return FileResponse(
            path,
            media_type="video/mp4",
            headers={"Cache-Control": "no-store"},
            background=BackgroundTask(release_reader),
        )

    @app.post("/jobs/{job_id}/playback")
    def playback(job_id: str, body: PlaybackRequest):
        return service.playback(service.get_job(job_id), body)

    @app.get("/jobs/{job_id}/progress")
    def progress_sse(job_id: str):
        job = service.get_job(job_id)

        def events():
            while True:
                snapshot = job.snapshot()
                yield f"data: {json.dumps(snapshot)}\n\n"
                if snapshot["state"] in {"done", "error", "cancelled", "preview_ready", "interrupted"}:
                    break
                time.sleep(0.5)

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/jobs/{job_id}/download")
    def download(job_id: str):
        job = service.get_job(job_id)
        return FileResponse(
            service.result_file(job),
            media_type="video/mp4",
            filename=f"{Path(job.original_filename).stem}_clean.mp4",
        )

    @app.get("/jobs/{job_id}/source-video")
    def source_video(job_id: str):
        job = service.get_job(job_id)
        path = service.job_file(job, job.video_path)
        media_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if not media_type.startswith("video/"):
            media_type = "application/octet-stream"
        return FileResponse(path, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/jobs/{job_id}/result-video")
    def result_video(job_id: str):
        return FileResponse(service.result_file(service.get_job(job_id)), media_type="video/mp4")

    @app.get("/jobs/{job_id}/frame")
    def source_frame(job_id: str, frame_index: int = Query(ge=0)):
        frame = service.source_frame(service.get_job(job_id), frame_index)
        if isinstance(frame, Path):
            return FileResponse(frame, media_type="image/jpeg")
        return Response(frame, media_type="image/jpeg")

    return app


app = create_app(store=_default_store)
