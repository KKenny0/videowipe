"""Job-scoped media paths, probes, and evidence frames."""
from __future__ import annotations

import math
import subprocess
import unicodedata
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

import cv2

from videowipe import _config
from videowipe._infra import atomic_write_bytes, safe_child_path
from videowipe._media import ffprobe_video_stream
from videowipe.errors import InvalidInputError
from videowipe.plan import WipePlan
from videowipe.server.errors import RequestError
from videowipe.server.jobs import Job


def display_filename(name: str | None) -> str:
    name = (name or "input.mp4").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(c for c in name if not unicodedata.category(c).startswith("C"))
    return name.strip(" .")[:120].encode("utf-8")[:180].decode("utf-8", errors="ignore") or "input.mp4"


def job_path(job: Job, path: str | Path, jobs_root: str | Path | None = None) -> Path:
    root = Path(job.output_dir).resolve()
    resolved = Path(path).resolve()
    base = Path(_config.get_jobs_dir() if jobs_root is None else jobs_root).resolve()
    if not root.is_relative_to(base) or not resolved.is_relative_to(root):
        raise RequestError(status_code=409, detail="media path escapes the job")
    return resolved


def job_file(job: Job, path: str | Path, jobs_root: str | Path | None = None) -> Path:
    resolved = job_path(job, path, jobs_root)
    if not resolved.is_file():
        raise RequestError(status_code=404, detail="media file not found")
    return resolved


def owned_cache_path(job: Job, relative: str) -> Path:
    """Containment alone does not prove ownership: never follow cache links."""
    return safe_child_path(job.output_dir, relative, reject_symlinks=True)


def validate_trial_file(path: str | Path, plan: WipePlan, frame_range: tuple[int, int]) -> None:
    probe = ffprobe_video_stream(path, "stream=width,height,nb_read_frames", count_frames=True, timeout=60)
    if (int(probe["width"]), int(probe["height"]), int(probe["nb_read_frames"])) != (
        plan.source.width, plan.source.height * 2, frame_range[1] - frame_range[0]
    ):
        raise ValueError("Trial output is incomplete or has unexpected dimensions")


def probe_input_warnings(video_path: str | Path) -> list[str]:
    warnings: list[str] = []
    try:
        probe = ffprobe_video_stream(video_path, "stream=color_transfer,r_frame_rate,avg_frame_rate")
        if probe.get("color_transfer") in {"smpte2084", "arib-std-b67"}:
            warnings.append("HDR 视频不在本次 SDR 清理验收范围内，请检查导出颜色。")
        nominal = float(Fraction(probe.get("r_frame_rate", "0")))
        average = float(Fraction(probe.get("avg_frame_rate", "0")))
        if nominal and average and not math.isclose(nominal, average, rel_tol=0.001):
            warnings.append("视频帧率可能不恒定；精确时间定位只对恒定帧率视频验收。")
    except (OSError, ValueError, KeyError, IndexError, ZeroDivisionError, subprocess.SubprocessError):
        warnings.append("未能核实视频帧率与色彩信息，请检查试擦和导出效果。")
    return warnings


def extract_source_frame(
    job: Job,
    frame_index: int,
    plan: WipePlan,
    candidates: Iterable[dict],
    *,
    jobs_root: str | Path | None = None,
) -> Path | bytes:
    source = job_file(job, job.video_path, jobs_root)
    if not 0 <= frame_index < plan.source.frame_count:
        raise InvalidInputError("frame is outside the video")
    # Only evidence frames are cached: a free scrub must not fill the disk.
    evidence_frames = {0}
    for candidate in candidates:
        present = [n for n in candidate.get("presence_frames", [])
                   if type(n) is int and 0 <= n < plan.source.frame_count]
        if present:
            evidence_frames.add(min(present))
    with job.runtime.media_lock:
        cache = Path(job.output_dir) / f"evidence-{frame_index}.jpg"
        if frame_index in evidence_frames and cache.exists():
            return job_file(job, cache, jobs_root)
        reader = cv2.VideoCapture(str(source))
        try:
            # ponytail: decode from zero for exact frame identity; index keyframes if long-video evidence becomes slow.
            for _ in range(frame_index):
                if not reader.grab():
                    raise RequestError(status_code=422, detail="cannot decode requested frame")
            ok, frame = reader.read()
            if not ok:
                raise RequestError(status_code=422, detail="cannot decode requested frame")
        finally:
            reader.release()
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise RequestError(status_code=422, detail="cannot encode requested frame")
        if frame_index in evidence_frames:
            try:
                atomic_write_bytes(cache, encoded.tobytes(), fsync=False)
            except ValueError as exc:
                raise RequestError(status_code=409, detail="unsafe evidence cache") from exc
            return cache
        return encoded.tobytes()
