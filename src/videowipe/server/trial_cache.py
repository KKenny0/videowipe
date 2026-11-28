"""Trial intervals and bounded reuse of verified trial MP4 files."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from videowipe._config import TRIAL_CACHE_MAX_BYTES, TRIAL_CACHE_MAX_ENTRIES
from videowipe._infra import safe_child_path, sha256_file
from videowipe.errors import InvalidInputError
from videowipe.plan import WipePlan
from videowipe.server.errors import RequestError
from videowipe.server.jobs import Job, relative_path
from videowipe.server.media import job_file, owned_cache_path
from videowipe.server.review import seconds_to_frames


def trial_range(plan: WipePlan, start: float, duration: float) -> tuple[int, int]:
    fps = plan.source.fps
    if start >= plan.source.frame_count / fps:
        raise InvalidInputError("trial starts outside the video")
    first, last = seconds_to_frames(start, min(start + duration, plan.source.frame_count / fps), plan.source)
    if not 0 <= first < last <= plan.source.frame_count:
        raise InvalidInputError("trial starts outside the video")
    if not any(
        track.mask is not None and track.mask.any()
        and any(s.start < last and s.end > first for s in track.segments)
        for track in plan.remove_tracks
    ):
        raise InvalidInputError("No selected target is active in this interval")
    return first, last


def recommended_trial(plan: WipePlan) -> dict | None:
    intervals = sorted(
        (s.start, s.end) for track in plan.remove_tracks
        if track.mask is not None and track.mask.any() for s in track.segments
    )
    merged: list[list[int]] = []
    for first, last in intervals:
        if merged and first <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], last)
        else:
            merged.append([first, last])
    if not merged:
        return None
    first, last = min(merged, key=lambda row: (-(row[1] - row[0]), row[0]))
    fps = plan.source.fps
    duration = min(3.0, plan.source.frame_count / fps)
    start = max(0.0, min(plan.source.frame_count / fps - duration,
                         (first + last) / (2 * fps) - duration / 2))
    frame_range = trial_range(plan, start, duration)
    return {"start_seconds": start, "duration_seconds": duration,
            "frame_range": list(frame_range)}


def trial_key(plan: WipePlan, frame_range: tuple[int, int], identity: dict) -> str:
    tracks = sorted(({
        "segments": [[segment.start, segment.end] for segment in track.segments],
        "mask": hashlib.sha256(np.ascontiguousarray(track.mask).tobytes()).hexdigest(),
        "dtype": str(track.mask.dtype), "shape": list(track.mask.shape),
        "action": track.action,
        **({"spatial_segments": [segment.to_dict() for segment in track.spatial_segments]}
           if track.spatial_segments is not None else {}),
    } for track in plan.tracks if track.action != "keep"), key=lambda item: json.dumps(item, sort_keys=True))
    payload = {"source": plan.source.to_dict(), "tracks": tracks,
               "frames": list(frame_range), "runtime": identity}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def cached_trial(job: Job, key: str, jobs_root: str | Path) -> dict | None:
    with job.runtime.lock:
        for entry in list(job.trials.trial_cache):
            if entry["key"] != key:
                continue
            try:
                path = job_file(job, safe_child_path(job.output_dir, entry["path"]), jobs_root)
                if path.stat().st_size != entry["size"] or sha256_file(path) != entry["sha256"]:
                    raise ValueError("cache content changed")
            except (OSError, ValueError, RequestError):
                job.trials.trial_cache.remove(entry)
                return None
            return entry
    return None


def cache_trial(job: Job, key: str, path: str) -> None:
    """Bounded MP4 reuse; only evict explicitly owned, idle cached files."""
    runtime = job.runtime
    with runtime.lock:
        trials = job.trials
        try:
            relative = relative_path(job.output_dir, path)
            size = Path(path).stat().st_size
            if size > TRIAL_CACHE_MAX_BYTES:
                return
            while (len(trials.trial_cache) >= TRIAL_CACHE_MAX_ENTRIES
                   or sum(row["size"] for row in trials.trial_cache) + size > TRIAL_CACHE_MAX_BYTES):
                victim = next((row for row in trials.trial_cache
                               if str(safe_child_path(job.output_dir, row["path"])) not in {trials.trial_path, trials.last_trial_path}
                               and not runtime.readers.get(row["path"])
                               and row["path"] not in runtime.playback.values()), None)
                if victim is None:
                    return
                owned = owned_cache_path(job, victim["path"])
                # Never delete unknown legacy artifacts or an entire run directory.
                if not re.fullmatch(r"trials/[0-9a-f]{32}/[^/]+\.mp4", victim["path"]):
                    return
                owned.unlink(missing_ok=True)
                trials.trial_cache.remove(victim)
            trials.trial_cache.append({
                "key": key, "path": relative, "size": size, "sha256": sha256_file(path),
            })
        except (OSError, ValueError):
            # ponytail: cache capacity and write failures only disable reuse; the verified output remains usable.
            return
