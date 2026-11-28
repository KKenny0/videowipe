"""Shared runtime settings and domain constants."""
from __future__ import annotations

import os

STTN_INPUT_WIDTH = 640
STTN_INPUT_HEIGHT = 120
STTN_INPUT_SIZE = (STTN_INPUT_WIDTH, STTN_INPUT_HEIGHT)
STTN_BAND_RATIO = 3 / 16
DEFAULT_FEATHER_RADIUS = 4
TOP_REGION_FRACTION = 0.30
MAX_SPATIAL_BOXES_PER_FRAME = 64
MAX_PROTECTION_REGIONS = 64
MAX_SEGMENTS_PER_TRACK = 512
MAX_REVIEW_MARKS = 512
TRIAL_CACHE_MAX_ENTRIES = 3
TRIAL_CACHE_MAX_BYTES = 128 * 1024 * 1024
PREDICTION_CACHE_TASK_BYTES = 512 * 1024 * 1024
PREDICTION_CACHE_TOTAL_BYTES = 2 * 1024 * 1024 * 1024


def get_weights_dir() -> str:
    return os.environ.get("VIDEOWIPE_WEIGHTS_DIR") or os.path.expanduser("~/.videowipe/weights")


def get_jobs_dir() -> str:
    return os.environ.get("VIDEOWIPE_JOBS_DIR") or "jobs"


def get_propainter_dir(explicit: str | os.PathLike[str] | None = None) -> str | None:
    if explicit:
        return os.fspath(explicit)
    return os.environ.get("VIDEOWIPE_PROPAINTER_DIR") or os.environ.get("VIDEOWIPE_PROPINTER_DIR") or None
