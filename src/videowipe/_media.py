"""Shared video metadata, sequential decoding, and mask I/O."""
from __future__ import annotations

import json
import os
import subprocess

import cv2


def read_frame_info(video_path: str):
    """Read video metadata. Returns (VideoCapture, frame_info dict)."""
    reader = cv2.VideoCapture(video_path)
    if not reader.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    info = {
        "W_ori": int(reader.get(cv2.CAP_PROP_FRAME_WIDTH) + 0.5),
        "H_ori": int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT) + 0.5),
        "fps": reader.get(cv2.CAP_PROP_FPS),
        "len": int(reader.get(cv2.CAP_PROP_FRAME_COUNT) + 0.5),
    }
    return reader, info


def read_mask(path: str):
    """Read and binarize a mask image. Returns ndarray with shape (H, W, 1), values in {0, 1}."""
    img = cv2.imread(path, 0)
    if img is None:
        raise ValueError(f"Cannot read mask image: {path}")
    _, img = cv2.threshold(img, 127, 1, cv2.THRESH_BINARY)
    return img[:, :, None]


def validate_mask_shape(mask, frame_info: dict) -> None:
    """Validate that a mask has the same spatial size as the video."""
    expected = (frame_info["H_ori"], frame_info["W_ori"])
    actual = mask.shape[:2]
    if actual != expected:
        raise ValueError(
            f"Mask shape {actual[1]}x{actual[0]} does not match video "
            f"shape {expected[1]}x{expected[0]}"
        )


def ffprobe_video_stream(
    video_path: str | os.PathLike[str],
    entries: str,
    *,
    count_frames: bool = False,
    timeout: int = 30,
) -> dict:
    """Return the requested ffprobe fields for the first video stream."""
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0"]
    if count_frames:
        command.append("-count_frames")
    command += ["-show_entries", entries, "-of", "json", os.fspath(video_path)]
    output = subprocess.check_output(command, timeout=timeout, stderr=subprocess.DEVNULL)
    return json.loads(output)["streams"][0]


def skip_frames(reader, count: int, check_cancelled=None) -> None:
    """Consume exactly ``count`` frames from the reader's current position.

    Callers own the reader and track its next ordinal. OpenCV's successful
    frame seek can still land on another image for timestamp-irregular video;
    reading forward preserves the same ordinals as a full run from frame zero.
    """
    for decoded in range(count):
        if check_cancelled is not None:
            check_cancelled()
        if not reader.read()[0]:
            raise ValueError(
                f"Cannot advance source reader by {count} frames; decoded {decoded}"
            )
