"""Rasterize clean candidate masks and write review artifacts."""
from __future__ import annotations

import json
import os
from collections.abc import Iterable

import cv2
import numpy as np

from videowipe._infra import feather_mask
from videowipe.detection.types import CleanCandidate, CleanDetectionResult


def mask_from_candidates(
    candidates: Iterable[CleanCandidate],
    frame_shape: tuple[int, int],
    feather_radius: int = 0,
) -> np.ndarray:
    """Merge candidate masks into the mask format used by inpainting tasks.

    Candidates are merged first (``np.maximum``). When ``feather_radius > 0``,
    the *merged* mask's outer boundary is then blurred with a Gaussian so the
    inpainting blend produces a soft seam instead of a hard edge. The interior
    (mask >= 1.0) is pinned back to full opacity so thin candidates (e.g. a
    4-pixel-tall subtitle band) are not eroded inward.

    Earlier revisions feathered each bbox-only candidate independently. That
    was a no-op in practice because the clean-task detector emits a full-image
    ``mask`` for every candidate, so the bbox-only branch never ran. Feathering
    the final merged mask fixes this and also softens seams around candidates
    whose detector-provided mask already has a hard edge.

    Output dtype is ``float32`` with values in ``[0, 1]`` when
    ``feather_radius > 0``, and ``uint8`` with values in ``{0, 1}`` when
    ``feather_radius == 0`` (backwards-compatible with the eval IoU path,
    which compares against binary ground-truth masks).
    """
    h, w = frame_shape
    # Always merge candidates as float32 internally; cast down to uint8 only
    # for the legacy binary path at the end.
    mask = np.zeros((h, w, 1), dtype=np.float32)
    for candidate in candidates:
        if candidate.mask is not None:
            mask = np.maximum(mask, candidate.mask.astype(np.float32))
            continue
        x1, y1, x2, y2 = candidate.bbox
        mask[y1:y2 + 1, x1:x2 + 1, 0] = 1.0

    return feather_mask(mask, feather_radius)


def write_clean_artifacts(
    result: CleanDetectionResult,
    selected: Iterable[CleanCandidate],
    output_dir: str,
) -> dict[str, str]:
    """Write candidate JSON and preview image artifacts."""
    os.makedirs(output_dir, exist_ok=True)
    selected_ids = {c.id for c in selected}
    candidates_path = os.path.join(output_dir, "clean_candidates.json")
    with open(candidates_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "candidates": [
                    {
                        **candidate.to_dict(),
                        "selected": candidate.id in selected_ids,
                    }
                    for candidate in result.candidates
                ]
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    preview_path = os.path.join(output_dir, "clean_preview.jpg")
    editable_preview_path = os.path.join(output_dir, "clean_preview_source.jpg")
    if result.preview_frame is not None:
        preview = result.preview_frame.copy()
        for candidate in result.candidates:
            x1, y1, x2, y2 = candidate.bbox
            color = (0, 200, 0) if candidate.id in selected_ids else (0, 165, 255)
            cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                preview,
                f"{candidate.id}:{candidate.type}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        if not cv2.imwrite(preview_path, preview):
            raise OSError(f"Failed to write image: {preview_path}")
        if not cv2.imwrite(editable_preview_path, result.preview_frame):
            raise OSError(f"Failed to write image: {editable_preview_path}")

    return {
        "candidates": candidates_path,
        "preview": preview_path,
        "editable_preview": editable_preview_path,
    }
