"""Shared detection records and the pluggable detector contract."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np


@dataclass
class TextBox:
    """A detected text region.

    Attributes:
        points: ``(N, 2)`` float array of polygon vertices (pixel coords).
        confidence: Detection confidence in ``[0, 1]``.
    """

    points: np.ndarray
    confidence: float
    text: str = ""


TargetType = Literal[
    "subtitle",
    "timestamp",
    "watermark",
    "logo",
    "scene_text",
    "unknown_text",
    "region",
]


@dataclass
class CleanCandidate:
    """A candidate object that can be removed from a video."""

    id: str
    type: TargetType
    label: str
    bbox: tuple[int, int, int, int]
    confidence: float
    frame_fraction: float
    reason: str
    default_remove: bool
    text_samples: list[str] = field(default_factory=list)
    presence_frames: list[int] = field(default_factory=list)
    mask: np.ndarray | None = field(default=None, repr=False)
    # Runtime-only evidence used to sharpen temporal plan segments.  It is
    # deliberately absent from to_dict()/WipePlan v1 serialization.
    temporal_sample_indices: list[int] = field(default_factory=list, repr=False)
    detector_backed: bool = field(default=False, repr=False)

    def to_dict(self) -> dict:
        """Return a JSON-safe representation without the binary mask."""
        return {
            "id": self.id,
            "type": self.type,
            "label": self.label,
            "bbox": list(self.bbox),
            "confidence": round(float(self.confidence), 3),
            "frame_fraction": round(float(self.frame_fraction), 3),
            "reason": self.reason,
            "default_remove": self.default_remove,
            "text_samples": self.text_samples[:5],
            "presence_frames": list(self.presence_frames),
        }


@runtime_checkable
class TextDetector(Protocol):
    """Protocol for pluggable text-region detectors.

    Implement this to use a custom detection model or an external API.
    The only required method is :meth:`detect`.

    Example — wrapping a remote OCR API::

        import requests

        class APIDetector:
            def __init__(self, endpoint: str, api_key: str):
                self.endpoint = endpoint
                self.api_key = api_key

            def detect(self, frame: np.ndarray) -> list[TextBox]:
                _, buf = cv2.imencode(".png", frame)
                resp = requests.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    files={"image": buf.tobytes()},
                )
                resp.raise_for_status()
                return [
                    TextBox(
                        points=np.array(d["polygon"], dtype=np.float32),
                        confidence=d["score"],
                    )
                    for d in resp.json()["detections"]
                ]
    """

    def detect(self, frame: np.ndarray) -> list[TextBox]:
        """Detect text regions in a BGR ``uint8`` frame.

        Args:
            frame: ``(H, W, 3)`` BGR image.

        Returns:
            List of :class:`TextBox`.
        """
        ...


@dataclass
class CleanDetectionResult:
    """Result of clean-target detection."""

    candidates: list[CleanCandidate]
    frame_shape: tuple[int, int]
    sample_indices: list[int] = field(default_factory=list)
    preview_frame: np.ndarray | None = field(default=None, repr=False)
    detector: TextDetector | None = field(default=None, repr=False)
    sampled_frame_boxes: dict[int, list[TextBox]] = field(
        default_factory=dict, repr=False,
    )

    failed_frame_indices: set[int] = field(default_factory=set, repr=False)
