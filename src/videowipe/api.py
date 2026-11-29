"""Public request, result, progress, and cancellation contracts."""
from __future__ import annotations

import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from videowipe.errors import ProcessingCancelledError

Pathish = str | os.PathLike


@dataclass(frozen=True)
class WipeRequest:
    """One video-cleanup request.

    Model configuration belongs to :class:`WipeEngine`; this object contains
    only per-video inputs so one loaded engine can be reused across a batch.
    """

    video: Pathish
    output_dir: Pathish = "result/"
    mask: Pathish | None = None
    detector: Any = None
    targets: Sequence[str] = ()
    intent: str | None = None
    agent: str | None = None
    regions: Sequence[str] = ()
    preview: bool = False
    confirm: bool = False
    detect_mode: str | None = None
    ocr: str | None = None
    plan: Any = None  # a WipePlan, a path to wipe_plan.json, or None; mutually exclusive with mask
    # STTN-only comparison trial, half-open source-frame interval [start, end).
    trial_range: tuple[int, int] | None = None
    prediction_cache_dir: Pathish | None = None


@dataclass(frozen=True)
class ProgressEvent:
    """Structured progress emitted by :meth:`WipeEngine.run` and ``plan``."""

    phase: str
    completed: int = 0
    total: int = 0
    message: str | None = None

    @property
    def fraction(self) -> float | None:
        if self.total <= 0:
            return None
        return min(1.0, max(0.0, self.completed / self.total))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class WipeResult:
    """Structured outcome of one SDK request."""

    output_path: str
    backend: str | None
    mask_source: str
    artifacts: Sequence[str] = ()
    timings: Mapping[str, float] = field(default_factory=dict)
    warnings: Sequence[str] = ()
    preview: bool = False
    agent_decision: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "output_path": self.output_path,
            "backend": self.backend,
            "mask_source": self.mask_source,
            "artifacts": list(self.artifacts),
            "timings": dict(self.timings),
            "warnings": list(self.warnings),
            "preview": self.preview,
            "agent_decision": dict(self.agent_decision),
        }


class CancellationToken:
    """Thread-safe cooperative cancellation flag.

    Cancellation is observed at VideoWipe phase and segment boundaries. It
    does not forcibly interrupt a single backend inference call.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled:
            raise ProcessingCancelledError("Video cleanup was cancelled")


ProgressCallback = Callable[[ProgressEvent], None]
