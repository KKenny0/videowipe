"""WipeEngine and convenience functions."""
from __future__ import annotations

import importlib
import json
import logging
import os
import platform
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache
from types import SimpleNamespace
from typing import TYPE_CHECKING

import cv2
import numpy as np

from videowipe._config import DEFAULT_FEATHER_RADIUS
from videowipe._infra import atomic_write_json
from videowipe._media import read_frame_info, read_mask, validate_mask_shape
from videowipe.api import (
    CancellationToken,
    ProgressCallback,
    ProgressEvent,
    WipeRequest,
    WipeResult,
)
from videowipe.errors import (
    BackendUnavailableError,
    InvalidInputError,
    ProcessingCancelledError,
    ProcessingError,
    WipeError,
)
from videowipe.inpainters import Inpainter, InpaintJob, get_registry
from videowipe.inpainters.sttn import compute_inpaint_bands
from videowipe.plan import (
    WipePlan,
    compute_source,
    execution_masks,
    is_temporal,
    load_wipe_plan,
    save_wipe_plan,
    validate_plan,
)
from videowipe.planning import (
    finalize as finalize_clean_plan,
)
from videowipe.planning import (
    prepare as prepare_clean_plan,
)
from videowipe.weights import ensure_onnx_weights, ensure_weight

if TYPE_CHECKING:
    from videowipe.detection.dbnet import TextDetector

logger = logging.getLogger(__name__)

_DEFAULT_WEIGHTS_PTH = {
    "detext": "detext_trial.pth",
    "clean": "detext_trial.pth",
}
_DEFAULT_WEIGHTS_ONNX = {
    "detext": "sttn",
    "clean": "sttn",
}
_LOCAL_RULES_DECISION = {
    "status": "not_requested", "selection_source": "local_rules", "reason": None,
}

@cache
def _module_available(name: str) -> bool:
    """Return whether a backend can actually be imported in this process."""
    try:
        importlib.import_module(name)
    except (ImportError, OSError, RuntimeError):
        return False
    return True


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


class _ProgressCallbackError(Exception):
    """Keep consumer callback failures outside VideoWipe error mapping."""

    def __init__(self, cause: Exception) -> None:
        super().__init__(str(cause))
        self.cause = cause


@dataclass
class _ExecutionContext:
    cancellation: CancellationToken | None = None
    on_progress: ProgressCallback | None = None
    legacy_progress: Callable[[int, int], None] | None = None
    warnings: list[str] = field(default_factory=list)
    artifacts: dict[str, None] = field(default_factory=dict)
    agent_decision: dict = field(default_factory=dict)

    def check_cancelled(self) -> None:
        if self.cancellation is not None:
            self.cancellation.raise_if_cancelled()

    def emit(self, event: ProgressEvent, *, check_after: bool = True) -> None:
        self.check_cancelled()
        if self.on_progress is not None:
            try:
                self.on_progress(event)
            except Exception as exc:
                raise _ProgressCallbackError(exc) from exc
        if check_after:
            self.check_cancelled()

    def phase_progress(self, phase: str, done: int, total: int, message: str | None = None) -> None:
        self.emit(ProgressEvent(phase, done, total, message))

    def inpaint_progress(self, done: int, total: int) -> None:
        self.phase_progress("inpaint", done, total)

    def record_artifacts(self, *paths: str) -> None:
        for path in paths:
            self.artifacts[path] = None

    def _artifact_snapshot(self) -> tuple[str, ...]:
        return tuple(self.artifacts)


class WipeEngine:
    """Reusable engine for video inpainting tasks.

    Create one engine, call run() for each video, then cleanup().

    Args:
        task: Task type, "detext" or "clean".
        weight: Path to model weight file (.pth for PyTorch, .onnx for ONNX).
            For STTN, None auto-resolves the default weights. Custom adapters
            receive None in their ``load()`` method when no weight is set.
        device: "auto", "cuda", "mps", or "cpu". Only used with .pth weights.
        gap: Frames per inpainting segment. The conservative default of 25
            balances context and performance; larger values provide more
            context but have superlinear compute and memory cost.
        dual: Show original video side-by-side in output.
        detector: TextDetector for auto mask generation. None to use default.
        external_command: External inpainting command string. When set,
            bypasses built-in STTN and calls the command with
            ``<command> <video> <mask> <output_dir>``.
        model: Inpainter name resolved via the registry. Default "sttn".
            Use "propainter" for the ProPainter external model (requires a
            ProPainter source checkout; see ``propainter_dir``).
        propainter_dir: Path to a ProPainter source checkout, used only when
            ``model == "propainter"``. Falls back to ``VIDEOWIPE_PROPAINTER_DIR``
            or the legacy ``VIDEOWIPE_PROPINTER_DIR`` environment variable.
        detect_mode: Detection preset: "fast", "balanced", or "sensitive".
            Controls sample count, consistency threshold, and subtitle fallback.
            Only used for the "clean" task. Default is "balanced".
        ocr: OCR mode: "auto", "off", or "rapidocr". "auto" silently degrades
            when OCR is not installed. "off" never imports OCR. "rapidocr"
            raises an error if unavailable.
    """

    def __init__(
        self,
        task: str = "detext",
        weight: str | None = None,
        device: str = "auto",
        gap: int = 25,
        dual: bool = False,
        detector: TextDetector | None = None,
        external_command: str | None = None,
        model: str = "sttn",
        propainter_dir: str | None = None,
        detect_mode: str = "balanced",
        ocr: str = "auto",
    ):
        if task not in _DEFAULT_WEIGHTS_PTH:
            raise ValueError(f"Unknown task: {task}. Choose from: {list(_DEFAULT_WEIGHTS_PTH)}")

        self.task = task
        self._weight = weight
        self._device = device
        self._detector = detector
        self._external_command = external_command
        self._model = model
        self._propainter_dir = propainter_dir
        self._detect_mode = detect_mode
        self._ocr = ocr
        self._inpainter: Inpainter | None = None
        self._gap = gap
        self._dual = dual
        self._feather_radius = DEFAULT_FEATHER_RADIUS
        self._output_suffix = "clean" if task == "clean" else "detext"
        self._run_lock = threading.Lock()
        self._last_agent_decision = _LOCAL_RULES_DECISION.copy()

    @property
    def feather_radius(self) -> int:
        """Radius used to soften WipePlan mask edges. Zero keeps a binary edge."""
        return self._feather_radius

    @feather_radius.setter
    def feather_radius(self, radius: int) -> None:
        self._feather_radius = radius

    @staticmethod
    def inpaint_bands(width: int, height: int, mask: np.ndarray) -> list[tuple[int, int]]:
        """Return the STTN crop bands for an execution mask."""
        return compute_inpaint_bands(width, height, mask)

    def _acquire_run_lock(self) -> None:
        if not self._run_lock.acquire(blocking=False):
            raise ProcessingError(
                "This WipeEngine is already processing a request",
                code="ENGINE_BUSY",
                retryable=True,
            )

    def __enter__(self) -> WipeEngine:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.cleanup()

    @property
    def agent_decision(self) -> dict:
        """Safe diagnostic snapshot for the most recent request, including process()."""
        return self._last_agent_decision.copy()

    def _reset_agent_decision(self, ctx: _ExecutionContext, mask=None, plan=None) -> None:
        ctx.agent_decision = _LOCAL_RULES_DECISION.copy()
        if mask is not None:
            ctx.agent_decision.update(selection_source="manual_mask", reason="mask_supplied")
        elif plan is not None:
            ctx.agent_decision.update(selection_source="saved_plan", reason="plan_supplied")
        self._last_agent_decision = ctx.agent_decision.copy()

    def _save_agent_decision(self, output: str, ctx: _ExecutionContext) -> None:
        if self.task == "clean":
            path = os.path.join(output, "agent_decision.json")
            atomic_write_json(path, ctx.agent_decision, indent=2)
            ctx.record_artifacts(path)

    def run(
        self,
        request: WipeRequest,
        on_progress: ProgressCallback | None = None,
        cancellation: CancellationToken | None = None,
    ) -> WipeResult:
        """Run one structured SDK request.

        ``process()`` remains the backwards-compatible path-returning API.
        New integrations should use this method for structured progress,
        cancellation, errors, and result metadata.
        """
        if not isinstance(request, WipeRequest):
            raise InvalidInputError("request must be a WipeRequest instance")
        if on_progress is not None and not callable(on_progress):
            raise InvalidInputError("on_progress must be callable")
        if cancellation is not None and not isinstance(cancellation, CancellationToken):
            raise InvalidInputError("cancellation must be a CancellationToken")
        if isinstance(request.targets, (str, bytes)):
            raise InvalidInputError("targets must be a sequence of strings, not a string")
        if isinstance(request.regions, (str, bytes)):
            raise InvalidInputError("regions must be a sequence of strings, not a string")
        try:
            video_path = os.fspath(request.video)
            output_dir = os.fspath(request.output_dir)
            mask_path = os.fspath(request.mask) if request.mask is not None else None
            targets = list(request.targets)
            regions = list(request.regions)
        except TypeError as exc:
            raise InvalidInputError(
                "video, mask, and output_dir must be filesystem paths; "
                "targets and regions must be sequences",
                cause=exc,
            ) from exc
        if not video_path or not output_dir:
            raise InvalidInputError("video and output_dir must not be empty")
        request = replace(
            request, video=video_path, output_dir=output_dir, mask=mask_path,
            targets=targets, regions=regions,
        )
        self._acquire_run_lock()
        try:
            ctx = _ExecutionContext(cancellation or CancellationToken(), on_progress)
            ctx.legacy_progress = ctx.inpaint_progress
            self._reset_agent_decision(ctx, request.mask, request.plan)
            ctx.emit(ProgressEvent("prepare", 0, 1))
            result = self._execute(request, ctx)
            # A final notification cannot retroactively cancel a successful run.
            ctx.emit(ProgressEvent("complete", 1, 1), check_after=False)
            return result
        except _ProgressCallbackError as exc:
            raise exc.cause  # noqa: B904 - preserve the callback exception's own cause
        except ProcessingCancelledError:
            raise
        except WipeError:
            raise
        except ValueError as exc:
            raise InvalidInputError(str(exc), cause=exc) from exc
        except Exception as exc:
            from videowipe.external import ExternalModelError

            code = (
                "EXTERNAL_MODEL_ERROR"
                if isinstance(exc, ExternalModelError)
                else "PROCESSING_FAILED"
            )
            message = (
                "External inpainting backend failed"
                if isinstance(exc, ExternalModelError)
                else str(exc)
            )
            raise ProcessingError(message, code=code, cause=exc) from exc
        finally:
            self._run_lock.release()

    def _ensure_model(self) -> Inpainter:
        if self._inpainter is not None:
            return self._inpainter
        weight_path = self._weight
        if self._model == "sttn":
            if weight_path is None:
                torch_available = _module_available("torch") and _module_available(
                    "torchvision"
                )
                onnx_available = _module_available("onnxruntime")
                # ONNX Runtime's CPU provider is slower than Torch on Apple
                # Silicon; other platforms retain the lightweight ONNX default.
                if _is_apple_silicon() and torch_available:
                    weight_path = ensure_weight(_DEFAULT_WEIGHTS_PTH[self.task])
                elif onnx_available:
                    base = ensure_onnx_weights(_DEFAULT_WEIGHTS_ONNX[self.task])
                    weight_path = base + ".onnx"
                elif torch_available:
                    weight_path = ensure_weight(_DEFAULT_WEIGHTS_PTH[self.task])
                else:
                    raise BackendUnavailableError(
                        "No inference backend found. Install one of:\n"
                        "  pip install videowipe[onnx]   (lightweight, ~200MB)\n"
                        "  pip install videowipe[torch]  (full PyTorch, ~2.5GB)"
                    )
            elif weight_path.endswith(".onnx") and not _module_available("onnxruntime"):
                raise BackendUnavailableError(
                    "ONNX weights require: pip install videowipe[onnx]"
                )
            elif weight_path.endswith((".pth", ".pt")) and not (
                _module_available("torch") and _module_available("torchvision")
            ):
                raise BackendUnavailableError(
                    "PyTorch weights require: pip install videowipe[torch]"
                )
        inpainter = get_registry().create(self._model)
        try:
            inpainter.load(weight_path, device=self._device)
        except ImportError as exc:
            raise BackendUnavailableError(
                f"The {self._model} backend could not load its runtime dependency",
                cause=exc,
            ) from exc
        self._inpainter = inpainter
        return inpainter

    def _resolve_file_inpainter(self):
        """Return a file-based Inpainter for this run, or None for frame-based.

        File-based inpainters (external command, ProPainter) consume a video
        file and a mask file path rather than an in-memory frame stream, and
        share mask preparation and benchmarking with frame-based inpainters.
        """
        if self._external_command:
            return get_registry().create(
                "external", command=self._external_command
            )
        if self._model == "propainter":
            return get_registry().create(
                "propainter", propainter_dir=self._propainter_dir
            )
        return None

    def process(self, video: str, mask: str | None = None,
                output: str = "result/",
                detector: TextDetector | None = None,
                targets: list[str] | None = None,
                intent: str | None = None,
                agent: str | None = None,
                regions: list[str] | None = None,
                preview: bool = False,
                confirm: bool = False,
                detect_mode: str | None = None,
                ocr: str | None = None,
                progress=None,
                plan=None, trial_range=None, prediction_cache_dir=None) -> str:
        """Process a single video. Returns the output file path.

        Args:
            video: Path to input video.
            mask: Path to mask image. ``None`` to auto-detect subtitle regions.
            output: Output directory.
            detector: Override the text detector for auto-mask generation.
            plan: A :class:`WipePlan` or path to ``wipe_plan.json``. Mutually
                exclusive with *mask*; only supported for the ``clean`` task.
            trial_range: Optional half-open source-frame interval. STTN emits
                original-above/cleaned-below comparison using full-run context.
        """
        request = WipeRequest(
            video=video, mask=mask, output_dir=output, detector=detector,
            targets=targets if targets is not None else (), intent=intent, agent=agent,
            regions=regions if regions is not None else (),
            preview=preview, confirm=confirm, detect_mode=detect_mode, ocr=ocr,
            plan=plan, trial_range=trial_range, prediction_cache_dir=prediction_cache_dir,
        )
        self._acquire_run_lock()
        try:
            return self._execute(request, _ExecutionContext(legacy_progress=progress)).output_path
        finally:
            self._run_lock.release()

    def _execute(self, request: WipeRequest, ctx: _ExecutionContext) -> WipeResult:
        if not ctx.agent_decision:
            self._reset_agent_decision(ctx, request.mask, request.plan)
        ctx.check_cancelled()
        video = os.fspath(request.video)
        output = os.fspath(request.output_dir)
        mask = os.fspath(request.mask) if request.mask is not None else None
        plan = request.plan
        preview = request.preview
        feather_radius = self.feather_radius
        prediction_cache_dir = request.prediction_cache_dir
        trial_range = request.trial_range

        if mask is not None and plan is not None:
            raise InvalidInputError("mask and plan are mutually exclusive")
        if plan is not None and self.task != "clean":
            raise InvalidInputError("plan is only supported for the clean task")
        if prediction_cache_dir is not None:
            if self._model != "sttn" or self._external_command or preview:
                raise InvalidInputError("prediction_cache_dir requires STTN execution")
            prediction_cache_dir = os.fspath(prediction_cache_dir)
        if trial_range is not None:
            if (not isinstance(trial_range, (tuple, list)) or len(trial_range) != 2
                    or any(type(value) is not int for value in trial_range)
                    or not 0 <= trial_range[0] < trial_range[1]):
                raise InvalidInputError("trial_range must be integer frames [start, end), 0 <= start < end")
            if self._model != "sttn" or self._external_command or preview:
                raise InvalidInputError("trial_range requires STTN execution, not detection preview")

        wipe_plan = None
        frame_mask = None
        os.makedirs(output, exist_ok=True)
        mask_source = "manual" if mask is not None else "auto"
        bm: dict = {"video_path": video, "timing": {}, "mask_source": mask_source}
        t_total_start = time.monotonic()

        if mask is not None:
            mask_arr = read_mask(mask)
            mask_path = mask
            self._save_agent_decision(output, ctx)
        else:
            detector = request.detector or self._detector
            t_detect_start = time.monotonic()
            mask_path = os.path.join(output, "auto_mask.png")
            if self.task == "clean":
                wipe_plan = self._resolve_clean_plan(request, video, detector, output, ctx)
                if plan is not None:
                    self._save_agent_decision(output, ctx)
                ctx.warnings.extend(wipe_plan.warnings)
                mask_arr, frame_mask = execution_masks(wipe_plan, feather_radius)
                self._write_auto_mask(mask_path, mask_arr, ctx, required=True)
                if plan is None:
                    ctx.emit(ProgressEvent("persist", 1, 1))
            else:
                from videowipe.detection.dbnet import detect_subtitle_mask

                mask_arr = detect_subtitle_mask(video, detector=detector)
                self._write_auto_mask(mask_path, mask_arr, ctx, required=False)
            bm["timing"]["detection_s"] = round(time.monotonic() - t_detect_start, 3)

        if self.task == "clean":
            bm["agent_decision"] = ctx.agent_decision.copy()
        ctx.check_cancelled()
        if preview:
            logger.info("Preview saved to %s", output)
            return WipeResult(
                output, None, mask_source, artifacts=ctx._artifact_snapshot(),
                warnings=tuple(ctx.warnings), preview=True,
                agent_decision=ctx.agent_decision.copy(),
            )

        # Validate the plan before loading a backend, including an all-keep
        # plan produced by `confirm none`.
        if wipe_plan is not None:
            validate_plan(wipe_plan, require_remove=True)
            if not np.any(mask_arr):
                raise InvalidInputError("没有需要处理的区域")

        job = InpaintJob(
            video_path=video,
            mask=mask_arr,
            mask_path=mask_path,
            output_dir=output,
            fps=0.0,
            frame_count=0,
            width=0,
            height=0,
            progress=ctx.legacy_progress,
        )
        file_inpainter = self._resolve_file_inpainter()
        if file_inpainter is not None:
            ctx.check_cancelled()
            if wipe_plan is not None and any(t.action == "protect" for t in wipe_plan.tracks):
                raise InvalidInputError("protect WipePlan v2 is not supported by file-based backends")
            if wipe_plan is not None and is_temporal(wipe_plan):
                raise InvalidInputError(
                    "temporal WipePlan (per-frame segments) is not supported by "
                    "file-based backends; a static mask cannot honor time ranges"
                )
            bm["model_type"] = file_inpainter.name
            if self._external_command:
                bm["external_command"] = self._external_command
            t_ext_start = time.monotonic()
            out_path = file_inpainter.inpaint(job).output_path
            ctx.check_cancelled()
            bm["timing"]["external_s"] = round(time.monotonic() - t_ext_start, 3)
            bm["backend"] = file_inpainter.name
            self._write_benchmark(bm, output, t_total_start, out_path, None, ctx)
        else:
            job.dual = self._dual or trial_range is not None
            job.gap = self._gap
            job.output_suffix = self._output_suffix
            job.metrics = bm["timing"]
            job.feather_radius = feather_radius
            job.frame_mask = frame_mask
            job.trial_range = trial_range
            job.prediction_cache_dir = prediction_cache_dir
            if ctx.on_progress is not None:
                job.phase_progress = ctx.phase_progress
            out_path = self._inpaint_frames(job, bm, t_total_start, ctx)

        if os.path.isfile(out_path):
            ctx.record_artifacts(out_path)
        return WipeResult(
            output_path=out_path,
            backend=bm["backend"],
            mask_source=mask_source,
            artifacts=ctx._artifact_snapshot(),
            timings=dict(bm["timing"]),
            warnings=tuple(ctx.warnings),
            agent_decision=ctx.agent_decision.copy(),
        )

    def _inpaint_frames(
        self, job: InpaintJob, bm: dict, started: float, ctx: _ExecutionContext,
    ) -> str:
        t_model_start = time.monotonic()
        ctx.check_cancelled()
        inpainter = self._ensure_model()
        ctx.check_cancelled()
        bm["timing"]["model_load_s"] = round(time.monotonic() - t_model_start, 3)
        bm["backend"] = type(getattr(inpainter, "backend", inpainter)).__name__

        out_path = None
        error = None
        try:
            job.reader, frame_info = read_frame_info(job.video_path)
            job.width = frame_info["W_ori"]
            job.height = frame_info["H_ori"]
            job.frame_count = frame_info["len"]
            job.fps = frame_info["fps"]
            bm.update(
                width=job.width, height=job.height,
                frame_count=job.frame_count, fps=round(job.fps, 2),
            )
            if job.trial_range is not None:
                if job.trial_range[1] > job.frame_count:
                    raise InvalidInputError("trial_range exceeds the source video")
                bm["trial_range"] = list(job.trial_range)
            validate_mask_shape(job.mask, frame_info)
            mask_pixels = float(np.sum(job.mask > 0))
            total_pixels = job.height * job.width
            bm["mask_area_ratio"] = round(mask_pixels / total_pixels, 6) if total_pixels else 0.0
            outcome = inpainter.inpaint(job)
            out_path = outcome.output_path
            bm["backend"] = outcome.backend
            ctx.check_cancelled()
            return out_path
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            if job.reader is not None:
                job.reader.release()
            self._write_benchmark(bm, job.output_dir, started, out_path, error, ctx)

    @staticmethod
    def _write_auto_mask(
        path: str, mask: np.ndarray, ctx: _ExecutionContext, *, required: bool,
    ) -> None:
        if cv2.imwrite(path, (mask * 255).astype(np.uint8)):
            ctx.record_artifacts(path)
        elif required:
            raise OSError(f"Failed to write image: {path}")

    @staticmethod
    def _write_benchmark(
        bm: dict, output: str, started: float, out_path: str | None, error: str | None,
        ctx: _ExecutionContext,
    ) -> None:
        bm["timing"]["total_s"] = round(time.monotonic() - started, 3)
        bm["output_path"] = out_path or None
        bm["error"] = error
        path = os.path.join(output, "benchmark.json")
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(bm, fh, indent=2)
        except OSError:
            return
        ctx.record_artifacts(path)

    def cleanup(self):
        """Release model and GPU memory."""
        if not self._run_lock.acquire(blocking=False):
            raise ProcessingError(
                "Cannot clean up a WipeEngine while a request is running",
                code="ENGINE_BUSY",
                retryable=True,
            )
        try:
            if self._inpainter is not None:
                self._inpainter.cleanup()
                self._inpainter = None
        finally:
            self._run_lock.release()

    @staticmethod
    def _confirm_candidates(candidates, selected):
        """Ask the user which candidates should be removed."""
        selected_ids = {candidate.id for candidate in selected}
        print("Detected clean targets:")
        for candidate in candidates:
            marker = "*" if candidate.id in selected_ids else " "
            print(
                f"{marker} {candidate.id}: {candidate.label} "
                f"({candidate.reason}, confidence {candidate.confidence:.2f})"
            )
        answer = input(
            "Remove candidate ids separated by commas, press Enter to accept, "
            "or type 'none': "
        ).strip()
        if not answer:
            return list(selected)
        if answer.lower() in {"none", "cancel", "no"}:
            return []
        wanted = {item.strip() for item in answer.split(",") if item.strip()}
        return [candidate for candidate in candidates if candidate.id in wanted]

    @staticmethod
    def _select_candidates_with_agent(agent, candidates, intent):
        """Support structured outcomes and legacy custom selectors."""
        from videowipe.agent import select_with_agent_result

        return select_with_agent_result(agent, candidates, intent)

    def plan(
        self,
        request: WipeRequest,
        on_progress: ProgressCallback | None = None,
        cancellation: CancellationToken | None = None,
        on_candidates: Callable[[dict], None] | None = None,
    ) -> WipePlan:
        """Detect, build, and persist a :class:`WipePlan` without loading the model.

        Writes ``wipe_plan.json`` + ``wipe_plan_masks.npz`` (and the overview
        ``auto_mask.png``) into ``request.output_dir``. The plan encodes the
        resolved remove/keep action per track, including the top-overlay safety
        default. Re-running with this plan (via ``WipeRequest(plan=...)``)
        reproduces the same mask deterministically.

        ``on_candidates`` receives independent JSON-compatible metadata after
        candidate artifacts exist, before temporal refinement. It is a review
        snapshot, not an executable plan. Callback exceptions propagate.
        """
        if not isinstance(request, WipeRequest):
            raise InvalidInputError("request must be a WipeRequest instance")
        if on_progress is not None and not callable(on_progress):
            raise InvalidInputError("on_progress must be callable")
        if on_candidates is not None and not callable(on_candidates):
            raise InvalidInputError("on_candidates must be callable")
        if cancellation is not None and not isinstance(cancellation, CancellationToken):
            raise InvalidInputError("cancellation must be a CancellationToken")
        if isinstance(request.targets, (str, bytes)):
            raise InvalidInputError("targets must be a sequence of strings, not a string")
        if isinstance(request.regions, (str, bytes)):
            raise InvalidInputError("regions must be a sequence of strings, not a string")
        if request.mask is not None:
            raise InvalidInputError("mask and plan are mutually exclusive")
        if self.task != "clean":
            raise InvalidInputError("plan is only supported for the clean task")
        try:
            video_path = os.fspath(request.video)
            output_dir = os.fspath(request.output_dir)
            targets = list(request.targets)
            regions = list(request.regions)
        except TypeError as exc:
            raise InvalidInputError(
                "video and output_dir must be filesystem paths; "
                "targets and regions must be sequences",
                cause=exc,
            ) from exc
        if not video_path or not output_dir:
            raise InvalidInputError("video and output_dir must not be empty")
        request = replace(request, targets=targets, regions=regions)
        ctx = _ExecutionContext(cancellation or CancellationToken(), on_progress)
        self._acquire_run_lock()
        try:
            self._reset_agent_decision(ctx)
            ctx.emit(ProgressEvent("prepare", 0, 1))
            os.makedirs(output_dir, exist_ok=True)
            draft = self._prepare_clean_draft(
                request, video_path, request.detector or self._detector, output_dir, ctx,
            )
            if on_candidates is not None:
                coarse = finalize_clean_plan(draft, refine=False)
                save_wipe_plan(coarse, os.path.join(output_dir, "coarse"))
                snapshot = draft.review_snapshot(output_dir)
                snapshot["default_selected_ids"] = sorted(track.id for track in coarse.remove_tracks)
                on_candidates(snapshot)
            wipe_plan = self._finalize_clean_draft(draft, ctx)
            ctx.emit(ProgressEvent("persist", 0, 1))
            if on_candidates is not None:
                draft.save_refinement_evidence(output_dir)
            self._write_clean_artifacts(
                draft, {track.id for track in wipe_plan.remove_tracks}, output_dir, ctx,
            )
            save_wipe_plan(wipe_plan, output_dir)
            mask_arr, _ = execution_masks(wipe_plan, self.feather_radius)
            self._write_auto_mask(os.path.join(output_dir, "auto_mask.png"), mask_arr, ctx, required=True)
            ctx.emit(ProgressEvent("persist", 1, 1))
            ctx.emit(ProgressEvent("complete", 1, 1))
            return wipe_plan
        except _ProgressCallbackError as exc:
            raise exc.cause  # noqa: B904 - preserve the callback exception's own cause
        finally:
            self._run_lock.release()

    def refine_review(
        self, video, machine_plan, reviewed_plan, evidence_path, *,
        on_progress=None, cancellation=None, output_dir=None,
    ) -> WipePlan:
        """Refine a reviewed plan using the stored detection evidence."""
        from videowipe.detection.dbnet import default_detector
        from videowipe.planning import refine_review

        ctx = _ExecutionContext(cancellation, on_progress)
        self._acquire_run_lock()
        try:
            ctx.check_cancelled()
            if self._detector is None:
                self._detector = default_detector()
            return refine_review(
                video, machine_plan, reviewed_plan, evidence_path, self._detector,
                progress=lambda done, total: ctx.phase_progress("refine", done, total),
                check_cancelled=ctx.check_cancelled,
                output_dir=output_dir,
            )
        except _ProgressCallbackError as exc:
            raise exc.cause  # noqa: B904 - preserve the callback exception's own cause
        finally:
            self._run_lock.release()

    def runtime_identity(self) -> dict:
        """Load the STTN runtime if needed and return its cache identity."""
        self._acquire_run_lock()
        try:
            inpainter = self._ensure_model()
            identity = getattr(inpainter, "runtime_identity", None)
            if identity is None:
                raise InvalidInputError("runtime_identity requires an STTN runtime")
            return identity(gap=self._gap, feather_radius=self.feather_radius)
        finally:
            self._run_lock.release()

    def _resolve_clean_plan(self, request, video, detector, output, ctx: _ExecutionContext) -> WipePlan:
        """Return an explicit plan or adapt Clean Planning for a fresh run."""
        if request.plan is not None:
            return self._resolve_plan_argument(request.plan, video)
        draft = self._prepare_clean_draft(request, video, detector, output, ctx)
        wipe_plan = self._finalize_clean_draft(draft, ctx)
        ctx.emit(ProgressEvent("persist", 0, 1))
        self._write_clean_artifacts(
            draft, {track.id for track in wipe_plan.remove_tracks}, output, ctx,
        )
        ctx.record_artifacts(*save_wipe_plan(wipe_plan, output))
        return wipe_plan

    def _prepare_clean_draft(self, request, video, detector, output, ctx: _ExecutionContext):
        """Adapt progress, confirmation, and preview artifacts around prepare()."""
        ctx.emit(ProgressEvent("detect", 0, 0))

        def record_decision(decision: dict) -> None:
            ctx.agent_decision = decision.copy()
            self._last_agent_decision = decision.copy()
            self._save_agent_decision(output, ctx)

        draft = prepare_clean_plan(
            video,
            detector=detector,
            targets=request.targets,
            intent=request.intent,
            agent=request.agent,
            regions=request.regions,
            detect_mode=request.detect_mode or self._detect_mode,
            ocr=request.ocr or self._ocr,
            agent_selector=self._select_candidates_with_agent,
            on_agent_decision=record_decision,
            check_cancelled=ctx.check_cancelled,
        )
        self._write_clean_artifacts(draft, draft.proposed_remove_ids, output, ctx)
        if request.confirm:
            selected = self._confirm_candidates(
                draft.candidates,
                [
                    candidate for candidate in draft.candidates
                    if candidate.id in draft.proposed_remove_ids
                ],
            )
            draft = draft.with_remove_ids(candidate.id for candidate in selected)
            record_decision(draft.resolved_request["agent_decision"])
            self._write_clean_artifacts(draft, draft.proposed_remove_ids, output, ctx)
        ctx.emit(ProgressEvent("detect", 1, 1))
        return draft

    @staticmethod
    def _finalize_clean_draft(draft, ctx: _ExecutionContext) -> WipePlan:
        return finalize_clean_plan(
            draft,
            progress=lambda done, total: ctx.phase_progress("refine", done, total),
            check_cancelled=ctx.check_cancelled,
        )

    @staticmethod
    def _write_clean_artifacts(draft, selected_ids, output, ctx: _ExecutionContext) -> None:
        from videowipe.detection.artifacts import write_clean_artifacts

        candidates = list(draft.candidates)
        preview_frame = draft.preview_frame
        paths = write_clean_artifacts(
            SimpleNamespace(
                candidates=candidates,
                preview_frame=preview_frame,
            ),
            [candidate for candidate in candidates if candidate.id in selected_ids],
            output,
        )
        ctx.record_artifacts(paths["candidates"])
        if preview_frame is not None:
            ctx.record_artifacts(paths["preview"], paths["editable_preview"])

    @staticmethod
    def _resolve_plan_argument(plan, video) -> WipePlan:
        """Accept a WipePlan object or a path to wipe_plan.json; bind to video."""
        if isinstance(plan, WipePlan):
            validate_plan(plan, require_remove=True)
            actual = compute_source(video)
            if actual.sha256 != plan.source.sha256:
                raise InvalidInputError(
                    "plan source sha256 does not match the video"
                )
            if (actual.width, actual.height, actual.frame_count) != (
                plan.source.width, plan.source.height, plan.source.frame_count,
            ):
                raise InvalidInputError(
                    "plan source width/height/frame_count do not match the video"
                )
            return plan
        return load_wipe_plan(os.fspath(plan), video_path=video)

def remove_text(
    video: str,
    mask: str | None = None,
    output: str = "result/",
    weight: str | None = None,
    device: str = "auto",
    gap: int = 25,
    dual: bool = False,
    detector: TextDetector | None = None,
) -> str:
    """Remove hardcoded subtitles from a video. Convenience wrapper.

    Backend is auto-detected from the weight file:
      .pth → PyTorch (requires ``pip install videowipe[torch]``)
      .onnx → ONNX Runtime (requires ``pip install videowipe[onnx]``)

    If *mask* is ``None``, subtitle regions are auto-detected.
    """
    engine = WipeEngine(
        task="detext", weight=weight, device=device, gap=gap, dual=dual,
        detector=detector,
    )
    try:
        return engine.process(video=video, mask=mask, output=output)
    finally:
        engine.cleanup()
