import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from videowipe import (
    BackendUnavailableError,
    CancellationToken,
    InvalidInputError,
    ProcessingCancelledError,
    ProcessingError,
    ProgressEvent,
    WipeEngine,
    WipeRequest,
    WipeResult,
)
from videowipe.detect import TextBox
from videowipe.inpainters import InpaintOutcome


class _FakeInpainter:
    def inpaint(self, job):
        assert job.reader.isOpened()
        for completed in (2, 4):
            if job.progress is not None:
                job.progress(completed, 4)
        job.metrics["inpainting_s"] = 1.25
        output_path = Path(job.output_dir) / "clean.mp4"
        output_path.write_bytes(b"video")
        return InpaintOutcome(str(output_path), "FakeBackend")


def _sdk_run_fixture(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=4)
    mask = tmp_path / "mask.png"
    pixels = np.zeros((64, 96), np.uint8)
    pixels[50:60, 10:86] = 255
    assert cv2.imwrite(str(mask), pixels)
    monkeypatch.setattr("videowipe.detection.dbnet.detect_subtitle_mask",
                        lambda *args, **kwargs: pixels[:, :, None] // 255)
    engine = WipeEngine()
    engine._inpainter = _FakeInpainter()
    return engine, video, mask


def test_run_returns_structured_result_and_progress(tmp_path, monkeypatch):
    engine, video, _ = _sdk_run_fixture(tmp_path, monkeypatch)
    output_dir = tmp_path / "result"
    monkeypatch.setattr(engine, "process", lambda **kwargs: pytest.fail("run must execute directly"))
    events = []
    result = engine.run(WipeRequest(video=video, output_dir=output_dir), on_progress=events.append)

    assert isinstance(result, WipeResult)
    assert result.backend == "FakeBackend"
    assert result.mask_source == "auto"
    assert result.timings["inpainting_s"] == 1.25
    assert "total_s" in result.timings
    assert result.output_path.endswith("clean.mp4")
    assert {Path(path).name for path in result.artifacts} == {
        "auto_mask.png", "benchmark.json", "clean.mp4",
    }
    assert [event.phase for event in events] == [
        "prepare", "inpaint", "inpaint", "complete",
    ]
    assert events[1].fraction == 0.5
    assert result.to_dict()["artifacts"] == list(result.artifacts)


def test_run_preserves_manual_mask_and_preview_contract(tmp_path, monkeypatch):
    engine, video, mask = _sdk_run_fixture(tmp_path, monkeypatch)
    output_dir = tmp_path / "preview"
    output_dir.mkdir()
    (output_dir / "clean_preview.jpg").write_bytes(b"old preview")
    (output_dir / "benchmark.json").write_text(json.dumps({"backend": "stale"}))

    result = engine.run(WipeRequest(video=video, mask=mask, output_dir=output_dir, preview=True))

    assert result.output_path == str(output_dir)
    assert result.preview is True
    assert result.mask_source == "manual"
    assert result.backend is None
    assert not result.artifacts
    assert not result.timings


def test_process_preserves_legacy_progress_and_path_return(tmp_path, monkeypatch):
    engine, video, mask = _sdk_run_fixture(tmp_path, monkeypatch)
    progress = []
    output = tmp_path / "result"
    result = engine.process(video, mask, output, progress=lambda done, total: progress.append((done, total)))
    assert result == str(output / "clean.mp4")
    assert progress == [(2, 4), (4, 4)]


def test_run_rejects_non_request_and_maps_input_errors(monkeypatch):
    engine = WipeEngine()
    with pytest.raises(InvalidInputError, match="WipeRequest") as wrong_type:
        engine.run({"video": "input.mp4"})
    assert wrong_type.value.code == "INVALID_INPUT"

    def fail_execute(*args):
        raise ValueError("bad mask shape")

    monkeypatch.setattr(engine, "_execute", fail_execute)
    with pytest.raises(InvalidInputError, match="bad mask shape") as invalid:
        engine.run(WipeRequest(video="input.mp4"))
    assert isinstance(invalid.value.cause, ValueError)


def test_run_validates_callback_paths_and_sequence_shapes():
    engine = WipeEngine()
    with pytest.raises(InvalidInputError, match="on_progress"):
        engine.run(WipeRequest(video="input.mp4"), on_progress="print")
    with pytest.raises(InvalidInputError, match="targets"):
        engine.run(WipeRequest(video="input.mp4", targets="subtitle"))
    with pytest.raises(InvalidInputError, match="filesystem paths"):
        engine.run(WipeRequest(video=object()))


def test_progress_callback_error_is_not_misclassified(monkeypatch):
    engine = WipeEngine()
    callback_error = ValueError("consumer queue closed")

    def fail_callback(event):
        raise callback_error

    with pytest.raises(ValueError) as raised:
        engine.run(WipeRequest(video="input.mp4"), on_progress=fail_callback)
    assert raised.value is callback_error

    # Callback failure must release the engine admission lock.
    request = WipeRequest(video="input.mp4")
    monkeypatch.setattr(engine, "_execute", lambda request, ctx: WipeResult("output.mp4", None, "auto"))
    assert engine.run(request).output_path == "output.mp4"


def test_run_maps_processing_errors(monkeypatch):
    engine = WipeEngine()

    def fail_execute(*args):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(engine, "_execute", fail_execute)
    with pytest.raises(ProcessingError, match="model crashed") as failed:
        engine.run(WipeRequest(video="input.mp4"))
    assert failed.value.code == "PROCESSING_FAILED"
    assert isinstance(failed.value.cause, RuntimeError)


def test_external_error_message_does_not_expose_stderr(monkeypatch):
    from videowipe.external import ExternalModelError

    engine = WipeEngine()
    secret = "signed-url-secret"
    monkeypatch.setattr(
        engine,
        "_execute",
        lambda *args: (_ for _ in ()).throw(ExternalModelError(secret)),
    )

    with pytest.raises(ProcessingError) as failed:
        engine.run(WipeRequest(video="input.mp4"))
    assert failed.value.code == "EXTERNAL_MODEL_ERROR"
    assert secret not in str(failed.value)
    assert secret in str(failed.value.cause)


def test_result_uses_in_memory_metrics_and_excludes_unwritten_artifacts(tmp_path, monkeypatch):
    engine, video, mask = _sdk_run_fixture(tmp_path, monkeypatch)
    output_dir = tmp_path / "shared"
    output_dir.mkdir()
    for name in ("auto_mask.png", "clean_candidates.json", "clean_preview.jpg"):
        (output_dir / name).write_bytes(b"previous-request")
    # Force the benchmark write to fail even when running as root.
    (output_dir / "benchmark.json").mkdir()

    result = engine.run(WipeRequest(video=video, mask=mask, output_dir=output_dir))

    assert [Path(path).name for path in result.artifacts] == ["clean.mp4"]
    assert result.backend == "FakeBackend"
    assert result.timings["inpainting_s"] == 1.25


def test_cancellation_is_cooperative_and_does_not_poison_engine(tmp_path, monkeypatch):
    engine, video, mask = _sdk_run_fixture(tmp_path, monkeypatch)
    request = WipeRequest(video=video, mask=mask, output_dir=tmp_path / "result")
    token = CancellationToken()

    def cancel_on_inpaint(event):
        if event.phase == "inpaint":
            token.cancel()

    with pytest.raises(ProcessingCancelledError) as cancelled:
        engine.run(request, on_progress=cancel_on_inpaint, cancellation=token)
    assert cancelled.value.code == "PROCESSING_CANCELLED"

    assert engine.run(request).output_path.endswith("clean.mp4")


def test_cancellation_during_complete_notification_keeps_success(tmp_path, monkeypatch):
    engine, video, mask = _sdk_run_fixture(tmp_path, monkeypatch)
    request = WipeRequest(video=video, mask=mask, output_dir=tmp_path / "result")
    token = CancellationToken()

    def cancel_on_complete(event):
        if event.phase == "complete":
            token.cancel()

    result = engine.run(request, on_progress=cancel_on_complete, cancellation=token)
    assert token.is_cancelled
    assert result.output_path.endswith("clean.mp4")


def test_engine_busy_guard_and_cleanup_are_atomic():
    engine = WipeEngine(task="clean")
    assert engine._run_lock.acquire(blocking=False)
    try:
        with pytest.raises(ProcessingError) as busy:
            engine.run(WipeRequest(video="input.mp4"))
        assert busy.value.code == "ENGINE_BUSY"
        with pytest.raises(ProcessingError) as cleanup_busy:
            engine.cleanup()
        assert cleanup_busy.value.code == "ENGINE_BUSY"
        with pytest.raises(ProcessingError) as plan_busy:
            engine.plan(WipeRequest(video="input.mp4"))
        assert plan_busy.value.code == "ENGINE_BUSY"
        with pytest.raises(ProcessingError) as process_busy:
            engine.process("input.mp4")
        assert process_busy.value.code == "ENGINE_BUSY"
        with pytest.raises(ProcessingError) as identity_busy:
            engine.runtime_identity()
        assert identity_busy.value.code == "ENGINE_BUSY"
    finally:
        engine._run_lock.release()


def test_pre_cancelled_request_never_enters_execute(monkeypatch):
    engine = WipeEngine()
    token = CancellationToken()
    token.cancel()
    entered = []
    monkeypatch.setattr(engine, "_execute", lambda *args: entered.append(True))

    with pytest.raises(ProcessingCancelledError):
        engine.run(WipeRequest(video="input.mp4"), cancellation=token)
    assert entered == []


def test_engine_context_manager_cleans_up(monkeypatch):
    engine = WipeEngine()
    calls = []
    monkeypatch.setattr(engine, "cleanup", lambda: calls.append("cleanup"))

    with engine as entered:
        assert entered is engine

    assert calls == ["cleanup"]


def test_missing_backend_fails_before_weight_download(monkeypatch):
    import videowipe.engine as engine_module

    monkeypatch.setattr(engine_module, "_module_available", lambda name: False)
    monkeypatch.setattr(
        engine_module,
        "ensure_weight",
        lambda *args: pytest.fail("missing backend must not download weights"),
    )
    monkeypatch.setattr(
        engine_module,
        "ensure_onnx_weights",
        lambda *args: pytest.fail("missing backend must not download weights"),
    )

    with pytest.raises(BackendUnavailableError) as failed:
        WipeEngine()._ensure_model()
    assert failed.value.code == "BACKEND_UNAVAILABLE"


def test_backend_probe_requires_successful_import(monkeypatch):
    import videowipe.engine as engine_module

    engine_module._module_available.cache_clear()
    monkeypatch.setattr(
        engine_module.importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(OSError("native library missing")),
    )

    assert engine_module._module_available("present_but_broken") is False
    engine_module._module_available.cache_clear()


def test_backend_import_failure_maps_to_backend_unavailable(monkeypatch):
    import videowipe.engine as engine_module

    class MissingRuntimeInpainter:
        def load(self, weight_path, device="auto"):
            raise ImportError("missing native runtime")

    monkeypatch.setattr(engine_module, "_module_available", lambda name: True)
    monkeypatch.setattr(
        engine_module, "ensure_onnx_weights", lambda *args: "fake-model"
    )
    monkeypatch.setattr(engine_module, "ensure_weight", lambda *args: "fake-model.pth")
    monkeypatch.setattr(
        engine_module.get_registry(),
        "create",
        lambda name: MissingRuntimeInpainter(),
    )

    with pytest.raises(BackendUnavailableError) as failed:
        WipeEngine()._ensure_model()
    assert isinstance(failed.value.cause, ImportError)


def test_progress_event_with_unknown_total_has_no_fraction():
    assert ProgressEvent("detect").fraction is None


# ── WipePlan Phase A / C3: plan() entry point + clean-path wiring ────────────


def _write_plan_video(path, frames=30, width=96, height=64):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (width, height))
    for _i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[50:60, 8:88] = 200  # subtitle band
        frame[5:15, 38:58] = 200  # persistent top overlay (logo)
        writer.write(frame)
    writer.release()


class _PlanFakeDetector:
    """Always reports a bottom subtitle + a persistent top overlay."""

    def detect(self, frame):
        if frame.shape[:2] != (64, 96):
            # Contrast-recovery crops of a candidate band are outside this
            # fake's modeled full-frame behavior.
            return []
        return [
            TextBox(
                points=np.array([[8, 50], [88, 50], [88, 60], [8, 60]]),
                confidence=0.9, text="subtitle",
            ),
            TextBox(
                points=np.array([[38, 5], [58, 5], [58, 15], [38, 15]]),
                confidence=0.95, text="MangoTV",
            ),
        ]


def test_plan_builds_wipeplan_without_loading_model(tmp_path):
    engine = WipeEngine(task="clean")
    video = tmp_path / "input.mp4"
    _write_plan_video(video)
    out = tmp_path / "result"

    plan = engine.plan(WipeRequest(
        video=video, output_dir=out, detector=_PlanFakeDetector(),
    ))

    from videowipe.plan import JSON_FILENAME, MASK_FILENAME
    assert (out / JSON_FILENAME).exists()
    assert (out / MASK_FILENAME).exists()
    assert (out / "auto_mask.png").exists()

    # subtitle (bottom, default_remove) -> remove
    assert any(t.action == "remove" for t in plan.tracks)
    # persistent top overlay (cy < 0.30*64 ~= 19) -> safety keep
    top = [t for t in plan.tracks if (t.bbox[1] + t.bbox[3]) / 2 < 19]
    assert top and all(t.action == "keep" for t in top)
    assert any("safety:persistent-top-overlay" in t.decision_reason for t in top)


@pytest.mark.parametrize(
    ("api_request", "kwargs", "message"),
    [
        ({"video": "input.mp4"}, {}, "WipeRequest"),
        (WipeRequest(video="input.mp4"), {"on_progress": "print"}, "on_progress"),
        (WipeRequest(video="input.mp4"), {"cancellation": object()}, "CancellationToken"),
    ],
)
def test_plan_validates_structured_api(api_request, kwargs, message):
    with pytest.raises(InvalidInputError, match=message):
        WipeEngine(task="clean").plan(api_request, **kwargs)


def test_plan_reports_ordered_progress_and_fast_skips_refine(tmp_path):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=5)

    events = []
    WipeEngine(task="clean").plan(
        WipeRequest(video=video, output_dir=tmp_path / "balanced", detector=_PlanFakeDetector()),
        on_progress=events.append,
    )
    assert [(event.phase, event.completed, event.total) for event in events] == [
        ("prepare", 0, 1),
        ("detect", 0, 0),
        ("detect", 1, 1),
        *(("refine", index, 5) for index in range(1, 6)),
        ("persist", 0, 1),
        ("persist", 1, 1),
        ("complete", 1, 1),
    ]

    fast_events = []
    WipeEngine(task="clean").plan(
        WipeRequest(
            video=video, output_dir=tmp_path / "fast",
            detector=_PlanFakeDetector(), detect_mode="fast",
        ),
        on_progress=fast_events.append,
    )
    assert "refine" not in [event.phase for event in fast_events]


def test_plan_callback_failure_releases_engine(tmp_path):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=2)
    engine = WipeEngine(task="clean")
    callback_error = RuntimeError("consumer stopped")

    with pytest.raises(RuntimeError) as raised:
        engine.plan(
            WipeRequest(video=video, output_dir=tmp_path / "failed"),
            on_progress=lambda _event: (_ for _ in ()).throw(callback_error),
        )
    assert raised.value is callback_error

    plan = engine.plan(WipeRequest(
        video=video, output_dir=tmp_path / "retry",
        detector=_PlanFakeDetector(), detect_mode="fast",
    ))
    assert plan.tracks


def test_plan_cancellation_from_complete_callback_is_observed(tmp_path):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=2)
    token = CancellationToken()
    events = []

    def cancel_on_complete(event):
        events.append(event)
        if event.phase == "complete":
            token.cancel()

    with pytest.raises(ProcessingCancelledError):
        WipeEngine(task="clean").plan(
            WipeRequest(
                video=video, output_dir=tmp_path / "out",
                detector=_PlanFakeDetector(), detect_mode="fast",
            ),
            on_progress=cancel_on_complete,
            cancellation=token,
        )
    assert events[-1].phase == "complete"


def test_plan_does_not_finish_detect_when_preview_write_returns_false(
    tmp_path, monkeypatch,
):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=2)
    events = []
    monkeypatch.setattr("videowipe.detection.artifacts.cv2.imwrite", lambda *_args: False)

    with pytest.raises(OSError, match=r"clean_preview\.jpg"):
        WipeEngine(task="clean").plan(
            WipeRequest(
                video=video, output_dir=tmp_path / "out",
                detector=_PlanFakeDetector(), detect_mode="fast",
            ),
            on_progress=events.append,
        )
    assert [(event.phase, event.completed) for event in events] == [
        ("prepare", 0), ("detect", 0),
    ]


def test_plan_does_not_finish_persist_when_overview_write_returns_false(
    tmp_path, monkeypatch,
):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=2)
    events = []
    monkeypatch.setattr(
        "videowipe.engine.cv2.imwrite",
        lambda path, _image: not str(path).endswith("auto_mask.png"),
    )

    with pytest.raises(OSError, match=r"auto_mask\.png"):
        WipeEngine(task="clean").plan(
            WipeRequest(
                video=video, output_dir=tmp_path / "out",
                detector=_PlanFakeDetector(), detect_mode="fast",
            ),
            on_progress=events.append,
        )
    assert [(event.phase, event.completed) for event in events[-2:]] == [
        ("detect", 1), ("persist", 0),
    ]


def test_pre_cancelled_plan_never_enters_detection(monkeypatch):
    engine = WipeEngine(task="clean")
    token = CancellationToken()
    token.cancel()
    entered = []
    monkeypatch.setattr(
        "videowipe.engine.prepare_clean_plan",
        lambda *args, **kwargs: entered.append(True),
    )

    with pytest.raises(ProcessingCancelledError):
        engine.plan(WipeRequest(video="input.mp4"), cancellation=token)
    assert entered == []


def test_cancelling_refine_aborts_plan_and_engine_is_reusable(tmp_path):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=5)
    output = tmp_path / "cancelled"
    token = CancellationToken()
    events = []
    engine = WipeEngine(task="clean")

    def cancel_on_refine(event):
        events.append(event)
        if event.phase == "refine":
            token.cancel()

    with pytest.raises(ProcessingCancelledError):
        engine.plan(
            WipeRequest(video=video, output_dir=output, detector=_PlanFakeDetector()),
            on_progress=cancel_on_refine,
            cancellation=token,
        )
    assert "complete" not in [event.phase for event in events]
    assert not (output / "wipe_plan.json").exists()

    assert engine.plan(WipeRequest(
        video=video, output_dir=tmp_path / "retry",
        detector=_PlanFakeDetector(), detect_mode="fast",
    )).tracks


def test_clean_preview_run_exposes_plan_progress_once(tmp_path):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=5)
    events = []

    WipeEngine(task="clean").run(
        WipeRequest(
            video=video, output_dir=tmp_path / "preview",
            detector=_PlanFakeDetector(), preview=True,
        ),
        on_progress=events.append,
    )

    phases = [event.phase for event in events]
    assert "refine" in phases
    assert phases.count("complete") == 1


def test_clean_preview_run_maps_failed_overview_write(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=2)
    events = []
    monkeypatch.setattr(
        "videowipe.engine.cv2.imwrite",
        lambda path, _image: not str(path).endswith("auto_mask.png"),
    )

    with pytest.raises(ProcessingError, match=r"auto_mask\.png"):
        WipeEngine(task="clean").run(
            WipeRequest(
                video=video, output_dir=tmp_path / "out",
                detector=_PlanFakeDetector(), detect_mode="fast", preview=True,
            ),
            on_progress=events.append,
        )
    assert [(event.phase, event.completed) for event in events[-2:]] == [
        ("detect", 1), ("persist", 0),
    ]


def test_run_rejects_mask_and_plan_together(tmp_path):
    engine = WipeEngine(task="clean")
    with pytest.raises(InvalidInputError, match="mutually exclusive"):
        engine.run(WipeRequest(
            video=tmp_path / "x.mp4", output_dir=tmp_path / "out",
            mask=tmp_path / "m.png", plan="some_plan.json",
        ))


def test_clean_run_writes_plan_and_propagates_warnings(tmp_path, monkeypatch):
    from videowipe.detection import temporal

    video = tmp_path / "input.mp4"
    _write_plan_video(video)
    out = tmp_path / "result"
    received_masks = {}

    class FakeCleanInpainter:
        def inpaint(self, job):
            received_masks["arr"] = job.mask
            assert job.frame_mask is not None and job.frame_mask(0).shape == job.mask.shape[:2]
            assert job.output_suffix == "clean"
            job.metrics["inpainting_s"] = 0.001
            return InpaintOutcome(os.path.join(job.output_dir, "output_clean.mp4"), "FakeBackend")

    engine = WipeEngine(task="clean")
    engine.feather_radius = 0
    engine._inpainter = FakeCleanInpainter()
    refine = temporal.refine_temporal_presence

    def refine_with_warning(*args, **kwargs):
        return [*refine(*args, **kwargs), "Fixture warning from temporal refinement"]

    monkeypatch.setattr(temporal, "refine_temporal_presence", refine_with_warning)
    result = engine.run(WipeRequest(video=video, output_dir=out, detector=_PlanFakeDetector()))
    assert "Fixture warning from temporal refinement" in result.warnings
    assert json.loads((out / "benchmark.json").read_text())["agent_decision"] == result.agent_decision
    preview = engine.run(WipeRequest(video=video, mask=out / "auto_mask.png", output_dir=out, preview=True))
    assert not preview.warnings
    assert preview.agent_decision["selection_source"] == "manual_mask"
    assert result.agent_decision["selection_source"] == "local_rules"

    # plan artifacts surfaced
    names = {Path(p).name for p in result.artifacts}
    assert "wipe_plan.json" in names
    assert "wipe_plan_masks.npz" in names
    # the persistent top overlay was kept out of the executed remove mask
    mask_arr = received_masks["arr"]
    top_band_pixels = int(np.sum(mask_arr[5:15, 38:58] > 0))
    sub_band_pixels = int(np.sum(mask_arr[50:60, 8:88] > 0))
    assert sub_band_pixels > 0
    assert top_band_pixels == 0


# ── Fix 1: confirm produces a complete, final action mapping ────────────────

def _write_two_subtitle_video(path, frames=30, width=320, height=64):
    """Two widely-spaced bottom subtitle boxes — neither a top overlay."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (width, height))
    for _ in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[50:60, 20:80] = 200      # left subtitle
        frame[50:60, 240:300] = 200    # right subtitle
        writer.write(frame)
    writer.release()


class _TwoSubtitleDetector:
    def detect(self, frame):
        return [
            TextBox(points=np.array([[20, 50], [80, 50], [80, 60], [20, 60]]),
                    confidence=0.9, text="left"),
            TextBox(points=np.array([[240, 50], [300, 50], [300, 60], [240, 60]]),
                    confidence=0.9, text="right"),
        ]


def test_confirm_accepts_default_selection(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    _write_two_subtitle_video(video)
    monkeypatch.setattr(
        WipeEngine, "_confirm_candidates",
        staticmethod(lambda cands, selected: list(selected)),
    )
    engine = WipeEngine(task="clean")
    plan = engine.plan(WipeRequest(
        video=video, output_dir=tmp_path / "out", detector=_TwoSubtitleDetector(), confirm=True,
    ))
    assert len(plan.tracks) == 2
    assert all(t.action == "remove" for t in plan.tracks)


def test_confirm_partial_cancel_keeps_deselected(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    _write_two_subtitle_video(video)
    monkeypatch.setattr(
        WipeEngine, "_confirm_candidates",
        staticmethod(lambda cands, selected: list(cands)[:1]),
    )
    engine = WipeEngine(task="clean")
    plan = engine.plan(WipeRequest(
        video=video, output_dir=tmp_path / "out", detector=_TwoSubtitleDetector(), confirm=True,
    ))
    assert len(plan.tracks) == 2
    removed = [t for t in plan.tracks if t.action == "remove"]
    kept = [t for t in plan.tracks if t.action == "keep"]
    assert len(removed) == 1
    assert len(kept) == 1
    # deselected bottom subtitle is kept via explicit-keep (not safety: it's not a top overlay)
    assert "explicit-keep" in kept[0].decision_reason


def test_confirm_none_yields_all_keep_plan(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    _write_two_subtitle_video(video)
    monkeypatch.setattr(
        WipeEngine, "_confirm_candidates",
        staticmethod(lambda cands, selected: []),
    )
    engine = WipeEngine(task="clean")
    plan = engine.plan(WipeRequest(
        video=video, output_dir=tmp_path / "out", detector=_TwoSubtitleDetector(), confirm=True,
    ))
    assert all(t.action == "keep" for t in plan.tracks)


def test_execute_all_keep_plan_raises_before_model_load(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    _write_two_subtitle_video(video)
    monkeypatch.setattr(
        WipeEngine, "_confirm_candidates",
        staticmethod(lambda cands, selected: []),
    )
    engine = WipeEngine(task="clean")
    all_keep_plan = engine.plan(WipeRequest(
        video=video, output_dir=tmp_path / "plan", detector=_TwoSubtitleDetector(), confirm=True,
    ))

    def boom(self):
        raise AssertionError("model must not load for an unexecutable plan")

    monkeypatch.setattr(WipeEngine, "_ensure_model", boom)
    with pytest.raises(InvalidInputError, match="no remove track"):
        engine.run(WipeRequest(
            video=video, output_dir=tmp_path / "run", plan=all_keep_plan,
        ))


def test_targets_keep_unselected_default_remove_candidate(tmp_path):
    """Specifying one target does not silently remove an unselected default-remove candidate."""
    video = tmp_path / "input.mp4"
    _write_two_subtitle_video(video)
    engine = WipeEngine(task="clean")
    plan = engine.plan(WipeRequest(
        video=video, output_dir=tmp_path / "out",
        detector=_TwoSubtitleDetector(), targets=["subtitle"],
    ))
    # both candidates are subtitle-type, so targets=["subtitle"] selects both;
    # verify the action mapping is complete and consistent with the selection
    assert len(plan.tracks) == 2
    assert all(t.action == "remove" for t in plan.tracks)
    # now restrict to a target that matches neither box's content -> nothing selected -> all keep
    plan2 = engine.plan(WipeRequest(
        video=video, output_dir=tmp_path / "out2",
        detector=_TwoSubtitleDetector(), targets=["watermark"],
    ))
    assert all(t.action == "keep" for t in plan2.tracks)


def test_candidates_are_independent_and_arrive_before_refinement(tmp_path):
    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=5)
    events = []
    snapshots = []
    engine = WipeEngine(task="clean")
    request = WipeRequest(video=video, output_dir=tmp_path / "plan",
                          detector=_PlanFakeDetector())

    def review(snapshot):
        assert "refine" not in events
        assert all(Path(path).is_file() for path in snapshot["evidence"].values())
        json.dumps(snapshot)  # no arrays, detector, or private draft
        snapshots.append(snapshot)
        snapshot["candidates"][0]["bbox"][0] = -999
        snapshot["default_selected_ids"].clear()
        snapshot["source"]["width"] = 0

    plan = engine.plan(request, on_progress=lambda event: events.append(event.phase),
                       on_candidates=review)
    assert snapshots and "refine" in events
    assert plan.source.width > 0 and plan.remove_tracks
    assert all(track.bbox[0] >= 0 for track in plan.tracks)
    assert (tmp_path / "plan" / "refinement_evidence.json").is_file()
    failure = RuntimeError("review consumer closed")
    with pytest.raises(RuntimeError) as raised:
        engine.plan(request, on_candidates=lambda _: (_ for _ in ()).throw(failure))
    assert raised.value is failure
    assert engine.plan(request).tracks  # callback failure releases the engine
    with pytest.raises(InvalidInputError, match="on_candidates"):
        engine.plan(request, on_candidates="invalid")


def test_new_remove_refines_keep_and_reuses_frame_evidence(tmp_path):
    from copy import deepcopy

    class CountingDetector(_PlanFakeDetector):
        calls = 0

        def detect(self, frame):
            if frame.shape[:2] != (64, 96):
                # Contrast-recovery variants are not full-frame detections;
                # the cache-reuse assertions count the latter only.
                return super().detect(frame)
            self.calls += 1
            return super().detect(frame)

    video = tmp_path / "input.mp4"
    _write_plan_video(video, frames=5)
    detector = CountingDetector()
    engine = WipeEngine(task="clean", detector=detector)
    snapshots = []
    machine = engine.plan(WipeRequest(video=video, output_dir=tmp_path / "plan", ocr="off"),
                          on_candidates=snapshots.append)
    assert snapshots[0]["default_selected_ids"] == sorted(track.id for track in machine.remove_tracks)
    keep_ids = {track.id for track in machine.tracks if track.action == "keep"}
    assert keep_ids
    reviewed = deepcopy(machine)
    for track in reviewed.tracks:
        track.action = "remove"
    before = detector.calls
    evidence = tmp_path / "plan/refinement_evidence.json"
    result = engine.refine_review(str(video), machine, reviewed, evidence,
                                   output_dir=str(tmp_path / "execution"))
    assert detector.calls == before  # initial subtitle refinement already checked all frames
    assert all(track.segments for track in result.remove_tracks)
    saved = json.loads((tmp_path / "execution/refinement_evidence.json").read_text())
    assert saved["failed_frame_indices"] == []
    prior = json.loads(evidence.read_text())
    prior["failed_frame_indices"] = [2]
    evidence.write_text(json.dumps(prior))
    engine.refine_review(str(video), machine, deepcopy(reviewed), evidence,
                          output_dir=str(tmp_path / "restored"))
    restored = json.loads((tmp_path / "restored/refinement_evidence.json").read_text())
    assert restored["failed_frame_indices"] == [2]
    assert restored["boxes"]["2"] == []
    assert all(2 not in candidate["presence_frames"] for candidate in restored["candidates"]
               if candidate["id"] in keep_ids)
    for candidate in saved["candidates"]:
        if candidate["id"] in keep_ids:
            assert candidate["temporal_sample_indices"] == list(range(5))
    # Fully negative evidence must not fall back to removing the entire video.
    saved["boxes"] = {str(index): [] for index in range(5)}
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps(saved))
    with pytest.raises(InvalidInputError, match="remove track must have at least one segment"):
        engine.refine_review(str(video), machine, deepcopy(reviewed), empty)
    assert detector.calls == before
    assert all(track.action == "keep" for track in machine.tracks if track.id in keep_ids)
