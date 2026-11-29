import json
import pathlib
import re
import shutil
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import videowipe
from videowipe import agent as agent_module
from videowipe._media import ffprobe_video_stream, read_mask, validate_mask_shape
from videowipe.backends import ONNXBackend
from videowipe.detect import (
    TextBox,
    detect_clean_candidates,
)
from videowipe.engine import WipeEngine, remove_text


def test_version_fields_are_in_sync():
    pyproject = pathlib.Path("pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"', pyproject, re.MULTILINE)

    assert match is not None, "pyproject version not found"
    assert match.group(1) == videowipe.__version__


def test_public_package_exports():
    expected = [
        "BackendUnavailableError",
        "CancellationToken",
        "CleanCandidate",
        "CleanDetectionResult",
        "DBNetDetector",
        "InpaintJob",
        "InpaintOutcome",
        "Inpainter",
        "InvalidInputError",
        "MaskAsset",
        "ProcessingCancelledError",
        "ProcessingError",
        "ProgressEvent",
        "STTNInpainter",
        "Segment",
        "Source",
        "TemporalResolution",
        "TextBox",
        "TextDetector",
        "Track",
        "WipeEngine",
        "WipeError",
        "WipePlan",
        "WipeRequest",
        "WipeResult",
        "build_wipe_plan",
        "compute_source",
        "detect_clean_candidates",
        "detect_subtitle_mask",
        "get_registry",
        "infer_regions_from_text",
        "infer_targets_from_text",
        "is_temporal",
        "load_wipe_plan",
        "mask_from_candidates",
        "normalize_region",
        "predicted_mask_at",
        "register_inpainter",
        "remove_text",
        "remove_union_mask",
        "save_wipe_plan",
        "select_candidates_by_intent",
        "select_clean_candidates",
        "validate_plan",
    ]
    assert videowipe.__all__ == expected
    assert all(hasattr(videowipe, name) for name in expected)


def test_gpu_docker_stage_sets_noninteractive_install_and_pythonpath():
    dockerfile = pathlib.Path("Dockerfile").read_text(encoding="utf-8")
    gpu_stage = dockerfile.split(
        "FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS runtime-gpu",
        maxsplit=1,
    )[1]

    assert "ENV TZ=Etc/UTC" in gpu_stage
    assert "DEBIAN_FRONTEND=noninteractive" in gpu_stage
    assert "tzdata" in gpu_stage
    assert "dpkg-reconfigure --frontend noninteractive tzdata" in gpu_stage
    assert "PYTHONPATH=/usr/local/lib/python3.11/site-packages" in gpu_stage


def test_engine_rejects_unregistered_task():
    with pytest.raises(ValueError, match="Unknown task"):
        WipeEngine(task="delogo")


def test_read_mask_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="Cannot read mask image"):
        read_mask(str(tmp_path / "missing.png"))


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="requires ffprobe")
def test_ffprobe_video_stream_selects_requested_fields_and_can_count_frames(tmp_path, write_test_video):
    video = tmp_path / "sample clip.mp4"
    write_test_video(video, frames=4)
    assert ffprobe_video_stream(video, "stream=width,height") == {"width": 96, "height": 64}
    assert ffprobe_video_stream(
        video, "stream=nb_read_frames", count_frames=True, timeout=10,
    ) == {"nb_read_frames": "4"}


def test_validate_mask_shape_rejects_video_size_mismatch():
    mask = np.zeros((10, 20, 1), dtype=np.uint8)
    frame_info = {"H_ori": 11, "W_ori": 20}

    with pytest.raises(ValueError, match="does not match video shape"):
        validate_mask_shape(mask, frame_info)


@pytest.mark.parametrize(
    ("system", "machine", "available", "expected"),
    [
        ("Darwin", "arm64", {"onnxruntime", "torch", "torchvision"}, "model.pth"),
        ("Darwin", "arm64", {"onnxruntime"}, "model.onnx"),
        ("Linux", "aarch64", {"onnxruntime", "torch", "torchvision"}, "model.onnx"),
    ],
)
def test_default_backend_selection_matches_platform_benchmark(
    monkeypatch, system, machine, available, expected,
):
    import videowipe.engine as engine_module

    loaded = []

    class FakeInpainter:
        backend = object()

        def load(self, weight_path, device="auto"):
            loaded.append(weight_path)

    monkeypatch.setattr(engine_module.platform, "system", lambda: system)
    monkeypatch.setattr(engine_module.platform, "machine", lambda: machine)
    monkeypatch.setattr(
        engine_module, "_module_available", lambda name: name in available,
    )
    monkeypatch.setattr(engine_module, "ensure_weight", lambda *args: "model.pth")
    monkeypatch.setattr(
        engine_module, "ensure_onnx_weights", lambda *args: "model",
    )
    monkeypatch.setattr(
        engine_module.get_registry(), "create", lambda name: FakeInpainter(),
    )

    WipeEngine()._ensure_model()

    assert loaded == [expected]


def test_onnx_backend_filters_unavailable_providers(tmp_path, monkeypatch):
    calls = []

    class FakeSession:
        def __init__(self, path, providers):
            calls.append((path, providers))

        def get_inputs(self):
            return [SimpleNamespace(name="input")]

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: [
            "CoreMLExecutionProvider", "CPUExecutionProvider",
        ],
        InferenceSession=FakeSession,
        __version__="test",
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    base = tmp_path / "sttn"
    for part in ("encoder", "transformer", "decoder"):
        (tmp_path / f"sttn_{part}.onnx").touch()

    ONNXBackend(str(base) + ".onnx")

    assert [providers for _, providers in calls] == [
        ["CPUExecutionProvider"],
        ["CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]


def test_onnx_backend_requires_cpu_provider(tmp_path, monkeypatch):
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CoreMLExecutionProvider"],
        InferenceSession=lambda *args, **kwargs: pytest.fail(
            "session must not load without the CPU provider"
        ),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    base = tmp_path / "sttn"
    for part in ("encoder", "transformer", "decoder"):
        (tmp_path / f"sttn_{part}.onnx").touch()

    with pytest.raises(RuntimeError, match="CPUExecutionProvider is required"):
        ONNXBackend(str(base) + ".onnx")


def test_remove_text_cleans_up_when_processing_fails(monkeypatch):
    calls = []

    def fail_process(self, **kwargs):
        raise RuntimeError("boom")

    def track_cleanup(self):
        calls.append("cleanup")

    monkeypatch.setattr(WipeEngine, "process", fail_process)
    monkeypatch.setattr(WipeEngine, "cleanup", track_cleanup)

    with pytest.raises(RuntimeError, match="boom"):
        remove_text(video="input.mp4")

    assert calls == ["cleanup"]


def test_clean_preview_writes_artifacts_without_loading_model(tmp_path, monkeypatch, write_test_video):
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"
    write_test_video(video)

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[10, 52], [86, 52], [86, 60], [10, 60]]),
                    confidence=0.9,
                    text="hello subtitle",
                )
            ]

    def fail_model_load(self):
        raise AssertionError("preview should not load the inpainting model")

    monkeypatch.setattr(WipeEngine, "_ensure_model", fail_model_load)

    engine = WipeEngine(task="clean", detector=FakeDetector())
    try:
        assert engine.process(video=str(video), output=str(output), preview=True) == str(output)
    finally:
        engine.cleanup()

    assert (output / "clean_candidates.json").exists()
    assert (output / "clean_preview.jpg").exists()
    assert (output / "clean_preview_source.jpg").exists()
    assert (output / "auto_mask.png").exists()


def test_clean_agent_selection_overrides_local_rules(tmp_path, monkeypatch, write_test_video):
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"
    write_test_video(video)

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[10, 52], [86, 52], [86, 60], [10, 60]]),
                    confidence=0.9,
                    text="hello subtitle",
                ),
                TextBox(
                    points=np.array([[70, 4], [94, 4], [94, 12], [70, 12]]),
                    confidence=0.8,
                    text="@brand",
                ),
            ]

    monkeypatch.setattr(WipeEngine, "_ensure_model", lambda self: None)
    monkeypatch.setattr(
        agent_module,
        "select_with_agent",
        lambda agent, candidates, intent: [c.id for c in candidates if c.type == "watermark"],
    )

    engine = WipeEngine(task="clean", detector=FakeDetector())
    try:
        engine.process(
            video=str(video),
            output=str(output),
            preview=True,
            intent="去掉底部字幕",
            agent="codex",
        )
    finally:
        engine.cleanup()

    data = (output / "clean_candidates.json").read_text(encoding="utf-8")
    assert '"type": "watermark"' in data
    assert '"selected": true' in data


def test_clean_agent_failure_falls_back_to_local_rules(tmp_path, monkeypatch, write_test_video):
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"
    write_test_video(video)

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[10, 52], [86, 52], [86, 60], [10, 60]]),
                    confidence=0.9,
                    text="hello subtitle",
                )
            ]

    monkeypatch.setattr(WipeEngine, "_ensure_model", lambda self: None)
    monkeypatch.setattr(
        agent_module,
        "select_with_agent",
        lambda agent, candidates, intent: None,
    )

    engine = WipeEngine(task="clean", detector=FakeDetector())
    try:
        engine.process(
            video=str(video),
            output=str(output),
            preview=True,
            intent="去掉字幕",
            agent="missing-agent",
        )
    finally:
        engine.cleanup()

    data = (output / "clean_candidates.json").read_text(encoding="utf-8")
    assert '"type": "subtitle"' in data
    assert '"selected": true' in data


def test_clean_region_preview_skips_text_detector_and_writes_region(tmp_path, monkeypatch, write_test_video):
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"
    write_test_video(video)

    monkeypatch.setattr(WipeEngine, "_ensure_model", lambda self: None)

    class FakeDetector:
        def detect(self, frame):
            return []

    engine = WipeEngine(task="clean", detector=FakeDetector())
    try:
        engine.process(
            video=str(video),
            output=str(output),
            preview=True,
            regions=["top-right"],
        )
    finally:
        engine.cleanup()

    data = (output / "clean_candidates.json").read_text(encoding="utf-8")
    assert '"type": "region"' in data
    assert '"label": "top-right region"' in data
    assert '"selected": true' in data


def test_clean_target_phrase_infers_region_and_logo(tmp_path, monkeypatch, write_test_video):
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"

    def draw_logo(frame, i):
        cv2.rectangle(frame, (74, 4), (90, 16), (255, 255, 255), 1)
        cv2.line(frame, (76, 14), (88, 6), (255, 255, 255), 1)

    write_test_video(video, draw=draw_logo)
    monkeypatch.setattr(WipeEngine, "_ensure_model", lambda self: None)

    class FakeDetector:
        def detect(self, frame):
            return []

    engine = WipeEngine(task="clean", detector=FakeDetector())
    try:
        engine.process(
            video=str(video),
            output=str(output),
            preview=True,
            targets=["右上角台标"],
        )
    finally:
        engine.cleanup()

    data = (output / "clean_candidates.json").read_text(encoding="utf-8")
    assert '"type": "logo"' in data
    assert '"type": "region"' in data


def test_clean_watermark_target_enables_translucent_watermark_scan(tmp_path, monkeypatch, write_test_video):
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"

    def draw_watermark(frame, i):
        cv2.putText(
            frame,
            "WATER",
            (28, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (35, 35, 35),
            1,
            cv2.LINE_AA,
        )

    write_test_video(video, draw=draw_watermark)
    monkeypatch.setattr(WipeEngine, "_ensure_model", lambda self: None)

    class FakeDetector:
        def detect(self, frame):
            return []

    engine = WipeEngine(task="clean", detector=FakeDetector())
    try:
        engine.process(
            video=str(video),
            output=str(output),
            preview=True,
            targets=["watermark"],
        )
    finally:
        engine.cleanup()

    data = (output / "clean_candidates.json").read_text(encoding="utf-8")
    assert '"possible translucent center watermark"' in data


def test_clean_timestamp_target_warns_when_detector_has_no_text(tmp_path, caplog, write_test_video):
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"
    write_test_video(video)

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[2, 2], [44, 2], [44, 10], [2, 10]]),
                    confidence=0.95,
                )
            ]

    engine = WipeEngine(task="clean", detector=FakeDetector())
    try:
        engine.process(
            video=str(video),
            output=str(output),
            preview=True,
            targets=["timestamp"],
        )
    finally:
        engine.cleanup()

    assert "Timestamp detection requires recognized text content" in caplog.text


def test_engine_writes_benchmark_json_on_manual_mask(tmp_path, monkeypatch, write_test_video, fake_inpainter_class):
    """WipeEngine.process() writes benchmark.json with timing data."""
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"
    mask = tmp_path / "mask.png"
    write_test_video(video)

    # Create a valid mask (96x64)
    mask_arr = np.zeros((64, 96), dtype=np.uint8)
    mask_arr[50:60, 10:86] = 255
    cv2.imwrite(str(mask), mask_arr)

    engine = WipeEngine(task="detext")
    engine._inpainter = fake_inpainter_class()
    try:
        engine.process(video=video, mask=mask, output=output)
    finally:
        engine.cleanup()

    bm_path = output / "benchmark.json"
    assert bm_path.exists(), "benchmark.json should be written"
    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    assert bm["mask_source"] == "manual"
    assert "total_s" in bm["timing"]
    assert "model_load_s" in bm["timing"]
    assert "inpainting_s" in bm["timing"]
    assert bm["width"] == 96
    assert bm["height"] == 64
    assert bm["video_path"] == str(video)
    assert bm["output_path"] == str(output / "output_detext.mp4")
    assert bm["error"] is None


def test_engine_writes_benchmark_json_on_error(tmp_path, write_test_video, fake_inpainter_class):
    """benchmark.json is written even when processing fails."""
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"
    write_test_video(video)

    class FailingInpainter(fake_inpainter_class):
        def inpaint(self, job):
            raise RuntimeError("inpainting failed")

    # Create a minimal mask file
    mask = tmp_path / "mask.png"
    mask_arr = np.zeros((64, 96), dtype=np.uint8)
    mask_arr[50:60, 10:86] = 255
    cv2.imwrite(str(mask), mask_arr)

    engine = WipeEngine(task="detext")
    engine._inpainter = FailingInpainter()
    with pytest.raises(RuntimeError, match="inpainting failed"):
        engine.process(video=str(video), mask=str(mask), output=str(output))
    engine.cleanup()

    bm_path = output / "benchmark.json"
    assert bm_path.exists()
    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    assert bm["error"] == "inpainting failed"
    assert "total_s" in bm["timing"]


def test_engine_detect_mode_override_in_process(tmp_path, monkeypatch, write_test_video):
    """detect_mode passed to process() overrides the constructor default."""
    video = tmp_path / "input.mp4"
    write_test_video(video)

    captured = {}

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[10, 52], [86, 52], [86, 60], [10, 60]]),
                    confidence=0.9,
                    text="subtitle",
                )
            ]

    original_detect = detect_clean_candidates

    def spy_detect(*args, **kwargs):
        captured.update(kwargs)
        return original_detect(*args, **kwargs)

    monkeypatch.setattr("videowipe.detection.candidates.detect_clean_candidates", spy_detect)
    monkeypatch.setattr(WipeEngine, "_ensure_model", lambda self: None)

    # Constructor says fast, process() says sensitive
    engine = WipeEngine(task="clean", detector=FakeDetector(), detect_mode="fast")
    try:
        engine.process(
            video=str(video),
            output=str(tmp_path / "result"),
            preview=True,
            detect_mode="sensitive",
        )
    finally:
        engine.cleanup()

    assert captured["sample_count"] == 80
    assert captured["consistency"] == 0.30


def test_engine_sets_nonzero_feather_radius_by_default():
    """WipeEngine applies a non-zero feather_radius to its task impl so the
    STTN blend produces a soft seam in the default run path (the eval path
    opts out by passing feather_radius=0 explicitly)."""
    from videowipe._config import DEFAULT_FEATHER_RADIUS

    engine = WipeEngine(task="detext")
    try:
        assert DEFAULT_FEATHER_RADIUS > 0
        assert engine.feather_radius == DEFAULT_FEATHER_RADIUS
        engine.feather_radius = 0
        assert engine.feather_radius == 0
    finally:
        engine.cleanup()
