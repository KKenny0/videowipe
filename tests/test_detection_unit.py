import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from videowipe import agent as agent_module
from videowipe.detect import (
    CleanCandidate,
    CleanDetectionResult,
    DBNetDetector,
    TextBox,
    _classify_region,
    _iou_bbox,
    detect_clean_candidates,
    mask_from_candidates,
    resolve_detect_params,
    select_candidates_by_intent,
    select_clean_candidates,
    write_clean_artifacts,
)
from videowipe.engine import WipeEngine
from videowipe.planning import build_recognizer


def test_write_clean_artifacts_marks_selection_and_preserves_source_preview(tmp_path):
    candidates = [
        CleanCandidate(
            id=label, type="subtitle", label=label, bbox=bbox, confidence=0.9,
            frame_fraction=1.0, reason="subtitle", default_remove=True,
        )
        for label, bbox in [("keep", (5, 30, 30, 38)), ("remove", (45, 30, 75, 38))]
    ]
    frame = np.zeros((48, 80, 3), dtype=np.uint8)
    result = CleanDetectionResult(candidates, frame.shape[:2], preview_frame=frame)
    paths = write_clean_artifacts(result, [candidates[1]], str(tmp_path))

    payload = json.loads(Path(paths["candidates"]).read_text(encoding="utf-8"))
    assert [(item["id"], item["selected"]) for item in payload["candidates"]] == [
        ("keep", False), ("remove", True),
    ]
    np.testing.assert_array_equal(cv2.imread(paths["editable_preview"]), frame)
    annotated = cv2.imread(paths["preview"])
    assert annotated is not None and annotated.shape == frame.shape
    assert annotated.any()
    assert not frame.any()


def test_dbnet_latches_manual_only_after_proven_high_level_miss(monkeypatch):
    detector = object.__new__(DBNetDetector)
    detector._adaptive = False
    detector._input_w = detector._input_h = 32
    high_level_model = object()
    detector._hl_model = high_level_model
    detector._manual_only = False
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    box = TextBox(
        points=np.array([[1, 1], [2, 1], [2, 2], [1, 2]], dtype=np.float32),
        confidence=0.9,
    )
    calls = {"hl": 0, "manual": 0}
    hl_results = iter([[box], [], [], []])
    manual_results = iter([[], [], [box], [box]])

    def high_level(_frame):
        calls["hl"] += 1
        return next(hl_results)

    def manual(_frame, **_kwargs):
        calls["manual"] += 1
        return next(manual_results)

    monkeypatch.setattr(detector, "_detect_hl", high_level)
    monkeypatch.setattr(detector, "_detect_manual", manual)

    assert detector.detect(frame) == [box]
    assert calls == {"hl": 1, "manual": 0}
    assert detector.detect(frame) == []
    assert detector.detect(frame) == []
    assert detector._manual_only is False
    assert detector.detect(frame) == [box]
    assert detector._manual_only is True
    assert detector._hl_model is high_level_model
    assert detector.detect(frame) == [box]
    assert calls == {"hl": 4, "manual": 4}


def test_clean_detection_classifies_text_targets(tmp_path, write_test_video):
    video = tmp_path / "input.mp4"
    write_test_video(video, width=320, height=180)

    class FakeDetector:
        def __init__(self):
            self.calls = 0

        def detect(self, frame):
            self.calls += 1
            boxes = [
                TextBox(
                    points=np.array([[30, 160], [290, 160], [290, 175], [30, 175]]),
                    confidence=0.9,
                    text="hello subtitle",
                ),
                TextBox(
                    points=np.array([[5, 5], [150, 5], [150, 20], [5, 20]]),
                    confidence=0.95,
                    text="2026-05-25 12:30:05",
                ),
                TextBox(
                    points=np.array([[250, 5], [315, 5], [315, 20], [250, 20]]),
                    confidence=0.8,
                    text="@brand",
                ),
            ]
            if self.calls < 3:
                boxes.append(TextBox(
                    points=np.array([[120, 75], [200, 75], [200, 95], [120, 95]]),
                    confidence=0.7,
                    text="Main St",
                ))
            return boxes

    result = detect_clean_candidates(str(video), detector=FakeDetector(), sample_count=3)
    types = {candidate.type for candidate in result.candidates}

    assert {"subtitle", "timestamp", "watermark", "scene_text"} <= types
    scene_text = next(candidate for candidate in result.candidates if candidate.type == "scene_text")
    assert scene_text.default_remove is False


def test_clean_timestamp_requires_recognized_text_content(tmp_path, write_test_video):
    video = tmp_path / "input.mp4"
    write_test_video(video)

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[2, 2], [44, 2], [44, 10], [2, 10]]),
                    confidence=0.95,
                )
            ]

    result = detect_clean_candidates(str(video), detector=FakeDetector(), sample_count=3)

    assert all(candidate.type != "timestamp" for candidate in result.candidates)
    assert select_clean_candidates(result.candidates, targets=["timestamp"]) == []


@pytest.mark.parametrize(
    ("bbox", "zone", "presence", "appearance", "expected"),
    [
        ((5, 5, 150, 20), "top-left", 1.0, 1.0, ("watermark", False)),
        ((170, 5, 315, 20), "top-right", 1.0, 1.0, ("logo", False)),
        ((5, 5, 150, 20), "top-left", 1.0, None, ("watermark", False)),
        ((5, 5, 150, 20), "top-left", 0.5, 1.0, ("subtitle", True)),
    ],
)
def test_top_text_semantics_use_persistence_and_side(
    bbox, zone, presence, appearance, expected
):
    target_type, _reason, default_remove = _classify_region(
        bbox, zone, [], 320, 180, presence_fraction=presence,
        appearance_stability=appearance,
    )

    assert (target_type, default_remove) == expected


@pytest.mark.parametrize(
    ("text_template", "expected"),
    [
        ("brand", ("watermark", False)),
        ("headline {index}", ("subtitle", True)),
    ],
)
def test_top_overlay_requires_stable_appearance(
    tmp_path, text_template, expected, write_test_video
):
    video = tmp_path / "input.mp4"

    def draw(frame, index):
        cv2.putText(
            frame, text_template.format(index=index),
            (20, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2,
        )

    write_test_video(video, width=320, height=180, frames=5, draw=draw)

    class TopSubtitleDetector:
        def detect(self, frame):
            return [TextBox(
                points=np.array([[15, 5], [260, 5], [260, 35], [15, 35]]),
                confidence=0.9,
            )]

    result = detect_clean_candidates(
        str(video), detector=TopSubtitleDetector(), sample_count=5,
    )

    candidate = result.candidates[0]
    assert (candidate.type, candidate.default_remove) == expected


def test_dbnet_rejects_weight_replaced_during_load(tmp_path, monkeypatch):
    weight = tmp_path / "detector.onnx"
    weight.write_bytes(b"first")

    def load(path):
        assert isinstance(path, np.ndarray)
        weight.write_bytes(b"second")
        return object()

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", load)

    with pytest.raises(RuntimeError, match="changed while it was being loaded"):
        DBNetDetector(str(weight))


def test_clean_candidate_selection_and_mask_merge():
    subtitle_mask = np.zeros((20, 30, 1), dtype=np.uint8)
    subtitle_mask[15:18, 2:28] = 1
    timestamp_mask = np.zeros((20, 30, 1), dtype=np.uint8)
    timestamp_mask[1:4, 1:8] = 1
    scene_mask = np.zeros((20, 30, 1), dtype=np.uint8)
    scene_mask[8:12, 10:18] = 1

    candidates = [
        CleanCandidate(
            id="c1", type="subtitle", label="bottom subtitle",
            bbox=(2, 15, 27, 17), confidence=0.9, frame_fraction=1.0,
            reason="wide bottom text", default_remove=True, mask=subtitle_mask,
        ),
        CleanCandidate(
            id="c2", type="timestamp", label="top timestamp",
            bbox=(1, 1, 7, 3), confidence=0.9, frame_fraction=1.0,
            reason="time-like text", default_remove=True, mask=timestamp_mask,
        ),
        CleanCandidate(
            id="c3", type="scene_text", label="center scene text",
            bbox=(10, 8, 17, 11), confidence=0.9, frame_fraction=1.0,
            reason="scene text", default_remove=False, mask=scene_mask,
        ),
    ]

    assert [c.id for c in select_clean_candidates(candidates)] == ["c1", "c2"]
    assert [c.id for c in select_clean_candidates(candidates, targets=["timestamp"])] == ["c2"]

    mask = mask_from_candidates(select_clean_candidates(candidates), (20, 30))
    assert mask[16, 5, 0] == 1
    assert mask[2, 2, 0] == 1
    assert mask[9, 12, 0] == 0


def test_clean_intent_selects_remove_target_and_keeps_scene_text():
    candidates = [
        CleanCandidate(
            id="c1", type="subtitle", label="bottom subtitle",
            bbox=(2, 15, 27, 17), confidence=0.9, frame_fraction=1.0,
            reason="wide bottom text", default_remove=True,
            text_samples=["中文字幕"],
        ),
        CleanCandidate(
            id="c2", type="scene_text", label="center scene text",
            bbox=(10, 8, 17, 11), confidence=0.9, frame_fraction=1.0,
            reason="scene text", default_remove=False,
            text_samples=["路牌"],
        ),
    ]

    selected = select_candidates_by_intent(candidates, "去掉底部中文字幕，保留路牌")

    assert [candidate.id for candidate in selected] == ["c1"]


def test_clean_intent_keep_only_removes_from_default_selection():
    candidates = [
        CleanCandidate(
            id="c1", type="subtitle", label="bottom subtitle",
            bbox=(2, 15, 27, 17), confidence=0.9, frame_fraction=1.0,
            reason="wide bottom text", default_remove=True,
        ),
        CleanCandidate(
            id="c2", type="watermark", label="top-right text watermark",
            bbox=(20, 1, 29, 4), confidence=0.9, frame_fraction=1.0,
            reason="watermark-like text", default_remove=True,
        ),
    ]

    selected = select_clean_candidates(candidates, intent="保留右上角水印")

    assert [candidate.id for candidate in selected] == ["c1"]


def test_stable_center_overlay_is_default_watermark_and_includes_icon(tmp_path, write_test_video):
    video = tmp_path / "input.mp4"

    def draw_overlay(frame, _i):
        cv2.polylines(
            frame,
            [np.array([[78, 91], [96, 78], [105, 99], [81, 106]], np.int32)],
            True,
            (220, 220, 220),
            2,
        )
        cv2.putText(
            frame, "AI", (114, 99), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (220, 220, 220), 2, cv2.LINE_AA,
        )

    write_test_video(video, width=256, height=192, frames=5, draw=draw_overlay)

    class TextOnlyDetector:
        def detect(self, frame):
            return [TextBox(
                points=np.array([[112, 78], [165, 78], [165, 99], [112, 99]]),
                confidence=0.9,
            )]

    result = detect_clean_candidates(
        str(video), detector=TextOnlyDetector(), sample_count=5,
    )
    candidate = result.candidates[0]

    assert candidate.type == "watermark"
    assert candidate.default_remove is True
    assert select_clean_candidates(result.candidates) == [candidate]
    # The DBNet polygon starts at x=112 and its normal dilation at x=98;
    # pixels left of that prove the adjacent non-text icon expanded the mask.
    assert candidate.mask[76:108, 76:98].sum() > 0
    mask_ys, mask_xs = np.where(candidate.mask[:, :, 0] > 0)
    assert candidate.bbox == (
        int(mask_xs.min()), int(mask_ys.min()),
        int(mask_xs.max()), int(mask_ys.max()),
    )


def test_persistent_center_title_without_adjacent_graphic_stays_scene_text(tmp_path, write_test_video):
    video = tmp_path / "input.mp4"

    def draw_title(frame, _i):
        cv2.putText(
            frame, "TITLE", (40, 53), cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (220, 220, 220), 1, cv2.LINE_AA,
        )

    write_test_video(
        video, width=128, height=96, frames=5, draw=draw_title,
    )

    class PersistentTitleDetector:
        def detect(self, frame):
            return [TextBox(
                points=np.array([[44, 39], [84, 39], [84, 55], [44, 55]]),
                confidence=0.9,
            )]

    result = detect_clean_candidates(
        str(video), detector=PersistentTitleDetector(), sample_count=5,
    )
    candidate = result.candidates[0]

    assert candidate.presence_frames == [0, 1, 2, 3, 4]
    assert candidate.type == "scene_text"
    assert candidate.default_remove is False
    assert select_clean_candidates(result.candidates) == []

    targeted = detect_clean_candidates(
        str(video), detector=PersistentTitleDetector(), sample_count=5,
        include_translucent_watermark=True,
    )
    assert any(item.type == "watermark" for item in targeted.candidates)


def test_local_agent_selector_returns_valid_ids(monkeypatch):
    candidate = CleanCandidate(
        id="c1", type="subtitle", label="bottom subtitle",
        bbox=(2, 15, 27, 17), confidence=0.9, frame_fraction=1.0,
        reason="wide bottom text", default_remove=True,
    )

    class Result:
        returncode = 0
        stdout = '{"remove":["c1"]}'

    monkeypatch.setattr(agent_module.shutil, "which", lambda command: command)
    monkeypatch.setattr(agent_module.subprocess, "run", lambda *args, **kwargs: Result())

    assert agent_module.select_with_agent("codex", [candidate], "去掉字幕") == ["c1"]


def test_local_agent_selector_rejects_invalid_ids(monkeypatch):
    candidate = CleanCandidate(
        id="c1", type="subtitle", label="bottom subtitle",
        bbox=(2, 15, 27, 17), confidence=0.9, frame_fraction=1.0,
        reason="wide bottom text", default_remove=True,
    )

    class Result:
        returncode = 0
        stdout = '{"remove":["c9"]}'

    monkeypatch.setattr(agent_module.shutil, "which", lambda command: command)
    monkeypatch.setattr(agent_module.subprocess, "run", lambda *args, **kwargs: Result())

    assert agent_module.select_with_agent("codex", [candidate], "去掉字幕") is None


def test_iou_bbox_overlap_and_disjoint():
    assert _iou_bbox((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert _iou_bbox((0, 0, 5, 5), (5, 5, 10, 10)) == pytest.approx(0.0, abs=0.05)
    assert 0 < _iou_bbox((0, 0, 8, 8), (4, 4, 12, 12)) < 1


def test_band_fallback_catches_missed_bottom_subtitle(tmp_path, write_test_video):
    video = tmp_path / "input.mp4"
    write_test_video(video)

    class BandOnlyDetector:
        """Returns text only on short (cropped) frames, simulating DBNet miss."""

        def detect(self, frame):
            h = frame.shape[0]
            if h < 50:
                w = frame.shape[1]
                return [
                    TextBox(
                        points=np.array([[2, h - 10], [w - 2, h - 10],
                                         [w - 2, h - 2], [2, h - 2]]),
                        confidence=0.9,
                        text="hidden subtitle",
                    )
                ]
            return []

    # Without fallback: no candidates (main detection sees nothing)
    result_off = detect_clean_candidates(
        str(video), detector=BandOnlyDetector(), sample_count=3, subtitle_fallback="off",
    )
    assert len(result_off.candidates) == 0

    # With light fallback: should find the hidden subtitle
    result_light = detect_clean_candidates(
        str(video), detector=BandOnlyDetector(), sample_count=3, subtitle_fallback="light",
    )
    types = {c.type for c in result_light.candidates}
    assert "subtitle" in types
    assert any("band fallback" in c.reason for c in result_light.candidates)


def test_band_fallback_deduplicates_against_main_detection(tmp_path, write_test_video):
    video = tmp_path / "input.mp4"
    write_test_video(video)

    class AlwaysDetectBottom:
        """Returns the same bottom text on both full frame and crop."""

        def detect(self, frame):
            h, w = frame.shape[:2]
            return [
                TextBox(
                    points=np.array([[2, h - 10], [w - 2, h - 10],
                                     [w - 2, h - 2], [2, h - 2]]),
                    confidence=0.9,
                    text="subtitle",
                )
            ]

    # Main detection already finds it; fallback should not duplicate
    result = detect_clean_candidates(
        str(video), detector=AlwaysDetectBottom(), sample_count=3, subtitle_fallback="light",
    )
    # Should have exactly one candidate (from main detection), no fallback duplicate
    assert len(result.candidates) == 1
    assert result.candidates[0].id.startswith("c")


def test_resolve_detect_params_maps_modes():
    fast = resolve_detect_params("fast")
    assert fast["sample_count"] == 24
    assert fast["consistency"] == 0.50
    assert fast["subtitle_fallback"] == "off"

    balanced = resolve_detect_params("balanced")
    assert balanced["sample_count"] == 50
    assert balanced["consistency"] == 0.40
    assert balanced["subtitle_fallback"] == "light"

    sensitive = resolve_detect_params("sensitive")
    assert sensitive["sample_count"] == 80
    assert sensitive["consistency"] == 0.30
    assert sensitive["subtitle_fallback"] == "force"


def test_resolve_detect_params_subtitle_override():
    """When has_subtitle_target is True, subtitle_fallback upgrades to force."""
    fast = resolve_detect_params("fast", has_subtitle_target=True)
    assert fast["subtitle_fallback"] == "force"

    balanced = resolve_detect_params("balanced", has_subtitle_target=True)
    assert balanced["subtitle_fallback"] == "force"


def test_resolve_detect_params_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown detect mode"):
        resolve_detect_params("turbo")


def test_detect_mode_fast_uses_fewer_samples(tmp_path, monkeypatch, write_test_video):
    """Fast mode should call detect_clean_candidates with sample_count=24."""
    video = tmp_path / "input.mp4"
    write_test_video(video)

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[10, 52], [86, 52], [86, 60], [10, 60]]),
                    confidence=0.9,
                    text="test subtitle",
                )
            ]

    captured = {}
    original_detect = detect_clean_candidates

    def spy_detect(*args, **kwargs):
        captured.update(kwargs)
        return original_detect(*args, **kwargs)

    monkeypatch.setattr("videowipe.detection.candidates.detect_clean_candidates", spy_detect)
    monkeypatch.setattr(WipeEngine, "_ensure_model", lambda self: None)

    engine = WipeEngine(task="clean", detector=FakeDetector(), detect_mode="fast")
    try:
        engine.process(video=str(video), output=str(tmp_path / "result"), preview=True)
    finally:
        engine.cleanup()

    assert captured["sample_count"] == 24
    assert captured["consistency"] == 0.50


def test_detect_mode_sensitive_uses_more_samples(tmp_path, monkeypatch, write_test_video):
    """Sensitive mode should call detect_clean_candidates with sample_count=80."""
    video = tmp_path / "input.mp4"
    write_test_video(video)

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[10, 52], [86, 52], [86, 60], [10, 60]]),
                    confidence=0.9,
                    text="test subtitle",
                )
            ]

    captured = {}
    original_detect = detect_clean_candidates

    def spy_detect(*args, **kwargs):
        captured.update(kwargs)
        return original_detect(*args, **kwargs)

    monkeypatch.setattr("videowipe.detection.candidates.detect_clean_candidates", spy_detect)
    monkeypatch.setattr(WipeEngine, "_ensure_model", lambda self: None)

    engine = WipeEngine(task="clean", detector=FakeDetector(), detect_mode="sensitive")
    try:
        engine.process(video=str(video), output=str(tmp_path / "result"), preview=True)
    finally:
        engine.cleanup()

    assert captured["sample_count"] == 80
    assert captured["consistency"] == 0.30


def test_ocr_off_builds_no_recognizer():
    """ocr='off' should always return None recognizer."""
    assert build_recognizer("off") is None


def test_ocr_auto_degrades_gracefully(monkeypatch):
    """ocr='auto' returns None when rapidocr is not installed."""
    import sys
    # Remove ocr module if present to force re-import path
    monkeypatch.setitem(sys.modules, "videowipe.ocr", None)
    # The from import in build_recognizer will hit videowipe.ocr which is None,
    # causing ImportError. Auto mode should catch and return None.
    result = build_recognizer("auto")
    assert result is None


def test_ocr_rapidocr_raises_when_missing(monkeypatch):
    """ocr='rapidocr' should raise RuntimeError when rapidocr is not installed."""
    import sys
    monkeypatch.setitem(sys.modules, "videowipe.ocr", None)
    with pytest.raises(RuntimeError, match="rapidocr-onnxruntime"):
        build_recognizer("rapidocr")


def test_recognizer_fills_text_samples(tmp_path, write_test_video):
    """A fake recognizer should populate text_samples on candidates."""
    video = tmp_path / "input.mp4"
    write_test_video(video, width=96, height=64)

    def fake_recognizer(crop):
        return "recognized text"

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[10, 52], [86, 52], [86, 60], [10, 60]]),
                    confidence=0.9,
                    text="",
                )
            ]

    result = detect_clean_candidates(
        str(video),
        detector=FakeDetector(),
        sample_count=3,
        recognizer=fake_recognizer,
    )

    assert len(result.candidates) >= 1
    candidate = result.candidates[0]
    assert "recognized text" in candidate.text_samples


def test_recognizer_skipped_when_text_already_present(tmp_path, write_test_video):
    """When box.text is set, recognizer should not be called."""
    video = tmp_path / "input.mp4"
    write_test_video(video, width=96, height=64)
    call_count = 0

    def counting_recognizer(crop):
        nonlocal call_count
        call_count += 1
        return "ocr result"

    class FakeDetector:
        def detect(self, frame):
            return [
                TextBox(
                    points=np.array([[10, 52], [86, 52], [86, 60], [10, 60]]),
                    confidence=0.9,
                    text="already has text",
                )
            ]

    result = detect_clean_candidates(
        str(video),
        detector=FakeDetector(),
        sample_count=3,
        recognizer=counting_recognizer,
    )

    assert call_count == 0
    assert result.candidates[0].text_samples == ["already has text"]


def test_mask_from_candidates_feather_radius_produces_continuous_alpha():
    """feather_radius > 0 yields a float32 mask with values in [0, 1],
    not the legacy binary uint8 {0, 1}. The bbox interior stays at 1.0;
    the seam outside the bbox contains intermediate values from the
    Gaussian falloff."""
    candidates = [
        CleanCandidate(
            id="c1", type="subtitle", label="bottom subtitle",
            bbox=(5, 15, 25, 18), confidence=0.9, frame_fraction=1.0,
            reason="subtitle band", default_remove=True,
        ),
    ]
    mask = mask_from_candidates(candidates, (20, 30), feather_radius=3)
    # Continuous alpha: float32, contains values strictly between 0 and 1
    assert mask.dtype == np.float32
    assert 0.0 < mask.max() <= 1.0
    # The bbox GEOMETRIC CENTER stays fully opaque (far enough from the
    # Gaussian-blurred edge). bbox y in [15,18], x in [5,25] → center (16, 15).
    # Gaussian blur erodes edges inward, so use a point at least one radius
    # away from every bbox edge: y=16 (1px from top edge 15) is too close;
    # pick the middle of the bbox interior instead.
    assert mask[16, 14, 0] == 1.0 or mask[16, 16, 0] == 1.0, (
        f"bbox interior should stay opaque; got center={mask[16, 14, 0]}"
    )
    # Somewhere outside the bbox there is a soft falloff value in (0, 1)
    flat = mask[:, :, 0]
    soft_pixels = flat[(flat > 0.0) & (flat < 1.0)]
    assert soft_pixels.size > 0


def test_mask_from_candidates_feather_radius_zero_keeps_binary_uint8():
    """feather_radius == 0 keeps the legacy binary uint8 {0, 1} output so
    the eval IoU path continues to compare against binary ground-truth."""
    candidates = [
        CleanCandidate(
            id="c1", type="subtitle", label="bottom subtitle",
            bbox=(5, 15, 25, 18), confidence=0.9, frame_fraction=1.0,
            reason="subtitle band", default_remove=True,
        ),
    ]
    mask = mask_from_candidates(candidates, (20, 30), feather_radius=0)
    assert mask.dtype == np.uint8
    assert mask[16, 15, 0] == 1
    # No intermediate values when feathering is disabled
    flat = mask[:, :, 0]
    soft_pixels = flat[(flat > 0) & (flat < 1)]
    assert soft_pixels.size == 0


def test_mask_from_candidates_feathers_candidate_with_premask():
    """Regression: when a candidate carries a precomputed binary ``mask``
    (as the clean-task detector emits for every candidate), feather_radius > 0
    must still soften the merged mask's outer boundary. The first A0
    implementation only feathered bbox-only candidates and was a no-op here,
    so feather=0 and feather=4 produced byte-identical output. This test pins
    the fix: feathering happens on the final merged mask, not per-candidate.
    """
    h, w = 20, 30
    # Candidate with a full-image binary mask (the real-world detector shape):
    # a solid block at rows 15-18, cols 5-25.
    premask = np.zeros((h, w, 1), dtype=np.uint8)
    premask[15:19, 5:26, 0] = 1
    candidate = CleanCandidate(
        id="c1", type="subtitle", label="bottom subtitle",
        bbox=(5, 15, 25, 18), confidence=0.9, frame_fraction=1.0,
        reason="subtitle band", default_remove=True,
        mask=premask,
    )
    hard = mask_from_candidates([candidate], (h, w), feather_radius=0)
    soft = mask_from_candidates([candidate], (h, w), feather_radius=4)

    # Hard path: binary uint8
    assert hard.dtype == np.uint8
    assert hard[16, 15, 0] == 1

    # Soft path: float32 with intermediate values OUTSIDE the original block,
    # and the interior pinned back to 1.0.
    assert soft.dtype == np.float32
    assert soft[16, 15, 0] == 1.0  # interior unchanged
    flat = soft[:, :, 0]
    soft_pixels = flat[(flat > 0.0) & (flat < 1.0)]
    assert soft_pixels.size > 0, (
        "feather_radius>0 must soften the merged mask boundary even when "
        "the candidate carries a precomputed mask"
    )
    # The hard mask is pure binary {0,1}; the soft mask has intermediate
    # values. They cannot be equal as arrays.
    assert not np.array_equal(soft, hard.astype(np.float32))
