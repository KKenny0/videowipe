import inspect
import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from videowipe import cli
from videowipe.cli import _build_parser
from videowipe.engine import WipeEngine, remove_text
from videowipe.inpainters import get_registry
from videowipe.inpainters.base import InpaintJob
from videowipe.plan import (
    JSON_FILENAME,
    build_wipe_plan,
    compute_source,
    save_wipe_plan,
)


def test_cli_exposes_detext_and_clean_commands():
    parser = _build_parser()

    assert parser.parse_args(["detext", "-v", "input.mp4"]).command == "detext"
    clean = parser.parse_args(["clean", "input.mp4", "--target", "watermark"])
    assert clean.command == "clean"
    assert clean.video == "input.mp4"
    assert clean.target == ["watermark"]
    intent = parser.parse_args(
        ["clean", "input.mp4", "--intent", "去掉底部字幕，保留路牌", "--agent", "codex"]
    )
    assert intent.intent == "去掉底部字幕，保留路牌"
    assert intent.agent == "codex"
    region = parser.parse_args(["clean", "input.mp4", "--region", "top-right"])
    assert region.region == ["top-right"]
    with pytest.raises(SystemExit):
        parser.parse_args(["delogo", "-v", "input.mp4", "-m", "mask.png"])


def test_cli_exposes_serve_command():
    parser = _build_parser()
    args = parser.parse_args(["serve", "--port", "9000"])

    assert args.command == "serve"
    assert args.host == "127.0.0.1"
    assert args.port == 9000


def test_gap_defaults_are_25_and_explicit_cli_value_reaches_engine(monkeypatch):
    parser = _build_parser()
    assert parser.parse_args(["detext", "-v", "input.mp4"]).gap == 25
    assert parser.parse_args(["clean", "input.mp4"]).gap == 25
    assert parser.parse_args(["clean", "input.mp4", "--gap", "17"]).gap == 17

    default_engine = WipeEngine()
    explicit_engine = WipeEngine(gap=17)
    try:
        assert default_engine._gap == 25
        assert explicit_engine._gap == 17
    finally:
        default_engine.cleanup()
        explicit_engine.cleanup()

    assert inspect.signature(remove_text).parameters["gap"].default == 25
    assert inspect.signature(WipeEngine).parameters["gap"].default == 25
    assert InpaintJob.__dataclass_fields__["gap"].default == 25

    captured = {}

    class RecordingEngine:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def process(self, **kwargs):
            pass

        def cleanup(self):
            pass

    monkeypatch.setattr(cli, "WipeEngine", RecordingEngine)
    monkeypatch.setattr(
        sys, "argv", ["videowipe", "clean", "input.mp4", "--gap", "17"]
    )
    cli.main()
    assert captured["gap"] == 17


def _plan_candidate(cid, frame_shape, default_remove=True):
    """Duck-typed candidate with a precise mask, for build_wipe_plan."""
    h, w = frame_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[50:60, 8:88] = 1
    return SimpleNamespace(
        id=cid,
        type="subtitle",
        label=f"{cid} subtitle",
        bbox=(8, 50, 88, 60),
        confidence=0.9,
        default_remove=default_remove,
        mask=mask,
        presence_frames=[],  # full-video segment; CLI test does not need temporal math
    )


def _save_two_track_plan(video_path, plan_dir):
    """Build + save a real WipePlan bound to *video_path* (c1 remove, c2 keep)."""
    cap = cv2.VideoCapture(str(video_path))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    cap.release()
    source = compute_source(str(video_path))
    plan = build_wipe_plan(
        [
            _plan_candidate("c1", (h, w), default_remove=True),
            _plan_candidate("c2", (h, w), default_remove=False),
        ],
        sample_indices=[0, 2, 4, 6],
        n_valid=4,
        source=source,
        frame_shape=(h, w),
    )
    plan_dir.mkdir(parents=True, exist_ok=True)
    save_wipe_plan(plan, str(plan_dir))
    return plan_dir / JSON_FILENAME


def test_cli_clean_exposes_plan_mutually_exclusive_with_mask():
    parser = _build_parser()
    args = parser.parse_args(["clean", "input.mp4", "--plan", "wipe_plan.json"])
    assert args.plan == "wipe_plan.json"
    # --mask and --plan cannot be combined; argparse rejects before the engine.
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["clean", "input.mp4", "--mask", "m.png", "--plan", "p.json"]
        )


def test_cli_clean_plan_round_trip_executes_and_rejects_mismatch(monkeypatch, tmp_path, write_test_video, fake_inpainter_class):
    monkeypatch.setattr(get_registry(), "create", lambda name: fake_inpainter_class())
    monkeypatch.setattr(fake_inpainter_class, "load", lambda self, weight, device: None, raising=False)
    monkeypatch.setattr("videowipe.engine._module_available", lambda name: True)
    monkeypatch.setattr("videowipe.engine.ensure_weight", lambda name: "fake.pth")
    monkeypatch.setattr("videowipe.engine.ensure_onnx_weights", lambda name: "fake")

    def run_cli(*argv):
        monkeypatch.setattr(sys, "argv", ["videowipe", *argv])
        cli.main()

    video = tmp_path / "input.mp4"
    write_test_video(video)
    plan_path = _save_two_track_plan(video, tmp_path / "plan")

    # Execute the generated plan unchanged.
    out = tmp_path / "run"
    run_cli("clean", str(video), "--plan", str(plan_path), "-o", str(out))
    assert (out / "output_clean.mp4").exists()

    # Execute a modified plan: swap the two tracks' actions in the JSON. The
    # NPZ (and its sha) is untouched, so load_wipe_plan still validates; the
    # newly-remove track's precise mask is already in the NPZ.
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    original = {t["id"]: t["action"] for t in data["tracks"]}
    for track in data["tracks"]:
        track["action"] = "keep" if track["id"] == "c1" else "remove"
    plan_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    out2 = tmp_path / "run2"
    run_cli("clean", str(video), "--plan", str(plan_path), "-o", str(out2))
    assert (out2 / "output_clean.mp4").exists()
    assert original["c1"] == "remove"  # confirm the edit actually flipped it

    # Source mismatch: the plan is bound to `video`; running it against a
    # different video is rejected before any model loads.
    other = tmp_path / "other.mp4"
    write_test_video(other, width=128)
    with pytest.raises(SystemExit):
        run_cli("clean", str(other), "--plan", str(plan_path),
                "-o", str(tmp_path / "run3"))


def test_cli_translates_errors_to_stderr(monkeypatch, capsys):
    class FailingEngine:
        def __init__(self, **kwargs):
            pass

        def process(self, **kwargs):
            raise ValueError("bad input")

        def cleanup(self):
            pass

    monkeypatch.setattr(cli, "WipeEngine", FailingEngine)
    monkeypatch.setattr(
        "sys.argv", ["videowipe", "detext", "-v", "input.mp4"]
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    assert "videowipe: bad input" in capsys.readouterr().err


def test_cli_detect_mode_choices():
    parser = _build_parser()

    # Valid modes
    for mode in ("fast", "balanced", "sensitive"):
        args = parser.parse_args(["clean", "input.mp4", "--detect-mode", mode])
        assert args.detect_mode == mode

    # Default is balanced
    args = parser.parse_args(["clean", "input.mp4"])
    assert args.detect_mode == "balanced"

    # Invalid mode rejected
    with pytest.raises(SystemExit):
        parser.parse_args(["clean", "input.mp4", "--detect-mode", "turbo"])


def test_cli_ocr_choices():
    parser = _build_parser()

    for mode in ("auto", "off", "rapidocr"):
        args = parser.parse_args(["clean", "input.mp4", "--ocr", mode])
        assert args.ocr == mode

    # Default is auto
    args = parser.parse_args(["clean", "input.mp4"])
    assert args.ocr == "auto"
