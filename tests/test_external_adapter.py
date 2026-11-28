import json
import os
import sys

import cv2
import numpy as np
import pytest

import videowipe
from videowipe.engine import WipeEngine
from videowipe.external import ExternalInpainter, ExternalModelError, run_external


def _fake_external_cmd():
    """Return a cross-platform command that copies arg1 to arg3 (video -> output_dir)."""
    return (
        f'{sys.executable} -c "import shutil,sys;'
        f'shutil.copy(sys.argv[1],sys.argv[3])"'
    )


def test_run_external_success(tmp_path, write_test_video):
    """Fake command copies input video to output dir; adapter discovers it."""
    video = tmp_path / "input.mp4"
    write_test_video(video)
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    mask = tmp_path / "mask.png"
    cv2.imwrite(str(mask), np.zeros((64, 96), dtype=np.uint8))

    result = run_external(_fake_external_cmd(), str(video), str(mask), str(output_dir))
    assert os.path.exists(result)
    assert result.startswith(str(output_dir))


def test_run_external_nonzero_exit(tmp_path):
    """Non-zero exit raises ExternalModelError with stderr."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    # list-form invocation cannot run shell builtins like `exit`; use a real
    # executable that exits non-zero.
    fail_cmd = f'{sys.executable} -c "import sys; sys.exit(1)"'

    with pytest.raises(ExternalModelError, match="exited with code"):
        run_external(fail_cmd, "video.mp4", "mask.png", str(output_dir))


def test_run_external_invokes_subprocess_without_shell(monkeypatch, tmp_path):
    """Injection fix: the command runs as an argv list with shell disabled, so
    shell metacharacters are never interpreted and paths stay verbatim."""
    captured = {}

    class _OK:
        returncode = 0
        stdout = ""
        stderr = ""

    def spy(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["shell"] = kwargs.get("shell", False)
        out_dir = cmd[-1]
        os.makedirs(out_dir, exist_ok=True)
        # run_external only checks the file extension; create a placeholder.
        with open(os.path.join(out_dir, "out.mp4"), "wb"):
            pass
        return _OK()

    monkeypatch.setattr("videowipe.external.subprocess.run", spy)
    run_external(
        "python propainter.py --fp16",
        "my video.mp4",        # space in name
        "m; rm -rf x.png",     # shell metacharacters
        str(tmp_path / "out"),
    )

    assert captured["shell"] is False
    assert isinstance(captured["cmd"], list)
    # Command split by shlex; paths appended verbatim as single argv entries.
    assert captured["cmd"][:3] == ["python", "propainter.py", "--fp16"]
    assert captured["cmd"][-3:] == [
        "my video.mp4", "m; rm -rf x.png", str(tmp_path / "out"),
    ]


def test_run_external_missing_command(tmp_path):
    """A command whose executable does not exist raises ExternalModelError."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    with pytest.raises(ExternalModelError, match="not found"):
        run_external(
            "nonexistent-binary-xyz-12345", "v.mp4", "m.png", str(output_dir)
        )


def test_run_external_no_output(tmp_path):
    """Command succeeds but produces no video file raises ExternalModelError."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    # Python no-op that exits 0 but writes nothing
    noop = f'{sys.executable} -c "pass"'

    with pytest.raises(ExternalModelError, match="no output video"):
        run_external(noop, "video.mp4", "mask.png", str(output_dir))


def test_engine_external_command_skips_model_loading(tmp_path, monkeypatch, write_test_video):
    """Engine with external_command set never calls _ensure_model."""
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"
    write_test_video(video)

    mask = tmp_path / "mask.png"
    mask_arr = np.zeros((64, 96), dtype=np.uint8)
    mask_arr[50:60, 10:86] = 255
    cv2.imwrite(str(mask), mask_arr)

    def fail_model_load(self):
        raise AssertionError("external mode should not load model")

    monkeypatch.setattr(WipeEngine, "_ensure_model", fail_model_load)

    engine = WipeEngine(task="detext", external_command=_fake_external_cmd())
    try:
        out_path = engine.process(
            video=str(video), mask=str(mask), output=str(output)
        )
    finally:
        engine.cleanup()

    assert os.path.exists(out_path)
    assert out_path.startswith(str(output))


def test_engine_external_command_benchmark_json(tmp_path, monkeypatch, write_test_video):
    """benchmark.json has model_type: external and external_s timing."""
    video = tmp_path / "input.mp4"
    output = tmp_path / "result"
    write_test_video(video)

    mask = tmp_path / "mask.png"
    mask_arr = np.zeros((64, 96), dtype=np.uint8)
    mask_arr[50:60, 10:86] = 255
    cv2.imwrite(str(mask), mask_arr)

    engine = WipeEngine(task="detext", external_command=_fake_external_cmd())
    try:
        engine.process(video=str(video), mask=str(mask), output=str(output))
    finally:
        engine.cleanup()

    bm_path = output / "benchmark.json"
    assert bm_path.exists()
    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    assert bm["model_type"] == "external"
    assert bm["backend"] == "external"
    assert "external_s" in bm["timing"]
    assert bm["error"] is None


def test_external_inpainter_requires_nonempty_command():
    """ExternalInpainter rejects an empty command string."""
    with pytest.raises(ValueError, match="non-empty command"):
        ExternalInpainter(command="")


def test_external_inpainter_requires_mask_path():
    """ExternalInpainter.inpaint raises if job.mask_path is missing."""
    from videowipe.inpainters.base import InpaintJob

    inpainter = ExternalInpainter(command="echo noop")
    job = InpaintJob(
        video_path="v.mp4",
        mask=np.zeros((4, 4, 1), dtype=np.uint8),
        output_dir=".",
        fps=0.0,
        frame_count=0,
        width=0,
        height=0,
    )
    with pytest.raises(ValueError, match="mask_path"):
        inpainter.inpaint(job)


def test_file_based_backend_rejects_temporal_plan(tmp_path, write_test_video):
    """A temporal WipePlan cannot be flattened to a static PNG for file backends."""
    from types import SimpleNamespace

    from videowipe.plan import build_wipe_plan, compute_source

    video = tmp_path / "input.mp4"
    write_test_video(video, width=96, height=64, frames=30)
    src = compute_source(str(video))
    H, W = src.height, src.width
    band = np.zeros((H, W), dtype=np.uint8)
    band[50:60, 10:86] = 1
    cand = SimpleNamespace(
        id="c1", type="subtitle", label="sub", bbox=(10, 50, 86, 60),
        confidence=0.9, default_remove=True, mask=band, presence_frames=[0, 10],
    )
    plan = build_wipe_plan(
        [cand], sample_indices=[0, 10, 20], n_valid=3, source=src, frame_shape=(H, W),
    )
    from videowipe.plan import is_temporal
    assert is_temporal(plan)

    engine = WipeEngine(task="clean", external_command="echo")
    try:
        with pytest.raises(videowipe.InvalidInputError, match="temporal WipePlan"):
            engine.process(
                video=str(video), output=str(tmp_path / "out"), plan=plan,
            )
    finally:
        engine.cleanup()
