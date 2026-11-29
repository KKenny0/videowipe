import cv2
import numpy as np
import pytest

from videowipe.external import ExternalInpainter
from videowipe.inpainters import STTNInpainter, get_registry
from videowipe.inpainters.base import InpaintJob


def test_registry_exposes_sttn():
    """The built-in STTN inpainter is registered under the name 'sttn'."""
    registry = get_registry()
    assert "sttn" in registry.names()
    inpainter = registry.create("sttn")
    assert isinstance(inpainter, STTNInpainter)
    assert inpainter.name == "sttn"


def test_registry_rejects_unknown_model():
    """Creating an unregistered model name raises a clear ValueError."""
    with pytest.raises(ValueError, match="Unknown inpainter"):
        get_registry().create("nonexistent-model")


def test_registry_exposes_external():
    """The external inpainter is registered under 'external'."""
    registry = get_registry()
    assert "external" in registry.names()
    inpainter = registry.create("external", command="echo noop")
    assert isinstance(inpainter, ExternalInpainter)
    assert inpainter.name == "external"
    assert inpainter.command == "echo noop"


def test_registry_exposes_propainter():
    """ProPainter is registered as an ExternalInpainter named 'propainter'."""
    registry = get_registry()
    assert "propainter" in registry.names()
    inpainter = registry.create("propainter", propainter_dir="/some/path")
    assert isinstance(inpainter, ExternalInpainter)
    assert inpainter.name == "propainter"  # overridden by the factory
    assert "-m videowipe.propainter_wipe" in inpainter.command
    assert "--propainter-dir /some/path" in inpainter.command


def test_propainter_factory_omits_dir_flag_when_unset():
    """Without propainter_dir, the command has no --propainter-dir flag."""
    inpainter = get_registry().create("propainter")
    assert isinstance(inpainter, ExternalInpainter)
    assert inpainter.name == "propainter"
    assert "--propainter-dir" not in inpainter.command
    assert "-m videowipe.propainter_wipe" in inpainter.command


def test_propainter_factory_preserves_directory_with_spaces(tmp_path):
    from videowipe._infra import split_command

    propainter_dir = tmp_path / "Pro Painter"
    inpainter = get_registry().create(
        "propainter", propainter_dir=str(propainter_dir)
    )
    argv = split_command(inpainter.command)

    assert argv[-2:] == ["--propainter-dir", str(propainter_dir)]


def test_inpaint_job_defaults_to_static_mask():
    job = InpaintJob(
        video_path="v.mp4",
        mask=np.zeros((4, 4, 1), dtype=np.uint8),
        output_dir=".",
        fps=0.0,
        frame_count=0,
        width=0,
        height=0,
    )
    assert job.feather_radius == 0
    assert job.frame_mask is None
    assert job.progress is None


def _ffmpeg_available() -> bool:
    import shutil
    return shutil.which("ffmpeg") is not None


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg not on PATH")
def test_sttn_inpaint_preserves_audio_and_reports_progress(tmp_path, monkeypatch, write_test_video):
    """End-to-end A0 verification of the three "finished feel" fixes against
    a real ffmpeg:

    1. The ffmpeg command built by STTNInpainter maps the original video's
       audio stream (``-map 1:a?`` and ``-c:a aac``).
    2. The ``job.progress`` callback is invoked at least once during the
       segment loop.
    3. The soft-alpha blend does not raise on a float32 mask.

    A fake backend returns zero-filled predicted frames so the real STTN
    segment loop and ffmpeg pipe are exercised without loading model weights.
    """
    from videowipe.inpainters.sttn import STTNInpainter

    # Build a tiny test video WITH an audio track so the -map 1:a? path has
    # a real stream to attach. 96x64, 8 frames, silent aac track.
    video = tmp_path / "input.mp4"
    write_test_video(
        video, width=96, height=64, frames=8,
        draw=lambda frame, i: frame.__setitem__(
            (slice(50, 60), slice(10, 86)), 200),
    )
    # Re-encode with a silent audio track so ffprobe can find a stream.
    import subprocess as _sp
    audio_video = tmp_path / "input_audio.mp4"
    _sp.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-i", str(video),
         "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
         "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest",
         str(audio_video)],
        check=True,
    )

    # Fake backend: real preprocess, no-op model, zero prediction frames.
    class _FakeBackend:
        __name__ = "FakeBackend"

        def preprocess(self, frames):
            from videowipe.backends import InpaintBackend
            return InpaintBackend.preprocess(self, frames)

        def encode(self, tensor):
            return np.zeros((tensor.shape[0], 1, 1, 1), dtype=np.float32)

        def transform(self, feats):
            return feats

        def decode(self, feats):
            t = feats.shape[0]
            return np.zeros((t, 120, 640, 3), dtype=np.uint8)

        def cleanup(self):
            pass

    inpainter = STTNInpainter()
    inpainter.backend = _FakeBackend()

    captured_cmds = []
    real_popen = _sp.Popen

    def _spy_popen(cmd, *args, **kwargs):
        captured_cmds.append(list(cmd))
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr("videowipe.inpainters.sttn.subprocess.Popen", _spy_popen)

    progress_calls = []

    def _progress(done, total):
        progress_calls.append((done, total))

    reader = cv2.VideoCapture(str(audio_video))
    try:
        mask = np.zeros((64, 96, 1), dtype=np.float32)
        mask[50:60, 10:86, 0] = 1.0
        job = InpaintJob(
            video_path=str(audio_video),
            mask=mask,
            output_dir=str(tmp_path),
            fps=4.0,
            frame_count=8,
            width=96,
            height=64,
            reader=reader,
            progress=_progress,
            gap=8,
        )
        outcome = inpainter.inpaint(job)
    finally:
        reader.release()
        inpainter.cleanup()

    # 1. ffmpeg command mapped the original audio stream
    assert captured_cmds, "ffmpeg was not invoked"
    flat_args = [a for cmd in captured_cmds for a in cmd]
    assert "-map" in flat_args and "1:a?" in flat_args
    assert "-c:a" in flat_args and "aac" in flat_args

    # 2. progress callback fired at least once, final call frames_done == total
    assert progress_calls, "progress callback was never invoked"
    assert progress_calls[-1][0] == 8
    assert progress_calls[-1][1] == 8

    # 3. Output mp4 contains an audio stream
    probe = _sp.run(
        ["ffmpeg", "-i", outcome.output_path, "-hide_banner"],
        capture_output=True, text=True, check=False,
    )
    diagnostic = probe.stderr + probe.stdout
    assert "Audio:" in diagnostic, (
        f"output has no audio stream\n{diagnostic}"
    )


def test_get_inpaint_mode_uses_an_unprocessed_frontier():
    from videowipe.inpainters.sttn import get_inpaint_mode

    height, split_h = 1080, 360
    mask = np.zeros((height, 16), dtype=np.uint8)
    mask[355:375] = 1
    mask[715:735] = 1

    modes = get_inpaint_mode(height, split_h, mask)

    assert modes == [(720, 1080), (360, 720), (0, 360)]
    active_rows = np.flatnonzero(mask.any(axis=1))
    assert all(any(start <= row < end for start, end in modes) for row in active_rows)
    assert all(end - start == split_h for start, end in modes)
    assert all(
        max(0, min(first_end, second_end) - max(first_start, second_start)) < split_h // 4
        for first_start, first_end in modes
        for second_start, second_end in modes
        if (first_start, first_end) != (second_start, second_end)
    )


def test_get_inpaint_mode_shifts_only_when_top_edge_is_clear():
    from videowipe.inpainters.sttn import get_inpaint_mode

    mask = np.zeros((1080, 16), dtype=np.uint8)
    mask[715:735] = 1

    assert get_inpaint_mode(1080, 360, mask) == [(720, 1080), (375, 735)]


def test_get_inpaint_mode_clamps_window_when_height_is_less_than_split():
    from videowipe.inpainters.sttn import get_inpaint_mode

    mask = np.ones((120, 16), dtype=np.uint8)

    modes = get_inpaint_mode(120, 360, mask)

    assert modes == [(0, 120)]
    assert all(0 <= start < end <= 120 for start, end in modes)


def test_blend_frame_regions_matches_whole_frame_float_reference():
    from videowipe.inpainters.sttn import _blend_frame_regions

    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    original = frame.copy()
    modes = [(2, 12), (8, 18)]
    comps = [
        rng.integers(0, 256, (10, 32, 3), dtype=np.uint8).astype(np.float32),
        rng.integers(0, 256, (10, 32, 3), dtype=np.uint8).astype(np.float32),
    ]
    mask = np.zeros((24, 32, 1), dtype=np.float32)
    mask[2:12, 5:25] = rng.random((10, 20, 1), dtype=np.float32)
    mask[8:18, 8:28] = rng.random((10, 20, 1), dtype=np.float32)

    reference = frame.astype(np.float32)
    for (start, end), comp in zip(modes, comps, strict=False):
        alpha = mask[start:end]
        reference[start:end] = (
            alpha * comp + (1.0 - alpha) * reference[start:end]
        )
    reference = np.clip(reference, 0, 255).astype(np.uint8)

    actual = _blend_frame_regions(frame, comps, modes, mask)

    np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(actual[:2], frame[:2])
    np.testing.assert_array_equal(actual[18:], frame[18:])
    np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize(
    "temporal,production,output_count",
    [
        (False, False, 3),
        (False, True, 3),
        (True, True, 3),
        (False, True, 2),
    ],
)
def test_sttn_preserves_model_input_before_preprocess(
    tmp_path, monkeypatch, temporal, production, output_count,
):
    """STTN sees source pixels; masks are applied only to the final blend."""
    from videowipe.inpainters.sttn import STTNInpainter

    height, width = 8, 64  # split_h=12 exercises H < split_h too.
    frames = [
        np.full((height, width, 3), (30 + i * 10, 90, 180), np.uint8)
        for i in range(3)
    ]
    mask = np.zeros((height, width, 1), dtype=np.float32)
    mask[:, 12:52] = 0.5
    mask[1:7, 18:46] = 1.0
    captured = []
    mask_indices = []

    class Reader:
        def __init__(self, source_frames):
            self.frames = source_frames
            self.index = 0
            self.released = False

        def isOpened(self):
            return True

        def read(self):
            if self.index == len(self.frames):
                return False, None
            frame = self.frames[self.index]
            self.index += 1
            return True, frame.copy()

        def release(self):
            self.released = True

    class SpyBackend:
        def preprocess(self, model_frames):
            captured.extend(frame.copy() for frame in model_frames)
            return np.zeros((len(model_frames), 1, 1, 1), dtype=np.float32)

        def encode(self, tensor):
            return tensor

        def transform(self, feats):
            return feats

        def decode(self, feats):
            return np.zeros((len(feats), 120, 640, 3), dtype=np.uint8)

        def cleanup(self):
            pass

    class Sink:
        def __init__(self):
            self.data = bytearray()

        def write(self, data):
            self.data.extend(data)
            return len(data)

        def close(self):
            pass

    class Pipe:
        def __init__(self):
            self.returncode = 0
            self.stdin = Sink()

        def wait(self):
            return 0

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -1

    pipe = Pipe()
    monkeypatch.setattr(
        "videowipe.inpainters.sttn.subprocess.Popen",
        lambda *_args, **_kwargs: pipe,
    )
    output_reader = Reader(frames[:output_count])
    if production:
        monkeypatch.setattr(
            "videowipe.inpainters.sttn._VIDEO_CAPTURE_TYPE", Reader,
        )
        monkeypatch.setattr(
            "videowipe.inpainters.sttn.cv2.VideoCapture",
            lambda _path: output_reader,
        )

    def frame_mask(global_index):
        mask_indices.append(global_index)
        if global_index == 1:
            return mask[:, :, 0]
        return np.zeros((height, width), dtype=np.float32)

    inpainter = STTNInpainter()
    inpainter.backend = SpyBackend()
    inference_reader = Reader(frames)
    job = InpaintJob(
        video_path="input.mp4" if production else "", mask=mask,
        output_dir=str(tmp_path), fps=4.0, frame_count=len(frames),
        width=width, height=height, reader=inference_reader, gap=2,
        frame_mask=frame_mask if temporal else None,
    )
    if output_count < len(frames):
        with pytest.raises(ValueError, match=r"output decoded 2 frames; expected 3"):
            inpainter.inpaint(job)
        assert output_reader.released
        return
    inpainter.inpaint(job)

    assert len(captured) == (2 if temporal else len(frames))
    assert inference_reader.index == len(frames)
    for source, model_input in zip(frames, captured, strict=False):
        expected = cv2.resize(
            source, (640, 120), interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
        assert np.array_equal(model_input, expected)
    if temporal:
        assert mask_indices == [0, 1, 2]
    if production:
        assert output_reader.index == len(frames)
        assert output_reader.released
    output = np.frombuffer(pipe.stdin.data, dtype=np.uint8).reshape(
        len(frames), height, width, 3,
    )
    for index, source in enumerate(frames):
        active = not temporal or index == 1
        alpha = mask if active else np.zeros_like(mask)
        expected = np.clip((1.0 - alpha) * source, 0, 255).astype(np.uint8)
        assert np.array_equal(output[index], expected)


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg not on PATH")
def test_sttn_frame_mask_blends_only_active_frames_across_segments(tmp_path, monkeypatch, write_test_video):
    """A temporal frame_mask active on [10,30) blends exactly those frames,
    including across gap-bounded segments (no start_f+j off-by-one).

    FakeBackend returns zero composites, so active frames become black in the
    masked band while inactive frames pass through unchanged.
    """
    from videowipe.inpainters.sttn import STTNInpainter

    H, W, N = 64, 96, 60
    band = (slice(50, 60), slice(10, 86))
    video = tmp_path / "input.mp4"
    write_test_video(
        video, width=W, height=H, frames=N,
        draw=lambda frame, i: frame.__setitem__(band, 200),
    )

    class _ZeroBackend:
        __name__ = "FakeBackend"

        def preprocess(self, frames):
            from videowipe.backends import InpaintBackend
            return InpaintBackend.preprocess(self, frames)

        def encode(self, tensor):
            return np.zeros((tensor.shape[0], 1, 1, 1), dtype=np.float32)

        def transform(self, feats):
            return feats

        def decode(self, feats):
            return np.zeros((feats.shape[0], 120, 640, 3), dtype=np.uint8)

        def cleanup(self):
            pass

    inpainter = STTNInpainter()
    inpainter.backend = _ZeroBackend()

    def frame_mask(global_idx):
        m = np.zeros((H, W), dtype=np.uint8)
        if 10 <= global_idx < 30:
            m[50:60, 10:86] = 1
        return m

    static = np.zeros((H, W, 1), dtype=np.uint8)
    static[50:60, 10:86, 0] = 1  # lets get_inpaint_mode find the band

    reader = cv2.VideoCapture(str(video))
    try:
        job = InpaintJob(
            video_path=str(video), mask=static, output_dir=str(tmp_path),
            fps=4.0, frame_count=N, width=W, height=H,
            reader=reader, gap=15, frame_mask=frame_mask,
        )
        outcome = inpainter.inpaint(job)
    finally:
        reader.release()
        inpainter.cleanup()

    cap = cv2.VideoCapture(outcome.output_path)
    band_value = {}
    idx = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        band_value[idx] = int(f[55, 48].mean())
        idx += 1
    cap.release()
    assert idx == N, f"expected {N} output frames, read {idx}"

    # inactive frames keep the original band (200); active frames blend to black
    for i in (0, 9, 30, 45, 59):
        assert band_value[i] > 100, f"inactive frame {i} should be unchanged, got {band_value[i]}"
    # active frames incl. the segment boundary at 15 and the active tail at 29
    for i in (10, 15, 24, 29):
        assert band_value[i] < 100, f"active frame {i} should be blended black, got {band_value[i]}"
