import pathlib

import pytest


@pytest.fixture
def write_test_video():
    import cv2
    import numpy as np

    def _write_test_video(path, width=96, height=64, frames=4, draw=None):
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            4,
            (width, height),
        )
        for i in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            if draw is not None:
                draw(frame, i)
            writer.write(frame)
        writer.release()

    return _write_test_video


@pytest.fixture
def fake_inpainter_class():
    from videowipe.inpainters.base import InpaintOutcome

    class _FakeInpainter:
        """Write a sentinel output and record an inpainting metric."""

        def inpaint(self, job):
            job.metrics["inpainting_s"] = 0.001
            out_path = pathlib.Path(job.output_dir) / f"output_{job.output_suffix}.mp4"
            out_path.write_bytes(b"clean")
            return InpaintOutcome(str(out_path), "FakeBackend")

        def cleanup(self):
            pass

    return _FakeInpainter
