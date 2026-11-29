"""DBNet inference and frame sampling for subtitle mask detection."""
from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

from videowipe._infra import sha256_file
from videowipe._media import skip_frames
from videowipe.detection.types import TextBox
from videowipe.detection.types import TextDetector as TextDetector

logger = logging.getLogger(__name__)


class DBNetDetector:
    """DBNet-family text detector using OpenCV DNN.

    Loads an ONNX model and performs text detection with configurable
    post-processing.  Works with DBNet models exported from PaddleOCR,
    MMOCR, or other frameworks that output a probability map.

    Tries to use ``cv2.dnn.TextDetectionModel_DB`` (OpenCV >= 4.5.4)
    for built-in post-processing; falls back to a manual implementation
    if the high-level API is unavailable.

    Args:
        weight_path: Path to the ONNX model file.
        input_size: ``(width, height)`` — both should be multiples of 32.
        bin_thresh: Threshold for binarising the probability map.
        box_thresh: Minimum mean probability inside a contour.
        unclip_ratio: Box expansion ratio. The manual fallback applies the
            short-side expansion equally to both axes.
        mean: Channel means for normalisation (ImageNet defaults).
        scale: Pixel-scale factor (``1/255`` normalises to ``[0, 1]``).
    """

    def __init__(
        self,
        weight_path: str,
        input_size: tuple[int, int] = (640, 640),
        bin_thresh: float = 0.3,
        box_thresh: float = 0.5,
        unclip_ratio: float = 1.5,
        mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        scale: float = 1.0 / 255.0,
        adaptive: bool = True,
    ):
        self._weight_path = os.path.abspath(weight_path)
        self._input_w, self._input_h = input_size
        self._bin_thresh = bin_thresh
        self._box_thresh = box_thresh
        self._unclip_ratio = unclip_ratio
        self._mean = mean
        self._scale = scale
        self._adaptive = adaptive

        weight_bytes = Path(self._weight_path).read_bytes()
        self._weight_sha256 = hashlib.sha256(weight_bytes).hexdigest()
        self._net = cv2.dnn.readNetFromONNX(
            np.frombuffer(weight_bytes, dtype=np.uint8)
        )
        if sha256_file(self._weight_path) != self._weight_sha256:
            raise RuntimeError(
                f"Detector weight changed while it was being loaded: {self._weight_path}"
            )

        # Cache for adaptive input-size computation
        self._cached_frame_dims: tuple[int, int] | None = None
        self._cached_input_size: tuple[int, int] | None = None

        # Try high-level OpenCV API (>= 4.5.4)
        self._hl_model = None
        self._manual_only = False
        try:
            model = cv2.dnn.TextDetectionModel_DB(self._net)
            model.setInputParams(
                scale=scale, size=input_size, mean=mean, swapRB=True,
            )
            model.setBinaryThreshold(bin_thresh)
            model.setPolygonThreshold(box_thresh)
            model.setUnclipRatio(unclip_ratio)
            model.setMaxCandidates(200)
            self._hl_model = model
        except (AttributeError, cv2.error):
            pass

    def _adaptive_input_size(self, frame_h: int, frame_w: int) -> tuple[int, int]:
        """Compute model input size that matches the frame aspect ratio.

        Keeps the total pixel budget close to ``input_size`` area while
        choosing width/height that match the frame's aspect ratio.
        This avoids the resolution loss that occurs when a widescreen
        frame is squeezed into a square input.
        """
        dims = (frame_h, frame_w)
        if self._cached_frame_dims == dims and self._cached_input_size is not None:
            return self._cached_input_size

        aspect = frame_w / frame_h
        target_area = self._input_w * self._input_h
        new_w = int(np.sqrt(target_area * aspect))
        new_h = int(new_w / aspect)
        # Round up to multiples of 32 (required by the model)
        new_w = ((new_w + 31) // 32) * 32
        new_h = ((new_h + 31) // 32) * 32

        result = (new_w, new_h)
        self._cached_frame_dims = dims
        self._cached_input_size = result
        return result

    def detect(self, frame: np.ndarray) -> list[TextBox]:
        """Run text detection on a single frame."""
        h, w = frame.shape[:2]
        if self._adaptive:
            input_w, input_h = self._adaptive_input_size(h, w)
        else:
            input_w, input_h = self._input_w, self._input_h

        tried_hl = self._hl_model is not None and not self._manual_only
        if tried_hl:
            # Reconfigure input size when adaptive or first call
            if self._adaptive:
                self._hl_model.setInputParams(
                    scale=self._scale, size=(input_w, input_h),
                    mean=self._mean, swapRB=True,
                )
            boxes = self._detect_hl(frame)
            if boxes:
                return boxes
            # High-level API returned nothing — fall back to manual post-processing
            logger.debug("High-level DB API returned 0 boxes; falling back to manual path")
        boxes = self._detect_manual(frame, input_w=input_w, input_h=input_h)
        if tried_hl and boxes:
            self._manual_only = True
        return boxes

    def _detect_hl(self, frame: np.ndarray) -> list[TextBox]:
        detections, confidences = self._hl_model.detect(frame)
        boxes: list[TextBox] = []
        for pts, conf in zip(detections, confidences, strict=False):
            pts = pts.squeeze()
            if pts.ndim != 2 or pts.shape[0] < 3:
                continue
            boxes.append(
                TextBox(points=pts.astype(np.float32), confidence=float(conf))
            )
        return boxes

    def _detect_manual(
        self,
        frame: np.ndarray,
        input_w: int | None = None,
        input_h: int | None = None,
    ) -> list[TextBox]:
        iw = input_w or self._input_w
        ih = input_h or self._input_h
        h, w = frame.shape[:2]
        ratio = min(iw / w, ih / h)
        new_w, new_h = int(w * ratio), int(h * ratio)

        resized = cv2.resize(frame, (new_w, new_h))
        padded = np.full((ih, iw, 3), 128, dtype=np.uint8)
        padded[:new_h, :new_w] = resized

        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=self._scale,
            size=(iw, ih),
            mean=self._mean,
            swapRB=True,
        )
        self._net.setInput(blob)
        out = self._net.forward()

        # Probability map: (1, 1, H', W')  or  (1, 2, H', W')
        prob = out[0, 0]
        # Apply sigmoid if raw logits
        if prob.max() > 1.0 or prob.min() < 0.0:
            prob = 1.0 / (1.0 + np.exp(-prob))

        # Undo letterboxing before projecting detections into source coordinates.
        prob = cv2.resize(prob, (iw, ih))[:new_h, :new_w]
        prob = cv2.resize(prob, (w, h))

        binary = (prob > self._bin_thresh).astype(np.uint8)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )

        boxes: list[TextBox] = []
        for cnt in contours:
            if len(cnt) < 4:
                continue
            rect = cv2.minAreaRect(cnt)
            bw, bh = rect[1]
            if min(bw, bh) < 3:
                continue

            cnt_mask = np.zeros(prob.shape, dtype=np.uint8)
            cv2.fillPoly(cnt_mask, [cnt], 1)
            score = float(cv2.mean(prob, cnt_mask)[0])
            if score < self._box_thresh:
                continue

            # Preserve the existing short-side expansion without making the
            # horizontal margin grow with sentence length.
            # ponytail: rectangular approximation; polygon offsets if curved text is needed.
            padding = min(bw, bh) * (self._unclip_ratio - 1) / 2
            expanded = cv2.boxPoints((
                rect[0], (bw + 2 * padding, bh + 2 * padding), rect[2],
            )).astype(np.float32)

            boxes.append(TextBox(points=expanded, confidence=score))
        return boxes


# ── Mask generation pipeline ─────────────────────────────────────────────────

def iter_sample_frames_with_indices(
    video_path: str, count: int = 30, *, check_cancelled: Callable[[], None] | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield uniformly sampled ``(frame_index, frame)`` pairs.

    The frame indices are the real positions in the source video, preserved so
    callers can derive temporal evidence (which frames a candidate was present
    on). Readers advance sequentially and a decode failure stops sampling.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise ValueError(f"Cannot determine frame count: {video_path}")

    count = min(count, total)
    indices = sorted(set(np.linspace(0, total - 1, count, dtype=int)))

    try:
        next_frame = 0
        for idx in indices:
            skip_frames(cap, int(idx) - next_frame, check_cancelled)
            if check_cancelled is not None:
                check_cancelled()
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode sampled source frame {idx}")
            next_frame = int(idx) + 1
            yield int(idx), frame
    finally:
        cap.release()


def _sample_frames_with_indices(
    video_path: str, count: int = 30
) -> list[tuple[int, np.ndarray]]:
    """Return uniformly sampled frames as a list for legacy callers."""
    return list(iter_sample_frames_with_indices(video_path, count))


def _sample_frames(video_path: str, count: int = 30) -> list[np.ndarray]:
    """Uniformly sample *count* frames from a video (drops frame indices)."""
    return [frame for _, frame in _sample_frames_with_indices(video_path, count)]


def detect_subtitle_mask(
    video_path: str,
    detector: TextDetector | None = None,
    sample_count: int = 30,
    consistency: float = 0.6,
) -> np.ndarray:
    """Auto-detect subtitle regions and return a binary mask.

    1. Uniformly sample *sample_count* frames from the video.
    2. Run *detector* :meth:`~TextDetector.detect` on each frame.
    3. Build a per-pixel frequency map (fraction of frames with detected
       text at that location).
    4. Threshold at *consistency* and apply morphological cleanup.

    Args:
        video_path: Path to the input video.
        detector: A :class:`TextDetector`. ``None`` uses the built-in
            :class:`DBNetDetector` with auto-downloaded weights.
        sample_count: Frames to sample from the video.
        consistency: Fraction (0–1) of frames a pixel must appear in.
            Higher values reduce false positives but may miss short subtitles.

    Returns:
        ``(H, W, 1)`` uint8 array with values in ``{0, 1}`` —
        same format as :func:`~videowipe._media.read_mask`.

    Raises:
        ValueError: Cannot read the video.
        RuntimeError: Detection fails on every sampled frame.
    """
    if detector is None:
        detector = default_detector()

    logger.info("Sampling %d frames for mask detection...", sample_count)
    frames = _sample_frames(video_path, sample_count)
    if not frames:
        raise ValueError(f"No frames could be read from: {video_path}")

    h, w = frames[0].shape[:2]

    # Accumulate detection frequency
    freq = np.zeros((h, w), dtype=np.float32)
    n_valid = 0

    for i, frame in enumerate(frames):
        try:
            boxes = detector.detect(frame)
        except Exception as exc:
            logger.warning("Detection failed on frame %d: %s", i, exc)
            continue

        frame_mask = np.zeros((h, w), dtype=np.uint8)
        for box in boxes:
            cv2.fillPoly(frame_mask, [box.points.astype(np.int32)], 1)
        freq += frame_mask
        n_valid += 1

    if n_valid == 0:
        raise RuntimeError(
            "Text detection failed on all sampled frames.\n"
            "Provide a mask manually with -m, or check the detection model."
        )

    freq /= n_valid
    mask = (freq >= consistency).astype(np.uint8)

    # Morphological cleanup: dilate then close
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    pct = 100.0 * mask.sum() / (h * w)
    logger.info("Auto-detected mask: %.1f%% of frame area", pct)

    return mask[:, :, None]


def default_detector() -> DBNetDetector:
    """Create the default detector with auto-downloaded weights."""
    from videowipe.weights import ensure_weight

    weight = ensure_weight("ppocrv5_det_mob.onnx", version="v0.1.0")
    return DBNetDetector(weight)
