"""Detect and classify candidate overlays from sampled video frames."""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from itertools import chain

import cv2
import numpy as np

from videowipe._config import TOP_REGION_FRACTION
from videowipe.detection.dbnet import TextDetector, default_detector, iter_sample_frames_with_indices
from videowipe.detection.intent import normalize_region
from videowipe.detection.types import CleanCandidate, CleanDetectionResult, TextBox
from videowipe.errors import ProcessingCancelledError

logger = logging.getLogger(__name__)


_PERSISTENT_OVERLAY_FRACTION = 0.80
_STABLE_APPEARANCE_CORRELATION = 0.80


_TIME_RE = re.compile(
    r"(\b\d{1,2}:\d{2}(:\d{2})?\b|\b\d{4}[-/\.]\d{1,2}[-/\.]\d{1,2}\b)"
)
_WATERMARK_RE = re.compile(
    r"(@|www\.|https?://|\.com\b|\.net\b|\.tv\b|tiktok|douyin|bilibili|youtube|weibo)",
    re.IGNORECASE,
)


def bbox_from_points(points: np.ndarray, w: int, h: int) -> tuple[int, int, int, int]:
    pts = points.astype(np.float32)
    x1 = max(0, int(np.floor(pts[:, 0].min())))
    y1 = max(0, int(np.floor(pts[:, 1].min())))
    x2 = min(w - 1, int(np.ceil(pts[:, 0].max())))
    y2 = min(h - 1, int(np.ceil(pts[:, 1].max())))
    return x1, y1, x2, y2


def _zone(bbox: tuple[int, int, int, int], w: int, h: int) -> str:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    vertical = "top" if cy < h * 0.25 else "bottom" if cy > h * 0.68 else "middle"
    horizontal = "left" if cx < w * 0.33 else "right" if cx > w * 0.67 else "center"
    if vertical == "middle" and horizontal == "center":
        return "center"
    if vertical == "middle":
        return horizontal
    if horizontal == "center":
        return vertical
    return f"{vertical}-{horizontal}"


def _appearance_thumbnail(frame: np.ndarray, max_width: int = 320) -> np.ndarray:
    """Keep a small grayscale sample for later candidate-identity checks."""
    h, w = frame.shape[:2]
    width = min(w, max_width)
    height = max(1, round(h * width / w))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)


def _appearance_signature(
    thumbnail: np.ndarray,
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, int],
) -> np.ndarray | None:
    h, w = frame_shape
    th, tw = thumbnail.shape
    x1, y1, x2, y2 = bbox
    tx1 = max(0, min(tw - 1, int(x1 * tw / w)))
    ty1 = max(0, min(th - 1, int(y1 * th / h)))
    tx2 = max(tx1 + 1, min(tw, int(np.ceil((x2 + 1) * tw / w))))
    ty2 = max(ty1 + 1, min(th, int(np.ceil((y2 + 1) * th / h))))
    crop = thumbnail[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None
    resized = cv2.resize(crop, (64, 16), interpolation=cv2.INTER_AREA)
    edges = cv2.Laplacian(resized, cv2.CV_32F)
    deviation = float(edges.std())
    if deviation < 1e-6:
        return None
    return ((edges - edges.mean()) / deviation).reshape(-1)


def _appearance_stability(
    thumbnails: dict[int, np.ndarray],
    presence_frames: list[int],
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, int],
) -> float | None:
    signatures = [
        signature
        for frame_index in presence_frames
        if frame_index in thumbnails
        for signature in [
            _appearance_signature(thumbnails[frame_index], bbox, frame_shape)
        ]
        if signature is not None
    ]
    if len(signatures) < 3:
        return None
    reference = signatures[0]
    correlations = [
        float(np.dot(reference, signature) / reference.size)
        for signature in signatures[1:]
    ]
    return float(np.median(correlations))



def _candidate_label(target_type: str, zone: str) -> str:
    labels = {
        "subtitle": "subtitle",
        "timestamp": "timestamp",
        "watermark": "text watermark",
        "logo": "logo",
        "scene_text": "scene text",
        "unknown_text": "unknown text",
        "region": "region",
    }
    return f"{zone} {labels.get(target_type, target_type)}"


def _region_bbox(region: str, w: int, h: int) -> tuple[int, int, int, int]:
    band_h = max(1, int(h * 0.22))
    band_w = max(1, int(w * 0.22))
    center_w = max(1, int(w * 0.36))
    center_h = max(1, int(h * 0.24))
    boxes = {
        "top-left": (0, 0, band_w - 1, band_h - 1),
        "top-right": (w - band_w, 0, w - 1, band_h - 1),
        "bottom-left": (0, h - band_h, band_w - 1, h - 1),
        "bottom-right": (w - band_w, h - band_h, w - 1, h - 1),
        "top": (0, 0, w - 1, band_h - 1),
        "bottom": (0, h - band_h, w - 1, h - 1),
        "center": (
            (w - center_w) // 2,
            (h - center_h) // 2,
            (w + center_w) // 2,
            (h + center_h) // 2,
        ),
    }
    if region not in boxes:
        raise ValueError(f"Unknown region: {region}")
    return boxes[region]


def _mask_from_bbox(bbox: tuple[int, int, int, int], shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    x1, y1, x2, y2 = bbox
    mask = np.zeros((h, w, 1), dtype=np.uint8)
    mask[max(0, y1):min(h, y2 + 1), max(0, x1):min(w, x2 + 1), 0] = 1
    return mask


def _region_candidates(
    regions: Iterable[str],
    shape: tuple[int, int],
    start_index: int = 1,
) -> list[CleanCandidate]:
    h, w = shape
    candidates: list[CleanCandidate] = []
    for offset, raw_region in enumerate(regions):
        region = normalize_region(raw_region)
        bbox = _region_bbox(region, w, h)
        candidates.append(
            CleanCandidate(
                id=f"r{start_index + offset}",
                type="region",
                label=f"{region} region",
                bbox=bbox,
                confidence=1.0,
                frame_fraction=1.0,
                reason=f"user-specified {region} region",
                default_remove=True,
                mask=_mask_from_bbox(bbox, shape),
            )
        )
    return candidates


def _largest_overlay_candidate(
    mask: np.ndarray,
    zone: str,
    target_type: str,
    reason: str,
    shape: tuple[int, int],
    candidate_id: str,
    confidence: float,
) -> CleanCandidate | None:
    h, w = shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < max(12, h * w * 0.0005):
        return None
    x, y, bw, bh = cv2.boundingRect(contour)
    if bw > w * 0.55 or bh > h * 0.35:
        return None
    bbox = (x, y, x + bw - 1, y + bh - 1)
    dilated = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=1)
    return CleanCandidate(
        id=candidate_id,
        type=target_type,  # type: ignore[arg-type]
        label=_candidate_label(target_type, zone),
        bbox=bbox,
        confidence=confidence,
        frame_fraction=1.0,
        reason=reason,
        default_remove=False,
        mask=dilated[:, :, None],
    )


def _prepare_band_variant(crop: np.ndarray, variant: str) -> np.ndarray:
    """Prepare an image variant for band fallback detection."""
    if variant == "original":
        return crop
    if variant == "contrast":
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    if variant == "inverted":
        return cv2.bitwise_not(crop)
    return crop


def bbox_iou(
    bbox1: tuple[int, int, int, int],
    bbox2: tuple[int, int, int, int],
) -> float:
    """Compute IoU between two axis-aligned bounding boxes."""
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    inter = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1)
    area1 = (bbox1[2] - bbox1[0] + 1) * (bbox1[3] - bbox1[1] + 1)
    area2 = (bbox2[2] - bbox2[0] + 1) * (bbox2[3] - bbox2[1] + 1)
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def box_overlaps_bbox(
    box: TextBox, bbox: tuple[int, int, int, int], width: int, height: int,
) -> bool:
    """Whether a detector box intersects a candidate bbox."""
    bx1, by1, bx2, by2 = bbox_from_points(box.points, width, height)
    x1, y1, x2, y2 = bbox
    return bx1 <= x2 and bx2 >= x1 and by1 <= y2 and by2 >= y1


def _band_fallback_detect(
    frames: Iterable[np.ndarray],
    detector: TextDetector,
    mode: str = "light",
    consistency: float = 0.4,
    frame_shape: tuple[int, int] | None = None,
) -> list[CleanCandidate]:
    """Detect text in subtitle bands missed by the main frequency-map pass.

    For each band (bottom 40%, optionally top 25%), creates image variants
    and runs the detector.  Builds a per-pixel frequency map from fallback
    detections, then extracts connected-component candidates.
    """
    frame_iter = iter(frames)
    if frame_shape is None:
        try:
            first = next(frame_iter)
        except StopIteration:
            return []
        frame_shape = first.shape[:2]
        frame_iter = chain((first,), frame_iter)
    h, w = frame_shape

    bands: list[tuple[str, int, int, int, int]] = []
    bands.append(("bottom", 0, int(h * 0.6), w - 1, h - 1))
    if mode == "force":
        bands.append(("top", 0, 0, w - 1, max(0, int(h * 0.25) - 1)))

    variants = ["original", "contrast"] if mode == "light" else ["original", "contrast", "inverted"]

    freq = np.zeros((h, w), dtype=np.float32)
    n_valid = 0

    for frame in frame_iter:
        frame_mask = np.zeros((h, w), dtype=np.uint8)
        for _band_name, bx1, by1, bx2, by2 in bands:
            crop = frame[by1:by2 + 1, bx1:bx2 + 1]
            if crop.size == 0:
                continue
            for variant in variants:
                prepared = _prepare_band_variant(crop, variant)
                try:
                    boxes = detector.detect(prepared)
                except Exception:
                    continue
                for box in boxes:
                    pts = box.points.copy()
                    pts[:, 0] += bx1
                    pts[:, 1] += by1
                    cv2.fillPoly(frame_mask, [pts.astype(np.int32)], 1)
        freq += frame_mask
        n_valid += 1

    if n_valid == 0:
        return []

    freq /= n_valid

    text_mask = (freq >= consistency).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    text_mask = cv2.dilate(text_mask, kernel, iterations=2)
    text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels = cv2.connectedComponents(text_mask)

    candidates: list[CleanCandidate] = []
    for label_id in range(1, num_labels):
        component = (labels == label_id).astype(np.uint8)
        ys, xs = np.where(component > 0)
        if len(xs) < 10:
            continue
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

        region_freq = freq[y1:y2 + 1, x1:x2 + 1]
        pos_freq = region_freq[region_freq > 0]
        confidence = float(pos_freq.mean()) if len(pos_freq) > 0 else 0.0
        frame_fraction = float(region_freq.mean())
        zone = _zone((x1, y1, x2, y2), w, h)
        target_type, reason, default_remove = _classify_region(
            (x1, y1, x2, y2), zone, [], w, h,
            presence_fraction=confidence,
        )

        component_mask = (labels[y1:y2 + 1, x1:x2 + 1] == label_id).astype(np.uint8)
        full_mask = np.zeros((h, w, 1), dtype=np.uint8)
        full_mask[y1:y2 + 1, x1:x2 + 1, 0] = component_mask

        candidates.append(
            CleanCandidate(
                id=f"b{len(candidates) + 1}",
                type=target_type,  # type: ignore[arg-type]
                label=_candidate_label(target_type, zone),
                bbox=(x1, y1, x2, y2),
                confidence=confidence,
                frame_fraction=frame_fraction,
                reason=f"band fallback: {reason}",
                default_remove=default_remove,
                mask=full_mask,
            )
        )

    return candidates


def _detect_fixed_logo_candidates(
    frames: list[np.ndarray],
    start_index: int = 1,
) -> list[CleanCandidate]:
    if len(frames) < 2:
        return []
    h, w = frames[0].shape[:2]
    zones = ["top-left", "top-right", "bottom-left", "bottom-right"]
    candidates: list[CleanCandidate] = []
    first_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(first_gray, 40, 120)

    for zone in zones:
        x1, y1, x2, y2 = _region_bbox(zone, w, h)
        zone_mask = np.zeros((h, w), dtype=np.uint8)
        crop = edge[y1:y2 + 1, x1:x2 + 1]
        if crop.mean() < 1.5:
            continue
        zone_mask[y1:y2 + 1, x1:x2 + 1] = crop > 0

        stable = True
        for frame in frames[1:min(len(frames), 6)]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            next_crop = cv2.Canny(gray, 40, 120)[y1:y2 + 1, x1:x2 + 1] > 0
            base = crop > 0
            union = np.logical_or(base, next_crop).sum()
            overlap = np.logical_and(base, next_crop).sum()
            if union and overlap / union < 0.45:
                stable = False
                break
        if not stable:
            continue

        zone_mask = cv2.dilate(
            zone_mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )
        candidate = _largest_overlay_candidate(
            zone_mask,
            zone,
            "logo",
            f"fixed edge graphic in {zone}",
            (h, w),
            f"l{start_index + len(candidates)}",
            confidence=0.55,
        )
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _detect_translucent_watermark_candidates(
    frames: list[np.ndarray],
    start_index: int = 1,
    anchors: Iterable[CleanCandidate] | None = None,
) -> list[CleanCandidate]:
    if not frames:
        return []
    h, w = frames[0].shape[:2]
    gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 7)
    contrast = cv2.absdiff(gray, blur)
    soft = ((contrast > 5) & (contrast < 45)).astype(np.uint8)
    candidates: list[CleanCandidate] = []
    anchor_list = list(anchors or [])
    regions = [(None, _region_bbox("center", w, h))]
    if anchor_list:
        regions = []
        for anchor in anchor_list:
            x1, y1, x2, y2 = anchor.bbox
            pad_x = max(12, (x2 - x1 + 1) // 6)
            pad_y = max(8, (y2 - y1 + 1) // 2)
            regions.append((anchor, (
                max(0, x1 - pad_x), max(0, y1 - pad_y),
                min(w - 1, x2 + pad_x), min(h - 1, y2 + pad_y),
            )))

    for anchor, (x1, y1, x2, y2) in regions:
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y1:y2 + 1, x1:x2 + 1] = soft[y1:y2 + 1, x1:x2 + 1]
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)),
        )
        candidate = _largest_overlay_candidate(
            mask,
            "center",
            "watermark",
            "possible translucent center watermark",
            (h, w),
            anchor.id if anchor is not None else f"w{start_index}",
            confidence=0.45,
        )
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _classify_region(
    bbox: tuple[int, int, int, int],
    zone: str,
    text_samples: list[str],
    w: int,
    h: int,
    presence_fraction: float | None = None,
    appearance_stability: float | None = None,
) -> tuple[str, str, bool]:
    """Classify a detected region by position and content patterns."""
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cy = (y1 + y2) / 2
    width_ratio = bw / float(w)
    area_ratio = (bw * bh) / float(w * h)
    text = " ".join(text_samples).strip()

    if text and _TIME_RE.search(text):
        return "timestamp", f"time-like text in {zone}", True
    if text and _WATERMARK_RE.search(text):
        return "watermark", f"watermark-like text in {zone}", True

    height_ratio = bh / float(h)

    if cy > h * 0.50 and width_ratio > 0.15:
        return "subtitle", f"wide bottom text in {zone}", True
    if cy < h * TOP_REGION_FRACTION:
        persistent = (
            presence_fraction is not None
            and presence_fraction >= _PERSISTENT_OVERLAY_FRACTION
        )
        appearance_changed = (
            appearance_stability is not None
            and appearance_stability < _STABLE_APPEARANCE_CORRELATION
        )
        if persistent and not appearance_changed:
            if zone.startswith("top-right"):
                return "logo", f"persistent top-right overlay in {zone}", False
            if width_ratio > 0.15:
                return "watermark", f"persistent top text overlay in {zone}", False
        if width_ratio > 0.15:
            return "subtitle", f"transient wide top text in {zone}", True

    # Wide thin text strip below top 25% → likely subtitle regardless of vertical position
    if width_ratio > 0.40 and height_ratio < 0.08 and cy > h * 0.25:
        return "subtitle", f"wide thin text in {zone}", True

    edge = x1 < w * 0.12 or x2 > w * 0.88 or y1 < h * 0.18 or y2 > h * 0.80
    if edge and area_ratio < 0.05:
        return "watermark", f"small edge text in {zone}; watermark evidence uncertain", False

    return "scene_text", f"text in {zone}", False


DETECT_MODES: dict[str, dict] = {
    "fast": {
        "sample_count": 24,
        "consistency": 0.50,
        "subtitle_fallback": "off",
    },
    "balanced": {
        "sample_count": 50,
        "consistency": 0.40,
        "subtitle_fallback": "light",
    },
    "sensitive": {
        "sample_count": 80,
        "consistency": 0.30,
        "subtitle_fallback": "force",
    },
}


def resolve_detect_params(
    mode: str,
    has_subtitle_target: bool = False,
) -> dict:
    """Resolve a detect-mode name into concrete detection parameters.

    Returns a dict with keys ``sample_count``, ``consistency``, and
    ``subtitle_fallback``.

    When *has_subtitle_target* is ``True``, ``subtitle_fallback`` is
    upgraded to ``"force"`` regardless of mode, because an explicit subtitle
    request signals that subtitle recall matters more than speed.
    """
    if mode not in DETECT_MODES:
        raise ValueError(
            f"Unknown detect mode: {mode!r}. Choose from: {list(DETECT_MODES)}"
        )
    params = dict(DETECT_MODES[mode])
    if has_subtitle_target:
        params["subtitle_fallback"] = "force"
    return params


def detect_clean_candidates(
    video_path: str,
    detector: TextDetector | None = None,
    sample_count: int = 50,
    regions: Iterable[str] | None = None,
    detect_text: bool = True,
    include_logo: bool = False,
    include_translucent_watermark: bool = False,
    consistency: float = 0.4,
    subtitle_fallback: str = "off",
    recognizer: object | None = None,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> CleanDetectionResult:
    """Detect removable clean targets from sampled video frames.

    Uses a frequency-map approach: builds a per-pixel frequency map of
    text detections across sampled frames, then finds connected regions
    and classifies each by position and content.

    Args:
        recognizer: Optional callable ``(image_crop) -> str | None``.
            When provided and a detected text box has no ``.text`` field,
            the crop is passed to *recognizer* to fill ``text_samples``.
    """
    if detect_text and detector is None:
        detector = default_detector()

    candidates: list[CleanCandidate] = []
    n_valid = 0
    valid_sample_indices: list[int] = []
    sampled_frame_boxes: dict[int, list[TextBox]] = {}
    failed_frame_indices: set[int] = set()
    all_frame_boxes: list[tuple[int, list[TextBox]]] = []
    appearance_thumbnails: dict[int, np.ndarray] = {}
    first_frame = None
    best_preview = None
    best_preview_score = -1
    logo_frames: list[np.ndarray] = []
    freq = None

    for sample_index, frame in iter_sample_frames_with_indices(
        video_path, sample_count, check_cancelled=check_cancelled,
    ):
        if first_frame is None:
            first_frame = frame
            h, w = frame.shape[:2]
            if detect_text and detector is not None:
                freq = np.zeros((h, w), dtype=np.float32)
        if include_logo and len(logo_frames) < 6:
            logo_frames.append(frame)

        if not detect_text or detector is None:
            continue
        try:
            boxes = detector.detect(frame)
        except ProcessingCancelledError:
            raise
        except Exception as exc:
            failed_frame_indices.add(sample_index)
            sampled_frame_boxes[sample_index] = []
            logger.warning("Clean detection failed on sampled frame: %s", exc)
            continue
        n_valid += 1
        valid_sample_indices.append(sample_index)
        sampled_frame_boxes[sample_index] = boxes
        all_frame_boxes.append((sample_index, boxes))
        appearance_thumbnails[sample_index] = _appearance_thumbnail(frame)
        frame_mask = np.zeros((h, w), dtype=np.uint8)
        for box in boxes:
            cv2.fillPoly(frame_mask, [box.points.astype(np.int32)], 1)
        freq += frame_mask

        score = int(frame_mask.sum())
        if score > best_preview_score:
            best_preview_score = score
            best_preview = frame

    if first_frame is None:
        raise ValueError(f"No frames could be read from: {video_path}")
    frame = None
    h, w = first_frame.shape[:2]

    if detect_text and detector is not None:
        if n_valid == 0:
            raise RuntimeError("Target detection failed on all sampled frames.")

        assert freq is not None
        freq /= n_valid

        text_mask = (freq >= consistency).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        text_mask = cv2.dilate(text_mask, kernel, iterations=2)
        text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel)

        num_labels, labels = cv2.connectedComponents(text_mask)

        raw_regions: list[tuple[int, int, int, int, int]] = []  # (label_id, x1, y1, x2, y2)
        for label_id in range(1, num_labels):
            component = (labels == label_id).astype(np.uint8)
            ys, xs = np.where(component > 0)
            if len(xs) < 10:
                continue
            raw_regions.append((label_id, int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))

        raw_regions.sort(key=lambda b: (b[2], b[1]))

        for label_id, x1, y1, x2, y2 in raw_regions:
            text_samples: list[str] = []
            ocr_crops: list[np.ndarray] = []
            presence_frames: list[int] = []
            for sample_index, boxes in all_frame_boxes:
                overlapped = False
                for box in boxes:
                    if box_overlaps_bbox(box, (x1, y1, x2, y2), w, h):
                        overlapped = True
                        bx1, by1, bx2, by2 = bbox_from_points(box.points, w, h)
                        if box.text:
                            text_samples.append(box.text)
                        elif recognizer is not None:
                            crop = first_frame[by1:by2 + 1, bx1:bx2 + 1]
                            if crop.size > 0:
                                ocr_crops.append(crop)
                if overlapped:
                    presence_frames.append(sample_index)

            if not text_samples and ocr_crops and recognizer is not None:
                for crop in ocr_crops[:3]:
                    try:
                        text = recognizer(crop)
                    except Exception:
                        text = None
                    if text:
                        text_samples.append(text)

            zone = _zone((x1, y1, x2, y2), w, h)
            appearance_stability = _appearance_stability(
                appearance_thumbnails,
                presence_frames,
                (x1, y1, x2, y2),
                (h, w),
            )
            target_type, reason, default_remove = _classify_region(
                (x1, y1, x2, y2), zone, text_samples, w, h,
                presence_fraction=len(presence_frames) / n_valid,
                appearance_stability=appearance_stability,
            )

            region_freq = freq[y1:y2 + 1, x1:x2 + 1]
            pos_freq = region_freq[region_freq > 0]
            confidence = float(pos_freq.mean()) if len(pos_freq) > 0 else 0.0
            frame_fraction = float(region_freq.mean())

            component_mask = (labels[y1:y2 + 1, x1:x2 + 1] == label_id).astype(np.uint8)
            full_mask = np.zeros((h, w, 1), dtype=np.uint8)
            full_mask[y1:y2 + 1, x1:x2 + 1, 0] = component_mask

            candidates.append(
                CleanCandidate(
                    id=f"c{len(candidates) + 1}",
                    type=target_type,  # type: ignore[arg-type]
                    label=_candidate_label(target_type, zone),
                    bbox=(x1, y1, x2, y2),
                    confidence=confidence,
                    frame_fraction=frame_fraction,
                    reason=reason,
                    default_remove=default_remove,
                    text_samples=sorted(set(text_samples))[:5],
                    presence_frames=presence_frames,
                    mask=full_mask,
                    detector_backed=True,
                )
            )

    if subtitle_fallback != "off" and detect_text and detector is not None:
        fallback_raw = _band_fallback_detect(
            (
                frame
                for _, frame in iter_sample_frames_with_indices(
                    video_path, sample_count, check_cancelled=check_cancelled,
                )
            ),
            detector,
            mode=subtitle_fallback,
            consistency=consistency,
            frame_shape=(h, w),
        )
        main_bboxes = [c.bbox for c in candidates]
        surviving = [
            fc for fc in fallback_raw
            if not any(bbox_iou(fc.bbox, mb) > 0.3 for mb in main_bboxes)
        ]
        for idx, fc in enumerate(surviving, 1):
            fc.id = f"b{idx}"
            candidates.append(fc)

    stable_overlays = []
    if n_valid:
        for candidate in candidates:
            x1, y1, x2, y2 = candidate.bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if (
                candidate.detector_backed
                and candidate.type == "scene_text"
                and len(candidate.presence_frames) / n_valid
                >= _PERSISTENT_OVERLAY_FRACTION
                and w * 0.25 <= cx <= w * 0.75
                and h * TOP_REGION_FRACTION <= cy <= h * 0.82
                and (x2 - x1 + 1) / w <= 0.45
                and (y2 - y1 + 1) / h <= 0.18
            ):
                stable_overlays.append(candidate)

    details = (
        _detect_translucent_watermark_candidates(
            [first_frame], anchors=stable_overlays,
        )
        if stable_overlays else []
    )
    details_by_id = {candidate.id: candidate for candidate in details}
    promoted_overlay_ids: set[str] = set()
    for candidate in stable_overlays:
        detail = details_by_id.get(candidate.id)
        if detail is None:
            continue
        anchor_width = candidate.bbox[2] - candidate.bbox[0] + 1
        horizontal_extension = max(
            candidate.bbox[0] - detail.bbox[0],
            detail.bbox[2] - candidate.bbox[2],
        )
        if horizontal_extension < max(4, round(anchor_width * 0.08)):
            continue
        detail_mask = cv2.dilate(
            detail.mask[:, :, 0],
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )[:, :, None]
        candidate.mask = np.maximum(candidate.mask, detail_mask)
        mask_ys, mask_xs = np.where(candidate.mask[:, :, 0] > 0)
        candidate.bbox = (
            int(mask_xs.min()), int(mask_ys.min()),
            int(mask_xs.max()), int(mask_ys.max()),
        )
        candidate.type = "watermark"
        candidate.label = _candidate_label("watermark", _zone(candidate.bbox, w, h))
        candidate.reason = "stable compact center overlay"
        candidate.default_remove = True
        promoted_overlay_ids.add(candidate.id)

    next_index = len(candidates) + 1
    if regions:
        candidates.extend(_region_candidates(regions, (h, w), start_index=next_index))
        next_index = len(candidates) + 1
    if include_logo:
        candidates.extend(
            _detect_fixed_logo_candidates(logo_frames, start_index=next_index)
        )
        next_index = len(candidates) + 1
    if include_translucent_watermark and not promoted_overlay_ids:
        candidates.extend(
            _detect_translucent_watermark_candidates(
                [first_frame], start_index=next_index,
            )
        )

    return CleanDetectionResult(
        candidates=candidates,
        frame_shape=(h, w),
        sample_indices=valid_sample_indices,
        preview_frame=(
            best_preview if best_preview is not None else first_frame
        ).copy(),
        detector=detector,
        sampled_frame_boxes=sampled_frame_boxes,
        failed_frame_indices=failed_frame_indices,
    )
