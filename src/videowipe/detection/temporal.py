"""Frame-level verification and recovery of subtitle evidence."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping

import cv2
import numpy as np

from videowipe._config import MAX_SPATIAL_BOXES_PER_FRAME
from videowipe._media import skip_frames
from videowipe.detection.candidates import bbox_from_points, bbox_iou, box_overlaps_bbox
from videowipe.detection.dbnet import TextDetector
from videowipe.detection.types import CleanDetectionResult, TextBox
from videowipe.errors import ProcessingCancelledError


def _contrast_restored_variants(crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Independent contrast restorations for one band crop.

    White flashes and cross-dissolves leave subtitle pixels present but with
    almost no local contrast. Each variant restores contrast through a
    different mechanism so a real glyph survives several of them while
    amplified sensor/texture noise rarely survives two.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    background = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 25)
    highpass = np.clip(gray.astype(np.float32) - background + 128, 0, 255)
    darkened = np.power(crop.astype(np.float32) / 255.0, 2.2) * 255
    # Preserve the mild views; strong views recover faint strokes without
    # lowering detector thresholds. Repeated names identify the same family.
    strong_highpass = np.clip((gray.astype(np.float32) - background) * 16 + 128, 0, 255)
    strong_darkened = np.power(crop.astype(np.float32) / 255.0, 16) * 255
    return [
        ("contrast", cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)),
        ("highpass", cv2.cvtColor(highpass.astype(np.uint8), cv2.COLOR_GRAY2BGR)),
        ("darkened", darkened.astype(np.uint8)),
        ("contrast", cv2.cvtColor(
            cv2.createCLAHE(clipLimit=16.0, tileGridSize=(8, 8)).apply(gray),
            cv2.COLOR_GRAY2BGR,
        )),
        ("highpass", cv2.cvtColor(strong_highpass.astype(np.uint8), cv2.COLOR_GRAY2BGR)),
        ("darkened", strong_darkened.astype(np.uint8)),
    ]


def _rects_agree(
    rect1: tuple[int, int, int, int], rect2: tuple[int, int, int, int],
) -> bool:
    """Require majority geometric agreement, not incidental touching pixels."""
    return bbox_iou(rect1, rect2) >= 0.5


def needs_contrast_recovery(
    boxes: list[TextBox], bbox: tuple[int, int, int, int], width: int, height: int,
) -> bool:
    """Spend a recovery pass on empty or fragmentary bands, never infer a mask."""
    x1, y1, x2, y2 = bbox
    local = [bbox_from_points(box.points, width, height) for box in boxes]
    local = [b for b in local if x1 <= (b[0] + b[2]) / 2 <= x2
             and y1 <= (b[1] + b[3]) / 2 <= y2]
    # Half the candidate width is only a compute gate. Any added pixels still
    # require two agreeing current-frame detector boxes, including short text.
    return not local or (max(b[2] for b in local) - min(b[0] for b in local)
                         < (x2 - x1) / 2)


def contrast_recovered_boxes(
    detector: TextDetector,
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> list[TextBox]:
    """Second-chance detection for one candidate band on the current frame.

    Runs detection on contrast-restored variants of the band around *bbox*.
    A recovered box must (a) have its center inside the candidate bbox and
    (b) be agreed on by at least two independent restorations; single-variant
    hits stay negative. Returns boxes mapped back to frame coordinates.
    """
    x1, y1, x2, y2 = bbox
    height, width = frame.shape[:2]
    margin_y = max(8, (y2 - y1 + 1) // 4)
    margin_x = max(8, (x2 - x1 + 1) // 8)
    cx1, cy1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
    cx2, cy2 = min(width - 1, x2 + margin_x), min(height - 1, y2 + margin_y)
    crop = frame[cy1:cy2 + 1, cx1:cx2 + 1]
    if crop.size == 0:
        return []

    def band_boxes(variant_crop: np.ndarray) -> list[tuple[TextBox, tuple[int, int, int, int]]]:
        found: list[tuple[TextBox, tuple[int, int, int, int]]] = []
        for box in detector.detect(variant_crop):
            bx1, by1, bx2, by2 = bbox_from_points(box.points, crop.shape[1], crop.shape[0])
            fx1, fy1, fx2, fy2 = bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1
            center_x, center_y = (fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0
            if x1 <= center_x <= x2 and y1 <= center_y <= y2:
                # TextBox carries crop-local polygon points; remap them so the
                # returned evidence lives in frame coordinates like every other
                # detector box.
                remapped = TextBox(
                    points=box.points.astype(np.float64) + np.array([cx1, cy1]),
                    confidence=box.confidence,
                    text=box.text,
                )
                found.append((remapped, (fx1, fy1, fx2, fy2)))
        return found

    # Flip state of the shared detector must not leak: the manual fallback is
    # a per-call choice here, not a mode switch for the rest of the video.
    manual_only = getattr(detector, "_manual_only", None)
    try:
        per_variant: list[tuple[str, list[tuple[TextBox, tuple[int, int, int, int]]]]] = []
        confirmed: dict[tuple[int, int, int, int], TextBox] = {}
        for family, variant_crop in _contrast_restored_variants(crop):
            entries = band_boxes(variant_crop)
            for earlier_family, earlier in per_variant:
                if family == earlier_family:
                    continue
                for entry in entries:
                    for other in earlier:
                        if _rects_agree(entry[1], other[1]):
                            confirmed.setdefault(entry[1], entry[0])
                            confirmed.setdefault(other[1], other[0])
            per_variant.append((family, entries))
            # Other glyphs may only agree with a later variant; one match
            # must not stop evidence collection for the rest of the band.
        return [confirmed[coords] for coords in sorted(confirmed)]
    finally:
        if manual_only is not None:
            detector._manual_only = manual_only


def refine_temporal_presence(
    video_path: str,
    result: CleanDetectionResult,
    candidate_segments: dict[str, Iterable[object]],
    expected_frame_count: int,
    progress=None,
    check_cancelled=None,
) -> list[str]:
    """Densely recheck detector-backed remove candidates inside coarse segments.

    Detection remains sequential and each active video frame is passed to the
    detector once.  A detector error is negative evidence: keeping that frame
    is safer than carrying forward a coarse remove decision.  A frame whose
    normal detection succeeds but finds nothing may still recover evidence
    through :func:`contrast_recovered_boxes` — per-frame positive evidence
    only; empty, failed, and protected content never gains presence.
    """
    detector = result.detector
    candidates = {
        candidate.id: candidate
        for candidate in result.candidates
        if candidate.id in candidate_segments and getattr(
            candidate, "detector_backed", bool(candidate.presence_frames)
        )
    }
    if detector is None or not candidates:
        return []

    segments = {
        candidate_id: [
            (int(segment.start), int(segment.end))
            for segment in candidate_segments[candidate_id]
        ]
        for candidate_id in candidates
    }
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video for temporal refinement: {video_path}")

    warnings: list[str] = []
    failed = getattr(result, "failed_frame_indices", set())
    result.failed_frame_indices = failed
    try:
        frame_index = 0
        while frame_index < expected_frame_count:
            if check_cancelled is not None:
                check_cancelled()
            ok, frame = cap.read()
            if not ok:
                raise ValueError(
                    f"Temporal refinement decoded {frame_index} frames; "
                    f"expected {expected_frame_count}"
                )
            active = [
                candidate
                for candidate_id, candidate in candidates.items()
                if any(start <= frame_index < end for start, end in segments[candidate_id])
            ]
            if active:
                for candidate in active:
                    candidate.temporal_sample_indices = sorted(set(
                        candidate.temporal_sample_indices or result.sample_indices
                    ) | {frame_index})
                    candidate.presence_frames = [
                        index for index in candidate.presence_frames if index != frame_index
                    ]
                if frame_index in failed:
                    boxes = []
                    detect_failed = True
                    result.sampled_frame_boxes[frame_index] = []
                elif frame_index in result.sampled_frame_boxes:
                    boxes = result.sampled_frame_boxes[frame_index]
                    detect_failed = False
                else:
                    try:
                        boxes = detector.detect(frame)
                        detect_failed = False
                    except ProcessingCancelledError:
                        raise
                    except Exception as exc:  # safety boundary: failed frame remains keep.
                        warnings.append(
                            f"temporal refinement failed at frame {frame_index}; "
                            f"keeping frame: {exc}"
                        )
                        boxes = []
                        detect_failed = True
                        failed.add(frame_index)
                    result.sampled_frame_boxes[frame_index] = boxes
                for candidate in active:
                    if any(
                        box_overlaps_bbox(
                            box, candidate.bbox,
                            frame.shape[1], frame.shape[0],
                        )
                        for box in boxes
                    ):
                        candidate.presence_frames.append(frame_index)
                    if not detect_failed and needs_contrast_recovery(
                        boxes, candidate.bbox, frame.shape[1], frame.shape[0],
                    ):
                        # White flash / cross-dissolve recovery: per-frame
                        # positive evidence from contrast-restored variants of
                        # this candidate's own band. Failed detection above
                        # never gets a second chance.
                        try:
                            recovered = contrast_recovered_boxes(
                                detector, frame, candidate.bbox,
                            )
                        except ProcessingCancelledError:
                            raise
                        except Exception as exc:
                            warnings.append(
                                f"temporal recovery failed at frame {frame_index}; "
                                f"keeping frame: {exc}"
                            )
                            failed.add(frame_index)
                            result.sampled_frame_boxes[frame_index] = []
                            for affected in active:
                                affected.presence_frames = [
                                    index for index in affected.presence_frames
                                    if index != frame_index
                                ]
                            break
                        if recovered:
                            candidate.presence_frames.append(frame_index)
                            result.sampled_frame_boxes[frame_index] = (
                                list(result.sampled_frame_boxes[frame_index])
                                + recovered
                            )
            frame_index += 1
            if progress is not None:
                progress(frame_index, expected_frame_count)
    finally:
        cap.release()

    for candidate in candidates.values():
        candidate.presence_frames = sorted(set(candidate.presence_frames))
    return warnings


def _leading_extensions(frame, boxes, min_x):
    """Recover leading glyphs clipped off a box by low horizontal contrast.

    Same conservative evidence as descender tails — neutral light/faint pixels
    with adjacent dark contrast — searched left of each box within the track
    bbox and at most half the box height, so bright scenery can only qualify
    when a dark separation borders it. White-on-white flashes carry no dark
    contrast and never qualify.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    extra = []
    for x1, y1, _x2, y2 in boxes:
        left = max(int(min_x), x1 - max(12, (y2 - y1 + 1) // 2))
        if left >= x1:
            continue
        strip = gray[y1:y2+1, left:x1]
        color = frame[y1:y2+1, left:x1]
        blue, green, red = color[..., 0], color[..., 1], color[..., 2]
        high = np.maximum(np.maximum(blue, green), red)
        low = np.minimum(np.minimum(blue, green), red)
        neutral = high - low <= 40
        light = ((strip >= 180) & neutral).astype(np.uint8)
        if not light.any():
            continue
        glyph = ((light > 0)
                 | (((strip >= 128) & neutral)
                    & cv2.dilate(light, np.ones((5, 5), np.uint8)))).astype(np.uint8)
        support = cv2.dilate((strip <= 90).astype(np.uint8), np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(glyph)
        for label in range(1, count):
            x, y, width, height, _ = stats[label]
            component = labels[y:y+height, x:x+width] == label
            if (width < 3 or height < max(3, (y2 - y1 + 1) // 4)
                    or not np.any(support[y:y+height, x:x+width][component])
                    or not np.any(light[y:y+height, x:x+width][component])):
                continue
            # The leading glyph belongs to the same text line, so it inherits the
            # row's vertical band instead of its own core extent.
            extra.append((left+int(x), y1, left+int(x+width)-1, y2))
    return sorted(set(extra))


def _descender_extensions(frame, boxes):
    """Recover narrow glyph tails supported by contrasting lower-edge pixels.

    Conservative light glyph / dark edge evidence only; other subtitle styles
    retain their detector geometry. White tails use the existing 20% glyph margin;
    black tails retain their three-pixel search limit.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    extra = []
    for x1, y1, x2, y2 in boxes:
        top, end = y1, min(gray.shape[0], y2+1+max(3, int(np.ceil((y2-y1+1)*.2))))
        strip = gray[top:end, x1:x2+1]
        color = frame[top:end, x1:x2+1]
        blue, green, red = color[..., 0], color[..., 1], color[..., 2]
        high = np.maximum(np.maximum(blue, green), red)
        low = np.minimum(np.minimum(blue, green), red)
        neutral = high - low <= 40
        light = ((strip >= 180) & neutral).astype(np.uint8)
        dark = (strip < 16).astype(np.uint8)
        dark[:max(0, y2-8-top)] = 0
        dark[y2+4-top:] = 0
        kernel = np.ones((9,9),np.uint8)
        # A weak light band connects antialiased edges to the bright glyph;
        # it cannot qualify without a bright seed and adjacent dark contrast.
        faint = ((strip >= 128) & neutral).astype(np.uint8)
        faint &= cv2.dilate(light, np.ones((3,3), np.uint8))
        contrast = (strip <= 90).astype(np.uint8)
        candidates = ((dark, cv2.dilate(light, kernel), dark),
                      (faint, cv2.dilate(contrast, kernel), light))
        for pixels, support, seed in candidates:
            count, labels, stats, _ = cv2.connectedComponentsWithStats(pixels)
            for label in range(1, count):
                x, y, width, height, _ = stats[label]
                bottom = top+y+height-1
                if (top+y > y2 or bottom <= y2
                        or (pixels is faint and (bottom == end-1 or x == 0 or x+width == strip.shape[1]))
                        ):
                    continue
                component = labels[y:y+height, x:x+width] == label
                if (not np.any(support[y:y+height, x:x+width][component])
                        or not np.any(seed[y:y+height, x:x+width][component])):
                    continue
                # Neighboring letters may share one outline above the edge; only
                # measure each disconnected tail below it, not the whole word.
                tail = component[y2-top+1-y:].astype(np.uint8)
                _, _, tails, _ = cv2.connectedComponentsWithStats(tail)
                for tx, ty, tw, th, _ in tails[1:]:
                    if tw <= y2-y1+1:
                        extra.append((x1+int(x+tx), y2+1+int(ty),
                                      x1+int(x+tx+tw)-1, y2+int(ty+th)))
    return sorted(set(extra))


def iter_boundary_frames(
    video_path: str,
    indices: Iterable[int],
    check_cancelled: Callable[[], None] | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Decode the requested subtitle boundary frames in ascending ordinal order."""
    reader = cv2.VideoCapture(video_path)
    try:
        if not reader.isOpened():
            raise ValueError("Cannot open video for local subtitle boundary checks")
        next_frame = 0
        for index in indices:
            if check_cancelled is not None:
                check_cancelled()
            skip_frames(reader, index - next_frame, check_cancelled)
            ok, frame = reader.read()
            if not ok:
                raise ValueError(f"Cannot decode subtitle boundary frame {index}")
            next_frame = index + 1
            yield index, frame
    finally:
        reader.release()


def recover_descenders(
    video_path: str,
    boxes_by_track: dict[str, dict[int, list[tuple[int, int, int, int]]]],
    left_bounds: Mapping[str, int],
    check_cancelled=None,
) -> None:
    """Extend per-frame boxes with glyph evidence from the same video frame."""
    indices = sorted({index for frames in boxes_by_track.values() for index in frames})
    if not indices:
        return
    reader = cv2.VideoCapture(video_path)
    try:
        if not reader.isOpened():
            raise ValueError("Cannot read subtitle outline evidence")
        skip_frames(reader, indices[0], check_cancelled)
        for index in range(indices[0], indices[-1] + 1):
            if check_cancelled is not None:
                check_cancelled()
            ok, frame = reader.read()
            if not ok:
                raise ValueError(f"Cannot decode subtitle outline frame {index}")
            for track_id, frames in boxes_by_track.items():
                boxes = frames.get(index)
                if boxes is None:
                    continue
                extra = (_descender_extensions(frame, boxes)
                         + _leading_extensions(frame, boxes, left_bounds[track_id]))
                if len(boxes) + len(extra) <= MAX_SPATIAL_BOXES_PER_FRAME:
                    frames[index] = boxes + extra
    finally:
        reader.release()
