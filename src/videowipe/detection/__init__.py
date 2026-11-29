"""Text detection, candidate selection, and mask generation."""

from videowipe.detection.artifacts import (
    mask_from_candidates,
    write_clean_artifacts,
)
from videowipe.detection.candidates import (
    DETECT_MODES,
    bbox_from_points,
    bbox_iou,
    box_overlaps_bbox,
    detect_clean_candidates,
    resolve_detect_params,
)
from videowipe.detection.dbnet import (
    DBNetDetector,
    default_detector,
    detect_subtitle_mask,
    iter_sample_frames_with_indices,
)
from videowipe.detection.intent import (
    infer_regions_from_text,
    infer_targets_from_text,
    normalize_region,
    normalize_target,
    resolve_requested_targets,
    select_candidates_by_intent,
    select_clean_candidates,
)
from videowipe.detection.temporal import (
    contrast_recovered_boxes,
    needs_contrast_recovery,
    refine_temporal_presence,
)
from videowipe.detection.types import (
    CleanCandidate,
    CleanDetectionResult,
    TargetType,
    TextBox,
    TextDetector,
)

__all__ = [
    "DETECT_MODES",
    "CleanCandidate",
    "CleanDetectionResult",
    "DBNetDetector",
    "TargetType",
    "TextBox",
    "TextDetector",
    "bbox_from_points",
    "bbox_iou",
    "box_overlaps_bbox",
    "contrast_recovered_boxes",
    "default_detector",
    "detect_clean_candidates",
    "detect_subtitle_mask",
    "infer_regions_from_text",
    "infer_targets_from_text",
    "iter_sample_frames_with_indices",
    "mask_from_candidates",
    "needs_contrast_recovery",
    "normalize_region",
    "normalize_target",
    "refine_temporal_presence",
    "resolve_detect_params",
    "resolve_requested_targets",
    "select_candidates_by_intent",
    "select_clean_candidates",
    "write_clean_artifacts",
]
