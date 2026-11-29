"""Compatibility imports for the original text-detection module."""

import cv2 as cv2

from videowipe.detection.artifacts import (  # noqa: F401
    mask_from_candidates,
    write_clean_artifacts,
)
from videowipe.detection.candidates import (  # noqa: F401
    _PERSISTENT_OVERLAY_FRACTION,
    _STABLE_APPEARANCE_CORRELATION,
    _TIME_RE,
    _WATERMARK_RE,
    DETECT_MODES,
    _appearance_signature,
    _appearance_stability,
    _appearance_thumbnail,
    _band_fallback_detect,
    _candidate_label,
    _classify_region,
    _detect_fixed_logo_candidates,
    _detect_translucent_watermark_candidates,
    _largest_overlay_candidate,
    _mask_from_bbox,
    _prepare_band_variant,
    _region_bbox,
    _region_candidates,
    _zone,
    detect_clean_candidates,
    resolve_detect_params,
)
from videowipe.detection.candidates import bbox_from_points as _bbox  # noqa: F401
from videowipe.detection.candidates import bbox_iou as _iou_bbox  # noqa: F401
from videowipe.detection.candidates import box_overlaps_bbox as _box_overlaps_bbox  # noqa: F401
from videowipe.detection.dbnet import (  # noqa: F401
    DBNetDetector,
    _sample_frames,
    _sample_frames_with_indices,
    detect_subtitle_mask,
)
from videowipe.detection.dbnet import default_detector as _default_detector  # noqa: F401
from videowipe.detection.dbnet import iter_sample_frames_with_indices as _iter_sample_frames_with_indices  # noqa: F401
from videowipe.detection.intent import (  # noqa: F401
    _INTENT_TARGETS,
    _INTENT_ZONES,
    _KEEP_WORDS,
    _REGION_ALIASES,
    _REMOVE_WORDS,
    _candidate_matches_intent,
    _mentioned_after_words,
    _mentioned_targets,
    _mentioned_zones,
    _mentions_any,
    infer_regions_from_text,
    infer_targets_from_text,
    normalize_region,
    normalize_target,
    resolve_requested_targets,
    select_candidates_by_intent,
    select_clean_candidates,
)
from videowipe.detection.temporal import (  # noqa: F401
    _contrast_restored_variants,
    _rects_agree,
    refine_temporal_presence,
)
from videowipe.detection.temporal import contrast_recovered_boxes as _contrast_recovered_boxes  # noqa: F401
from videowipe.detection.temporal import needs_contrast_recovery as _needs_contrast_recovery  # noqa: F401
from videowipe.detection.types import (  # noqa: F401
    CleanCandidate,
    CleanDetectionResult,
    TargetType,
    TextBox,
    TextDetector,
)
