"""Target and region vocabulary, and intent-based candidate selection."""
from __future__ import annotations

from collections.abc import Iterable

from videowipe.detection.types import CleanCandidate

_INTENT_TARGETS = {
    "subtitle": ("subtitle", "subtitles", "caption", "captions", "字幕"),
    "timestamp": ("timestamp", "timecode", "date", "time", "时间戳", "日期", "时间"),
    "watermark": ("watermark", "water mark", "水印", "账号", "网址"),
    "logo": ("logo", "台标", "角标", "标志"),
    "scene_text": ("scene text", "road sign", "sign", "路牌", "招牌", "画面文字"),
}
_INTENT_ZONES = {
    "top-left": ("top left", "upper left", "左上", "左上角"),
    "top-right": ("top right", "upper right", "右上", "右上角"),
    "bottom-left": ("bottom left", "lower left", "左下", "左下角"),
    "bottom-right": ("bottom right", "lower right", "右下", "右下角"),
    "top": ("top", "upper", "顶部", "上方"),
    "bottom": ("bottom", "lower", "底部", "下方"),
    "center": ("center", "middle", "中间", "中央"),
}
_REGION_ALIASES = {
    "top-left": ("top-left", "upper-left", "left-top", "左上", "左上角"),
    "top-right": ("top-right", "upper-right", "right-top", "右上", "右上角"),
    "bottom-left": ("bottom-left", "lower-left", "left-bottom", "左下", "左下角"),
    "bottom-right": ("bottom-right", "lower-right", "right-bottom", "右下", "右下角"),
    "top": ("top", "upper", "顶部", "上方"),
    "bottom": ("bottom", "lower", "底部", "下方"),
    "center": ("center", "middle", "中间", "中央"),
}
_KEEP_WORDS = ("keep", "preserve", "保留", "不要去", "别去", "别删", "不要删")
_REMOVE_WORDS = ("remove", "clean", "erase", "delete", "去掉", "清理", "删除", "擦掉")


def normalize_target(value: str) -> str:
    """Normalize user-facing target names to candidate types."""
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "sub": "subtitle",
        "subs": "subtitle",
        "caption": "subtitle",
        "captions": "subtitle",
        "text": "subtitle",
        "subtitle": "subtitle",
        "timestamp": "timestamp",
        "time": "timestamp",
        "date": "timestamp",
        "watermark": "watermark",
        "text_watermark": "watermark",
        "logo": "logo",
        "scene_text": "scene_text",
        "unknown": "unknown_text",
        "region": "region",
    }
    return aliases.get(key, key)


def normalize_region(value: str) -> str:
    """Normalize user-facing region names."""
    key = value.strip().lower().replace("_", "-").replace(" ", "-")
    for region, aliases in _REGION_ALIASES.items():
        if key in {alias.lower().replace("_", "-").replace(" ", "-") for alias in aliases}:
            return region
    return key


def infer_regions_from_text(text: str) -> list[str]:
    """Infer region names mentioned in free-form text."""
    regions = []
    for region, aliases in _REGION_ALIASES.items():
        if _mentions_any(text, aliases):
            regions.append(region)
    return regions


def infer_targets_from_text(text: str) -> list[str]:
    """Infer target types mentioned in free-form text."""
    return sorted(_mentioned_targets(text))


def resolve_requested_targets(targets: Iterable[str] | None) -> list[str]:
    """Return target arguments accepted by the production clean request path."""
    target_list = list(targets or [])
    inferred = infer_targets_from_text(" ".join(target_list))
    target_list.extend(inferred)
    return [
        target
        for target in dict.fromkeys(target_list)
        if normalize_target(target) != target or target in inferred
    ]


def _mentions_any(text: str, terms: Iterable[str]) -> bool:
    folded = text.casefold()
    return any(term.casefold() in folded for term in terms)


def _mentioned_targets(intent: str) -> set[str]:
    return {
        target
        for target, terms in _INTENT_TARGETS.items()
        if _mentions_any(intent, terms)
    }


def _mentioned_zones(intent: str) -> set[str]:
    zones = {
        zone
        for zone, terms in _INTENT_ZONES.items()
        if _mentions_any(intent, terms)
    }
    if any(zone.startswith("top-") for zone in zones):
        zones.add("top")
    if any(zone.startswith("bottom-") for zone in zones):
        zones.add("bottom")
    return zones


def _mentioned_after_words(intent: str, words: Iterable[str]) -> tuple[set[str], set[str]]:
    targets: set[str] = set()
    zones: set[str] = set()
    for word in words:
        start = intent.casefold().find(word.casefold())
        if start < 0:
            continue
        fragment = intent[start:start + 40]
        for sep in (",", ";", "，", "；", "."):
            fragment = fragment.split(sep, 1)[0]
        targets.update(_mentioned_targets(fragment))
        zones.update(_mentioned_zones(fragment))
    return targets, zones


def _candidate_matches_intent(
    candidate: CleanCandidate,
    targets: set[str],
    zones: set[str],
    intent: str,
) -> bool:
    candidate_zone = candidate.label.split(" ", 1)[0]
    if targets and normalize_target(candidate.type) not in targets:
        return False
    if zones:
        zone_matches = candidate_zone in zones
        if "top" in zones and candidate_zone.startswith("top"):
            zone_matches = True
        if "bottom" in zones and candidate_zone.startswith("bottom"):
            zone_matches = True
        if not zone_matches:
            return False
    samples = " ".join(candidate.text_samples).casefold()
    return not samples or not intent or any(
        sample.casefold() in intent.casefold()
        for sample in candidate.text_samples
        if sample
    ) or bool(targets or zones)


def select_clean_candidates(
    candidates: Iterable[CleanCandidate],
    targets: Iterable[str] | None = None,
    intent: str | None = None,
) -> list[CleanCandidate]:
    """Select candidates for removal by default rules or requested targets."""
    candidate_list = list(candidates)
    normalized = {normalize_target(t) for t in (targets or []) if t}
    if not normalized:
        selected = [c for c in candidate_list if c.default_remove]
    else:
        selected = [c for c in candidate_list if normalize_target(c.type) in normalized]
    if intent:
        selected = select_candidates_by_intent(candidate_list, intent, selected)
    return selected


def select_candidates_by_intent(
    candidates: Iterable[CleanCandidate],
    intent: str,
    fallback: Iterable[CleanCandidate] | None = None,
) -> list[CleanCandidate]:
    """Select candidates using conservative local intent rules."""
    candidate_list = list(candidates)
    keep_mode = _mentions_any(intent, _KEEP_WORDS)
    remove_mode = _mentions_any(intent, _REMOVE_WORDS)
    targets = _mentioned_targets(intent)
    zones = _mentioned_zones(intent)
    fallback_list = list(fallback or [])

    if keep_mode and not remove_mode:
        keep_targets = targets
        keep_zones = zones
        return [
            c for c in fallback_list
            if not _candidate_matches_intent(c, keep_targets, keep_zones, intent)
        ]

    keep_targets, keep_zones = _mentioned_after_words(intent, _KEEP_WORDS)
    remove_targets, remove_zones = _mentioned_after_words(intent, _REMOVE_WORDS)
    if keep_mode and remove_mode:
        targets = remove_targets or (targets - keep_targets)
        zones = remove_zones or zones

    if not targets and not zones:
        return fallback_list

    selected = [
        c for c in candidate_list
        if _candidate_matches_intent(c, targets, zones, intent)
    ]
    if keep_targets or keep_zones:
        selected = [
            c for c in selected
            if not _candidate_matches_intent(c, keep_targets, keep_zones, intent)
        ]
    return selected
