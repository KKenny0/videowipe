"""Detection regression snapshots and remove/keep baseline evaluation.

The default invocation preserves the historic candidate snapshot workflow.  It
is deliberately named a *regression snapshot*: it is not a quality benchmark.
Pass ``--manifest`` to evaluate fixed, indexed annotations with remove/keep
semantics and to write a structured fact-baseline report plus visual previews.
Pass ``--decision-manifest`` to reuse those annotations across multiple
selection requests without rerunning detection for every case.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import videowipe
from videowipe.detect import (
    mask_from_candidates,
    resolve_requested_targets,
)
from videowipe.plan import (
    predicted_mask_at,
    remove_union_mask,
)
from videowipe.planning import finalize, prepare

FACT_BASELINE_REPORT_SCHEMA_VERSION = 2
FACT_BASELINE_MANIFEST_SCHEMA_VERSION = 1
DECISION_BASELINE_REPORT_SCHEMA_VERSION = 2
DECISION_BASELINE_MANIFEST_SCHEMA_VERSION = 1
MIN_ANNOTATED_OBJECT_COVERAGE = 0.10


def _compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute region Jaccard for two binary masks.

    The empty/empty case is a perfect match.  Callers that want to exclude
    frames with no remove target do so explicitly rather than changing the
    metric definition.
    """
    a = np.asarray(mask_a).squeeze().astype(bool)
    b = np.asarray(mask_b).squeeze().astype(bool)
    if a.shape != b.shape:
        raise ValueError(f"Mask shapes differ: {a.shape} vs {b.shape}")
    intersection = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return intersection / union if union else 1.0


def _davis_seg2bmap(mask: np.ndarray) -> np.ndarray:
    """Port DAVIS' ``_seg2bmap`` for same-size binary masks.

    Its half-pixel, origin-directed boundary convention differs from a simple
    morphological erosion.  Keep this implementation aligned with the DAVIS
    reference so reported Boundary F remains comparable to its definition.
    """
    seg = np.asarray(mask).squeeze().astype(bool)
    if seg.ndim != 2:
        raise ValueError(f"DAVIS boundary requires a 2D mask, got {seg.shape}")
    east = np.zeros_like(seg)
    south = np.zeros_like(seg)
    southeast = np.zeros_like(seg)
    east[:, :-1] = seg[:, 1:]
    south[:-1, :] = seg[1:, :]
    southeast[:-1, :-1] = seg[1:, 1:]
    boundary = (seg ^ east) | (seg ^ south) | (seg ^ southeast)
    boundary[-1, :] = seg[-1, :] ^ east[-1, :]
    boundary[:, -1] = seg[:, -1] ^ south[:, -1]
    boundary[-1, -1] = False
    return boundary


def _davis_disk(radius: int) -> np.ndarray:
    """Return the same flat, Euclidean disk used by ``skimage.disk`` here."""
    coordinates = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    return ((xx * xx + yy * yy) <= radius * radius).astype(np.uint8)


def compute_boundary_f(
    mask_a: np.ndarray, mask_b: np.ndarray, bound_th: float = 0.008
) -> float:
    """Compute the DAVIS 2017 Boundary F definition for two binary masks."""
    foreground = np.asarray(mask_a).squeeze().astype(bool)
    ground_truth = np.asarray(mask_b).squeeze().astype(bool)
    if foreground.shape != ground_truth.shape:
        raise ValueError(f"Mask shapes differ: {foreground.shape} vs {ground_truth.shape}")
    if foreground.ndim != 2:
        raise ValueError(f"Boundary F requires 2D masks, got {foreground.shape}")
    bound_pix = bound_th if bound_th >= 1 else math.ceil(
        bound_th * np.linalg.norm(foreground.shape)
    )
    radius = int(bound_pix)
    foreground_boundary = _davis_seg2bmap(foreground)
    ground_truth_boundary = _davis_seg2bmap(ground_truth)
    kernel = _davis_disk(radius)
    foreground_dilated = cv2.dilate(foreground_boundary.astype(np.uint8), kernel).astype(bool)
    ground_truth_dilated = cv2.dilate(ground_truth_boundary.astype(np.uint8), kernel).astype(bool)
    ground_truth_match = ground_truth_boundary & foreground_dilated
    foreground_match = foreground_boundary & ground_truth_dilated
    foreground_count = int(foreground_boundary.sum())
    ground_truth_count = int(ground_truth_boundary.sum())
    if foreground_count == 0 and ground_truth_count > 0:
        precision, recall = 1.0, 0.0
    elif foreground_count > 0 and ground_truth_count == 0:
        precision, recall = 0.0, 1.0
    elif foreground_count == 0 and ground_truth_count == 0:
        precision = recall = 1.0
    else:
        precision = float(foreground_match.sum()) / foreground_count
        recall = float(ground_truth_match.sum()) / ground_truth_count
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _sha256_named_files(entries: list[tuple[str, Path]]) -> str:
    """Hash stable logical names and bytes, never caller-specific paths."""
    digest = hashlib.sha256()
    for logical_name, path in sorted(entries, key=lambda entry: entry[0]):
        digest.update(logical_name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _git_command(*args: str) -> list[str]:
    return ["git", "-C", str(_project_root()), *args]


def _git_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("GIT_DIR", None)
    environment.pop("GIT_WORK_TREE", None)
    return environment


def _git_provenance() -> dict[str, Any]:
    try:
        head = subprocess.check_output(
            _git_command("rev-parse", "HEAD"),
            text=True,
            stderr=subprocess.DEVNULL,
            env=_git_environment(),
        ).strip()
        tracked_status = subprocess.check_output(
            _git_command("status", "--porcelain=v1", "--untracked-files=no"),
            text=True,
            stderr=subprocess.DEVNULL,
            env=_git_environment(),
        )
        full_status = subprocess.check_output(
            _git_command("status", "--porcelain=v1", "--untracked-files=all"),
            text=True,
            stderr=subprocess.DEVNULL,
            env=_git_environment(),
        )
        untracked_paths = [
            line[3:] for line in full_status.splitlines() if line.startswith("?? ")
        ]
        return {
            "git_head": head,
            "tracked_worktree_is_clean": not bool(tracked_status.strip()),
            "untracked_paths": untracked_paths,
            "worktree_status_sha256": hashlib.sha256(
                full_status.encode("utf-8")
            ).hexdigest(),
        }
    except (OSError, subprocess.CalledProcessError):
        return {
            "git_head": None,
            "tracked_worktree_is_clean": None,
            "untracked_paths": None,
            "worktree_status_sha256": None,
        }


def _require_clean_git_worktree(relevant_paths: list[Path]) -> None:
    provenance = _git_provenance()
    if provenance["tracked_worktree_is_clean"] is not True:
        raise RuntimeError(
            "A formal baseline requires a clean tracked git worktree; commit "
            "the evaluator and tracked inputs before rerunning."
        )
    root = _project_root().resolve()
    for path in relevant_paths:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError:
            raise RuntimeError(
                f"A formal baseline input is outside the project repository: {resolved}"
            ) from None
        try:
            subprocess.check_output(
                _git_command("ls-files", "--error-unmatch", "--", str(relative)),
                text=True,
                stderr=subprocess.DEVNULL,
                env=_git_environment(),
            )
        except (OSError, subprocess.CalledProcessError):
            raise RuntimeError(
                f"A formal baseline input is not tracked by git: {relative}"
            ) from None


def _baseline_provenance(
    input_paths: list[tuple[str, Path]],
    annotation_paths: list[tuple[str, Path]],
    detect_mode: str,
    ocr_mode: str,
    legacy_paths: list[tuple[str, Path]] | None = None,
) -> dict[str, Any]:
    return {
        "git": _git_provenance(),
        "videowipe_version": videowipe.__version__,
        "python_version": sys.version.split()[0],
        "opencv_version": cv2.__version__,
        "detect_mode": detect_mode,
        "ocr_mode": ocr_mode,
        "evaluator_source_sha256": _evaluator_source_hash(),
        "input_sha256": _sha256_named_files(input_paths),
        "annotation_sha256": _sha256_named_files(annotation_paths),
        "legacy_calibration_sha256": (
            _sha256_named_files(legacy_paths) if legacy_paths else None
        ),
    }


def _assert_formal_state_unchanged(
    initial: dict[str, Any],
    capture: Any,
    relevant_paths: list[Path],
) -> None:
    _require_clean_git_worktree(relevant_paths)
    current = capture()
    if current != initial:
        raise RuntimeError(
            "Formal baseline source, inputs, or git state changed during evaluation; "
            "discard the report and rerun from a stable worktree."
        )


def _weight_provenance(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise RuntimeError(f"Detector weight is missing after detection: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "filename": path.name,
        "sha256": digest.hexdigest(),
    }


def _detector_weight_state(draft: Any) -> tuple[Path, dict[str, str]] | None:
    weight = draft.detector_weight
    if weight is None:
        return None
    supplied, loaded_sha256 = weight
    path = Path(supplied).resolve()
    provenance = _weight_provenance(path)
    if loaded_sha256 is not None and provenance["sha256"] != loaded_sha256:
        raise RuntimeError(f"Detector weight changed during evaluation: {path.name}")
    if loaded_sha256 is not None:
        provenance["sha256"] = loaded_sha256
    return path, provenance


def _record_detector_weight(
    states: dict[Path, dict[str, str]], draft: Any
) -> None:
    state = _detector_weight_state(draft)
    if state is None:
        return
    path, provenance = state
    if path in states and states[path] != provenance:
        raise RuntimeError(f"Detector weight changed during evaluation: {path.name}")
    states[path] = provenance


def _assert_detector_weights_unchanged(
    states: dict[Path, dict[str, str]],
) -> None:
    for path, expected in states.items():
        if _weight_provenance(path) != expected:
            raise RuntimeError(
                f"Detector weight changed during formal evaluation: {path.name}"
            )


class _BaselineCustody:
    """Keep baseline evidence stable until its report is atomically published."""

    def __init__(
        self,
        input_paths: list[tuple[str, Path]],
        annotation_paths: list[tuple[str, Path]],
        protected_paths: list[Path],
        detect_mode: str,
        ocr_mode: str,
        require_clean_git: bool,
        legacy_paths: list[tuple[str, Path]] | None = None,
    ) -> None:
        self._input_paths = input_paths
        self._annotation_paths = annotation_paths
        self._protected_paths = protected_paths
        self._detect_mode = detect_mode
        self._ocr_mode = ocr_mode
        self._legacy_paths = legacy_paths
        self._formal = require_clean_git
        self._detector_weights: dict[Path, dict[str, str]] = {}
        if self._formal:
            _require_clean_git_worktree(self._protected_paths)
        self._initial_provenance = self._capture()

    def _capture(self) -> dict[str, Any]:
        return _baseline_provenance(
            self._input_paths,
            self._annotation_paths,
            self._detect_mode,
            self._ocr_mode,
            self._legacy_paths,
        )

    def record_detector_weight(self, draft: Any) -> None:
        _record_detector_weight(self._detector_weights, draft)

    def publish(
        self,
        output_path: str,
        report: dict[str, Any],
        previews: _PreviewCustody | None = None,
    ) -> None:
        report["provenance"] = {
            **self._initial_provenance,
            "detector_weights": sorted(
                self._detector_weights.values(),
                key=lambda item: (item["filename"], item["sha256"]),
            ),
        }
        preview_paths: list[Path] = []
        if previews is not None:
            previews.validate_report_destination(Path(output_path))
            preview_paths = previews.protected_paths
            previews.publish()

        def final_check() -> None:
            _assert_formal_state_unchanged(
                self._initial_provenance,
                self._capture,
                self._protected_paths,
            )
            _assert_detector_weights_unchanged(self._detector_weights)

        _write_json_report(
            Path(output_path),
            report,
            [
                *self._protected_paths,
                *self._detector_weights,
                *preview_paths,
            ],
            before_replace=final_check if self._formal else None,
        )


def _evaluator_source_files() -> list[tuple[str, Path]]:
    package = Path(videowipe.__file__).resolve().parent
    return [
        ("scripts/eval_clean_detection.py", Path(__file__).resolve()),
        ("src/videowipe/_media.py", package / "_media.py"),
        ("src/videowipe/detect.py", Path(sys.modules["videowipe.detect"].__file__).resolve()),
        *((f"src/videowipe/detection/{path.name}", path) for path in sorted((package / "detection").glob("*.py"))),
        ("src/videowipe/engine.py", Path(sys.modules["videowipe.engine"].__file__).resolve()),
        ("src/videowipe/plan.py", Path(sys.modules["videowipe.plan"].__file__).resolve()),
        ("src/videowipe/planning.py", Path(sys.modules["videowipe.planning"].__file__).resolve()),
        ("src/videowipe/weights.py", package / "weights.py"),
    ]


def _evaluator_source_hash() -> str:
    return _sha256_named_files(_evaluator_source_files())


def _validate_supported_opencv() -> None:
    """Keep the evaluator on the same supported path as production detection."""
    try:
        major = int(cv2.__version__.split(".", maxsplit=1)[0])
    except ValueError:
        major = 0
    if major >= 5:
        raise RuntimeError(
            "OpenCV 5 is not currently supported by VideoWipe's production DBNet "
            "path; install opencv-python-headless<5."
        )


def _detect_video(
    video_path: str, detect_mode: str, ocr_mode: str
) -> tuple[Any, list[Any], np.ndarray, str]:
    _validate_supported_opencv()
    draft = prepare(
        video_path, detect_mode=detect_mode, ocr=ocr_mode,
    )
    selected = [
        candidate for candidate in draft.candidates
        if candidate.id in draft.proposed_remove_ids
    ]
    return draft, selected, np.asarray(
        mask_from_candidates(selected, draft.frame_shape)
    ).squeeze() > 0, "dbnet_default"


def _legacy_calibration_metric(
    generated_mask: np.ndarray, video_path: str, mask_dir: str | None
) -> dict[str, Any]:
    """Return the old static-Golden comparison with non-quality wording."""
    metric: dict[str, Any] = {"name": "legacy_calibration_metric", "available": False}
    if not mask_dir:
        return metric
    stem = Path(video_path).stem
    golden_path = Path(mask_dir) / f"{stem}_mask.png"
    if not golden_path.exists():
        metric["missing_golden"] = str(golden_path)
        return metric
    golden = cv2.imread(str(golden_path), cv2.IMREAD_GRAYSCALE)
    if golden is None:
        metric["missing_golden"] = f"cannot read: {golden_path}"
        return metric
    golden_binary = golden > 127
    if golden_binary.shape != generated_mask.shape:
        metric["missing_golden"] = (
            f"shape mismatch: {golden_binary.shape} vs {generated_mask.shape}"
        )
        return metric
    metric.update(
        {
            "available": True,
            "golden_area_ratio": round(float(golden_binary.mean()), 6),
            "iou": round(_compute_mask_iou(generated_mask, golden_binary), 6),
        }
    )
    return metric


def _candidate_report(result: Any, selected: list[Any]) -> list[dict[str, Any]]:
    selected_ids = {candidate.id for candidate in selected}
    height, width = result.frame_shape
    rows = []
    for candidate in result.candidates:
        x1, y1, x2, y2 = candidate.bbox
        rows.append(
            {
                "id": candidate.id,
                "type": candidate.type,
                "bbox": list(candidate.bbox),
                "area_ratio": round(((x2 - x1) * (y2 - y1)) / (width * height), 4),
                "selected": candidate.id in selected_ids,
                "reason": candidate.reason,
                "abnormal_bbox": x2 > width or y2 > height or x1 < 0 or y1 < 0,
                "text_samples": candidate.text_samples[:3],
            }
        )
    return rows


def _eval_video(
    video_path: str,
    mask_dir: str | None = None,
    detect_mode: str = "balanced",
    ocr_mode: str = "off",
) -> dict[str, Any]:
    """Return a candidate regression snapshot for compatibility."""
    result, selected, generated_mask, execution_path = _detect_video(
        video_path, detect_mode, ocr_mode
    )
    legacy = _legacy_calibration_metric(generated_mask, video_path, mask_dir)
    report: dict[str, Any] = {
        "report_kind": "regression_snapshot",
        "video": Path(video_path).name,
        "detect_mode": detect_mode,
        "ocr_mode": ocr_mode,
        "detector_execution_path": execution_path,
        "candidate_count": len(result.candidates),
        "selected_count": len(selected),
        "frame_shape": list(result.frame_shape),
        "empty_detection": not result.candidates,
        "generated_mask_area_ratio": round(float(generated_mask.mean()), 6),
        "candidates": _candidate_report(result, selected),
        "legacy_calibration_metric": legacy,
    }
    if not legacy["available"] and "missing_golden" in legacy:
        report["golden_mask_missing"] = legacy["missing_golden"]
    if report["empty_detection"]:
        report["warning"] = "No candidates detected"
    return report


def _print_report(report: dict[str, Any]) -> None:
    print(f"\n{'=' * 60}\nRegression snapshot: {report['video']}")
    print(f"Shape: {report['frame_shape']}")
    print(f"Mask area ratio: {report['generated_mask_area_ratio']:.4f}")
    legacy = report["legacy_calibration_metric"]
    if legacy["available"]:
        print(f"Legacy calibration IoU: {legacy['iou']:.4f}")
    if report.get("golden_mask_missing"):
        print(f"MISSING LEGACY GOLDEN: {report['golden_mask_missing']}")
    print(f"Candidates: {report['candidate_count']}  Selected: {report['selected_count']}")


def _compare_against_regression_snapshot(
    reports: list[dict[str, Any]], snapshot_path: str
) -> bool:
    if not os.path.exists(snapshot_path):
        print(f"Regression snapshot not found: {snapshot_path}")
        return False
    with open(snapshot_path, encoding="utf-8") as fh:
        snapshot = json.load(fh)
    by_video = {row["video"]: row for row in snapshot}
    current_videos = {report["video"] for report in reports}
    stable = True
    for report in reports:
        previous = by_video.get(report["video"])
        if previous is None:
            print(f"NEW: {report['video']} (not in regression snapshot)")
            stable = False
            continue
        if report["candidate_count"] != previous["candidate_count"]:
            print(f"DRIFT: {report['video']} candidate count changed")
            stable = False
        if report["empty_detection"] != previous["empty_detection"]:
            print(f"DRIFT: {report['video']} empty_detection changed")
            stable = False
        previous_types = {row["type"] for row in previous["candidates"]}
        current_types = {row["type"] for row in report["candidates"]}
        if previous_types != current_types:
            print(f"DRIFT: {report['video']} candidate types changed")
            stable = False
    for video in sorted(set(by_video) - current_videos):
        print(f"REMOVED: {video} (present in regression snapshot but not current run)")
        stable = False
    return stable


def _resolve_within(root: Path, relative_path: str, label: str) -> Path:
    """Resolve a manifest path and reject absolute, traversal, and escaping links."""
    supplied = Path(relative_path)
    if supplied.is_absolute():
        raise ValueError(f"{label} must be relative, not absolute: {relative_path}")
    if ".." in supplied.parts:
        raise ValueError(f"{label} must not contain parent traversal: {relative_path}")
    root = root.resolve()
    resolved = (root / supplied).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError(f"{label} escapes its root: {relative_path}") from None
    return resolved


def _load_fact_manifest(manifest_path: str, input_dir: str) -> dict[str, Any]:
    path = Path(manifest_path).resolve()
    with path.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    if not isinstance(manifest, dict):
        raise TypeError("Fact-baseline manifest root must be an object")
    if manifest.get("schema_version") != FACT_BASELINE_MANIFEST_SCHEMA_VERSION:
        raise ValueError("Unsupported or missing fact-baseline manifest schema_version")
    videos = manifest.get("videos")
    if not isinstance(videos, list) or not videos:
        raise ValueError("Manifest must contain a non-empty videos list")
    seen_videos: set[str] = set()
    root = Path(input_dir).resolve()
    for video in videos:
        if not isinstance(video, dict):
            raise TypeError("Every fact-baseline video must be an object")
        name = video.get("file")
        if not isinstance(name, str) or not name or name in seen_videos:
            raise ValueError("Every manifest video requires a unique file")
        seen_videos.add(name)
        video_path = _resolve_within(root, name, "Manifest video")
        if not video_path.is_file():
            raise ValueError(f"Manifest video is missing: {name}")
        objects = video.get("objects")
        frames = video.get("frames")
        if not isinstance(objects, list) or not isinstance(frames, list) or not frames:
            raise ValueError(f"Video {name} needs non-empty objects and frames")
        ids: set[int] = set()
        for obj in objects:
            if not isinstance(obj, dict):
                raise TypeError(f"Video {name} objects must be objects")
            object_id = obj.get("id")
            if not isinstance(object_id, int) or object_id < 1 or object_id in ids:
                raise ValueError(f"Video {name} has duplicate or invalid object ID: {object_id}")
            ids.add(object_id)
            if obj.get("action") not in {"remove", "keep"}:
                raise ValueError(f"Video {name} object {object_id} needs remove or keep action")
            if not isinstance(obj.get("type"), str) or not obj["type"]:
                raise ValueError(f"Video {name} object {object_id} needs a type")
        frame_numbers: set[int] = set()
        for frame in frames:
            if not isinstance(frame, dict):
                raise TypeError(f"Video {name} frames must be objects")
            index = frame.get("frame")
            mask = frame.get("mask")
            if not isinstance(index, int) or index < 0 or index in frame_numbers:
                raise ValueError(f"Video {name} has duplicate or invalid frame number: {index}")
            frame_numbers.add(index)
            if not isinstance(mask, str):
                raise TypeError(f"Video {name} frame {index} mask must be a string")
            mask_path = _resolve_within(path.parent, mask, "Annotation mask")
            if not mask_path.is_file():
                raise ValueError(f"Video {name} frame {index} has missing mask: {mask}")
    return manifest


def _load_decision_manifest(
    manifest_path: str, input_dir: str
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    path = Path(manifest_path).resolve()
    with path.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    if not isinstance(manifest, dict):
        raise TypeError("Decision-baseline manifest root must be an object")
    if manifest.get("schema_version") != DECISION_BASELINE_MANIFEST_SCHEMA_VERSION:
        raise ValueError("Unsupported or missing decision-baseline manifest schema_version")
    if manifest.get("set_kind") != "decision_calibration_set":
        raise ValueError("Decision-baseline manifest set_kind must be decision_calibration_set")
    fact_name = manifest.get("fact_manifest")
    if not isinstance(fact_name, str) or not fact_name:
        raise ValueError("Decision-baseline manifest requires fact_manifest")
    fact_path = _resolve_within(path.parent, fact_name, "Fact manifest")
    if not fact_path.is_file():
        raise ValueError(f"Decision-baseline fact manifest is missing: {fact_name}")
    fact_manifest = _load_fact_manifest(str(fact_path), input_dir)
    videos = {video["file"]: video for video in fact_manifest["videos"]}
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Decision-baseline manifest requires a non-empty cases list")

    seen: set[str] = set()
    normalized_cases: list[dict[str, Any]] = []
    for case in cases:
        if not isinstance(case, dict):
            raise TypeError("Every decision case must be an object")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError(f"Every decision case requires a unique id: {case_id}")
        seen.add(case_id)
        video_name = case.get("file")
        if video_name not in videos:
            raise ValueError(f"Decision case {case_id} references unknown video: {video_name}")
        request = case.get("request", {})
        if not isinstance(request, dict) or set(request) - {"targets", "intent"}:
            raise ValueError(
                f"Decision case {case_id} request only supports targets and intent"
            )
        targets = request.get("targets", [])
        intent = request.get("intent")
        if not isinstance(targets, list) or any(
            not isinstance(target, str) or not target.strip() for target in targets
        ):
            raise ValueError(f"Decision case {case_id} targets must be non-empty strings")
        targets = [target.strip() for target in targets]
        unsupported = [
            target for target in targets
            if not resolve_requested_targets([target])
        ]
        if unsupported:
            raise ValueError(
                f"Decision case {case_id} has unsupported target(s): {unsupported}"
            )
        targets = resolve_requested_targets(targets)
        if intent is not None and (
            not isinstance(intent, str) or not intent.strip()
        ):
            raise ValueError(f"Decision case {case_id} intent must be null or a non-empty string")
        intent = intent.strip() if intent is not None else None
        expected = case.get("expected_actions")
        if not isinstance(expected, dict):
            raise TypeError(f"Decision case {case_id} requires expected_actions")
        object_ids = {obj["id"] for obj in videos[video_name]["objects"]}
        try:
            expected_ids = {int(object_id) for object_id in expected}
        except (TypeError, ValueError):
            raise ValueError(
                f"Decision case {case_id} expected_actions keys must be object IDs"
            ) from None
        if expected_ids != object_ids or len(expected_ids) != len(expected):
            raise ValueError(
                f"Decision case {case_id} must define every object action exactly once"
            )
        normalized_actions = {int(key): value for key, value in expected.items()}
        if any(action not in {"remove", "keep"} for action in normalized_actions.values()):
            raise ValueError(
                f"Decision case {case_id} expected actions must be remove or keep"
            )
        normalized_cases.append(
            {
                "id": case_id,
                "file": video_name,
                "request": {"targets": targets, "intent": intent},
                "expected_actions": normalized_actions,
            }
        )
    return {**manifest, "cases": normalized_cases}, fact_manifest, fact_path


def _read_indexed_mask(mask_path: Path, shape: tuple[int, int], allowed_ids: set[int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Cannot read annotation mask: {mask_path}")
    if mask.ndim == 3:
        if not np.array_equal(mask[..., 0], mask[..., 1]) or not np.array_equal(mask[..., 1], mask[..., 2]):
            raise ValueError(f"Annotation mask must be indexed grayscale: {mask_path}")
        mask = mask[..., 0]
    if mask.shape != shape:
        raise ValueError(f"Annotation mask shape mismatch for {mask_path}: {mask.shape} vs {shape}")
    unknown = set(np.unique(mask).tolist()) - {0, *allowed_ids}
    if unknown:
        raise ValueError(f"Annotation mask has unknown object IDs {sorted(unknown)}: {mask_path}")
    return mask


def _read_fixed_frames(video_path: Path, frame_numbers: set[int]) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    frames: dict[int, np.ndarray] = {}
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index in frame_numbers:
            frames[index] = frame
        index += 1
    capture.release()
    missing = sorted(frame_numbers - frames.keys())
    if missing:
        raise ValueError(f"Video has missing annotated frame(s) {missing}: {video_path}")
    return frames


def _annotation_overlay(frame: np.ndarray, indexed: np.ndarray, objects: dict[int, dict[str, Any]]) -> np.ndarray:
    overlay = frame.copy()
    for object_id, obj in objects.items():
        color = (51, 204, 51) if obj["action"] == "remove" else (255, 204, 0)
        region = indexed == object_id
        overlay[region] = (
            overlay[region].astype(np.float32) * 0.35
            + np.asarray(color, dtype=np.float32) * 0.65
        ).astype(np.uint8)
    return overlay


def _preview_images(
    frame: np.ndarray,
    indexed: np.ndarray,
    predicted: np.ndarray,
    objects: dict[int, dict[str, Any]],
) -> dict[str, np.ndarray]:
    annotated = _annotation_overlay(frame, indexed, objects)
    prediction = frame.copy()
    prediction[predicted] = (
        prediction[predicted].astype(np.float32) * 0.3
        + np.asarray((255, 0, 255), dtype=np.float32) * 0.7
    ).astype(np.uint8)
    remove = np.isin(indexed, [key for key, value in objects.items() if value["action"] == "remove"])
    keep = np.isin(indexed, [key for key, value in objects.items() if value["action"] == "keep"])
    errors = frame.copy()
    errors[predicted & remove] = (0, 220, 0)
    errors[remove & ~predicted] = (0, 220, 255)
    errors[predicted & ~remove & ~keep] = (0, 0, 255)
    errors[predicted & keep] = (255, 0, 0)
    return {"annotations": annotated, "prediction": prediction, "errors": errors}


def _new_preview_run_id() -> str:
    return f"run-{secrets.token_hex(16)}"


class _PreviewCustody:
    """Keep encoded previews off stable paths until final custody succeeds."""

    # ponytail: immutable run directories can leave unreachable orphans if the
    # final report write fails; add pruning only if artifact growth matters.

    def __init__(self, artifact_dir: Path) -> None:
        supplied_root = artifact_dir.absolute()
        if supplied_root.is_symlink():
            raise ValueError(f"Preview artifact directory must not be a symlink: {supplied_root}")
        self._root = supplied_root.resolve()
        self._run_id = _new_preview_run_id()
        self._files: dict[str, bytes] = {}

    @property
    def protected_paths(self) -> list[Path]:
        run = self._root / self._run_id
        return [self._root, run, *(run / name for name in self._files)]

    def validate_report_destination(self, output_path: Path) -> None:
        supplied = output_path.absolute()
        if supplied.is_symlink():
            raise ValueError(f"Baseline report must not be a symlink: {supplied}")
        destination = supplied.resolve()
        run = (self._root / self._run_id).resolve()
        if (
            destination == self._root
            or destination == run
            or run in destination.parents
        ):
            raise ValueError(
                f"Baseline report must not overwrite preview evidence: {destination}"
            )

    def stage(
        self,
        artifact_id: str,
        frame_index: int,
        frame: np.ndarray,
        indexed: np.ndarray,
        predicted: np.ndarray,
        objects: dict[int, dict[str, Any]],
    ) -> dict[str, str]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", artifact_id):
            raise ValueError(f"Unsafe preview artifact id: {artifact_id!r}")
        if frame_index < 0:
            raise ValueError(f"Preview frame index must be non-negative: {frame_index}")
        paths: dict[str, str] = {}
        for key, image in _preview_images(frame, indexed, predicted, objects).items():
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise RuntimeError(f"Cannot encode preview: {artifact_id}/{key}")
            content = encoded.tobytes()
            digest = hashlib.sha256(content).hexdigest()
            filename = f"{artifact_id}-frame-{frame_index:06d}-{key}-{digest}.png"
            previous = self._files.setdefault(filename, content)
            if previous != content:
                raise RuntimeError(f"Preview digest collision: {filename}")
            paths[key] = f"{self._run_id}/{filename}"
        return paths

    def publish(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        if self._root.is_symlink():
            raise ValueError(f"Preview artifact directory must not be a symlink: {self._root}")
        destination = self._root / self._run_id
        if destination.is_symlink() or destination.exists():
            raise ValueError(f"Preview run destination already exists: {self._run_id}")
        with tempfile.TemporaryDirectory(
            dir=self._root,
            prefix=f".{self._run_id}-",
        ) as stage:
            stage_path = Path(stage)
            for filename, content in sorted(self._files.items()):
                with (stage_path / filename).open("xb") as output:
                    output.write(content)
            if destination.is_symlink() or destination.exists():
                raise ValueError(f"Preview run destination already exists: {self._run_id}")
            os.rename(stage_path, destination)


def _write_json_report(
    destination: Path,
    report: dict[str, Any],
    protected_paths: list[Path],
    before_replace: Any = None,
) -> None:
    """Write a report atomically without following an existing symlink."""
    destination = destination.absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError(f"Baseline report must not be a symlink: {destination}")
    resolved_destination = destination.resolve()
    if resolved_destination in {path.resolve() for path in protected_paths}:
        raise ValueError(
            f"Baseline report must not overwrite an input: {resolved_destination}"
        )
    if resolved_destination.exists() and not resolved_destination.is_file():
        raise ValueError(
            f"Baseline report must be a regular file: {resolved_destination}"
        )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=resolved_destination.parent,
            prefix=f".{resolved_destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            temporary_path = Path(temporary.name)
        if before_replace is not None:
            before_replace()
        os.replace(temporary_path, resolved_destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _artifact_id(video_name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(video_name).stem).strip("-") or "video"
    fingerprint = hashlib.sha256(video_name.encode("utf-8")).hexdigest()[:12]
    return f"{stem}-{fingerprint}"


def _candidate_masks(candidates: list[Any], shape: tuple[int, int]) -> list[tuple[Any, np.ndarray]]:
    return [
        (candidate, np.asarray(mask_from_candidates([candidate], shape)).squeeze() > 0)
        for candidate in candidates
    ]


def _visible_annotation_matches(
    indexed: np.ndarray,
    objects: dict[int, dict[str, Any]],
    candidate_masks: list[tuple[Any, np.ndarray]],
    selected_ids: set[str],
) -> list[dict[str, Any]]:
    """Separate classifier evidence from the selected removal decision."""
    matches = []
    for object_id, obj in objects.items():
        actual = indexed == object_id
        if not actual.any():
            continue
        hits = [candidate for candidate, mask in candidate_masks if np.any(mask & actual)]
        selected_hits = [candidate for candidate in hits if candidate.id in selected_ids]
        candidate_types = sorted({candidate.type for candidate in hits})
        selected_types = sorted({candidate.type for candidate in selected_hits})
        selected_masks = [
            mask for candidate, mask in candidate_masks
            if candidate.id in selected_ids and np.any(mask & actual)
        ]
        selected_prediction = (
            np.logical_or.reduce(selected_masks) if selected_masks else np.zeros_like(actual)
        )
        selected_coverage = float((selected_prediction & actual).sum()) / float(actual.sum())
        matches.append(
            {
                "object_id": object_id,
                "annotation_type": obj["type"],
                "action": obj["action"],
                "candidate_types": candidate_types,
                "selected_candidate_types": selected_types,
                "classifier_semantic_match": obj["type"] in candidate_types,
                "selected_prediction_coverage": round(selected_coverage, 6),
                "selection_intent_match": bool(selected_hits) if obj["action"] == "remove" else not bool(selected_hits),
            }
        )
    return matches


def _matched_object_metrics(
    indexed: np.ndarray,
    objects: dict[int, dict[str, Any]],
    candidate_masks: list[tuple[Any, np.ndarray]],
    selected_ids: set[str],
) -> list[dict[str, Any]]:
    """Score each visible object only against selected candidates that hit it.

    Global output quality is reported separately as the remove-union metric.
    This local score avoids treating a different, valid remove object as a
    false positive for the object currently being inspected.
    """
    metrics = []
    for object_id, obj in objects.items():
        actual = indexed == object_id
        if not actual.any():
            continue
        matched_masks = [
            mask for candidate, mask in candidate_masks
            if candidate.id in selected_ids and np.any(mask & actual)
        ]
        prediction = np.logical_or.reduce(matched_masks) if matched_masks else np.zeros_like(actual)
        if obj["action"] == "remove":
            metrics.append(
                {
                    "object_id": object_id,
                    "action": "remove",
                    "region_jaccard": round(_compute_mask_iou(prediction, actual), 6),
                    "boundary_f": round(compute_boundary_f(prediction, actual), 6),
                }
            )
        else:
            metrics.append(
                {
                    "object_id": object_id,
                    "action": "keep",
                    "prediction_coverage": round(float((prediction & actual).sum()) / float(actual.sum()), 6),
                }
            )
    return metrics


def _mean(values: list[float]) -> float | None:
    return round(float(np.mean(values)), 6) if values else None


def evaluate_fact_baseline(
    input_dir: str,
    manifest_path: str,
    output_path: str,
    artifact_dir: str,
    mask_dir: str | None = None,
    detect_mode: str = "balanced",
    ocr_mode: str = "off",
    require_clean_git: bool = False,
) -> dict[str, Any]:
    """Evaluate fixed indexed annotations and write the stable report schema."""
    manifest = _load_fact_manifest(manifest_path, input_dir)
    manifest_path_obj = Path(manifest_path).resolve()
    manifest_root = manifest_path_obj.parent
    input_root = Path(input_dir).resolve()
    artifacts = Path(artifact_dir).resolve()
    preview_custody = _PreviewCustody(artifacts)
    video_reports: list[dict[str, Any]] = []
    frame_union_jaccards: list[float] = []
    frame_union_boundary_f: list[float] = []
    object_jaccards: list[float] = []
    object_boundary_f: list[float] = []
    keep_injury: list[float] = []
    no_target_false_removal: list[float] = []
    all_semantic_matches: list[bool] = []
    all_selection_matches: list[bool] = []
    input_paths: list[tuple[str, Path]] = [
        (
            video_spec["file"],
            _resolve_within(input_root, video_spec["file"], "Manifest video"),
        )
        for video_spec in manifest["videos"]
    ]
    annotation_paths: list[tuple[str, Path]] = [
        (f"manifest/{manifest_path_obj.name}", manifest_path_obj)
    ]
    for video_spec in manifest["videos"]:
        for frame_spec in video_spec["frames"]:
            annotation_paths.append(
                (
                    frame_spec["mask"],
                    _resolve_within(
                        manifest_root, frame_spec["mask"], "Annotation mask"
                    ),
                )
            )
    legacy_calibration_paths: list[tuple[str, Path]] = []
    if mask_dir:
        for video_spec in manifest["videos"]:
            golden_path = Path(mask_dir) / f"{Path(video_spec['file']).stem}_mask.png"
            if golden_path.is_file():
                legacy_calibration_paths.append(
                    (f"legacy/{golden_path.name}", golden_path.resolve())
                )
    protected_paths = [
        path for _, path in input_paths + annotation_paths + legacy_calibration_paths
    ] + [path for _, path in _evaluator_source_files()]
    custody = _BaselineCustody(
        input_paths,
        annotation_paths,
        protected_paths,
        detect_mode,
        ocr_mode,
        require_clean_git,
        legacy_calibration_paths,
    )

    for video_spec in manifest["videos"]:
        video_name = video_spec["file"]
        video_path = _resolve_within(input_root, video_name, "Manifest video")
        draft, _default_selected, _static, execution_path = _detect_video(
            str(video_path), detect_mode, ocr_mode
        )
        custody.record_detector_weight(draft)
        shape = tuple(draft.frame_shape)
        # Build a WipePlan (default flow, no user direction) so the fact
        # baseline reflects the safety rule + temporal segments — the same
        # decision the engine makes on a default clean run. Per-frame metrics
        # use the plan's temporal prediction rather than one static mask.
        plan = finalize(draft, refine=detect_mode != "fast")
        selected = [c for c in draft.candidates if c.id in {t.id for t in plan.remove_tracks}]
        generated = remove_union_mask(plan)
        if generated.shape != shape:
            raise ValueError(f"Generated mask shape mismatch for {video_path}: {generated.shape} vs {shape}")
        objects = {obj["id"]: obj for obj in video_spec["objects"]}
        fixed_frames = _read_fixed_frames(video_path, {entry["frame"] for entry in video_spec["frames"]})
        candidate_masks = _candidate_masks(draft.candidates, shape)
        selected_ids = {candidate.id for candidate in selected}
        frame_reports = []
        legacy = _legacy_calibration_metric(generated, str(video_path), mask_dir)
        for frame_spec in video_spec["frames"]:
            frame_index = frame_spec["frame"]
            mask_name = frame_spec["mask"]
            mask_path = _resolve_within(manifest_root, mask_name, "Annotation mask")
            indexed = _read_indexed_mask(mask_path, shape, set(objects))
            remove = np.isin(indexed, [key for key, value in objects.items() if value["action"] == "remove"])
            keep = np.isin(indexed, [key for key, value in objects.items() if value["action"] == "keep"])
            has_remove = bool(remove.any())
            # Per-frame temporal prediction from the plan (vs. the old replayed
            # static mask). This is what closes subtitle-gap false erasures.
            prediction = predicted_mask_at(plan, frame_index)
            jaccard = _compute_mask_iou(prediction, remove) if has_remove else None
            boundary_f = compute_boundary_f(prediction, remove) if has_remove else None
            frame_keep_injury = float((prediction & keep).sum()) / float(keep.sum()) if keep.any() else None
            false_removal = float(prediction.sum()) / float(prediction.size) if not has_remove else None
            matches = _visible_annotation_matches(
                indexed, objects, candidate_masks, selected_ids
            )
            object_metrics = _matched_object_metrics(
                indexed, objects, candidate_masks, selected_ids
            )
            for metric in object_metrics:
                if metric["action"] == "remove":
                    object_jaccards.append(metric["region_jaccard"])
                    object_boundary_f.append(metric["boundary_f"])
                else:
                    keep_injury.append(metric["prediction_coverage"])
            all_semantic_matches.extend(
                match["classifier_semantic_match"] for match in matches
            )
            all_selection_matches.extend(
                match["selection_intent_match"] for match in matches
            )
            previews = preview_custody.stage(
                _artifact_id(video_name),
                frame_index,
                fixed_frames[frame_index],
                indexed,
                prediction,
                objects,
            )
            frame_reports.append(
                {
                    "frame": frame_index,
                    "annotation_mask": frame_spec["mask"],
                    "remove_region_jaccard": round(jaccard, 6) if jaccard is not None else None,
                    "remove_boundary_f": round(boundary_f, 6) if boundary_f is not None else None,
                    "keep_prediction_coverage": round(frame_keep_injury, 6) if frame_keep_injury is not None else None,
                    "no_remove_false_removal_area_ratio": round(false_removal, 6) if false_removal is not None else None,
                    "object_metrics": object_metrics,
                    "visible_annotation_matches": matches,
                    "previews": previews,
                }
            )
            if jaccard is not None:
                frame_union_jaccards.append(jaccard)
            if boundary_f is not None:
                frame_union_boundary_f.append(boundary_f)
            if false_removal is not None:
                no_target_false_removal.append(false_removal)
        video_reports.append(
            {
                "video": video_name,
                "artifact_id": _artifact_id(video_name),
                "frame_shape": list(shape),
                "objects": video_spec["objects"],
                "detect_mode": detect_mode,
                "ocr_mode": ocr_mode,
                "detector_execution_path": execution_path,
                "candidate_count": len(draft.candidates),
                "selected_count": len(selected),
                "candidates": _candidate_report(draft, selected),
                "legacy_calibration_metric": legacy,
                "frames": frame_reports,
            }
        )
    report = {
        "schema_version": FACT_BASELINE_REPORT_SCHEMA_VERSION,
        "report_kind": "detection_fact_baseline",
        "aggregation": {
            "frame_remove_union": "Mean across annotated frames with a visible remove target; compares the selected union with the remove union.",
            "visible_object": "Mean across visible annotation instances only; each object uses only selected candidates that overlap that object.",
            "semantic": "Classifier type and selection intent are evaluated separately on visible annotation instances only.",
        },
        "macro_average": {
            "frame_remove_union_region_jaccard": _mean(frame_union_jaccards),
            "frame_remove_union_boundary_f": _mean(frame_union_boundary_f),
            "visible_remove_object_region_jaccard": _mean(object_jaccards),
            "visible_remove_object_boundary_f": _mean(object_boundary_f),
            "visible_keep_prediction_coverage": _mean(keep_injury),
            "no_remove_false_removal_area_ratio": _mean(no_target_false_removal),
            "visible_annotation_semantic_match_rate": _mean([float(value) for value in all_semantic_matches]),
            "visible_annotation_selection_intent_match_rate": _mean([float(value) for value in all_selection_matches]),
        },
        "videos": video_reports,
    }
    custody.publish(output_path, report, preview_custody)
    return report


def evaluate_decision_baseline(
    input_dir: str,
    manifest_path: str,
    output_path: str,
    detect_mode: str = "balanced",
    ocr_mode: str = "off",
    require_clean_git: bool = False,
) -> dict[str, Any]:
    """Evaluate request-to-track decisions while reusing detection per video."""
    manifest, fact_manifest, fact_manifest_path = _load_decision_manifest(
        manifest_path, input_dir
    )
    manifest_path_obj = Path(manifest_path).resolve()
    manifest_root = fact_manifest_path.parent
    input_root = Path(input_dir).resolve()
    video_specs = {video["file"]: video for video in fact_manifest["videos"]}
    used_videos = sorted({case["file"] for case in manifest["cases"]})
    input_paths = [
        (name, _resolve_within(input_root, name, "Manifest video"))
        for name in used_videos
    ]
    annotation_paths: list[tuple[str, Path]] = [
        (f"manifest/{manifest_path_obj.name}", manifest_path_obj),
        (f"manifest/{fact_manifest_path.name}", fact_manifest_path),
    ]
    for name in used_videos:
        for frame_spec in video_specs[name]["frames"]:
            annotation_paths.append(
                (
                    frame_spec["mask"],
                    _resolve_within(
                        manifest_root, frame_spec["mask"], "Annotation mask"
                    ),
                )
            )
    protected_paths = [
        path for _, path in input_paths + annotation_paths
    ] + [path for _, path in _evaluator_source_files()]
    custody = _BaselineCustody(
        input_paths,
        annotation_paths,
        protected_paths,
        detect_mode,
        ocr_mode,
        require_clean_git,
    )

    detections: dict[str, Any] = {}
    indexed_frames: dict[str, list[tuple[int, np.ndarray]]] = {}
    candidate_masks_by_video: dict[str, list[tuple[Any, np.ndarray]]] = {}
    candidate_evidence_by_video: dict[str, list[dict[str, Any]]] = {}
    case_reports: list[dict[str, Any]] = []
    remove_available: list[bool] = []
    remove_selected_when_available: list[bool] = []
    keep_false_selected: list[bool] = []
    action_matches: list[bool] = []
    exact_cases: list[bool] = []
    visible_candidate_type_matches: list[bool] = []

    for case in manifest["cases"]:
        video_name = case["file"]
        video_path = _resolve_within(input_root, video_name, "Manifest video")
        video_spec = video_specs[video_name]
        if video_name not in detections:
            draft, _selected, _static, execution_path = _detect_video(
                str(video_path), detect_mode, ocr_mode
            )
            custody.record_detector_weight(draft)
            detections[video_name] = (draft, execution_path)
            objects = {obj["id"]: obj for obj in video_spec["objects"]}
            shape = tuple(draft.frame_shape)
            indexed_frames[video_name] = [
                (
                    frame_spec["frame"],
                    _read_indexed_mask(
                        _resolve_within(
                            manifest_root, frame_spec["mask"], "Annotation mask"
                        ),
                        shape,
                        set(objects),
                    ),
                )
                for frame_spec in video_spec["frames"]
            ]
            annotated_ids = {
                int(object_id)
                for _frame_index, indexed in indexed_frames[video_name]
                for object_id in np.unique(indexed)
                if object_id != 0
            }
            missing_ids = sorted(set(objects) - annotated_ids)
            if missing_ids:
                raise ValueError(
                    f"Decision baseline video {video_name} has declared object(s) "
                    f"missing from every annotation frame: {missing_ids}"
                )
            candidate_masks = _candidate_masks(draft.candidates, shape)
            candidate_masks_by_video[video_name] = candidate_masks
            evidence = []
            for candidate, mask in candidate_masks:
                object_coverages = {}
                for object_id in objects:
                    visible_pixels = sum(
                        int((indexed == object_id).sum())
                        for _frame_index, indexed in indexed_frames[video_name]
                    )
                    overlap_pixels = sum(
                        int((mask & (indexed == object_id)).sum())
                        for _frame_index, indexed in indexed_frames[video_name]
                    )
                    if visible_pixels:
                        object_coverages[object_id] = overlap_pixels / visible_pixels
                matched_ids = sorted(
                    object_id
                    for object_id, coverage in object_coverages.items()
                    if coverage >= MIN_ANNOTATED_OBJECT_COVERAGE
                )
                matched_types = sorted({objects[object_id]["type"] for object_id in matched_ids})
                evidence.append({
                    "candidate_id": candidate.id,
                    "candidate_type": candidate.type,
                    "matched_object_ids": matched_ids,
                    "matched_object_coverage": {
                        str(object_id): round(object_coverages[object_id], 6)
                        for object_id in matched_ids
                    },
                    "matched_annotation_types": matched_types,
                    "semantic_type_match": candidate.type in matched_types,
                    "mixed_object": len(matched_ids) > 1,
                    "mixed_semantic": len(matched_types) > 1,
                })
            candidate_evidence_by_video[video_name] = evidence
        draft, execution_path = detections[video_name]
        request = case["request"]
        case_draft = draft.for_request(
            targets=request["targets"], intent=request["intent"], request=request,
        )
        plan = finalize(
            case_draft,
            refine=False,
        )
        final_remove_ids = {track.id for track in plan.remove_tracks}
        candidate_masks = candidate_masks_by_video[video_name]
        candidate_evidence = {
            item["candidate_id"]: item
            for item in candidate_evidence_by_video[video_name]
        }
        objects = {
            obj["id"]: {**obj, "action": case["expected_actions"][obj["id"]]}
            for obj in video_spec["objects"]
        }
        frame_reports = []
        case_matches: list[bool] = []
        for frame_index, indexed in indexed_frames[video_name]:
            object_reports = []
            for object_id, obj in objects.items():
                actual = indexed == object_id
                if not actual.any():
                    continue
                hit_ids = sorted(
                    candidate.id
                    for candidate, mask in candidate_masks
                    if np.any(mask & actual)
                )
                selected_hit_ids = [
                    candidate_id
                    for candidate_id in hit_ids
                    if candidate_id in final_remove_ids
                ]
                candidate_available = bool(hit_ids)
                semantic_candidate_available = any(
                    candidate_evidence[candidate_id]["candidate_type"] == obj["type"]
                    for candidate_id in hit_ids
                )
                selected_for_removal = bool(selected_hit_ids)
                expected_action = obj["action"]
                action_match = (
                    selected_for_removal
                    if expected_action == "remove"
                    else not selected_for_removal
                )
                failure_kind = None
                if not action_match:
                    relevant_ids = (
                        selected_hit_ids if expected_action == "keep" else hit_ids
                    )
                    if expected_action == "remove" and not candidate_available:
                        failure_kind = "candidate_missing"
                    elif any(
                        candidate_evidence[candidate_id]["mixed_semantic"]
                        for candidate_id in relevant_ids
                    ):
                        failure_kind = "candidate_mixed"
                    elif not semantic_candidate_available:
                        failure_kind = "semantic_mismatch"
                    else:
                        failure_kind = "selection_miss"
                if expected_action == "remove":
                    remove_available.append(candidate_available)
                    if candidate_available:
                        remove_selected_when_available.append(selected_for_removal)
                else:
                    keep_false_selected.append(selected_for_removal)
                action_matches.append(action_match)
                case_matches.append(action_match)
                visible_candidate_type_matches.append(semantic_candidate_available)
                object_reports.append(
                    {
                        "object_id": object_id,
                        "annotation_type": obj["type"],
                        "expected_action": expected_action,
                        "candidate_ids": hit_ids,
                        "selected_candidate_ids": selected_hit_ids,
                        "candidate_available": candidate_available,
                        "semantic_candidate_available": semantic_candidate_available,
                        "action_match": action_match,
                        "failure_kind": failure_kind,
                    }
                )
            frame_reports.append({"frame": frame_index, "objects": object_reports})
        exact = bool(case_matches) and all(case_matches)
        exact_cases.append(exact)
        case_reports.append(
            {
                "id": case["id"],
                "video": video_name,
                "request": request,
                "detector_execution_path": execution_path,
                "candidate_count": len(draft.candidates),
                "selected_candidate_ids": sorted(final_remove_ids),
                "case_exact_action_match": exact,
                "frames": frame_reports,
            }
        )

    annotated_candidate_evidence = [
        item
        for video_name in used_videos
        for item in candidate_evidence_by_video[video_name]
        if item["matched_object_ids"]
    ]
    report = {
        "schema_version": DECISION_BASELINE_REPORT_SCHEMA_VERSION,
        "report_kind": "decision_selection_baseline",
        "set_kind": manifest["set_kind"],
        "aggregation": {
            "unit": "Visible annotated object instance on a fixed frame.",
            "candidate_availability": "Whether any detected candidate overlaps an expected remove object.",
            "selection_given_candidate": "Whether an available expected remove object is selected by the final plan decision.",
            "candidate_semantics": "Candidate purity and type agreement are measured against all fixed-frame annotations for each video.",
        },
        "macro_average": {
            "visible_remove_candidate_availability_rate": _mean(
                [float(value) for value in remove_available]
            ),
            "visible_remove_selection_recall_given_candidate": _mean(
                [float(value) for value in remove_selected_when_available]
            ),
            "visible_keep_false_selection_rate": _mean(
                [float(value) for value in keep_false_selected]
            ),
            "visible_annotation_action_match_rate": _mean(
                [float(value) for value in action_matches]
            ),
            "visible_annotation_candidate_type_match_rate": _mean(
                [float(value) for value in visible_candidate_type_matches]
            ),
            "annotated_candidate_semantic_match_rate": _mean([
                float(item["semantic_type_match"])
                for item in annotated_candidate_evidence
            ]),
            "mixed_object_candidate_rate": _mean([
                float(item["mixed_object"])
                for item in annotated_candidate_evidence
            ]),
            "mixed_semantic_candidate_rate": _mean([
                float(item["mixed_semantic"])
                for item in annotated_candidate_evidence
            ]),
            "case_exact_action_match_rate": _mean(
                [float(value) for value in exact_cases]
            ),
        },
        "videos": [
            {
                "video": video_name,
                "candidates": candidate_evidence_by_video[video_name],
            }
            for video_name in used_videos
        ],
        "cases": case_reports,
    }
    custody.publish(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="VideoWipe detection regression and baseline evaluator")
    parser.add_argument("input_dir", help="Directory containing calibration videos")
    manifests = parser.add_mutually_exclusive_group()
    manifests.add_argument("--manifest", help="Fact-baseline indexed annotation manifest")
    manifests.add_argument("--decision-manifest", help="Decision-baseline request manifest")
    parser.add_argument("--output", help="Baseline JSON output (mode-specific default)")
    parser.add_argument("--artifact-dir", default="result/fact-baseline/previews", help="Fact-baseline preview directory")
    parser.add_argument("--require-clean-git", action="store_true", help="Refuse a formal baseline from a dirty worktree")
    parser.add_argument("--write-regression-snapshot", dest="write_snapshot", action="store_true", help="Write detection_regression_snapshot.json")
    parser.add_argument("--write-baseline", dest="write_legacy_snapshot", action="store_true", help="Compatibility mode: write detection_baseline.json")
    parser.add_argument("--compare-regression-snapshot", action="store_true", help="Compare detection_regression_snapshot.json")
    parser.add_argument("--compare-baseline", dest="compare_legacy_snapshot", action="store_true", help="Compatibility mode: compare detection_baseline.json")
    parser.add_argument("--mask-dir", help="Legacy static Golden masks ({stem}_mask.png)")
    parser.add_argument("--detect-mode", default="balanced", choices=["fast", "balanced", "sensitive"])
    parser.add_argument("--ocr", default="off", choices=["auto", "off", "rapidocr"])
    args = parser.parse_args()
    if not os.path.isdir(args.input_dir):
        parser.error(f"Not a directory: {args.input_dir}")
    try:
        if args.decision_manifest:
            output = args.output or "result/decision-baseline/report.json"
            report = evaluate_decision_baseline(
                args.input_dir,
                args.decision_manifest,
                output,
                detect_mode=args.detect_mode,
                ocr_mode=args.ocr,
                require_clean_git=args.require_clean_git,
            )
            print(f"Decision baseline report: {output}")
            print(json.dumps(report["macro_average"], ensure_ascii=False))
            return
        if args.manifest:
            output = args.output or "result/fact-baseline/report.json"
            report = evaluate_fact_baseline(
                args.input_dir, args.manifest, output, args.artifact_dir,
                mask_dir=args.mask_dir, detect_mode=args.detect_mode, ocr_mode=args.ocr,
                require_clean_git=args.require_clean_git,
            )
            print(f"Fact baseline report: {output}")
            print(json.dumps(report["macro_average"], ensure_ascii=False))
            return
        videos = sorted(
            str(path) for path in Path(args.input_dir).iterdir()
            if path.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov", ".webm"}
        )
        if not videos:
            parser.error(f"No video files found in: {args.input_dir}")
        reports = []
        for path in videos:
            try:
                report = _eval_video(path, args.mask_dir, args.detect_mode, args.ocr)
            except Exception as exc:
                print(f"ERROR processing {path}: {exc}", file=sys.stderr)
                reports.append(
                    {
                        "video": Path(path).name,
                        "error": str(exc),
                        "candidate_count": 0,
                        "selected_count": 0,
                        "empty_detection": True,
                        "candidates": [],
                    }
                )
                continue
            reports.append(report)
            _print_report(report)
        new_snapshot_path = Path(args.input_dir) / "detection_regression_snapshot.json"
        legacy_snapshot_path = Path(args.input_dir) / "detection_baseline.json"
        write_paths = []
        if args.write_snapshot:
            write_paths.append(new_snapshot_path)
        if args.write_legacy_snapshot:
            write_paths.append(legacy_snapshot_path)
        for snapshot_path in write_paths:
            snapshot_path.write_text(
                json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"Regression snapshot written to {snapshot_path}")
        comparisons_are_stable = True
        if args.compare_regression_snapshot:
            comparisons_are_stable &= _compare_against_regression_snapshot(
                reports, str(new_snapshot_path)
            )
        if args.compare_legacy_snapshot:
            comparisons_are_stable &= _compare_against_regression_snapshot(
                reports, str(legacy_snapshot_path)
            )
        total_candidates = sum(report["candidate_count"] for report in reports)
        empty_count = sum(1 for report in reports if report["empty_detection"])
        errors = sum(1 for report in reports if "error" in report)
        abnormal_count = sum(
            1
            for report in reports
            for candidate in report.get("candidates", [])
            if candidate.get("abnormal_bbox")
        )
        print(
            f"Summary: {len(videos)} videos, {total_candidates} total candidates, "
            f"{empty_count} empty detections, {errors} errors, "
            f"{abnormal_count} abnormal bboxes"
        )
        if errors:
            raise SystemExit(1)
        if not comparisons_are_stable or abnormal_count:
            raise SystemExit(2)
    except (RuntimeError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
