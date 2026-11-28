const busyStatuses = new Set([
  "restoring", "uploading", "pending", "trial_running", "running", "cancelling",
]);

export function createState(status = "restoring") {
  return {
    job: { status, id: null, file: null, stream: null, trial: null, previewLoading: false },
    media: {
      source: null,
      view: "source",
      localURL: null,
      epoch: 0,
      seeking: false,
      sourceSupported: true,
    },
    review: {
      tracks: [],
      selectedIds: [],
      bboxDrafts: {},
      segmentDrafts: {},
      activeTrackId: null,
      manualTime: false,
      loaded: false,
      revision: 0,
      finalPlanReady: false,
      saveQueue: Promise.resolve(),
      saveError: null,
      saving: 0,
      saveGeneration: 0,
      keyboardSave: null,
      protections: [],
      undoStack: [],
      savedReview: null,
      evidenceImages: new Map(),
    },
    result: { revision: null, reviewRevision: null, loopWindow: null },
    mask: { epoch: 0, timer: null, hasRemoval: true },
  };
}

export function resetState({ job, media, review, result, mask }) {
  const initial = createState("ready");
  Object.assign(job, initial.job, { previewLoading: job.previewLoading });
  Object.assign(media, initial.media, { epoch: media.epoch + 1 });
  // In-flight saves still settle through this queue and decrement the counter.
  Object.assign(review, initial.review, {
    saveQueue: review.saveQueue,
    saving: review.saving,
    saveGeneration: review.saveGeneration + 1,
    keyboardSave: review.keyboardSave,
  });
  Object.assign(result, initial.result);
  Object.assign(mask, initial.mask, { epoch: mask.epoch + 1, timer: mask.timer });
}

export function busy(status) {
  return busyStatuses.has(status);
}

export function canEdit({ job, review }) {
  return review.loaded && ["pending", "preview_ready", "done"].includes(job.status);
}

export function duration(source) {
  return source ? source.frame_count / source.fps : 0;
}

export function effectiveSegments(review, track) {
  return review.segmentDrafts[track.id] || track.segments;
}

export function effectiveBBox(review, track) {
  return review.bboxDrafts[track.id] || track.bbox;
}

export function selectedTracks(review) {
  return review.tracks
    .filter(track => review.selectedIds.includes(track.id))
    .map(track => ({ ...track, segments: effectiveSegments(review, track) }));
}

export function removalTracks(review) {
  return selectedTracks(review)
    .filter(track => track.has_mask !== false || review.bboxDrafts[track.id]);
}

export function reviewRequest(review, start, length) {
  const { selectedIds, bboxDrafts, segmentDrafts, protections } = review;
  return {
    selected_ids: [...selectedIds],
    bbox_overrides: Object.fromEntries(Object.entries(bboxDrafts).filter(([id]) => selectedIds.includes(id))),
    segment_overrides: Object.fromEntries(Object.entries(segmentDrafts).filter(([id]) => selectedIds.includes(id))),
    protections: structuredClone(protections),
    start_seconds: Number(start),
    duration_seconds: Number(length),
  };
}

export function signature(request) {
  return JSON.stringify([
    ...(request.selected_ids || []).slice().sort(),
    Object.entries(request.bbox_overrides || {}).sort(([a], [b]) => a.localeCompare(b)),
    Object.entries(request.segment_overrides || {}).sort(([a], [b]) => a.localeCompare(b)),
    request.protections || [],
    request.start_seconds,
    request.duration_seconds,
  ]);
}
