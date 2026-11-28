const jobUrl = id => `/jobs/${encodeURIComponent(id)}`;

export async function request(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(typeof payload.detail === "string" ? payload.detail : `请求未完成 (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return payload;
}

function jsonOptions(method, body) {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export function postJson(url, body) {
  return request(url, jsonOptions("POST", body));
}

export function createJob(file, intent) {
  const form = new FormData();
  form.append("video", file);
  if (intent.trim()) form.append("intent", intent.trim());
  return request("/jobs", { method: "POST", body: form });
}

export const getJob = id => request(jobUrl(id));
export const getCurrentJob = () => request("/jobs/current");
export const deleteCurrentJob = () => request("/jobs/current", { method: "DELETE" });
export const getPreview = id => request(`${jobUrl(id)}/preview`);
export const saveReview = (id, body) => request(`${jobUrl(id)}/review`, jsonOptions("PATCH", body));
export const startTrial = (id, body) => postJson(`${jobUrl(id)}/trial`, body);
export const confirmJob = (id, body) => postJson(`${jobUrl(id)}/confirm`, body);
export const cancelJob = id => postJson(`${jobUrl(id)}/cancel`, {});
export const retryJob = (id, body) => postJson(`${jobUrl(id)}/retry`, body);
export const setPlayback = (id, body) => postJson(`${jobUrl(id)}/playback`, body);

export function releasePlayback(id, leaseId) {
  const options = jsonOptions("POST", { lease_id: leaseId, trial_id: null });
  return fetch(`${jobUrl(id)}/playback`, { ...options, keepalive: true });
}

export const sourceVideoUrl = id => `${jobUrl(id)}/source-video`;
export const trialVideoUrl = (id, trialId) => `${jobUrl(id)}/trial-video?trial_id=${encodeURIComponent(trialId)}`;
export const resultVideoUrl = (id, revision) => `${jobUrl(id)}/result-video?revision=${encodeURIComponent(revision)}`;
export const downloadUrl = id => `${jobUrl(id)}/download`;

export function getResultReview(id, trackId) {
  const query = trackId ? "?track_id=" + encodeURIComponent(trackId) : "";
  return request(`${jobUrl(id)}/result-review${query}`);
}

export const markResult = (id, body) => postJson(`${jobUrl(id)}/result-review`, body);
export const getMask = (id, frame, revision) => fetch(`${jobUrl(id)}/mask?frame_index=${frame}&revision=${revision}`);
export const clearPredictions = id => request(`${jobUrl(id)}/prediction-cache`, { method: "DELETE" });

export function openProgressStream(id, onStatus) {
  const stream = new EventSource(`${jobUrl(id)}/progress`);
  stream.onmessage = event => onStatus(JSON.parse(event.data));
  return stream;
}
