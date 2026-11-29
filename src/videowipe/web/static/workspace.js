import * as api from "./api.js";
import {
  fmt,
  imageMetrics,
  parseIntervals,
  recommendTrialWindow,
  trackName,
  transformBBox,
  validBBox,
  validTrialRange,
} from "./geometry.js";
import {
  busy,
  canEdit,
  createState,
  duration,
  effectiveBBox,
  effectiveSegments,
  removalTracks,
  resetState,
  reviewRequest,
  selectedTracks,
  signature,
} from "./store.js";

const state = createState();
const { job, media, review, result, mask } = state;

const $ = id => document.getElementById(id);
const video = $("video");
const jobStorageKey = "videowipe.currentJobId";
const playbackLease = crypto.randomUUID();
const position = () => video.currentTime + (media.view === "trial" && job.trial ? job.trial.start_seconds : 0);

function storageGet(key) {
  try {
    return sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

function storageSet(key, value) {
  try {
    if (value === null)
      sessionStorage.removeItem(key);
    else
      sessionStorage.setItem(key, value);
  } catch {}
}

function notify(text, tone = "info") {
  $("message").textContent = text;
  $("message").dataset.tone = tone;
  $("message").hidden = !text;
}

function showWarnings(warnings = []) {
  if (warnings.length)
    notify("需留意：" + warnings.join("；"));
}

function saveReview(recordUndo = true) {
  if (!job.id || !canEdit(state)) return review.saveQueue;
  const jobId = job.id, generation = review.saveGeneration, body = readReviewRequest();
  const overrides = {
    selected_ids: body.selected_ids,
    bbox_overrides: body.bbox_overrides,
    segment_overrides: body.segment_overrides,
    protections: body.protections
  };
  mask.epoch++;
  $("maskCanvas").hidden = true;
  if ($("showMask").checked)
    $("maskState").textContent = "正在更新范围…";
  review.saving++;
  $("saveState").textContent = "正在保存…";
  renderActions();
  review.saveQueue = review.saveQueue.catch(() => {}).then(async () => {
    try {
      if (jobId !== job.id || generation !== review.saveGeneration) return;
      const data = await api.saveReview(jobId, {
        expected_revision: review.revision,
        overrides
      });
      if (jobId !== job.id) return;
      if (recordUndo && review.savedReview && JSON.stringify(review.savedReview) !== JSON.stringify(overrides))
        review.undoStack.push(structuredClone(review.savedReview));
      review.savedReview = structuredClone(overrides);
      review.revision = data.review_revision;
      review.saveError = null;
      if (media.view === "clean")
        $("viewLabel").textContent = result.reviewRevision === review.revision ? "清理结果" : "上次结果 · 修改尚未导出";
    } catch (error) {
      if (jobId !== job.id) return;
      review.saveError = error;
      if (error.status === 409) {
        review.saveGeneration++;
        review.loaded = false;
        await loadPreview(jobId);
        review.saveError = null;
        notify("另一页面已修改决定，已载入当前版本，请核对后继续。", "error");
      } else
        notify("审阅尚未保存：" + error.message, "error");
    } finally {
      review.saving--;
      if (jobId === job.id)
        $("saveState").textContent = review.saveError ? "保存未完成" : review.saving ? "正在保存…" : "已保存";
      renderActions();
      scheduleMask();
    }
  });
  return review.saveQueue;
}

async function flushReview() {
  await saveReview();
  if (review.saveError)
    throw review.saveError;
}

function readReviewRequest() {
  return reviewRequest(review, $("start").value, $("duration").value);
}

function stageMetrics() {
  return media.source ? imageMetrics(media.source, $("stage").getBoundingClientRect()) : null;
}

function trackLabel(track) {
  return trackName(track, review.tracks);
}

function validRange() {
  const start = $("start");
  if (!mask.hasRemoval || !media.source || !start.value.trim() || !start.validity.valid)
    return false;
  return validTrialRange(removalTracks(review), media.source.fps, duration(media.source), Number(start.value), Number($("duration").value));
}

function recommend() {
  if (!media.source) return;
  const start = recommendTrialWindow(removalTracks(review), media.source.fps, duration(media.source), Number($("duration").value));
  if (start !== null)
    $("start").value = String(start);
}

function invalidateTrial() {
  if (job.trial && signature(job.trial.request) !== signature(readReviewRequest())) {
    const at = position();
    job.trial = null;
    if (media.view === "trial")
      void setMedia("source", at);
  }
  mask.hasRemoval = true;
  scheduleMask();
  renderActions();
  renderTimeline();
}

function updateMeta() {
  if (!media.source) return;
  $("filemeta").textContent = `${fmt(duration(media.source), true)} · ${media.source.width} × ${media.source.height}${media.source.provisional ? "" : ` · ${Number(media.source.fps.toFixed(3))} fps`}`;
  $("seek").max = duration(media.source);
  $("seek").step = 1 / media.source.fps;
  $("start").max = Math.max(0, (media.source.frame_count - 1) / media.source.fps);
  $("start").step = "any";
  $("totalTime").textContent = fmt(duration(media.source), true);
  $("midTick").textContent = fmt(duration(media.source) / 2);
  $("endTick").textContent = fmt(duration(media.source));
  $("stage").style.setProperty("--ratio", media.source.width / (media.source.height * (media.view === "trial" ? 2 : 1)));
}

function mediaEvent(event) {
  return new Promise((resolve, reject) => {
    const done = error => {
      clearTimeout(timer);
      video.removeEventListener(event, ok);
      video.removeEventListener("error", bad);
      error ? reject(error) : resolve();
    };
    const ok = () => done();
    const bad = () => done(new Error("此格式暂不能在浏览器预览"));
    const timer = setTimeout(() => done(new Error("视频定位超时，请重试")), 15000);
    video.addEventListener(event, ok, { once: true });
    video.addEventListener("error", bad, { once: true });
  });
}

async function setMedia(next, at = position()) {
  const epoch = ++media.epoch;
  if (job.id) {
    try {
      await api.setPlayback(job.id, {
        lease_id: playbackLease,
        trial_id: next === "trial" ? job.trial.id : null
      });
    } catch (error) {
      if (next === "trial") {
        notify(error.message, "error");
        return;
      }
    }
  }
  if (epoch !== media.epoch) return;
  video.pause();
  $("maskCanvas").hidden = true;
  media.view = next;
  media.seeking = true;
  $("stage").classList.add("is-seeking");
  $("overlays").replaceChildren();
  $("stage").classList.toggle("is-comparison", next === "trial");
  $("compareLabels").hidden = next !== "trial";
  $("viewLabel").hidden = next === "trial";
  $("viewLabel").textContent = next === "clean" ? result.reviewRevision === review.revision ? "清理结果" : "上次结果 · 修改尚未导出" : "原片";
  $("fallbackFrame").hidden = true;
  updateMeta();
  renderActions();
  const url = next === "trial" ? api.trialVideoUrl(job.id, job.trial.id) : next === "clean" ? api.resultVideoUrl(job.id, result.revision || "legacy") : media.localURL || api.sourceVideoUrl(job.id);
  try {
    if (video.getAttribute("src") !== url) {
      const loaded = mediaEvent("loadedmetadata");
      video.src = url;
      video.load();
      await loaded;
    } else if (video.readyState < 1)
      await mediaEvent("loadedmetadata");
    if (epoch !== media.epoch) return;
    if (!media.source && next === "source")
      media.source = {
        width: video.videoWidth,
        height: video.videoHeight,
        fps: 25,
        frame_count: video.duration * 25,
        provisional: true
      };
    const lastFrame = video.duration - 1 / (media.source?.fps || 25);
    const offset = next === "trial" ? job.trial.start_seconds : 0;
    const target = Math.max(0, Math.min(lastFrame, at - offset));
    if (Math.abs(video.currentTime - target) > 0.00001 || video.readyState < 2) {
      const settled = mediaEvent("seeked");
      video.currentTime = target;
      await settled;
    }
    if (epoch !== media.epoch) return;
    if (next === "source")
      media.sourceSupported = true;
    updateMeta();
    updatePlayback();
  } catch (error) {
    if (epoch !== media.epoch) return;
    if (next === "source") {
      media.sourceSupported = false;
      notify(`${error.message}，仍可检测并使用目标画面查看。`);
      showEvidenceFrame();
    } else
      notify(error.message, "error");
  } finally {
    if (epoch === media.epoch) {
      media.seeking = false;
      $("stage").classList.remove("is-seeking");
      renderOverlays();
      renderActions();
      scheduleMask();
    }
  }
}

function showEvidenceFrame() {
  const track = review.tracks.find(t => t.id === review.activeTrackId) || review.tracks[0];
  if (track) {
    $("fallbackFrame").src = track.evidence_url;
    $("fallbackFrame").hidden = false;
  }
}

function updatePlayback() {
  $("currentTime").textContent = fmt(position(), true);
  $("seek").value = position();
}

function renderTimeline() {
  $("presenceTrack").replaceChildren();
  if (!media.source) {
    $("trialWindow").hidden = true;
    $("windowLabel").textContent = "";
    $("rangeLabel").textContent = "拖动时间轴查看原片";
    return;
  }
  for (const track of selectedTracks(review))
    for (const [a, b] of track.segments) {
      const span = document.createElement("span");
      span.className = "presence";
      span.style.left = a / media.source.frame_count * 100 + "%";
      span.style.width = (b - a) / media.source.frame_count * 100 + "%";
      $("presenceTrack").append(span);
    }
  const start = Number($("start").value), end = Math.min(duration(media.source), start + Number($("duration").value));
  $("trialWindow").hidden = !review.loaded || !validRange();
  $("trialWindow").style.left = start / duration(media.source) * 100 + "%";
  $("trialWindow").style.width = (end - start) / duration(media.source) * 100 + "%";
  $("windowLabel").textContent = review.loaded && validRange() ? `试擦 ${fmt(start, true)}–${fmt(end, true)}` : "";
  $("rangeLabel").textContent = review.loaded ? "绿色为目标出现时间 · 橙色为试擦范围" : "拖动时间轴查看原片";
}

function renderActions() {
  const isBusy = busy(job.status);
  const editable = canEdit(state);
  const canRun = review.finalPlanReady && ["preview_ready", "done"].includes(job.status);
  const trialReady = job.trial?.ready && signature(job.trial.request) === signature(readReviewRequest());
  $("intro").hidden = Boolean(job.file || job.id);
  $("workspace").hidden = $("projectline").hidden = !job.file && !job.id;
  $("choose").disabled = isBusy;
  $("restart").disabled = isBusy;
  $("restart").hidden = isBusy;
  $("busy").hidden = !isBusy || job.status === "pending" && review.loaded;
  $("reviewProgress").hidden = job.status !== "pending" || !review.loaded;
  $("cancel").hidden = !["pending", "running", "trial_running", "cancelling"].includes(job.status);
  $("cancel").disabled = job.status === "cancelling";
  $("retry").hidden = !["error", "interrupted", "cancelled"].includes(job.status);
  $("primary").hidden = false;
  $("download").hidden = !result.revision;
  $("primary").disabled = isBusy || review.saving > 0
    || (job.status === "ready" ? !job.file : !canRun || !validRange());
  $("extra").hidden = !review.loaded;
  $("direct").hidden = Boolean(trialReady);
  $("direct").disabled = isBusy || !canRun || review.saving > 0 || !review.selectedIds.length || !mask.hasRemoval;
  for (const id of ["start", "duration", "recommend", "boxWidth", "boxY", "resetBox"]) {
    $(id).disabled = !editable;
  }
  $("revisionTools").hidden = $("protectionDetails").hidden = !review.loaded;
  $("drawProtect").disabled = $("addProtect").disabled = !editable;
  $("undoReview").disabled = !editable || !review.undoStack.length || review.saving > 0;
  $("applySegments").disabled = $("resetSegments").disabled = !editable;
  $("targetList").inert = isBusy && !editable;
  $("overlays").inert = !editable;
  document.querySelector('[data-view="trial"]').disabled = !trialReady || isBusy;
  document.querySelector('[data-view="clean"]').hidden = !result.revision;
  document.querySelector('[data-view="clean"]').disabled = isBusy;
  for (const button of document.querySelectorAll('[data-view]'))
    button.setAttribute("aria-pressed", String(button.dataset.view === media.view));
  $("play").disabled = isBusy && job.status !== "pending" || media.seeking || media.view === "source" && !media.sourceSupported;
  $("seek").disabled = media.seeking || media.view === "source" && !media.sourceSupported;
  const labels = {
    ready: ["等待检测", "先确认要清理的内容", "可以先播放视频，再开始检测。", "检测目标 →"],
    uploading: ["正在复制视频", "正在复制视频", "文件保存在本机。", "正在复制…"],
    pending: ["正在检测", "正在寻找清理目标", "检测结束后可先试擦一小段。", "正在检测…"],
    preview_ready: trialReady ? ["试擦已就绪", "这段效果满意吗？", "仅代表所选片段，可以调整目标后重新试擦。", "满意，处理全片 →"] : [
      "可以试擦",
      "先看一小段，再决定",
      validRange() ? "已推荐包含目标的片段，也可以手动调整时间。" : review.selectedIds.length ? "所选时间没有有效目标，请使用推荐片段。" : "尚未选择清理目标。",
      `先看这 ${Math.min(duration(media.source) || 3, Number($("duration").value))} 秒效果 →`
    ],
    trial_running: ["正在试擦", "正在修复所选片段", "全片处理等待你确认。", "正在试擦…"],
    running: ["正在处理", "正在清理全片", "完成后可在这里播放、检查和下载。", "正在处理…"],
    done: [
      "处理完成",
      "检查成片，必要时再修改",
      "按下方建议复查，也可修改时间或保护区后重新试擦。",
      trialReady ? "按当前修改重新导出 →" : "先试擦当前修改 →"
    ],
    error: ["处理停止", "本次处理未完成", "原视频保留，可换片重新开始。", "处理停止"],
    cancelled: ["已取消", "任务已取消", "可点击重试重新检测，或换一个视频。", "已取消"]
  };
  const text = labels[job.status] || labels.ready;
  $("status").textContent = text[0];
  $("busyTitle").textContent = text[0];
  $("actionTitle").textContent = text[1];
  $("actionHint").textContent = text[2];
  $("primary").textContent = text[3];
  if (job.status === "pending" && review.loaded) {
    $("status").textContent = "目标可审阅";
    $("busyTitle").textContent = "正在确认出现时间";
    $("primary").textContent = "确认时间后试擦";
    $("actionTitle").textContent = "可以先选目标";
    $("actionHint").textContent = "正在确认出现时间，完成后即可试擦。";
  }
  if (job.status === "cancelling") {
    $("status").textContent = "正在取消";
    $("busyTitle").textContent = "正在取消";
    $("actionTitle").textContent = "正在安全结束处理";
    $("primary").textContent = "正在取消…";
    $("actionHint").textContent = "等待当前分段安全结束。";
  }
  if (job.status === "interrupted") {
    $("status").textContent = "处理已中断";
    $("actionTitle").textContent = "可以从这里重试";
    $("primary").textContent = "请点击重试";
    $("actionHint").textContent = "已保存的决定和成功视频保留，可点击重试。";
  }
  if (!mask.hasRemoval && review.loaded)
    $("actionHint").textContent = "没有需要处理的区域，请调整选择或保护范围。";
  if (job.id)
    $("download").href = api.downloadUrl(job.id);
  $("download").textContent = result.reviewRevision === review.revision ? "下载成片" : "下载上次成片";
}

function renderTargets() {
  $("targetList").replaceChildren();
  $("targetCount").textContent = review.loaded ? `${review.selectedIds.length} / ${review.tracks.length} 项待清理` : "等待检测";
  $("selectionSummary").textContent = review.selectedIds.length ? "将移除已勾选的目标。" : "勾选需要清理的内容；未勾选的目标仍可查看。";
  if (!review.tracks.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = review.loaded ? "没有发现可清理目标。" : "检测后将在这里显示目标画面和出现时间。";
    $("targetList").append(empty);
  }
  for (const track of review.tracks) {
    const row = document.createElement("div");
    row.className = "target" + (track.id === review.activeTrackId ? " is-active" : "");
    row.dataset.trackId = track.id;
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = review.selectedIds.includes(track.id);
    checkbox.disabled = !canEdit(state);
    checkbox.setAttribute("aria-label", "移除" + trackLabel(track));
    checkbox.addEventListener("change", () => {
      review.selectedIds = checkbox.checked ? [...review.selectedIds, track.id] : review.selectedIds.filter(id => id !== track.id);
      if (!review.manualTime)
        recommend();
      invalidateTrial();
      renderTargets();
      renderOverlays();
      void saveReview();
    });
    const button = document.createElement("button");
    button.className = "target-inspect";
    button.type = "button";
    button.setAttribute("aria-label", "定位" + trackLabel(track));
    button.addEventListener("click", () => inspect(track.id));
    const title = document.createElement("span");
    title.className = "target-title";
    title.textContent = trackLabel(track);
    const badge = document.createElement("small");
    badge.textContent = checkbox.checked ? "移除" : "保留";
    title.append(badge);
    const meta = document.createElement("span");
    meta.className = "target-meta";
    const segments = effectiveSegments(review, track);
    meta.textContent = segments.length
      ? segments.map(([a, b]) => `${fmt(a / media.source.fps, true)}–${fmt(b / media.source.fps, true)}`).join("、")
      : "无有效时间";
    if (track.evidence_kind !== "observed")
      meta.textContent += " · 位置参考";
    const canvas = document.createElement("canvas");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", trackLabel(track) + "原片裁剪");
    button.append(title, meta, canvas);
    row.append(checkbox, button);
    $("targetList").append(row);
    if (!review.evidenceImages.has(track.evidence_url))
      review.evidenceImages.set(track.evidence_url, new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error("目标画面未能载入"));
        img.src = track.evidence_url;
      }));
    review.evidenceImages.get(track.evidence_url).then(img => {
      if (!canvas.isConnected) return;
      const [x, y, x2, y2] = track.bbox, w = x2 - x + 1, h = y2 - y + 1;
      canvas.width = Math.min(640, w);
      canvas.height = Math.max(1, Math.round(h * canvas.width / w));
      canvas.getContext("2d").drawImage(img, x, y, w, h, 0, 0, canvas.width, canvas.height);
    }).catch(() => {
      canvas.replaceWith(document.createTextNode("目标画面未能载入，请重新定位"));
    });
  }
  updateEditor();
  $("targetHint").hidden = !review.tracks.length;
  renderActions();
}

function updateEditor() {
  const track = review.tracks.find(t => t.id === review.activeTrackId);
  $("editor").hidden = !track || !review.selectedIds.includes(track.id);
  if (!track) return;
  $("segmentsInput").value = effectiveSegments(review, track).map(([a, b]) => `${a / media.source.fps}, ${b / media.source.fps}`).join("\n");
  const [x, y, x2] = effectiveBBox(review, track);
  $("editorTitle").textContent = trackLabel(track) + " · 区域框";
  $("boxWidth").value = (x2 - x + 1) / media.source.width * 100;
  $("boxY").value = y / media.source.height * 100;
  $("widthValue").textContent = Math.round((x2 - x + 1) / media.source.width * 100) + "%";
  $("yValue").textContent = Math.round(y / media.source.height * 100) + "%";
}

function inspect(id) {
  review.activeTrackId = id;
  const track = review.tracks.find(t => t.id === id);
  renderTargets();
  void setMedia("source", track.evidence_frame / media.source.fps);
}

function beginPointerEdit(event, track, edge) {
  if (!canEdit(state)) return;
  if (event.button !== undefined && event.button !== 0) return;
  event.preventDefault();
  event.stopPropagation();
  setActiveTrack(track.id);
  const metrics = stageMetrics();
  if (!metrics) return;
  const startX = event.clientX;
  const startY = event.clientY;
  const startBBox = [...effectiveBBox(review, track)];
  const target = event.currentTarget;
  target.focus();
  target.setPointerCapture(event.pointerId);
  target.onpointermove = moveEvent => {
    const dx = Math.round((moveEvent.clientX - startX) / metrics.scale);
    const dy = Math.round((moveEvent.clientY - startY) / metrics.scale);
    storeDraft(track, transformBBox(startBBox, edge, dx, dy, metrics.sourceWidth, metrics.sourceHeight));
  };
  target.onpointerup = target.onpointercancel = () => {
    void saveReview();
    target.onpointermove = null;
    target.onpointerup = null;
    target.onpointercancel = null;
  };
}

function keyboardEdit(event, track, edge) {
  if (!canEdit(state)) return;
  const deltas = {
    ArrowLeft: [-1, 0],
    ArrowRight: [1, 0],
    ArrowUp: [0, -1],
    ArrowDown: [0, 1]
  };
  if (!deltas[event.key]) return;
  event.preventDefault();
  event.stopPropagation();
  setActiveTrack(track.id);
  const metrics = stageMetrics();
  if (!metrics) return;
  const amount = event.shiftKey ? 10 : 1;
  const [dx, dy] = deltas[event.key].map(value => value * amount);
  clearTimeout(review.keyboardSave);
  review.keyboardSave = setTimeout(() => void saveReview(), 200);
  storeDraft(track, transformBBox(effectiveBBox(review, track), edge, dx, dy, metrics.sourceWidth, metrics.sourceHeight));
}

function setActiveTrack(id) {
  review.activeTrackId = id;
  for (const row of $("targetList").children)
    row.classList.toggle("is-active", row.dataset.trackId === id);
  for (const box of $("overlays").children)
    box.classList.toggle("is-active", box.dataset.trackId === id);
  updateEditor();
}

function storeDraft(track, bbox) {
  if (!canEdit(state) || !review.selectedIds.includes(track.id)) return;
  if (bbox.every((n, i) => n === track.bbox[i]))
    delete review.bboxDrafts[track.id];
  else
    review.bboxDrafts[track.id] = bbox;
  invalidateTrial();
  updateEditor();
  updateOverlayPositions();
}

function updateOverlayPositions() {
  const metrics = stageMetrics();
  if (!metrics) return;
  for (const box of $("overlays").children) {
    const track = review.tracks.find(t => t.id === box.dataset.trackId);
    if (!track) continue;
    const [x, y, x2, y2] = effectiveBBox(review, track);
    Object.assign(box.style, {
      left: metrics.left + x * metrics.scale + "px",
      top: metrics.top + y * metrics.scale + "px",
      width: (x2 - x + 1) * metrics.scale + "px",
      height: (y2 - y + 1) * metrics.scale + "px"
    });
  }
}

function updateOverlayVisibility() {
  const frame = media.sourceSupported ? Math.floor(position() * (media.source?.fps || 25) + 1e-7) : review.tracks.find(t => t.id === review.activeTrackId)?.evidence_frame || 0;
  for (const box of $("overlays").children) {
    const track = review.tracks.find(t => t.id === box.dataset.trackId);
    box.hidden = !track.segments.some(([a, b]) => a <= frame && frame < b);
  }
}

function renderOverlays() {
  $("overlays").replaceChildren();
  if (media.view !== "source" || busy(job.status) && !canEdit(state) || media.seeking || !review.loaded || job.status === "done")
    return;
  for (const track of review.tracks) {
    const selected = review.selectedIds.includes(track.id), box = document.createElement("div");
    box.dataset.trackId = track.id;
    box.className = "bbox-box" + (track.id === review.activeTrackId ? " is-active" : "");
    box.tabIndex = 0;
    box.setAttribute("role", "group");
    box.setAttribute("aria-label", `${selected ? "调整" : "查看"}${trackLabel(track)}区域`);
    if (selected) {
      box.addEventListener("pointerdown", e => {
        video.pause();
        beginPointerEdit(e, track, "move");
      });
      box.addEventListener("keydown", e => {
        video.pause();
        keyboardEdit(e, track, "move");
      });
      for (const edge of ["n", "ne", "e", "se", "s", "sw", "w", "nw"]) {
        const handle = document.createElement("button");
        handle.type = "button";
        handle.className = "bbox-handle";
        handle.dataset.edge = edge;
        handle.setAttribute("aria-label", `调整${trackLabel(track)} ${edge} 边缘`);
        handle.addEventListener("pointerdown", e => beginPointerEdit(e, track, edge));
        handle.addEventListener("keydown", e => keyboardEdit(e, track, edge));
        box.append(handle);
      }
    } else {
      box.style.borderStyle = "dashed";
      box.addEventListener("click", () => inspect(track.id));
      box.addEventListener("keydown", e => {
        if (e.key === "Enter")
          inspect(track.id);
      });
    }
    $("overlays").append(box);
  }
  updateOverlayPositions();
  updateOverlayVisibility();
}

function rememberJob(id) {
  job.id = id;
  storageSet(jobStorageKey, id);
}

async function loadPreview(jobId) {
  let preview;
  try {
    preview = await api.getPreview(jobId);
  } catch (error) {
    const status = await api.getJob(jobId);
    if (status.state !== "preview_ready") return applyStatus(status);
    throw error;
  }
  if (jobId !== job.id) return;
  const keepDraft = review.loaded;
  const oldSelection = [...review.selectedIds];
  const oldBoxes = { ...review.bboxDrafts };
  const oldSegments = review.segmentDrafts;
  const oldProtections = review.protections;
  const oldManual = review.manualTime;
  const oldStart = $("start").value;
  const oldDuration = $("duration").value;
  media.source = preview.source;
  review.tracks = preview.tracks || [];
  review.selectedIds = review.tracks.filter(t => t.action === "remove").map(t => t.id);
  review.bboxDrafts = {};
  review.segmentDrafts = {};
  review.protections = [];
  review.manualTime = false;
  let saved = preview.overrides || preview.confirmed_review || preview.trial?.request;
  if (saved)
    saved = {
      ...preview.trial?.request,
      ...saved
    };
  if (!keepDraft)
    review.revision = preview.review_revision;
  review.finalPlanReady = preview.final_plan_ready;
  if (saved) {
    review.segmentDrafts = structuredClone(saved.segment_overrides || {});
    review.protections = structuredClone(saved.protections || []);
    review.selectedIds = Array.isArray(saved.selected_ids) ? saved.selected_ids.filter(id => review.tracks.some(t => t.id === id)) : review.selectedIds;
    for (const [id, box] of Object.entries(saved.bbox_overrides || {})) {
      if (review.tracks.some(t => t.id === id) && validBBox(box, media.source.width, media.source.height)) {
        review.bboxDrafts[id] = box;
      }
    }
    review.manualTime = saved.manualTime ?? true;
    $("start").value = Number.isFinite(saved.start_seconds) ? saved.start_seconds : 0;
    $("duration").value = saved.duration_seconds === 5 ? "5" : "3";
  } else if (preview.recommended_trial) {
    $("start").value = preview.recommended_trial.start_seconds;
    $("duration").value = "3";
  }
  if (!saved && !preview.recommended_trial)
    recommend();
  if (keepDraft) {
    review.segmentDrafts = oldSegments;
    review.protections = oldProtections;
    review.selectedIds = oldSelection;
    review.bboxDrafts = oldBoxes;
    review.manualTime = oldManual;
    $("start").value = oldStart;
    $("duration").value = oldDuration;
    if (!review.manualTime)
      recommend();
  }
  $("previousReview").hidden = !preview.previous_review?.overrides;
  $("previousReviewItems").replaceChildren();
  if (preview.previous_review?.overrides) {
    const old = preview.previous_review;
    for (const candidate of old.candidates) {
      const item = document.createElement("p"), box = old.overrides.bbox_overrides?.[candidate.id] || candidate.bbox;
      item.textContent = `${old.overrides.selected_ids.includes(candidate.id) ? "移除" : "保留"} · ${candidate.label} · 区域 ${box.join(", ")}`;
      $("previousReviewItems").append(item);
    }
  }
  if (!keepDraft) {
    review.savedReview = {
      selected_ids: [...review.selectedIds],
      bbox_overrides: structuredClone(review.bboxDrafts),
      segment_overrides: structuredClone(review.segmentDrafts),
      protections: structuredClone(review.protections)
    };
    review.undoStack = [];
  }
  review.loaded = true;
  renderProtections();
  review.activeTrackId = review.tracks[0]?.id || null;
  $("filename").textContent = preview.original_filename;
  updateMeta();
  renderTargets();
  renderTimeline();
  renderOverlays();
  if (job.status === "preview_ready" && !(preview.trial?.ready && signature(preview.trial.request) === signature(readReviewRequest()))) {
    const stored = Number(preview.trial?.start_seconds || 0);
    void setMedia("source", stored || (review.tracks[0]?.evidence_frame || 0) / media.source.fps);
  }
}

function closeStream() {
  if (job.stream) {
    job.stream.close();
    job.stream = null;
  }
}

async function applyStatus(data) {
  if (data.id !== job.id) return;
  const wasFinal = review.finalPlanReady;
  job.status = data.state;
  result.revision = data.result_revision || null;
  result.reviewRevision = data.result_review_revision ?? null;
  $("resultReview").hidden = job.status !== "done";
  review.finalPlanReady = Boolean(data.final_plan_ready);
  if (["preview_ready", "done", "error", "cancelled", "interrupted"].includes(job.status))
    closeStream();
  if (data.review_ready && (!review.loaded || !wasFinal && review.finalPlanReady) && !job.previewLoading) {
    job.previewLoading = true;
    try {
      await loadPreview(data.id);
    } finally {
      job.previewLoading = false;
    }
  }
  $("filename").textContent = data.original_filename || $("filename").textContent;
  renderActions();
  const phaseNames = {
    upload: "复制视频",
    plan: "准备检测",
    prepare: "准备处理",
    detect: "检测目标",
    refine: "确认出现时间",
    persist: "保存计划",
    inpaint: "修复画面",
    predict: "计算或复用预测",
    compose: "从原片重新合成",
    encode: "编码视频",
    complete: "已完成",
    trial: "准备试擦",
    preview: "等待审阅"
  };
  $("busyHint").textContent = (phaseNames[data.phase] || "正在处理") + (data.progress > 0 ? ` · 当前阶段 ${Math.round(data.progress * 100)}%` : "");
  if (data.completed && data.total)
    $("busyHint").textContent += ` · ${data.completed} / ${data.total}${data.phase === "inpaint" || data.phase === "refine" ? " 帧" : ""}`;
  if (data.remaining_seconds)
    $("busyHint").textContent += ` · 处理约剩 ${Math.ceil(data.remaining_seconds[0])}–${Math.ceil(data.remaining_seconds[1])} 秒`;
  if (data.phase_counts?.predict || data.phase_counts?.compose) {
    const p = data.phase_counts.predict, c = data.phase_counts.compose;
    $("busyHint").textContent += (p ? ` · 预测 ${p[0]}/${p[1]} 帧` : "") + (c ? ` · 已合成 ${c[0]}/${c[1]} 帧` : "");
  }
  if (data.device)
    $("busyHint").textContent += ` · ${Array.isArray(data.device.device) ? data.device.device.join(", ") : data.device.device}`;
  $("reviewProgress").textContent = $("busyHint").textContent;
  if (data.conflicts?.length)
    notify("部分目标的出现证据已变化，请取消这些目标的选择后再试擦。", "error");
  if (data.progress > 0)
    $("progress").value = data.progress * 100;
  else
    $("progress").removeAttribute("value");
  if (data.state === "preview_ready" || data.state === "done") {
    if (!review.loaded)
      await loadPreview(data.id);
    if (data.id !== job.id) return;
    if (data.state === "done") {
      await showDone(data.id);
      showWarnings(data.warnings);
      return;
    }
    if (data.error) {
      job.trial = null;
      notify(`试擦未完成：${data.error}。视频和选择已保留，可以重试。`, "error");
    } else if (data.trial?.ready && signature(data.trial.request) === signature(readReviewRequest())) {
      job.trial = data.trial;
      void setMedia("trial", job.trial.start_seconds);
      notify(`试擦已就绪，用时 ${job.trial.elapsed_s} 秒。上下画面同步，仅代表这段效果。`);
    } else
      showWarnings(data.warnings);
    renderTargets();
    renderActions();
    renderTimeline();
    renderOverlays();
  } else if (data.state === "error" || data.state === "cancelled" || data.state === "interrupted") {
    notify(data.state === "cancelled" ? "已取消，可点击重试重新检测。" : data.error || "处理已停止", "error");
    renderTargets();
    renderActions();
  }
}

async function showDone(jobId) {
  job.status = "done";
  job.trial = null;
  renderTargets();
  renderActions();
  const data = await api.getJob(jobId);
  if (jobId !== job.id) return;
  job.trial = data.trial?.ready ? data.trial : null;
  renderActions();
  const at = data.trial?.start_seconds || 0;
  await setMedia("clean", at);
  await loadResultReview();
}

function startProgressStream(jobId) {
  closeStream();
  const connection = api.openProgressStream(jobId, data => {
    void applyStatus(data).catch(error => notify(error.message, "error"));
  });
  job.stream = connection;
  let reconnecting = false;
  connection.onopen = () => {
    if (job.stream !== connection) return;
    if (reconnecting) {
      reconnecting = false;
      notify("");
    }
    void api.getJob(jobId).then(applyStatus).catch(error => {
      if (error.status === 404)
        closeStream();
      notify(error.status === 404 ? "任务已不存在，无法恢复。" : error.message, "error");
    });
  };
  connection.onerror = () => {
    if (job.stream !== connection || [
        "preview_ready",
        "done",
        "error",
        "cancelled",
        "interrupted"
      ].includes(job.status))
      return;
    reconnecting = true;
    notify("正在重新连接进度，连接后将确认任务状态。");
    void api.getJob(jobId).catch(error => {
      if (error.status === 404) {
        closeStream();
        notify("任务已不存在，无法恢复。", "error");
      }
    });
  };
}

async function restoreJob() {
  let data = null;
  const storedId = storageGet(jobStorageKey);
  if (storedId) {
    try {
      data = await api.getJob(storedId);
    } catch {
      storageSet(jobStorageKey, null);
    }
  }
  if (!data)
    data = await api.getCurrentJob();
  if (!data || data.state === "idle") {
    if (data?.recovery_error)
      notify("任务恢复未完成：" + data.recovery_error, "error");
    return;
  }
  rememberJob(data.id);
  job.status = data.state;
  renderActions();
  if (data.review_ready) {
    try {
      await loadPreview(data.id);
    } catch {}
  }
  if (busy(data.state)) {
    void setMedia("source", data.trial?.start_seconds || 0);
    startProgressStream(data.id);
  }
  await applyStatus(data);
}

async function reset() {
  if (busy(job.status)) return;
  try {
    const current = await api.getCurrentJob();
    if (current.id === job.id)
      await api.deleteCurrentJob();
  } catch (error) {
    notify(error.message, "error");
    return;
  }
  closeStream();
  video.pause();
  if (media.localURL)
    URL.revokeObjectURL(media.localURL);
  resetState(state);
  rememberJob(null);
  video.removeAttribute("src");
  video.load();
  $("fallbackFrame").hidden = true;
  $("stage").classList.remove("is-seeking");
  $("resultReview").hidden = true;
  $("showMask").checked = false;
  $("maskCanvas").hidden = true;
  renderProtections();
  $("fileInput").value = "";
  $("start").value = 0;
  $("duration").value = "3";
  notify("");
  renderTargets();
  renderActions();
  renderOverlays();
  renderTimeline();
  $("saveState").textContent = "";
  $("previousReview").hidden = true;
  $("previousReviewItems").replaceChildren();
}

async function pickFile(file) {
  if (!file || busy(job.status)) return;
  if (job.id) {
    await reset();
    if (job.id) return;
  }
  if (media.localURL)
    URL.revokeObjectURL(media.localURL);
  job.file = file;
  media.source = null;
  media.sourceSupported = true;
  job.status = "ready";
  media.view = "source";
  media.localURL = URL.createObjectURL(file);
  $("filename").textContent = file.name;
  notify("");
  renderActions();
  await setMedia("source", 0);
  renderTimeline();
}

async function submit() {
  if (!job.file || busy(job.status)) return;
  job.status = "uploading";
  renderActions();
  notify("");
  try {
    const data = await api.createJob(job.file, $("intent").value);
    rememberJob(data.id);
    job.status = data.state;
    await applyStatus(data);
    if (busy(job.status))
      startProgressStream(data.id);
  } catch (error) {
    job.status = "ready";
    notify(error.message, "error");
    renderActions();
  }
}

async function runTrial() {
  if (!["preview_ready", "done"].includes(job.status) || !review.finalPlanReady || !validRange())
    return;
  const jobId = job.id;
  try {
    await flushReview();
  } catch {
    return;
  }
  if (jobId !== job.id) return;
  const body = {
    ...readReviewRequest(),
    expected_revision: review.revision,
    operation_id: crypto.randomUUID()
  };
  job.trial = null;
  job.status = "trial_running";
  renderActions();
  notify("");
  try {
    const data = await api.startTrial(job.id, body);
    await applyStatus(data);
    if (busy(job.status))
      startProgressStream(job.id);
  } catch (error) {
    job.status = "preview_ready";
    notify(`试擦未完成：${error.message}。可以调整或重试。`, "error");
    renderActions();
  }
}

async function confirmRun() {
  if (!["preview_ready", "done"].includes(job.status) || !review.finalPlanReady || !review.selectedIds.length)
    return;
  const jobId = job.id;
  try {
    await flushReview();
  } catch {
    return;
  }
  if (jobId !== job.id) return;
  job.status = "running";
  renderActions();
  notify("");
  const body = readReviewRequest();
  try {
    const data = await api.confirmJob(job.id, {
      selected_ids: body.selected_ids,
      bbox_overrides: body.bbox_overrides,
      segment_overrides: body.segment_overrides,
      protections: body.protections,
      expected_revision: review.revision,
      operation_id: crypto.randomUUID()
    });
    await applyStatus(data);
    if (busy(job.status))
      startProgressStream(job.id);
  } catch (error) {
    job.status = "preview_ready";
    notify(error.message, "error");
    renderActions();
  }
}

$("primary").addEventListener("click", () => {
  if (job.status === "ready")
    void submit();
  else if (job.trial?.ready && signature(job.trial.request) === signature(readReviewRequest()))
    void confirmRun();
  else
    void runTrial();
});

$("cancel").addEventListener("click", async () => {
  try {
    await applyStatus(await api.cancelJob(job.id));
  } catch (error) {
    notify(error.message, "error");
  }
});

$("retry").addEventListener("click", async () => {
  try {
    const data = await api.retryJob(job.id, { operation_id: crypto.randomUUID() });
    notify("");
    review.loaded = false;
    await applyStatus(data);
    if (busy(job.status))
      startProgressStream(job.id);
  } catch (error) {
    notify(error.message, "error");
  }
});

for (const id of ["boxWidth", "boxY"])
  $(id).addEventListener("change", () => void saveReview());

$("direct").addEventListener("click", confirmRun);

$("restart").addEventListener("click", reset);

$("choose").addEventListener("click", () => $("fileInput").click());

$("fileInput").addEventListener("change", () => void pickFile($("fileInput").files[0]));

$("intro").addEventListener("dragover", event => event.preventDefault());

$("intro").addEventListener("drop", event => {
  event.preventDefault();
  void pickFile(event.dataTransfer.files[0]);
});

$("start").addEventListener("input", () => {
  review.manualTime = true;
  invalidateTrial();
});

$("duration").addEventListener("change", () => {
  if (!review.manualTime)
    recommend();
  invalidateTrial();
});

$("recommend").addEventListener("click", () => {
  review.manualTime = false;
  recommend();
  invalidateTrial();
});

for (const [id, part] of [["boxWidth", 2], ["boxY", 1]])
  $(id).addEventListener("input", () => {
    const track = review.tracks.find(t => t.id === review.activeTrackId);
    if (!track) return;
    let [x, y, x2, y2] = effectiveBBox(review, track);
    const value = Number($(id).value) / 100;
    if (part === 2)
      x2 = Math.min(media.source.width - 1, Math.max(x + 1, x + Math.round(value * media.source.width) - 1));
    else {
      const h = y2 - y;
      y = Math.max(0, Math.min(media.source.height - 1 - h, Math.round(value * media.source.height)));
      y2 = y + h;
    }
    storeDraft(track, [x, y, x2, y2]);
  });

$("resetBox").addEventListener("click", () => {
  delete review.bboxDrafts[review.activeTrackId];
  invalidateTrial();
  updateEditor();
  updateOverlayPositions();
  void saveReview();
});

function edited() {
  if (!review.manualTime)
    recommend();
  invalidateTrial();
  renderTargets();
  renderTimeline();
  renderOverlays();
  void saveReview();
}

$('applySegments').addEventListener('click', () => {
  try {
    review.segmentDrafts[review.activeTrackId] = parseIntervals($('segmentsInput').value, media.source);
    edited();
  } catch (error) {
    notify(error.message, 'error');
  }
});

$('resetSegments').addEventListener('click', () => {
  delete review.segmentDrafts[review.activeTrackId];
  edited();
});

$('undoReview').addEventListener('click', async () => {
  await review.saveQueue;
  if (!review.undoStack.length) return;
  const previous = review.undoStack.pop();
  review.selectedIds = previous.selected_ids;
  review.bboxDrafts = previous.bbox_overrides;
  review.segmentDrafts = previous.segment_overrides || {};
  review.protections = previous.protections || [];
  invalidateTrial();
  renderTargets();
  renderProtections();
  renderOverlays();
  await saveReview(false);
});

function renderProtections() {
  $('protectionList').replaceChildren();
  $('protectionCount').textContent = review.protections.length;
  for (const region of review.protections) {
    const row = document.createElement('div');
    row.className = 'protection-row';
    const label = document.createElement('label');
    label.textContent = '矩形坐标：左, 上, 右, 下（像素）';
    const box = document.createElement('input');
    box.value = region.bbox.join(', ');
    box.setAttribute('aria-label', '保护区域矩形坐标');
    label.append(box);
    const timeLabel = document.createElement('label');
    timeLabel.textContent = '保护时间（秒，每行：开始, 结束）';
    const intervals = document.createElement('textarea');
    intervals.className = 'segment-edit';
    intervals.value = region.segments.map(([a, b]) => `${a / media.source.fps}, ${b / media.source.fps}`).join('\n');
    timeLabel.append(intervals);
    const save = document.createElement('button');
    save.textContent = '保存保护区域';
    save.type = 'button';
    save.disabled = !canEdit(state);
    save.onclick = () => {
      try {
        const values = box.value.split(/[,，]/).map(v => v.trim());
        const coords = values.map(Number);
        if (values.some(v => v === '') || !validBBox(coords, media.source.width, media.source.height))
          throw new Error('保护矩形需在画面内且至少 2×2 像素');
        const segments = parseIntervals(intervals.value, media.source);
        region.bbox = coords;
        region.segments = segments;
        edited();
        renderProtections();
      } catch (error) {
        notify(error.message, 'error');
      }
    };
    const remove = document.createElement('button');
    remove.textContent = '删除保护';
    remove.type = 'button';
    remove.disabled = !canEdit(state);
    remove.onclick = () => {
      review.protections = review.protections.filter(p => p.id !== region.id);
      edited();
      renderProtections();
    };
    row.append(label, timeLabel, save, remove);
    $('protectionList').append(row);
  }
}

function addProtection(box) {
  if (!canEdit(state)) return;
  if (review.protections.length >= 64) {
    notify('最多添加 64 个保护区域', 'error');
    return;
  }
  review.protections.push({
    id: 'p_' + crypto.randomUUID(),
    bbox: box,
    segments: [[0, media.source.frame_count]]
  });
  $('protectionDetails').open = true;
  edited();
  renderProtections();
  notify('保护区已添加，默认全片生效，可在保护区域中修改时间。');
}

$('addProtect').addEventListener('click', () => addProtection([
  Math.floor(media.source.width * .4),
  Math.floor(media.source.height * .4),
  Math.floor(media.source.width * .6),
  Math.floor(media.source.height * .6)
]));

$('drawProtect').addEventListener('click', async () => {
  if (!canEdit(state)) return;
  await setMedia('source');
  video.pause();
  const canvas = $('protectCanvas');
  canvas.width = media.source.width;
  canvas.height = media.source.height;
  canvas.hidden = false;
  canvas.classList.add('drawing');
  $('overlays').style.pointerEvents = 'none';
  $('overlays').hidden = true;
  notify('在画面拖出保护矩形；按 Esc 退出。');
});

function endDrawing() {
  const canvas = $('protectCanvas');
  canvas.classList.remove('drawing');
  canvas.hidden = true;
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  $('overlays').hidden = false;
  $('overlays').style.pointerEvents = '';
}

$('protectCanvas').addEventListener('pointerdown', event => {
  if (!canEdit(state)) return;
  event.preventDefault();
  const canvas = event.currentTarget, m = stageMetrics(), bounds = $('stage').getBoundingClientRect();
  const point = e => [
    Math.max(0, Math.min(media.source.width - 1, Math.round((e.clientX - bounds.left - m.left) / m.scale))),
    Math.max(0, Math.min(media.source.height - 1, Math.round((e.clientY - bounds.top - m.top) / m.scale)))
  ];
  const start = point(event);
  canvas.setPointerCapture(event.pointerId);
  let box = null;
  canvas.onpointermove = e => {
    const end = point(e);
    box = [
      Math.min(start[0], end[0]),
      Math.min(start[1], end[1]),
      Math.max(start[0], end[0]),
      Math.max(start[1], end[1])
    ];
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = '#45d9fc';
    ctx.lineWidth = 3 / m.scale;
    ctx.strokeRect(box[0], box[1], box[2] - box[0] + 1, box[3] - box[1] + 1);
  };
  canvas.onpointerup = () => {
    canvas.onpointermove = canvas.onpointerup = null;
    endDrawing();
    if (box && box[2] > box[0] && box[3] > box[1])
      addProtection(box);
  };
  canvas.onpointercancel = () => {
    canvas.onpointermove = canvas.onpointerup = null;
    endDrawing();
  };
});

document.addEventListener('keydown', event => {
  if (event.key === 'Escape')
    endDrawing();
});

function scheduleMask() {
  clearTimeout(mask.timer);
  mask.timer = setTimeout(() => void refreshMask(), 120);
}

async function refreshMask() {
  const canvas = $('maskCanvas');
  canvas.hidden = true;
  if (!job.id || !review.finalPlanReady || review.saving || busy(job.status) || media.view === 'trial')
    return;
  const jobId = job.id, revision = review.revision, epoch = ++mask.epoch, frame = Math.max(0, Math.min(media.source.frame_count - 1, Math.floor(position() * media.source.fps)));
  try {
    const response = await api.getMask(jobId, frame, revision);
    if (epoch !== mask.epoch || jobId !== job.id || revision !== review.revision) return;
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.detail || '范围尚未就绪');
    }
    mask.hasRemoval = response.headers.get('X-Has-Removal') !== 'false';
    renderActions();
    if (!$('showMask').checked) {
      $('maskState').textContent = '';
      return;
    }
    const bitmap = await createImageBitmap(await response.blob());
    if (epoch !== mask.epoch || revision !== review.revision || review.saving) {
      bitmap.close();
      return;
    }
    canvas.width = media.source.width;
    canvas.height = media.source.height;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < pixels.data.length; i += 4) {
      pixels.data[i + 3] = pixels.data[i];
      pixels.data[i] = 255;
      pixels.data[i + 1] = 107;
      pixels.data[i + 2] = 53;
    }
    ctx.putImageData(pixels, 0, 0);
    canvas.hidden = false;
    $('maskState').textContent = '橙色为此刻实际处理范围';
  } catch (error) {
    if (epoch === mask.epoch && $('showMask').checked)
      $('maskState').textContent = error.message;
  }
}

$('showMask').addEventListener('change', scheduleMask);

async function loadResultReview() {
  if (!job.id || job.status !== 'done') return;
  const jobId = job.id;
  try {
    const track = $('reviewTrack').value, data = await api.getResultReview(jobId, track);
    if (jobId !== job.id) return;
    result.revision = data.result_revision;
    $('resultReview').hidden = false;
    $('reviewWindows').replaceChildren();
    const chosen = $('reviewTrack').value;
    $('reviewTrack').replaceChildren(new Option('建议位置', ''), ...review.tracks.map(t => new Option(trackLabel(t), t.id)));
    $('reviewTrack').value = chosen;
    for (const window of data.windows) {
      const row = document.createElement('div');
      row.className = 'review-window';
      const go = document.createElement('button');
      go.type = 'button';
      go.textContent = `${fmt(window.start / media.source.fps, true)}–${fmt(window.end / media.source.fps, true)} · ${[...new Set(window.origins.map(o => o.reason))].join(' / ')}`;
      go.onclick = async () => {
        try {
          result.loopWindow = [window.start, window.end];
          await setMedia('clean', window.start / media.source.fps);
          await video.play();
        } catch (error) {
          notify(error.message, 'error');
        }
      };
      const seen = document.createElement('button');
      seen.type = 'button';
      const frame = window.origins[0].frame;
      seen.textContent = data.marks.some(m => m.frame_index === frame && m.status === 'seen') ? '已看过' : '看过了';
      seen.onclick = () => void markResult(frame, 'seen');
      const issue = document.createElement('button');
      issue.type = 'button';
      issue.textContent = data.marks.some(m => m.frame_index === frame && m.status === 'issue') ? '已标记问题' : '标记问题';
      issue.onclick = () => void markResult(frame, 'issue');
      row.append(go, seen, issue);
      $('reviewWindows').append(row);
    }
  } catch (error) {
    notify(error.message, 'error');
  }
}

async function markResult(frame, status) {
  try {
    await api.markResult(job.id, {
      result_revision: result.revision,
      frame_index: frame,
      status
    });
    await loadResultReview();
  } catch (error) {
    notify(error.message, 'error');
  }
}

$('markIssue').addEventListener('click', () => void markResult(Math.min(media.source.frame_count - 1, Math.floor(position() * media.source.fps)), 'issue'));

$('reviewTrack').addEventListener('change', () => void loadResultReview());

$('stopLoop').addEventListener('click', () => {
  result.loopWindow = null;
  video.pause();
});

$('clearPredictions').addEventListener('click', async () => {
  try {
    await api.clearPredictions(job.id);
    notify('本任务预测缓存已清除。');
  } catch (error) {
    notify(error.message, 'error');
  }
});

async function togglePlay() {
  if (busy(job.status) || media.seeking) return;
  if (video.paused) {
    try {
      await video.play();
    } catch {
      notify("浏览器无法播放此视频，可使用目标画面查看。", "error");
    }
  } else
    video.pause();
}

$("play").addEventListener("click", togglePlay);

$("mute").addEventListener("click", () => {
  video.muted = !video.muted;
  $("mute").textContent = video.muted ? "×" : "♪";
  $("mute").setAttribute("aria-label", video.muted ? "取消静音" : "静音");
});

video.addEventListener("play", () => {
  $("play").textContent = "Ⅱ";
  $("play").setAttribute("aria-label", "暂停");
});

video.addEventListener("pause", () => {
  $("play").textContent = "▶";
  $("play").setAttribute("aria-label", "播放");
});

video.addEventListener("timeupdate", () => {
  updatePlayback();
  updateOverlayVisibility();
  if (result.loopWindow && media.view === "clean" && video.currentTime >= result.loopWindow[1] / media.source.fps)
    video.currentTime = result.loopWindow[0] / media.source.fps;
  scheduleMask();
});

$("seek").addEventListener("change", () => void setMedia(media.view, Number($("seek").value)));

$("viewButtons").addEventListener("click", event => {
  const button = event.target.closest('[data-view]');
  if (button && !button.disabled)
    void setMedia(button.dataset.view, position());
});

document.addEventListener("keydown", event => {
  if (event.target.closest("textarea,input,select,button,a,summary,[role=group]")) return;
  if (event.code === "Space") {
    event.preventDefault();
    void togglePlay();
  }
  if (["ArrowLeft", "ArrowRight"].includes(event.code)) {
    event.preventDefault();
    void setMedia(media.view, position() + (event.code === "ArrowRight" ? 1 : -1) / (media.source?.fps || 25));
  }
});

window.addEventListener("resize", updateOverlayPositions);

window.addEventListener("beforeunload", () => {
  if (job.id)
    void api.releasePlayback(job.id, playbackLease);
  if (media.localURL)
    URL.revokeObjectURL(media.localURL);
});

let dark = storageGet("videowipe.theme") === "dark";

function applyTheme() {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme").textContent = dark ? "浅色" : "深色";
}

$("theme").addEventListener("click", () => {
  dark = !dark;
  applyTheme();
  storageSet("videowipe.theme", dark ? "dark" : "light");
});

applyTheme();
renderActions();
void restoreJob().catch(error => notify(error.message, "error")).finally(() => {
  if (job.status === "restoring")
    job.status = "ready";
  renderActions();
});
