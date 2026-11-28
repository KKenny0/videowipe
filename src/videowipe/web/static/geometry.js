export function fmt(value, decimal = false) {
  const time = Math.max(0, Number(value) || 0);
  const minutes = String(Math.floor(time / 60)).padStart(2, "0");
  const seconds = decimal
    ? (time % 60).toFixed(2).padStart(5, "0")
    : String(Math.floor(time % 60)).padStart(2, "0");
  return minutes + ":" + seconds;
}

export function imageMetrics(source, rect) {
  if (!source) return null;
  const scale = Math.min(rect.width / source.width, rect.height / source.height);
  return {
    scale,
    left: (rect.width - source.width * scale) / 2,
    top: (rect.height - source.height * scale) / 2,
    sourceWidth: source.width,
    sourceHeight: source.height,
  };
}

export function transformBBox(start, edge, dx, dy, width, height) {
  let [x1, y1, x2, y2] = start;
  if (edge === "move") {
    dx = Math.max(-x1, Math.min(width - 1 - x2, dx));
    dy = Math.max(-y1, Math.min(height - 1 - y2, dy));
    return [x1 + dx, y1 + dy, x2 + dx, y2 + dy];
  }
  if (edge.includes("w")) x1 = Math.max(0, Math.min(x2 - 1, x1 + dx));
  if (edge.includes("e")) x2 = Math.min(width - 1, Math.max(x1 + 1, x2 + dx));
  if (edge.includes("n")) y1 = Math.max(0, Math.min(y2 - 1, y1 + dy));
  if (edge.includes("s")) y2 = Math.min(height - 1, Math.max(y1 + 1, y2 + dy));
  return [x1, y1, x2, y2];
}

export function validBBox(box, width, height) {
  if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isInteger)) return false;
  const [x1, y1, x2, y2] = box;
  return x1 >= 0 && y1 >= 0 && x2 > x1 && y2 > y1 && x2 < width && y2 < height;
}

export function parseIntervals(text, source) {
  const total = source ? source.frame_count / source.fps : 0;
  return text.trim().split(/\n+/).map(line => {
    const parts = line.split(/[,，]/).map(value => value.trim());
    if (parts.length !== 2 || parts.some(value => value === "")) {
      throw new Error("每行填写开始秒数, 结束秒数");
    }
    const [a, b] = parts.map(Number);
    if (!Number.isFinite(a) || !Number.isFinite(b) || a < 0 || a >= b || b > total) {
      throw new Error("时间需在视频内，且结束晚于开始");
    }
    const frames = [a, b].map(value => {
      const f = value * source.fps;
      return Math.abs(f - Math.round(f)) < 1e-9 ? Math.round(f) : f;
    });
    return [Math.floor(frames[0]), Math.min(source.frame_count, Math.ceil(frames[1]))];
  });
}

export function recommendTrialWindow(tracks, fps, total, length) {
  const merged = [];
  for (const row of tracks.flatMap(track => track.segments).sort((a, b) => a[0] - b[0])) {
    const last = merged.at(-1);
    if (last && row[0] <= last[1]) last[1] = Math.max(last[1], row[1]);
    else merged.push(row.slice());
  }
  merged.sort((a, b) => (b[1] - b[0]) - (a[1] - a[0]) || a[0] - b[0]);
  if (!merged.length) return null;
  const [a, b] = merged[0];
  length = Math.min(total, length);
  return Math.max(0, Math.min(total - length, (a + b) / (2 * fps) - length / 2));
}

export function validTrialRange(tracks, fps, total, first, length) {
  const last = Math.min(total, first + length);
  return Number.isFinite(first) && first >= 0 && first < last
    && tracks.some(track => track.segments.some(([a, b]) => a < Math.ceil(last * fps) && b > Math.floor(first * fps)));
}

export function trackName(track, tracks) {
  const labels = { "bottom subtitle": "底部字幕", "top watermark": "顶部水印", "top logo": "顶部标记" };
  const types = { subtitle: "字幕", watermark: "水印", logo: "标记", text: "文字" };
  const label = labels[track.label] || track.label || types[track.type] || "画面文字";
  const same = tracks.filter(t => t.label === track.label).sort((a, b) => a.bbox[1] - b.bbox[1]);
  return same.length === 2 ? label + " · " + (same[0].id === track.id ? "上行" : "下行") : label;
}
